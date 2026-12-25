"""Measure MIG packing with ordered, resident CUDA probes and real ResourceClaims."""
import argparse
from collections import Counter
import json
import subprocess
import time
from uuid import uuid4

DRIVER = "gpu.nvidia.com"
REFERENCE_IMAGE = (
    "python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
)
SCENARIOS = {
    "three-small": ("1g.10gb", "1g.10gb", "1g.10gb"),
    "mixed": ("1g.10gb", "2g.20gb", "1g.20gb"),
}
LARGE = ("full", "4g.40gb", "3g.40gb")
CUDA = """
import ctypes
import signal
import time
signal.signal(signal.SIGTERM, lambda *_: exit(0))
cuda = ctypes.CDLL('libcuda.so.1')
assert cuda.cuInit(0) == 0
count = ctypes.c_int()
assert cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1
sm = ctypes.c_int()
assert cuda.cuDeviceGetAttribute(ctypes.byref(sm), 16, 0) == 0
print(sm.value, flush=True)
time.sleep(590)
"""


class Benchmark:
    def __init__(self, namespace, nodes):
        self.namespace = namespace
        self.nodes = set(nodes)
        self.run_id = uuid4().hex[:8]
        self.selector = f"llmass.io/mig-packing={self.run_id}"
        self.priority_class = f"llmass-mig-probe-{self.run_id}"
        self.devices = {}
        for resource_slice in self.get("resourceslices")["items"]:
            spec = resource_slice["spec"]
            if spec["driver"] != DRIVER or spec.get("nodeName") not in self.nodes:
                continue
            for device in spec.get("devices", []):
                self.devices[(spec["pool"]["name"], device["name"])] = sorted({
                    int(key.rsplit("-", 1)[1])
                    for counters in device.get("consumesCounters", [])
                    for key in counters["counters"] if key.startswith("memory-slice-")
                })
        if {pool for (pool, _), slots in self.devices.items() if slots} != self.nodes:
            raise RuntimeError("Both nodes must publish partitionable NVIDIA ResourceSlices")
        self.baseline = self.allocations()

    def kubectl(self, *args, manifest=None):
        call = subprocess.run(
            ["kubectl", "-n", self.namespace, *args],
            check=True, capture_output=True, text=True, timeout=60,
            input=json.dumps(manifest) if manifest else None,
        )
        return call.stdout

    def get(self, *args):
        return json.loads(self.kubectl("get", *args, "-o", "json"))

    def allocations(self):
        return sorted(
            (claim["metadata"]["namespace"], claim["metadata"]["name"], allocation["pool"], allocation["device"])
            for claim in self.get("resourceclaims", "-A")["items"]
            for allocation in claim.get("status", {}).get("allocation", {}).get("devices", {}).get("results", [])
            if allocation["driver"] == DRIVER and allocation["pool"] in self.nodes
        )

    def reset(self):
        self.kubectl("delete", "pods", "-l", self.selector, "--wait=true", "--timeout=45s")
        for _ in range(50):
            if self.allocations() == self.baseline:
                return
            time.sleep(0.3)
        raise RuntimeError("The initial DRA allocations did not return after cleanup")

    def create(self, scheduler, profile, name, anchor=None):
        manifest = {
            "apiVersion": "v1", "kind": "Pod",
            "metadata": {"name": name, "labels": {
                "llmass.io/mig-packing": self.run_id, "kai.scheduler/queue": "default-queue",
            }},
            "spec": {
                "schedulerName": scheduler,
                "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                    "nodeSelectorTerms": [{"matchExpressions": [{
                        "key": "kubernetes.io/hostname", "operator": "In",
                        "values": [anchor] if anchor else sorted(self.nodes),
                    }]}],
                }}},
                "tolerations": [{"key": "llmass.io/gpu-experiment", "operator": "Exists"}],
                "automountServiceAccountToken": False, "restartPolicy": "Never",
                "priorityClassName": self.priority_class,
                "activeDeadlineSeconds": 600, "terminationGracePeriodSeconds": 1,
                "resourceClaims": [{"name": "gpu",
                                    "resourceClaimTemplateName": "llmass-h100-" + profile.replace(".", "-")}],
                "containers": [{
                    "name": "probe", "image": REFERENCE_IMAGE, "imagePullPolicy": "IfNotPresent",
                    "command": ["python", "-u", "-c", CUDA], "env": [
                        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"},
                    ],
                    "resources": {"claims": [{"name": "gpu"}], "requests": {"cpu": "10m", "memory": "32Mi"}},
                }],
            },
        }
        if anchor:
            manifest["metadata"]["labels"]["llmass.io/mig-packing"] = self.run_id + "-anchor"
        self.kubectl("create", "-f", "-", manifest=manifest)

    def observe(self, name):
        deadline = time.monotonic() + 55
        unscheduled_since = None
        while time.monotonic() < deadline:
            pod = self.get("pod", name)
            status = pod.get("status", {})
            conditions = {condition["type"]: condition for condition in status.get("conditions", [])}
            node = pod["spec"].get("nodeName")
            if status.get("phase") == "Failed":
                raise RuntimeError(f"{name} failed: {self.kubectl('logs', name)}")
            if node and conditions.get("Ready", {}).get("status") == "True":
                claim_name = status["resourceClaimStatuses"][0]["resourceClaimName"]
                claim = self.get("resourceclaim", claim_name)
                allocation, = claim["status"]["allocation"]["devices"]["results"]
                pool, device = allocation["pool"], allocation["device"]
                logs = self.kubectl("logs", name).strip()
                if logs:
                    return {"node": node, "device": device, "slots": self.devices[(pool, device)], "sm": int(logs)}
            condition = conditions.get("PodScheduled", {})
            message = condition.get("message", "")
            cannot_fit = "cannot allocate" in message or "no new claims to deallocate" in message
            if node is None and condition.get("status") == "False" and cannot_fit:
                if unscheduled_since is None:
                    unscheduled_since = time.monotonic()
                if time.monotonic() - unscheduled_since >= 2.5:
                    return {"pending": message}
            else:
                unscheduled_since = None
            time.sleep(0.35)
        events = self.kubectl("get", "events", "--field-selector", "involvedObject.name=" + name)
        raise RuntimeError(f"No scheduling result for {name}: {events}")

    def trial(self, scheduler, trial_number, scenario, profiles, large_profiles):
        prefix = f"llmass-mig-{self.run_id}-{'kai' if scheduler == 'kai-scheduler' else 'k8s'}"
        small = []
        large = {}
        try:
            if self.allocations() != self.baseline:
                raise RuntimeError("DRA state changed between trials")
            for index, profile in enumerate(profiles):
                name = f"{prefix}-s{index}"
                self.create(scheduler, profile, name)
                result = self.observe(name)
                if "pending" in result:
                    raise RuntimeError(f"Small profile {profile} failed: {result}")
                small.append(dict(profile=profile, **result))

            expected = self.allocations()
            for index, profile in enumerate(large_profiles):
                # Large probes are independent and run against the same resident small pods.
                name = f"{prefix}-l{index}"
                self.create(scheduler, profile, name)
                large[profile] = self.observe(name)
                self.kubectl("delete", "pod", name, "--wait=true", "--timeout=45s")
                for _ in range(50):
                    if self.allocations() == expected:
                        break
                    time.sleep(0.3)
                else:
                    raise RuntimeError(f"Resources from {name} did not return to the small-pod state")
            placements = dict(Counter(result["node"] for result in small))
            print(json.dumps({
                "trial": trial_number, "scenario": scenario, "scheduler": scheduler,
                "small": small, "placement_counts": placements, "large": large,
            }), flush=True)
        finally:
            self.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default="llmass")
    parser.add_argument("--nodes", nargs=2, required=True, metavar=("NODE_A", "NODE_B"))
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--seed-second", action="store_true", help=(
        "Pin a 3g.40gb and a 1g.10gb probe on NODE_B. Test two unpinned 1g.10gb requests, then 3g.40gb."
    ))
    args = parser.parse_args()
    if args.trials < 1 or len(set(args.nodes)) != 2:
        parser.error("Use two distinct nodes and at least one trial")
    benchmark = Benchmark(args.namespace, args.nodes)
    benchmark.kubectl("create", "-f", "-", manifest={
        "apiVersion": "scheduling.k8s.io/v1", "kind": "PriorityClass",
        "metadata": {"name": benchmark.priority_class},
        "value": 0, "globalDefault": False, "preemptionPolicy": "Never",
    })
    try:
        original = benchmark.baseline
        scenarios, large = SCENARIOS, LARGE
        if args.seed_second:
            for index, profile in enumerate(("3g.40gb", "1g.10gb")):
                name = f"llmass-mig-{benchmark.run_id}-anchor-{index}"
                benchmark.create("default-scheduler", profile, name, anchor=args.nodes[1])
                if "pending" in benchmark.observe(name):
                    raise RuntimeError(f"Initial probe {profile} could not run on {args.nodes[1]}")
            benchmark.baseline = benchmark.allocations()
            scenarios = {"two-small-seeded": ("1g.10gb", "1g.10gb")}
            large = ("3g.40gb",)
        print(json.dumps({"nodes": args.nodes, "baseline": benchmark.baseline}), flush=True)
        for trial in range(1, args.trials + 1):
            for scenario, profiles in scenarios.items():
                schedulers = ("default-scheduler", "kai-scheduler")
                if trial % 2 == 0:
                    schedulers = schedulers[::-1]
                for scheduler in schedulers:
                    benchmark.trial(scheduler, trial, scenario, profiles, large)
    finally:
        try:
            if args.seed_second:
                benchmark.kubectl("delete", "pods", "-l", benchmark.selector + "-anchor",
                                  "--wait=true", "--timeout=45s")
            benchmark.baseline = original
            benchmark.reset()
        finally:
            benchmark.kubectl("delete", "priorityclass", benchmark.priority_class)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr.strip()) from error
