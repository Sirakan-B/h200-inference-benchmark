"""Benchmark warm vLLM servers on one GPU through their pod loopbacks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import time
import uuid


class Pod:
    def __init__(self, namespace, name, container, directory):
        self.name = name
        self.command = ["kubectl", "-n", namespace, "exec", "-i", name, "-c", container, "--"]
        self.directory = directory

    def run(self, *args, stdin=None):
        return subprocess.check_output(self.command + list(args), input=stdin, text=True)

    def prepare(self):
        client = Path(__file__).with_name("client.py").read_text()
        self.run("sh", "-ec", 'mkdir "$1" && cat > "$1/client.py"', "prepare", self.directory, stdin=client)
        self.client(4)

    def client(self, count):
        output = self.run("python3", self.directory + "/client.py", "--count", str(count))
        rows = [json.loads(line) for line in output.splitlines()]
        if len(rows) != count:
            raise RuntimeError(f"Expected {count} completed requests, got {len(rows)}")
        return rows

    def start_load(self):
        self.run("sh", "-ec", '''
            cd "$1"; rm -f stop
            nohup python3 client.py --count 100000 --workers 4 --stop-file stop > samples 2> errors < /dev/null &
            echo $! > pid
        ''', "start", self.directory)
        for _ in range(120):
            count = self.run("sh", "-ec", '''
                cd "$1"; test ! -s errors || { cat errors >&2; exit 1; }
                wc -l < samples
            ''', "check", self.directory)
            if int(count) >= 8:
                return
            time.sleep(1)
        raise TimeoutError("Neighbour failed to complete its warmup")

    def stop_load(self):
        self.run("touch", self.directory + "/stop")
        for _ in range(120):
            state = self.run("sh", "-ec", 'cd "$1"; ps -p "$(cat pid)" -o stat= || :', "check", self.directory)
            if not state.strip() or state.strip().startswith("Z"):
                break
            time.sleep(1)
        else:
            raise TimeoutError("Neighbour failed to stop")
        errors = self.run("cat", self.directory + "/errors")
        if errors:
            raise RuntimeError(errors)
        return [json.loads(line) for line in self.run("cat", self.directory + "/samples").splitlines()]


def measure(args, output):
    directory = "/tmp/vllm-bench-" + uuid.uuid4().hex
    pods = [Pod(args.namespace, name, args.container, directory)
            for name in [args.target, *args.neighbour]]
    target, *neighbours = pods
    with ThreadPoolExecutor(len(pods)) as pool:
        list(pool.map(lambda p: p.prepare(), pods))
    for i, phase in enumerate(("idle", "busy", "idle", "busy")):
        peers = {}
        def stop(pod):
            peers[pod.name] = pod.stop_load()

        with ExitStack() as cleanup:
            if phase == "busy":
                for neighbour in neighbours:
                    cleanup.callback(stop, neighbour)
                    neighbour.start_load()
            target.client(4)
            rows = target.client(30)
        overlap = []
        for name, samples in peers.items():
            active = [dict(row, source=name) for row in samples
                      if rows[0]["start"] <= row["start"] and row["end"] <= rows[-1]["end"]]
            if not active:
                raise RuntimeError(f"Missing simultaneous completions from {name}")
            overlap.extend(active)
        print(json.dumps({"mode": args.mode, "block": i, "phase": phase,
                          "requests": rows, "peer": overlap}), file=output, flush=True)

    for pod in pods:
        pod.run("sh", "-ec", 'cd "$1"; rm -f client.py samples errors pid stop; cd /; rmdir "$1"', "cleanup", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("namespace", "target", "mode"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--neighbour", required=True, action="append", help="Repeat for each noisy neighbour")
    parser.add_argument("--container", default="server")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(set([args.target, *args.neighbour])) != 1 + len(args.neighbour):
        parser.error("Provide distinct target and neighbour pods")
    with args.output.open("x") as output:
        measure(args, output)
