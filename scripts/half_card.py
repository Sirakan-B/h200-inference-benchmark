"""Measure single-stream latency and four-stream throughput on two warm vLLM pods."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shlex
import time
import uuid

from run import Pod


class BenchmarkPod(Pod):
    def __init__(self, namespace, name, directory, model):
        super().__init__(namespace, name, "server", directory)
        rng = random.Random(20261224)
        prompt = [rng.randrange(1000, 30000) for _ in range(256)]
        self.environment = ["env", "BENCH_MODEL=" + model, "BENCH_OUTPUT=48",
                            "BENCH_PROMPT_IDS=" + json.dumps(prompt, separators=(",", ":"))]

    def prepare(self):
        client = Path(__file__).with_name("client.py").read_text()
        self.run("sh", "-ec", 'mkdir "$1" && cat > "$1/client.py"', "prepare", self.directory, stdin=client)
        self.samples(4, 2)

    def samples(self, workers, per_worker):
        output = self.run(*self.environment, "python3", self.directory + "/client.py",
                          "--workers", str(workers), "--count", str(per_worker))
        rows = [json.loads(line) for line in output.splitlines()]
        if len(rows) != workers * per_worker or any(r["output"] != 48 or r["prompt"] != 256 for r in rows):
            raise RuntimeError("Incorrect request or token count")
        return rows

    def start_load(self):
        cmd = shlex.join(self.environment + ["python3", "client.py", "--workers", "4", "--count",
                                             "100000", "--stop-file", "stop"])
        self.run("sh", "-ec", 'cd "$1"; rm -f stop; nohup ' + cmd +
                 ' >samples 2>errors </dev/null & echo $! >pid', "start", self.directory)
        for _ in range(120):
            n = self.run("sh", "-ec", 'cd "$1"; test ! -s errors || { cat errors >&2; exit 1; }; wc -l <samples',
                         "check", self.directory)
            if int(n) >= 8:
                return
            time.sleep(1)
        raise TimeoutError("No warm completions from neighbour")


def window(rows):
    return min(r["start"] for r in rows), max(r["end"] for r in rows)


def measure(namespace, mode, model, target, neighbour, output):
    directory = "/tmp/half-card-" + uuid.uuid4().hex
    target, neighbour = [BenchmarkPod(namespace, name, directory, model) for name in (target, neighbour)]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda p: p.prepare(), [target, neighbour]))
    for block, phase in enumerate(["idle", "busy", "busy", "idle"]):
        batches = []
        try:
            if phase == "busy":
                neighbour.start_load()
            for workers in ((1, 4) if block < 2 else (4, 1)):
                target.samples(workers, 1)
                rows = target.samples(workers, 32 // workers)
                batches.append((workers, rows))
        finally:
            peers = neighbour.stop_load() if phase == "busy" else []
        for workers, rows in batches:
            start, end = window(rows)
            overlap = [r for r in peers if start <= r["start"] and r["end"] <= end]
            if phase == "busy" and not overlap:
                raise RuntimeError("No fully concurrent peer completions")
            print(json.dumps(dict(mode=mode, phase=phase, block=block, workers=workers,
                                  requests=rows, peer=overlap)), file=output, flush=True)
            print(mode, phase, block, workers, round(end-start, 2), len(overlap), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("namespace", "mode", "model", "target", "neighbour", "output"):
        parser.add_argument("--" + key, required=True)
    opt = parser.parse_args()
    if opt.target == opt.neighbour:
        parser.error("Choose two distinct pods")
    with Path(opt.output).open("x") as output:
        measure(opt.namespace, opt.mode, opt.model, opt.target, opt.neighbour, output)
