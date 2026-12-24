"""Summarize paired half-card experiments, validating overlap and the fixed token budget."""
import argparse
import gzip
import json
import math
from pathlib import Path


def summarize(blocks):
    if len(blocks) != 8:
        raise ValueError("Expected eight measured blocks per mode")
    results = []
    for phase, block_ids in (("idle", {0, 3}), ("busy", {1, 2})):
        for workers in (1, 4):
            group = [b for b in blocks if b["workers"] == workers and b["phase"] == phase]
            if len(group) != 2 or {b["block"] for b in group} != block_ids:
                raise ValueError("Missing or repeated block")
            all_rows, durations, rates, peers = [], [], [], []
            for block in group:
                rows = block["requests"]
                if len(rows) != 32 or any(r["output"] != 48 or r["prompt"] != 256 or
                                          min(r["ttft_ms"], r["decode_s"]) <= 0 for r in rows):
                    raise ValueError("Invalid target observations")
                start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
                if end <= start or bool(block["peer"]) != (phase == "busy"):
                    raise ValueError("Invalid measurement window or neighbour state")
                if any(not start <= r["start"] < r["end"] <= end or r["output"] != 48
                       for r in block["peer"]):
                    raise ValueError("Invalid simultaneous neighbour request")
                all_rows.extend(rows)
                durations.append(end-start)
                rates.append(len(rows)*48/(end-start))
                peers.extend(block["peer"])
            ttft = sorted(r["ttft_ms"] for r in all_rows)
            results.append(dict(mode=group[0]["mode"], phase=phase, workers=workers, n=len(all_rows),
                                p95_ttft_ms=ttft[math.ceil(0.95*len(ttft))-1],
                                output_tps=len(all_rows)*48/sum(durations), block_tps=rates,
                                peer_completed=len(peers), peer_tps_lower_bound=len(peers)*48/sum(durations)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    opt = parser.parse_args()
    output = []
    for path in opt.files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as src:
            output.extend(summarize([json.loads(line) for line in src]))
    print(json.dumps(output, indent=2))
