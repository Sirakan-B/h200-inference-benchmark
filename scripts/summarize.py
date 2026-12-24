"""Summarize streaming inference measurements, two 30-request blocks per state."""
import argparse
import gzip
import json
import math
from pathlib import Path


def summarize(blocks):
    if len(blocks) != 2 or any(len(block["requests"]) != 30 for block in blocks):
        raise ValueError("Expected 2 blocks of 30 successful requests")
    phase = blocks[0]["phase"]
    mode = blocks[0]["mode"]
    expected = {"idle": {0, 2}, "busy": {1, 3}}[phase]
    if {b["block"] for b in blocks} != expected or any(
        b["mode"] != mode or b["phase"] != phase for b in blocks
    ):
        raise ValueError("Inconsistent measurement blocks")

    requests = [r for block in blocks for r in block["requests"]]
    if any(r["output"] != 32 or r["decode_s"] <= 0 or r["ttft_ms"] <= 0 for r in requests):
        raise ValueError("Incomplete token stream or invalid timing")
    ttft = sorted(r["ttft_ms"] for r in requests)
    decode = sum(r["output"] - 1 for r in requests) / sum(r["decode_s"] for r in requests)
    seconds = 0.0
    peer_tokens = 0
    for block in blocks:
        start, end = block["requests"][0]["start"], block["requests"][-1]["end"]
        if end <= start or bool(block["peer"]) != (phase == "busy"):
            raise ValueError("Invalid measurement window or neighbour state")
        for peer in block["peer"]:
            if not start <= peer["start"] < peer["end"] <= end:
                raise ValueError("Neighbour request outside measurement window")
            peer_tokens += peer["output"]
        seconds += end - start
    return {"mode": mode, "phase": phase, "n": len(requests),
            "p95_ttft_ms": ttft[math.ceil(.95 * len(ttft)) - 1], "decode_tokens_s": decode,
            "output_tokens_s": sum(r["output"] for r in requests) / seconds,
            "neighbour_tokens_s_interior": peer_tokens / seconds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        reader = gzip.open if path.suffix == ".gz" else open
        with reader(path, "rt") as source:
            blocks = [json.loads(line) for line in source if line.strip()]
        for phase in ("idle", "busy"):
            print(json.dumps(summarize([b for b in blocks if b["phase"] == phase])))
