"""Loopback streaming vLLM benchmark; output is newline-delimited JSON."""
import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import threading
import time

PROMPT = (
    "You are writing a practical guide for a gardener. The greenhouse has tomatoes, basil, "
    "and a water tank. Sunlight reaches the eastern beds in the morning and the western beds "
    "after lunch. Before describing an irrigation schedule, explain in plain English how "
    "to check the moisture level of the soil and why that matters. Start with one simple step."
)
MODEL = os.environ.get("BENCH_MODEL", "smollm")
OUTPUT = int(os.environ.get("BENCH_OUTPUT", 32))
if os.environ.get("BENCH_PROMPT_IDS"):
    PROMPT = json.loads(os.environ["BENCH_PROMPT_IDS"])
lock = threading.Lock()


def record(data):
    with lock:
        print(json.dumps(data), flush=True)


def completion(conn):
    body = json.dumps({"model": MODEL, "prompt": PROMPT, "max_tokens": OUTPUT, "temperature": 0,
                       "ignore_eos": True, "stream": True, "return_token_ids": True,
                       "stream_options": {"include_usage": True}})
    start_wall = time.time()
    start = time.perf_counter()
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    rsp = conn.getresponse()
    if rsp.status != 200:
        raise RuntimeError(f"HTTP {rsp.status}: {rsp.read(1024)!r}")
    first = last = usage = None
    ids = []
    text = []
    done = False
    for line in rsp:
        if not line.startswith(b"data:"):
            continue
        chunk = line[5:].strip()
        if chunk == b"[DONE]":
            done = True
            continue
        event = json.loads(chunk)
        if event.get("error"):
            raise RuntimeError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            tokens = choice.get("token_ids") or []
            if tokens:
                last = time.perf_counter()
                if first is None:
                    first = last
                ids.extend(tokens)
            text.append(choice.get("text", ""))
    elapsed = time.perf_counter() - start
    if not done or not usage or usage["completion_tokens"] != OUTPUT or len(ids) != OUTPUT or not first or last == first:
        raise RuntimeError(f"Incomplete/untimed stream: done={done} ids={len(ids)} usage={usage}")
    return {"start": start_wall, "end": time.time(), "ttft_ms": 1000*(first-start),
            "decode_s": last-first, "elapsed_s": elapsed, "output": len(ids),
            "prompt": usage["prompt_tokens"], "preview": "".join(text)[:90]}


def worker(count, stop_file):
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        index = 0
        while index < count and (not stop_file or not stop_file.exists()):
            result = completion(conn)
            if index:
                result.pop("preview")
            record(result)
            index += 1
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stop-file", type=Path)
    opt = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(opt.workers) as executor:
        futures = [executor.submit(worker, opt.count, opt.stop_file) for _ in range(opt.workers)]
        for future in futures:
            future.result()
