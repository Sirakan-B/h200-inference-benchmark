import io
import json
import unittest
from argparse import Namespace
from unittest.mock import Mock, patch

import client
from summarize import summarize
import run


class StreamingTest(unittest.TestCase):
    def stream(self, count):
        events = [
            {"choices": [{"text": "", "token_ids": []}]},
            {"choices": [{"text": "first", "token_ids": [1]}]},
            {"choices": [{"text": " rest", "token_ids": list(range(1, count))}]},
            {"usage": {"completion_tokens": count, "prompt_tokens": 68}, "choices": []},
        ]
        lines = [b"data: " + json.dumps(event).encode() + b"\n\n" for event in events]
        response = io.BytesIO(b"".join(lines) + b"data: [DONE]\n\n")
        response.status = 200
        return Mock(getresponse=Mock(return_value=response))

    def test_times_first_token_and_decode_interval(self):
        with patch.object(client.time, "perf_counter", side_effect=[100, 100.125, 101.125, 101.25]):
            row = client.completion(self.stream(32))
        self.assertEqual(row["ttft_ms"], 125)
        self.assertEqual(row["decode_s"], 1)
        self.assertEqual(row["output"], 32)

    def test_rejects_truncated_completion(self):
        with self.assertRaises(RuntimeError):
            client.completion(self.stream(8))


class MultiNeighbourTest(unittest.TestCase):
    def test_requires_overlap_from_each_neighbour(self):
        target, neighbour_a, neighbour_c = [Mock(name=n) for n in ("target", "a", "c")]
        target.client.return_value = [{"start": 10, "end": 20}]
        neighbour_a.stop_load.return_value = [{"start": 12, "end": 18}]
        neighbour_c.stop_load.return_value = [{"start": 2, "end": 8}]
        args = Namespace(namespace="test", container="server", target="target",
                         neighbour=["a", "c"], mode="two")
        with patch.object(run, "Pod", side_effect=[target, neighbour_a, neighbour_c]):
            with self.assertRaisesRegex(RuntimeError, "Missing simultaneous completions"):
                run.measure(args, io.StringIO())
        neighbour_a.stop_load.assert_called_once()
        neighbour_c.stop_load.assert_called_once()


class SummaryTest(unittest.TestCase):
    def blocks(self):
        blocks = []
        for offset, block in ((0, 0), (30, 2)):
            rows = [{"start": i, "end": i + 1, "output": 32, "decode_s": 0.5,
                     "ttft_ms": i + 1} for i in range(offset, offset + 30)]
            blocks.append({"mode": "mig", "phase": "idle", "block": block, "requests": rows, "peer": []})
        return blocks

    def test_pooled_quantile_and_throughput(self):
        stats = summarize(self.blocks())
        self.assertEqual(stats["p95_ttft_ms"], 57)
        self.assertEqual(stats["output_tokens_s"], 32)
        self.assertEqual(stats["decode_tokens_s"], 62)

    def test_rejects_busy_block_without_a_neighbour(self):
        blocks = self.blocks()
        for block in blocks:
            block["phase"] = "busy"
            block["block"] += 1
        with self.assertRaises(ValueError):
            summarize(blocks)


if __name__ == "__main__":
    unittest.main()
