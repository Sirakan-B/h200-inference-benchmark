import unittest

from half_card_summary import summarize


def blocks():
    return [
        dict(mode="mig", block=i, phase=phase, workers=workers,
             requests=[dict(start=j // workers, end=j // workers + 1, prompt=256, output=48,
                            ttft_ms=j + 1, decode_s=0.5) for j in reversed(range(32))],
             peer=[dict(start=0.1, end=0.5, output=48)] if phase == "busy" else [])
        for i, phase in enumerate(["idle", "busy", "busy", "idle"]) for workers in (1, 4)
    ]


class HalfCardTest(unittest.TestCase):
    def test_counts_concurrent_requests_once_per_wall_clock_window(self):
        rows = summarize(blocks())
        self.assertEqual([r["output_tps"] for r in rows], [48, 192, 48, 192])
        self.assertEqual(rows[1]["p95_ttft_ms"], 31)

    def test_rejects_missing_neighbour_overlap(self):
        data = blocks()
        data[2]["peer"][0]["end"] = 100
        with self.assertRaises(ValueError):
            summarize(data)
