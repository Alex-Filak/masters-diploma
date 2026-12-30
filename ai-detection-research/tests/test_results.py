"""Regression tests. No input images, PyTorch installation or expert checkpoints required."""

import unittest
from itertools import permutations

import numpy as np

from ai_cascade.fusion import EXPERTS, Fusion
from experiments.analysis import comparisons, cutoff, probe_native, read, runtime, screening
from experiments.fit import baseline, refit_heads
from experiments.replay import Replay, inputs


class Results(unittest.TestCase):
    def compare(self, left, right, keys, metrics):
        a, b = [d.set_index(keys).sort_index() for d in (left, right)]
        self.assertTrue(a.index.equals(b.index))
        np.testing.assert_allclose(a[metrics], b[metrics], rtol=0, atol=1e-8)

    def test_strict_cutoff_with_ties(self):
        controls = np.r_[np.zeros(190), np.ones(10)]
        self.assertEqual((controls > cutoff(controls)).sum(), 10)
        controls[0] = 1
        self.assertEqual((controls > cutoff(controls)).sum(), 0)

    def test_native(self):
        self.compare(
            screening(),
            read("screening/metrics.csv"),
            ["task", "model"],
            ["threshold", "matched", "recall", "accuracy", "precision", "fpr", "mean", "p95"],
        )
        a, _ = probe_native()
        self.assertGreater(a.loc["cnn", "matched"], a.loc["tiles", "matched"])

    def test_baseline(self):
        actual = baseline()
        self.compare(
            actual, read("fusion/one-crop-validation.csv"), ["mask", "method"], ["macro", "pooled"]
        )
        self.compare(
            actual,
            read("fusion/one-crop-all.csv").query("panel=='pooled'"),
            ["mask", "method"],
            ["accuracy", "recall", "fpr", "precision", "matched_recall", "auroc"],
        )
        self.assertEqual(refit_heads()[1], 600)

    def test_replay(self):
        for row in read("cascade/panels.csv").itertuples():
            r = Replay(inputs(row.panel))
            summary = r.summary()
            for field, value in summary.items():
                self.assertAlmostEqual(value, getattr(row, field), places=9)
            if row.panel == "primary":
                self.compare(
                    r.grid(),
                    read("cascade/grid.csv"),
                    ["method", "order"],
                    [
                        "calls",
                        "changed",
                        "early",
                        "saved",
                        "accuracy",
                        "recall",
                        "fpr",
                        "precision",
                    ],
                )
            for order in permutations("PES"):
                pred, _ = r.run("".join(order))
                np.testing.assert_array_equal(pred, r.ref)

    def test_hidden_scores(self):
        r = Replay(inputs())
        for mask in range(1, 7):
            x = r.x[:40].copy()
            a = r.policy.interval(x, mask)
            for i in range(3):
                if not mask & (1 << i):
                    x[:, 7 + i] = np.nan
            b = r.policy.interval(x, mask)
            np.testing.assert_array_equal(a, b)

    def test_eligibility_and_profiles(self):
        r = Replay(inputs())
        self.assertNotEqual(r.policy.threshold, Fusion("demo").threshold)
        for i in [0, 12, 250, 317, 484, 1617]:
            calls = []

            def callback(key, calls=calls, i=i):
                calls.append(key)
                return r.x[i, 7 + EXPERTS.index(key)]

            result = r.policy.decide(r.x[i, :7], callback)
            expected = r.example(i, full=True)
            self.assertEqual(result["flagged"], expected["flagged"])
            self.assertEqual(calls[0], "probe")
            self.assertEqual(len(set(calls)), len(calls))
            if not r.x[i, 0]:
                self.assertNotIn("effort", calls)
            if result["early"]:
                self.assertIsNone(result["full_score"])

    def test_cpu_panels(self):
        timing, _ = runtime()
        self.assertEqual(timing.loc["Full", "calls"], 87)
        self.assertEqual(timing.loc["Early", "calls"], 75)
        self.assertEqual(len(comparisons()), 6)
        live = read("cascade/live-check.csv")
        self.assertEqual(len(live), 13)
        self.assertTrue(live.flagged.equals(live.archived))
        self.assertLess(live.max_expert_delta.max(), 1e-5)


if __name__ == "__main__":
    unittest.main()
