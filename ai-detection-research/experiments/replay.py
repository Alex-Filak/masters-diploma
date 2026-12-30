"""Replay early exits without loading any image or expert. No labels enter the policy."""

import numpy as np
import pandas as pd

from ai_cascade.fusion import CONTEXT, EXPERTS, Fusion

from .analysis import DATA, rates, read

BITS = {"P": 4, "E": 2, "S": 1}
COUNT = np.array([i.bit_count() for i in range(8)])


def inputs(panel="primary"):
    d = read(f"cascade/{panel}.csv.gz")
    # Recreate the selected PROBE views from the four cached corner scores.
    p = d.probe_single.copy()
    for i in d.index[d.corner.notna()]:
        other = p.at[i] if max(d.width.at[i], d.height.at[i]) >= 672 else d.at[i, d.opposite.at[i]]
        p.at[i] = max(other, d.at[i, d.corner.at[i]])
    np.testing.assert_allclose(p, d.probe, atol=1e-12)
    return d


class Replay:
    def __init__(self, d):
        self.policy = Fusion()
        self.x = d[list(CONTEXT + EXPERTS)].to_numpy(float)
        self.end = np.where(self.x[:, 0] > 0, 7, 5)
        self.norm = self.policy.normalize(self.x[:, :7])
        self.full = self.policy.interval(self.x, 7, self.norm)[0]
        np.testing.assert_allclose(self.full, d.expected_score, atol=1e-8, rtol=0.0)
        self.ref = self.full > self.policy.threshold
        self.cache = {}
        self.alternatives = None
        self.ids = d.example_id.to_numpy()
        self.y = d.label.to_numpy(bool)

    def partial(self, method, mask):
        if (method, mask) in self.cache:
            return self.cache[method, mask]
        if method == "bounded":
            lo, hi = self.policy.interval(self.x, mask, self.norm)
            eligible = (self.end & mask) == mask
            assert np.all(lo[eligible] <= self.full[eligible] + 1e-12)
            assert np.all(hi[eligible] >= self.full[eligible] - 1e-12)
            decision = lo > self.policy.threshold
            confidence = decision | (hi <= self.policy.threshold)
        else:
            if self.alternatives is None:
                # The four alternative controllers were saved on the primary test only.
                np.testing.assert_array_equal(self.ids, inputs().example_id.to_numpy())
                with np.load(DATA / "cascade/controller_outputs.npz", allow_pickle=False) as a:
                    self.alternatives = dict(a)
            decision = self.alternatives[f"{method}_{mask}_decision"]
            confidence = self.alternatives[f"{method}_{mask}_confidence"]
        self.cache[method, mask] = (decision, confidence)
        return decision, confidence

    def run(self, order="PES", method="bounded", threshold=0.5):
        if sorted(order) != ["E", "P", "S"]:
            raise ValueError("Use one of the six permutations of PES")
        if method == "bounded" and threshold != 0.5:
            raise ValueError("Bounded exit uses a Boolean certificate")
        seen = np.zeros_like(self.end)
        done = np.zeros_like(self.ref)
        out = self.ref.copy()
        for key in order:
            active = ~done & ((self.end & BITS[key]) != 0)
            seen[active] |= BITS[key]
            for mask in np.unique(seen[active & (seen != self.end)]):
                pred, conf = self.partial(method, mask)
                take = active & (seen == mask) & (seen != self.end) & (conf >= threshold)
                done[take] = True
                out[take] = pred[take]
        assert np.array_equal(seen != self.end, done)
        return out, seen

    def summary(self, order="PES", method="bounded", threshold=0.5):
        v, m = self.run(order, method, threshold)
        calls = COUNT[m]
        return dict(
            n=len(v),
            eligible=COUNT[self.end].sum(),
            calls=calls.sum(),
            saved=1 - calls.sum() / COUNT[self.end].sum(),
            early=(m != self.end).mean(),
            mean_calls=calls.mean(),
            changed=(v != self.ref).sum(),
            **rates(self.y, v),
        )

    def grid(self):
        rows = []
        for r in read("cascade/validation.csv").itertuples():
            rows.append(
                dict(
                    method=r.policy,
                    order=r.order,
                    validation=r.saved,
                    winner=r.winner,
                    **self.summary(r.order, r.policy, r.threshold),
                )
            )
        return pd.DataFrame(rows)

    def example(self, index, full=False):
        x = self.x[index]
        return self.policy.decide(x[:7], lambda k: x[7 + EXPERTS.index(k)], exhaustive=full)
