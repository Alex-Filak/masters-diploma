"""Frozen bounded fusion for both eager CPU inference and batched score replay.

Masks use one bit per expert in EXPERTS order. A set bit means its output is available.
Missing scores are represented by intervals; they are never read from the example.
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors

RESOURCES = Path(__file__).with_name("resources")
CONTEXT = ("face_count", "contrast", "sat", "texture", "edge", "residual", "grid")
EXPERTS = ("swinv2", "effort", "probe")
BITS = dict(zip(EXPERTS, (1, 2, 4), strict=True))
ORDER = ("probe", "effort", "swinv2")
EPS = 1e-8


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def features(x, mask):
    """Columns of the logistic and histogram gradient boosting heads."""
    cols = [x[:, :7]]
    for j, key in enumerate(EXPERTS):
        if mask & BITS[key]:
            v = np.clip(logit(x[:, 7 + j : 8 + j]), -12, 12)
            if key == "effort":
                v = np.where(x[:, 0:1] > 0, v, 0.0)
            cols.extend([v, np.maximum(v, 0.0)])
    return np.column_stack(cols)


def tree_limits(nodes, low, high):
    """Extrema of all leaves reachable by the feature rectangle."""

    def descend(index, rows):
        col, split, left, right, value = nodes[index]
        if col < 0:
            fixed = np.full(len(rows), value)
            return fixed, fixed
        a = np.full(len(rows), np.inf)
        b = np.full(len(rows), -np.inf)
        for choose, child in ((low[rows, col] <= split, left), (high[rows, col] > split, right)):
            if np.any(choose):
                lo, hi = descend(child, rows[choose])
                a[choose] = np.minimum(a[choose], lo)
                b[choose] = np.maximum(b[choose], hi)
        return a, b

    return descend(0, np.arange(len(low)))


def joint(head, x, seen, eligible):
    # Clip unknown logits to the exact training domain. Their positive parts
    # are bounded independently, which can widen but never shorten the interval.
    filled = x.copy()
    for j, k in enumerate(EXPERTS):
        if not (seen & BITS[k]):
            filled[:, 7 + j] = 0.5
    lo = features(filled, eligible)
    hi = lo.copy()
    col = 7
    for bit in (1, 2, 4):
        if eligible & bit:
            if not (seen & bit):
                lo[:, col : col + 2] = (-12, 0)
                hi[:, col : col + 2] = (12, 12)
            col += 2
    coef = np.array(head["coefficients"]) / head["scale"]
    bias = head["intercept"] - head["mean"] @ coef
    left = expit(bias + np.minimum(coef * lo, coef * hi).sum(axis=1))
    right = expit(bias + np.maximum(coef * lo, coef * hi).sum(axis=1))
    a = np.full(len(x), head["base"])
    b = a.copy()
    for tree in head["trees"]:
        tree_low, tree_high = tree_limits(tree, lo, hi)
        a += tree_low
        b += tree_high
    lower = (left + expit(a)) / 2
    upper = (right + expit(b)) / 2
    if seen & eligible != eligible:
        lower = np.maximum(0, lower - EPS)
        upper = np.minimum(1, upper + EPS)
    return lower, upper


class Fusion:
    """A two- or three-expert classifier with a fixed, explicit operating point."""

    def __init__(self, profile="research"):
        self.config = json.loads((RESOURCES / "model.json").read_text())
        if profile not in ("research", "demo"):
            raise ValueError("Expected research or demo")
        self.threshold = self.config["threshold" if profile == "research" else "demo_threshold"]
        with np.load(RESOURCES / "reference.npz", allow_pickle=False) as data:
            self.bank = dict(data)
        self.index = NearestNeighbors(n_neighbors=96, algorithm="kd_tree").fit(
            self.bank["neighbors"]
        )

    def normalize(self, context):
        """Reference scores on similar genuine photographs, independent of expert calls."""
        if context.ndim != 2 or context.shape[1] != 7 or not np.isfinite(context).all():
            raise ValueError("Expected a finite N × 7 context matrix")
        z = np.clip((context - self.bank["center"]) / self.bank["scale"], -5, 5)
        ids = self.index.kneighbors(z, return_distance=False)
        out = []
        for j in (2, 3):
            values = self.bank[f"logits{j}"][ids]
            q = (
                0.7 * np.quantile(values, [0.50, 0.95], axis=1)
                + 0.3 * self.bank[f"quantiles{j}"][:, None]
            )
            out.extend((q[1], np.maximum(q[1] - q[0], 0.45)))
        return np.column_stack(out)

    def interval(self, x, seen, norm=None):
        """Return lower and upper evidence bounds for every row of a numeric matrix.
        Columns follow CONTEXT + EXPERTS. The full evidence is not a probability.
        """
        if x.ndim != 2 or x.shape[1] != 10 or seen not in range(8):
            raise ValueError("Expected N × 10 inputs and an expert mask in 0..7")
        if norm is None:
            norm = self.normalize(x[:, :7])
        if not np.isin(x[:, 0], [0, 1, 2]).all():
            raise ValueError("Invalid face count")
        result = np.empty((2, len(x)))
        for eligible, select in [(5, x[:, 0] == 0), (7, x[:, 0] > 0)]:
            if not select.any():
                continue
            u = x[select]
            for j, bit in enumerate((1, 2, 4)):
                if seen & eligible & bit and not np.isfinite(u[:, 7 + j]).all():
                    raise ValueError("Missing or non-finite called expert score")
            low, high = joint(self.config["heads"][str(eligible)], u, seen, eligible)
            pc, ps, bc, bs = norm[select].T
            slack = EPS if seen & eligible != eligible else 0.0
            for k, raw in enumerate((low, high)):
                p = u[:, 9] if seen & 4 else float(k)
                probe = (logit(p) - pc) / ps
                base = (logit(raw) - bc) / bs
                result[k, select] = (
                    probe
                    + np.clip(base - probe, -self.config["down"], self.config["up"])
                    + (2 * k - 1) * slack
                )
        return result

    def decide(self, context, score, *, exhaustive=False):
        """score(name) is called lazily. No image label, filename or dataset is needed."""
        x = np.full((1, 10), np.nan)
        x[0, :7] = context
        if x[0, 0] not in (0, 1, 2):
            raise ValueError("Count up to two faces")
        norm = self.normalize(x[:, :7])
        eligible = 7 if x[0, 0] else 5
        seen = 0
        trace = []
        for name in ORDER:
            if not eligible & BITS[name]:
                continue
            value = float(score(name))
            if not 0 <= value <= 1:
                raise ValueError(f"Bad {name} probability")
            x[0, 7 + EXPERTS.index(name)] = value
            seen |= BITS[name]
            step = {"expert": name, "score": value}
            trace.append(step)
            if exhaustive and seen != eligible:
                continue
            low, high = self.interval(x, seen, norm)[:, 0]
            step.update(lower=float(low), upper=float(high))
            if low > self.threshold or high <= self.threshold:
                return dict(
                    flagged=bool(low > self.threshold),
                    threshold=self.threshold,
                    early=seen != eligible,
                    full_score=float(low) if seen == eligible else None,
                    trace=trace,
                )
        raise ArithmeticError("Invalid bounds on fully observed example")
