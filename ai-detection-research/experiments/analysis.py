"""Portable scoring utilities. Everything here reads only the packaged numeric results."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"


def read(name, **kw):
    return pd.read_csv(DATA / name, **kw)


def cutoff(real, alpha=0.05):
    """Strictly more than t flags at most floor(alpha*n) of the real controls."""
    a = np.asarray(real, float)
    if not len(a) or not np.isfinite(a).all() or not 0 <= alpha < 1:
        raise ValueError("Invalid controls or FPR")
    return np.sort(a)[::-1][int(len(a) * alpha)]


def rates(labels, pred):
    y = np.asarray(labels, bool)
    p = np.asarray(pred, bool)
    if len(y) != len(p) or y.all() or not y.any():
        raise ValueError("Need both classes and aligned arrays")
    return dict(
        accuracy=(y == p).mean(),
        recall=p[y].mean(),
        fpr=p[~y].mean(),
        precision=(y & p).sum() / max(1, p.sum()),
    )


def quality(labels, scores, threshold):
    y = np.asarray(labels, bool)
    s = np.asarray(scores, float)
    t = cutoff(s[~y])
    return dict(
        **rates(y, s > threshold),
        matched_recall=(s[y] > t).mean(),
        matched_fpr=(s[~y] > t).mean(),
        auroc=roc_auc_score(y, s),
    )


def groups(task, d):
    """A control may be shared across two swaps of the same original."""
    if task != "swap":
        yield from d.groupby("stratum")
        return
    for (source, m), f in d[d.label == 1].groupby(["source", "method"]):
        genuine = d[(d.source == source) & (d.label == 0)]
        a = genuine[genuine.method == m]
        if a.empty:
            a = genuine[genuine.method == "real"]
        yield source + "/" + m, pd.concat([a, f])


def screening():
    tests = read("screening/test.csv.gz")
    cal = read("screening/calibration-scores.csv")
    timing = read("screening/latency.csv.gz")
    rows = []
    for (task, model), d in tests.groupby(["task", "model"]):

        def subset(x, task=task, model=model):
            return x[(x.task == task) & (x.model == model)]

        controls = subset(cal)
        assert controls.row_id.nunique() == len(controls) == 200
        assert set(d.row_id).isdisjoint(controls.row_id)
        t = cutoff(controls.score)
        macro = pd.DataFrame([quality(g.label, g.score, t) for _, g in groups(task, d)])
        fixed = (
            macro[["recall", "fpr", "accuracy", "precision"]].mean().to_dict()
            if task == "swap"
            else rates(d.label, d.score > t)
        )
        runs = subset(timing)
        seconds = runs[runs.stage == "timed"].seconds
        assert len(runs) == 120 and len(seconds) == 100 and runs.threads.eq(1).all()
        rows.append(
            dict(
                task=task,
                model=model,
                groups=len(macro),
                matched=macro.matched_recall.mean(),
                **fixed,
                threshold=t,
                mean=seconds.mean(),
                p95=seconds.quantile(0.95),
            )
        )
    result = pd.DataFrame(rows).sort_values(["task", "mean"]).reset_index(drop=True)

    # A tie in one dimension requires strict improvement in the other.
    def frontier(r):
        same = result[result.task == r.task]
        return not (
            (same["mean"] <= r["mean"])
            & (same.matched >= r.matched)
            & ((same["mean"] < r["mean"]) | (same.matched > r.matched))
        ).any()

    result["pareto"] = result.apply(frontier, axis=1)
    return result


def probe_native():
    test = read("screening/test.csv.gz")
    tiled = test[(test.task == "edit") & (test.model == "probe-dino-tiled")]
    timing = read("screening/latency.csv.gz")
    runs = timing[timing.model == "probe-dino-tiled"]
    cnn = read("probe/cnn-scores.csv.gz", dtype={"row_id": str})
    new = read("probe/cnn-time.csv", dtype={"row_id": str})
    for col in ["stage", "row_id", "manifest", "label", "threads"]:
        np.testing.assert_array_equal(runs[col], new[col])
    joined = tiled.merge(cnn, on="row_id", suffixes=("_tiles", "_cnn"), validate="1:1")
    assert len(joined) == 1741
    summary = []
    detail = {}
    for mode, calls in [("tiles", runs), ("cnn", new)]:
        detail[mode] = {}
        for source, d in joined.groupby("stratum"):
            s = d["score_" + mode]
            t = cutoff(s[d.label == 0])
            detail[mode][source] = rates(d.label, s > t)["recall"]
        elapsed = calls[calls.stage == "timed"].seconds
        summary.append(
            dict(
                mode=mode,
                matched=np.mean(list(detail[mode].values())),
                mean=elapsed.mean(),
                p95=elapsed.quantile(0.95),
            )
        )
    return pd.DataFrame(summary).set_index("mode"), pd.DataFrame(detail)


def runtime():
    d = read("runtime/paired36.csv")
    assert (d.verdict == d.expected).all()
    pairs = d.pivot(
        index=["block", "row_id", "view", "family", "label"],
        columns="full",
        values=["wall", "cpu", "calls", "verdict"],
    )
    assert len(pairs) == 36 and not pairs.isna().any().any()
    assert pairs["verdict"][True].equals(pairs["verdict"][False])
    res = d.groupby("full").agg(
        mean_seconds=("wall", "mean"),
        cpu_seconds=("cpu", "mean"),
        p95_seconds=("wall", lambda x: x.quantile(0.95)),
        peak_gib=("peak_gib", "max"),
        calls=("calls", "sum"),
    )
    return res.rename(index={True: "Full", False: "Early"}), pairs


def comparisons():
    systems = read("runtime/competitors.csv").query("panel=='pooled'").set_index("model")
    baseline = read("fusion/one-crop-selected.csv").query("mask==1 and panel=='pooled'").iloc[0]
    final = (
        read("cascade/scores.csv")
        .query("panel=='primary' and model=='fusion' and task=='overall'")
        .iloc[0]
    )
    modelnames = {
        "cascade": "Cascade",
        "swinv2": "SwinV2",
        "trufor": "TruFor",
        "omniaid-clip-v2": "OmniAID-CLIP v2",
        "omniaid-dino-v2": "OmniAID-DINO v2",
        "venus": "Venus-DefakerOne2",
    }
    metrics = ["accuracy", "recall", "fpr", "precision", "matched_recall", "auroc"]
    rows = []
    for key, name in modelnames.items():
        d = read("runtime/" + key + ".csv")
        assert len(d) == 24 and d.sha256.equals(read("runtime/cascade.csv").sha256)
        if key == "cascade":
            q = final
        elif key == "swinv2":
            q = baseline
        else:
            q = systems.loc[name if key == "venus" else key]
        rows.append(
            dict(
                model=name,
                **q[metrics].to_dict(),
                mean_s=d.wall_s.mean(),
                p95_s=d.wall_s.quantile(0.95),
                peak_gib=d.peak_mib.max() / 1024,
                cpu_s=d.cpu_s.mean(),
            )
        )
    return pd.DataFrame(rows).sort_values("mean_s").set_index("model")
