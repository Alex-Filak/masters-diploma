"""Post-selection diagnostics. No decisions here replace the locked choices.

Use the archived one-view scores to isolate class weighting. Compare image-size
baselines and rerun the same fusion heads with CNN-selected views on validation.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CASCADE_PACKAGE", str(HERE.parents[1]))
os.environ.setdefault("BALANCED_RESULTS", str(HERE / "results"))

from balanced import (O, ORDERS, COUNT, FAMILIES, Fusion, fit, frame, all_scores, make_replay, subset,
                      model_fit, cutoff, read, rates)


def equal_cells(d):
    return 1.0 / (6 * d.groupby(["family", "label"]).label.transform("size").to_numpy())


def weighted_threshold(negative_scores, w):
    # The first block whose inclusion would exceed the allowance stays negative.
    order = np.argsort(-negative_scores)
    i = np.flatnonzero(np.cumsum(w[order]) > 0.05 * w.sum() + 1e-12)[0]
    return float(negative_scores[order[i]])


def evaluate(d, scores, equal):
    y = d.label.to_numpy(bool)
    w = equal_cells(d) if equal else np.ones(len(d))
    t = weighted_threshold(scores[~y], w[~y])
    flags = scores > t
    row = dict(n=len(d), threshold=t, accuracy=np.average(flags == y, weights=w),
               recall=np.average(flags[y], weights=w[y]),
               fpr=np.average(flags[~y], weights=w[~y]))
    for f in FAMILIES:
        row[f] = flags[y & d.family.eq(f).to_numpy()].mean()
    row["macro"] = np.mean([row[f] for f in FAMILIES])
    return row


def evidence(d):
    return Fusion().interval(d[fit.COLS].to_numpy(float), 7)[0]


def sensitivity(old, dev, fitted):
    rows = []
    mode = np.maximum(dev.width, dev.height) >= 672
    same = mode.groupby(dev.photo).transform("nunique").eq(1)
    for name, d, equal in [
        ("archived", old, False),
        ("archived-reweighted", old, True),
        ("balanced-one-view", dev.assign(probe=dev.probe_single), True),
        ("balanced-guided", dev, True),
        ("same-mode-guided", dev.loc[same], True),
        ("jpeg65-guided", frame("jpeg65"), True),
    ]:
        scores = dict(all_scores(d, fitted))
        if name.startswith("archived"):
            previous = read("fusion/one-crop-validation.csv").set_index(["mask", "method"])
        for (m, method), s in scores.items():
            row = evaluate(d, s, equal)
            if name == "archived":
                assert np.isclose(row["macro"], previous.loc[(m, method), "macro"])
            rows.append(dict(panel=name, model=subset(m), fusion=method, **row))
        if name.endswith("guided") or name == "balanced-one-view":
            rows.append(dict(panel=name, model=subset(7), fusion="bounded", **evaluate(d, evidence(d), equal)))
    table = pd.DataFrame(rows)
    table.to_csv(O / "sensitivity.csv", index=False)
    print(table.query('fusion != "bounded"').sort_values("macro",ascending=False)
          .drop_duplicates("panel")[["panel","model","fusion","accuracy","macro","fpr"]].to_string(index=False))


def size_checks(dev):
    rows = []
    for side, func in (("short", np.minimum), ("long", np.maximum)):
        v = func(dev.width, dev.height).to_numpy()
        fixed = cutoff(v[dev.label.eq(0)])
        for name in ("validation", "primary", "external", "new"):
            d = dev if name == "validation" else frame(name)
            sizes = func(d.width, d.height).to_numpy()
            y = d.label.to_numpy(bool)
            for mode, t in [("validation cutoff", fixed), ("panel cutoff", cutoff(sizes[~y]))]:
                rows.append(dict(panel=name, side=side, operating_point=mode, threshold=t,
                                 n=len(d), **rates(y, sizes > t)))
    table = pd.DataFrame(rows)
    table.to_csv(O / "size-control.csv", index=False)
    print(table[table.side.eq("short")].round(4).to_string(index=False))
    geom = dev.assign(above_672=np.maximum(dev.width, dev.height) >= 672)
    geom.groupby(["family", "method", "label"]).agg(
        n=("label", "size"), above_672=("above_672", "sum"),
        mean_width=("width", "mean"), mean_height=("height", "mean"),
        mean_views=("probe_views", "mean")).to_csv(O / "size-by-method.csv")


def order_check(dev):
    r = make_replay("validation", dev)
    mode = np.maximum(dev.width, dev.height) >= 672
    same = mode.groupby(dev.photo).transform("nunique").eq(1).to_numpy()
    strata = [("same-mode", same), ("different-mode", ~same)]
    # Different-mode pairs contain no face swaps. Only average over represented families.
    strata.extend((f,dev.family.eq(f).to_numpy()) for f in FAMILIES)
    rows = []
    for order in ORDERS:
        flags,m = r.run(order, "bounded", .5)
        assert np.array_equal(flags,r.ref)
        for label, ix in strata:
            w = equal_cells(dev[ix])
            eligible = COUNT[r.end[ix]]
            calls = COUNT[m[ix]]
            rows.append(dict(group=label,n=ix.sum(),order=order,
                             saved=1.-np.dot(w,calls)/np.dot(w,eligible),
                             early=np.average(calls<eligible,weights=w)))
    table = pd.DataFrame(rows)
    table.to_csv(O / "order-control.csv", index=False)
    print(table.pivot(index="group",columns="order",values="saved").round(4))


def paired(dev, fitted):
    scores = dict(all_scores(dev.assign(probe=dev.probe_single), fitted))
    guided = dict(all_scores(dev, fitted))
    values = {"pair blend":scores[3,"blend"], "trio logistic":scores[7,"logistic"],
              "guided pair mean":guided[6,"mean"], "guided trio logistic":guided[7,"logistic"],"guided bounded":evidence(dev)}
    comparisons = [("guided pair mean","guided trio logistic"),("pair blend","trio logistic"),("guided bounded","pair blend"),
                   ("guided trio logistic","pair blend"),("guided bounded","guided trio logistic")]
    groups = np.vstack([dev[dev.family.eq(f)].reset_index().pivot(
        index="photo",columns="label",values="index")[[0,1]].to_numpy(dtype=int) for f in FAMILIES])
    rng = np.random.default_rng(20261221)
    boot = {k: [] for k in values}
    for b in range(41):
        pick = (np.arange(600)[None,:] if b == 0 else
                (rng.integers(0,200,size=(50,3,200))+np.arange(3)[None,:,None]*200).reshape(50,600))
        idx = groups[pick]
        for k, s in values.items():
            v = s[idx]
            t = np.partition(v[:,:,0],569,axis=1)[:,569]
            boot[k].extend((v[:,:,1] > t[:,None]).mean(axis=1))
    rows = []
    for a,b in comparisons:
        delta = np.asarray(boot[a])-np.asarray(boot[b])
        lo,hi = np.quantile(delta[1:], [.025,.975])
        rows.append(dict(first=a,second=b,delta=delta[0],low=lo,high=hi,replicates=2000))
    table = pd.DataFrame(rows)
    table.to_csv(O / "paired-diagnostic.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        split = fit.splits()
        fitted = model_fit(split["fit"])
        d = frame("validation")
        sensitivity(split["validation"], d, fitted)
        size_checks(d)
        paired(d, fitted)
        order_check(d)
