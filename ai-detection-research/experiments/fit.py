"""Reproduce the one-view fusion search and refit the final joint prediction heads."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ai_cascade.fusion import CONTEXT, EXPERTS, Fusion, features, logit

from .analysis import cutoff, quality, read

COLS = list(CONTEXT + EXPERTS)


def splits():
    # Keep binary64 precision, especially for observations at a learned split.
    d = read(
        "fusion/inputs.csv.gz", converters={k: lambda v: float(v) if v else np.nan for k in COLS}
    )
    if d.groupby("photo").split.nunique().max() != 1:
        raise ValueError("Photo overlap")
    return {k: g.reset_index(drop=True) for k, g in d.groupby("split")}


def weights(d):
    copies = d.groupby(["family", "label", "photo"]).label.transform("size")
    each = 1 / copies
    w = each / each.groupby([d.family, d.label]).transform("sum")
    return (w / w.mean()).to_numpy()


def fit_pair(x, y, w, mask):
    v = features(x, mask)
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=400))
    linear.fit(v, y, logisticregression__sample_weight=w)
    boost = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=6,
        min_samples_leaf=24,
        learning_rate=0.055,
        l2_regularization=7,
        random_state=37,
    ).fit(v, y, sample_weight=w)
    return linear, boost


def probabilities(pair, x, mask):
    v = features(x, mask)
    p, q = [m.predict_proba(v)[:, 1] for m in pair]
    return p, (p + q) * 0.5


def predictions(x, mask, pair, scale):
    cols = [j for j in range(3) if mask & (1 << j)]
    if len(cols) == 1:
        j = cols[0]
        return {"single": np.where(x[:, 0] > 0, x[:, 8], 0.0) if j == 1 else x[:, 7 + j]}
    norm = (logit(x[:, 7:10]) - scale[0]) / scale[1]
    norm[x[:, 0] <= 0, 1] = np.nan
    linear, blend = probabilities(pair, x, mask)
    return dict(mean=np.nanmean(norm[:, cols], axis=1), logistic=linear, blend=blend)


def baseline():
    """Fit on development data, select on validation, calibrate, then evaluate."""
    s = splits()
    train, val, cal, test = [s[k] for k in ("fit", "validation", "calibration", "test")]
    x = train[COLS].to_numpy(float)
    ref = x[train.reference]
    quants = np.array(
        [
            np.quantile(logit((ref[ref[:, 0] > 0] if j == 1 else ref)[:, 7 + j]), [0.5, 0.95])
            for j in range(3)
        ]
    )
    scale = (quants[:, 1], np.maximum(quants[:, 1] - quants[:, 0], 0.45))
    results = []
    with threadpool_limits(limits=1):
        for mask in [1, 2, 4, 3, 5, 6, 7]:
            pair = (
                fit_pair(x, train.label.to_numpy(), weights(train), mask)
                if mask.bit_count() > 1
                else None
            )
            dev, controls, holdout = [
                predictions(d[COLS].to_numpy(float), mask, pair, scale) for d in (val, cal, test)
            ]
            for method, score in dev.items():
                flag = score > cutoff(score[val.label == 0])
                positives = val.label == 1
                macro = val.assign(flag=flag)[positives].groupby("family").flag.mean().mean()
                t = cutoff(controls[method])
                r = quality(test.label, holdout[method], t)
                results.append(
                    dict(
                        mask=mask,
                        method=method,
                        macro=macro,
                        pooled=flag[positives].mean(),
                        threshold=t,
                        **r,
                    )
                )
    table = pd.DataFrame(results).sort_values(["macro", "pooled"], ascending=False, kind="stable")
    table["winner"] = ~table["mask"].duplicated()
    return table


def refit_heads():
    """Refit both final expert combinations, including out-of-fold genuine reference scores."""
    data = splits()["fit"]
    core = data[data.head_fold >= 0]
    x = data[COLS].to_numpy(float)
    assert np.array_equal(core.index, np.arange(len(core)))
    w = weights(core)
    y = core.label.to_numpy()
    scores = np.empty(len(data))
    final = {}
    with threadpool_limits(limits=1):
        for mask in (5, 7):
            valid = (x[:, 0] > 0) == (mask == 7)
            for fold in (-1, 0, 1, 2, 3):
                train = np.flatnonzero(core.head_fold.to_numpy() != fold)
                pair = fit_pair(x[train], y[train], w[train], mask)
                idx = valid & (data.head_fold.to_numpy() == fold)
                if idx.any():
                    scores[idx] = probabilities(pair, x[idx], mask)[1]
                if fold == -1:
                    final[mask] = pair
    ref = data[data.reference].sort_values("ref_rank").index
    bank = Fusion().bank
    np.testing.assert_allclose(logit(scores[ref]), bank["logits3"], atol=1e-8)
    np.testing.assert_allclose(logit(x[ref, 9]), bank["logits2"], atol=1e-8)
    return final, len(ref)
