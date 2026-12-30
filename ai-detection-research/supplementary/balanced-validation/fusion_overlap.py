"""Descriptive fusion ablation on cached predictions. No model or operating point is changed.

Run with the research analysis dependencies in the supplementary folder.
For each panel use one threshold per method for the pooled false-positive budget.
The union is a diagnostic exception: each standalone model gets its own 5%.
"""
import numpy as np
import pandas as pd

from sensitivity import O, FAMILIES, Fusion, fit, frame, all_scores, model_fit, cutoff, rates
from ai_cascade.fusion import logit
from threadpoolctl import threadpool_limits


def analyze(name, d, fitted):
    y = d.label.to_numpy(bool)
    scores = dict(all_scores(d, fitted))
    x = d[fit.COLS].to_numpy(float)
    model = Fusion()
    norm = model.normalize(x[:, :7])
    bounded = model.interval(x, 7, norm)[0]
    if "expected_score" in d:
        np.testing.assert_allclose(bounded, d.expected_score, atol=1e-8, rtol=0)
    # Exact same face-eligible logistic/boosting heads and local normalization.
    # Remove the PROBE correction limits only in this temporary in-memory copy.
    up, down = model.config["up"], model.config["down"]
    model.config.update(up=np.inf, down=np.inf)
    unbounded = model.interval(x, 7, norm)[0]
    anchor = (logit(x[:, 9]) - norm[:, 0]) / norm[:, 1]
    np.testing.assert_allclose(bounded, np.clip(unbounded, anchor-down, anchor+up), atol=1e-12)

    def flags(s):
        return s > cutoff(s[~y])

    predictions = {
        tag: flags(scores[mask, "single"])
        for mask, tag in [(1, "SwinV2"), (2, "Effort"), (4, "PROBE")]
    }
    votes = np.column_stack(list(predictions.values()))
    predictions["any expert"] = votes.any(axis=1)
    for mask, experts in [(6, "Effort+PROBE"), (7, "all")]:
        for method in ["mean", "logistic", "blend"]:
            predictions[experts + " " + method] = flags(scores[mask, method])
    predictions["bounded"] = flags(bounded)
    predictions["no bounds"] = flags(unbounded)

    def counts(p):
        return dict(tp=int((p & y).sum()), fp=int((p & ~y).sum()),
                    **{fam: int((p & y & d.family.eq(fam).to_numpy()).sum()) for fam in FAMILIES})

    metrics = [dict(panel=name, method=k, **counts(p), **rates(y, p)) for k, p in predictions.items()]
    events = []
    for j, k in enumerate(("SwinV2", "Effort", "PROBE")):
        events.append(dict(panel=name, event=k + " alone flags", **counts(votes[:, j] & (votes.sum(1) == 1))))
    for a, b in [("Effort+PROBE " + m, "all " + m) for m in ("mean", "logistic", "blend")] + [
            ("bounded", "no bounds"), ("Effort+PROBE mean", "all logistic"),
            ("any expert", "bounded")]:
        p, q = predictions[a], predictions[b]
        events.append(dict(panel=name, event=f"{a} to {b} gained", **counts(~p & q)))
        events.append(dict(panel=name, event=f"{a} to {b} lost", **counts(p & ~q)))
    events.append(dict(panel=name, event="Any expert flags but PROBE cap prevents a positive at matched cutoff",
                       **counts(predictions["any expert"] & (anchor + up <= cutoff(bounded[~y])))))
    return metrics, events


if __name__ == "__main__":
    with threadpool_limits(1):
        fit_result = model_fit(fit.splits()["fit"])
        rows, events = [], []
        for panel in ["validation", "jpeg65", "primary", "external", "new"]:
            results, changes = analyze(panel, frame(panel), fit_result)
            rows.extend(results)
            events.extend(changes)
        metrics = pd.DataFrame(rows)
        events = pd.DataFrame(events)
        assert metrics.query("method != 'any expert'").fpr.le(.05).all()
        assert metrics.query("panel=='validation' and method=='bounded'").tp.item() == 176
        metrics.to_csv(O / "fusion-overlap.csv", index=False)
        events.to_csv(O / "fusion-changes.csv", index=False)
        print(metrics.pivot(index="method", columns="panel", values="recall").round(4))
        print(events[events.panel.eq("validation")].to_string(index=False))
