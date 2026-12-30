"""Diagnostic only. Predict manipulation from image statistics without any experts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run as ab


def main():
    s = ab.fit.splits()
    core = s["fit"].query("head_fold >= 0").reset_index(drop=True)
    assert len(core) == 899
    w = ab.fit.weights(core)
    y = core.label.to_numpy()
    frames = {p: ab.replay.inputs(p) for p in ab.PANELS}
    controls, pairs = [], []
    for label, cols in [("frame", ab.fit.COLS[1:7]), ("frame_count", ab.fit.COLS[:7])]:
        heads = ab.train_pair(core[cols].to_numpy(float), y, w)

        def predict(d):
            x = d[cols].to_numpy(float)
            return sum(m.predict_proba(x)[:, 1] for m in heads) / 2

        cut = ab.cutoff(predict(s["calibration"]))
        for panel, d in frames.items():
            score = predict(d)
            truth = d.label.to_numpy()
            splits = [("all", {"all": np.arange(len(d))})]
            splits += [(k, d.groupby(k).indices) for k in ("family", "source")]
            for split, groups in splits:
                for subset, idx in groups.items():
                    if len(np.unique(truth[idx])) == 2:
                        controls.append(dict(variant=label, panel=panel, split=split, subset=subset,
                                             n=len(idx), threshold=cut,
                                             **ab.quality(truth[idx], score[idx], cut)))
            if panel == "primary":
                pairs.extend(dict(variant=label, **q) for q in ab.paired_rows(d, score, cut))
    out = pd.DataFrame(controls)
    out.to_csv(ab.HERE / "control.csv", index=False)
    pd.DataFrame(pairs).to_csv(ab.HERE / "control-pairs.csv", index=False)
    print(out[out.split == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

