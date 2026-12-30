"""Source recognition on genuine photos. This diagnostic never changes the cascade."""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

import run as ab


def dataset(s):
    if s.startswith("WildRF/"):
        return "WildRF"
    if s in {"FLUX_Object", "NanoBanana2", "Qwen-Image-Edit-2511"}:
        return "DailyBench"
    if s.startswith("TGIF2-"):
        return "TGIF2"
    return s


def prepare(d):
    # One genuine view per original. Keep only the encodings that occur in the test.
    g = d[d.label.eq(0) & d.view.isin(["native", "instagram", "jpeg65"])].copy()
    g["dataset"] = g.source.map(dataset)
    assert g.groupby("photo").dataset.nunique().max() == 1
    return g.drop_duplicates("photo").reset_index(drop=True)


def inputs(d):
    x = d[ab.fit.COLS].to_numpy(float)
    return dict(frame=x[:, 1:7], frame_count=x[:, :7], scores=ab.features(x, 7)[:, 7:])


def main():
    train = prepare(ab.fit.splits()["fit"].query("head_fold >= 0"))
    test = prepare(ab.replay.inputs("primary"))
    assert not set(train.photo) & set(test.photo)
    assert set(train.dataset) == {"WildRF", "Frontier", "DailyBench", "TGIF2", "DGM4", "CocoGlide"}
    assert set(test.dataset) - set(train.dataset) == {"RTFS-10K"}
    test = test[test.dataset.isin(train.dataset)]
    summary, matrices = [], []
    for mode, condition in [("all", "label == 0"), ("jpeg65", "view == 'jpeg65'"),
                            ("edits", "view == 'jpeg65' and family == 'local-edit'")]:
        a, b = train.query(condition), test.query(condition)
        labels = sorted(set(a.dataset))
        assert set(b.dataset) == set(labels)
        w = compute_sample_weight("balanced", a.dataset)
        z = inputs(b)
        for k, x in inputs(a).items():
            heads = ab.train_pair(x, a.dataset.to_numpy(), w)
            assert all(list(m.classes_) == labels for m in heads)
            p = sum(m.predict_proba(z[k]) for m in heads) / 2
            vote = np.asarray(labels)[p.argmax(axis=1)]
            rate = balanced_accuracy_score(b.dataset, vote)
            summary.append(dict(subset=mode, variant=k, n_train=len(a), n_test=len(b),
                                datasets=len(labels), chance=1/len(labels), balanced_accuracy=rate))
            cm = confusion_matrix(b.dataset, vote, labels=labels)
            for i, label in enumerate(labels):
                for j, guess in enumerate(labels):
                    matrices.append(dict(subset=mode, variant=k, actual=label,
                                         predicted=guess, count=cm[i, j]))
    out = pd.DataFrame(summary)
    out.to_csv(ab.HERE / "source.csv", index=False)
    pd.DataFrame(matrices).to_csv(ab.HERE / "source-confusion.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

