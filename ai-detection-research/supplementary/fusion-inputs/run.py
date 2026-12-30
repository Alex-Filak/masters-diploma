"""Paired ablation of auxiliary inputs to the one-view baseline fusion heads.

Run from any directory. Requires the analysis environment and results/fusion.
Only the small fusion heads are fitted. No photo IDs or source names enter them.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from experiments import fit
from experiments.analysis import cutoff, quality, read
from ai_cascade.fusion import features, logit, EXPERTS

VARIANTS = ('original', 'count', 'scores')
TASKS = ('generation', 'face-swap', 'local-edit')
MASKS = (1, 2, 4, 3, 5, 6, 7)


def project(x, mask, mode):
    # The published transform zeroes Effort's contribution when no face is found.
    # This gate stays in every variant. Only the explicit numeric inputs change.
    v = features(x, mask)
    if mode == 'original':
        return v
    if mode == 'count':
        return np.column_stack((v[:, 0], v[:, 7:]))
    assert mode == 'scores'
    return v[:, 7:]


def fit_heads(v, y, w):
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=400))
    lr.fit(v, y, logisticregression__sample_weight=w)
    boost = HistGradientBoostingClassifier(
        max_iter=70, max_leaf_nodes=6, min_samples_leaf=24, learning_rate=0.055,
        l2_regularization=7, random_state=37,
    ).fit(v, y, sample_weight=w)
    return lr, boost


def predictions(x, mask, mode, heads, scale):
    if mask.bit_count() == 1:
        return fit.predictions(x, mask, None, scale)
    cols = [j for j in range(3) if mask & (1 << j)]
    norm = (logit(x[:, 7:10]) - scale[0]) / scale[1]
    norm[x[:, 0] <= 0, 1] = np.nan
    v = project(x, mask, mode)
    lr, boost = (h.predict_proba(v)[:, 1] for h in heads)
    return dict(mean=np.nanmean(norm[:, cols], axis=1), logistic=lr, blend=(lr+boost)/2)


def main():
    data = fit.splits()
    train, dev, cal, test = [data[k] for k in ('fit', 'validation', 'calibration', 'test')]
    assert [len(d) for d in (train, dev, cal, test)] == [2189, 427, 103, 4703]
    assert cal.label.sum() == 0 and dev.label.sum() == 222
    xt, xd, xc, xs = [d[fit.COLS].to_numpy(float) for d in (train, dev, cal, test)]
    ref = xt[train.reference]
    q = np.array([np.quantile(logit((ref[ref[:,0] > 0] if j == 1 else ref)[:,7+j]),
                              [0.5, 0.95]) for j in range(3)])
    scale = q[:,1], np.maximum(q[:,1] - q[:,0], 0.45)
    w = fit.weights(train)
    y = train.label.to_numpy()
    pos = dev.label.to_numpy() == 1
    example = test.index[(test.photo=='98eb0162b4673ef8b191') & (test.label==1)].item()
    assert test.iloc[example].method == 'infoswap'
    val_rows, test_rows = [], []
    for mode in VARIANTS:
        for mask in MASKS:
            subset = '+'.join(name for i,name in enumerate(EXPERTS) if mask & (1<<i))
            heads = fit_heads(project(xt,mask,mode),y,w) if mask.bit_count()>1 else None
            dev_s, cal_s, test_s = [predictions(x, mask, mode, heads, scale) for x in (xd,xc,xs)]
            for method, v in dev_s.items():
                key = dict(variant=mode, mask=mask, subset=subset, method=method)
                vt = cutoff(v[~pos])
                flag = v > vt
                task = {name:flag[pos & dev.family.eq(name).to_numpy()].mean() for name in TASKS}
                val_rows.append(dict(**key, threshold=vt, accuracy=(flag==pos).mean(),
                                     correct=(flag==pos).sum(), fpr=flag[~pos].mean(),
                                     macro=np.mean(list(task.values())), pooled=flag[pos].mean(), **task))
                t = cutoff(cal_s[method])
                z = test_s[method]
                for panel in ('pooled', *TASKS):
                    ix = np.ones(len(test),bool) if panel=='pooled' else test.family.eq(panel).to_numpy()
                    test_rows.append(dict(**key, panel=panel, threshold=t, example=z[example],
                                          **quality(test.label.to_numpy()[ix], z[ix], t)))
    val, scores = pd.DataFrame(val_rows), pd.DataFrame(test_rows)
    # Choose the fusion method for each fixed subset on validation only.
    winners = val.sort_values(['macro','pooled'],ascending=False,kind='stable').drop_duplicates(['variant','mask'])
    selected = winners[['variant','mask','method','macro']].merge(
        scores, on=['variant','mask','method'], validate='one_to_many')
    for tbl, name, keys, fields in [
        (scores,'one-crop-all.csv',['mask','method','panel'],
         ['threshold','accuracy','recall','fpr','precision','matched_recall','auroc']),
        (val,'one-crop-validation.csv',['mask','method'],['macro','pooled',*TASKS]),
    ]:
        baseline = read('fusion/'+name).set_index(keys).sort_index()
        current = tbl[tbl.variant=='original'].set_index(keys).sort_index()
        assert current.index.equals(baseline.index)
        np.testing.assert_allclose(current[fields],baseline[fields],atol=1e-7,rtol=0)
    print('Original calibration, validation and test reproduced.')
    for frame, name in [(val,'validation'),(scores,'test'),(selected,'selected')]:
        frame.to_csv(HERE/(name+'.csv'),index=False)
    print(val[(val['mask']==7)][['variant','method','accuracy','macro','fpr']].to_string(index=False))
    print(scores[(scores['mask']==7)&(scores.panel=='pooled')][
        ['variant','method','threshold','example','accuracy','recall','fpr','precision','matched_recall','auroc']
    ].to_string(index=False))
    print(selected[(selected.variant=='scores')&(selected.panel=='pooled')][
        ['subset','method','macro','accuracy','recall','fpr','matched_recall']].to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

