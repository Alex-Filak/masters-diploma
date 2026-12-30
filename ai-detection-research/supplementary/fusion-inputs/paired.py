"""Audit scores for matched photo pairs. Run in the analysis environment."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as ab


def generate():
    data = ab.fit.splits()
    train,cal,t = [data[k] for k in ('fit','calibration','test')]
    x = train[ab.fit.COLS].to_numpy(float)
    ref = pd.read_csv(HERE/'test.csv')
    for mode in ('scores','count','original'):
        heads = ab.fit_heads(ab.project(x,7,mode),train.label.to_numpy(),ab.fit.weights(train))

        def pred(d):
            v = ab.project(d[ab.fit.COLS].to_numpy(float),7,mode)
            lr, boost = (h.predict_proba(v)[:,1] for h in heads)
            return {'logistic':lr, 'boosted_trees':boost, 'blend':(lr+boost)/2}

        c, s = pred(cal), pred(t)
        for method in s:
            if mode!='scores' and method!='blend':
                continue
            cut = ab.cutoff(c[method])
            if method!='boosted_trees':
                r = ref.query("variant==@mode and mask==7 and panel=='pooled' and method==@method").iloc[0]
                assert abs(cut-r.threshold)<1e-8
                for k,v in ab.quality(t.label,s[method],cut).items():
                    assert abs(float(r[k])-v)<1e-8
            yield mode+'_'+method, t.assign(score=s[method]),cut
    full = ab.read('cascade/primary.csv.gz')
    for key in ['photo','label','family','source','method','view','face_count']:
        assert (t[key].fillna('')==full[key].fillna('')).all()
    yield 'cascade',full.assign(score=full.expected_score),0.3147090803648728


def compare(model,subset,z):
    # Repeated variants share their original. Resample whole photos for uncertainty.
    counts=z.groupby('photo').wins.agg(['sum','size']).to_numpy()
    rng=np.random.default_rng(42)
    boot=counts[rng.integers(len(counts),size=(3000,len(counts)))].sum(axis=1)
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    return dict(model=model,subset=subset,photos=len(counts),pairs=len(z),
                higher=int(z.wins.sum()),tied=int(z.tied.sum()),higher_rate=z.wins.mean(),
                low=lo,high=hi,photo_mean=(counts[:,0]/counts[:,1]).mean(),
                same_face_count_rate=z.loc[z.face_count_f==z.face_count_r,'wins'].mean(),
                both_correct=int(z.correct.sum()),both_correct_rate=z.correct.mean())


def main():
    pairs,sources=[],[]
    for model,d,cut in generate():
        for family in ['face-swap','local-edit']:
            f=d[d.family==family]
            z=f[f.label==1].merge(f[f.label==0],on=['source','photo'],validate='many_to_one',suffixes=('_f','_r'))
            assert len(z)==f.label.sum() and (z.view_f==z.view_r).all()
            z['wins']=z.score_f>z.score_r
            z['tied']=z.score_f==z.score_r
            z['correct']=(z.score_f>cut)&(z.score_r<=cut)
            pairs.append(compare(model,family,z))
            if family=='local-edit':
                pairs.append(compare(model,'edits_excluding_Qwen',z[z.source!='Qwen-Image-Edit-2511']))
            for name,b in z.groupby('source'):
                pairs.append(compare(model,name,b))
        for src,f in d.groupby('source'):
            sources.append(dict(model=model,source=src,real=int((f.label==0).sum()),fake=int(f.label.sum()),
                                auc=roc_auc_score(f.label,f.score),cutoff=cut,
                                fpr=(f.score[f.label==0]>cut).mean(),recall=(f.score[f.label==1]>cut).mean()))
    p=pd.DataFrame(pairs)
    p.to_csv(HERE/'paired.csv',index=False)
    pd.DataFrame(sources).to_csv(HERE/'within-source.csv',index=False)
    print(p[p.subset.isin(['face-swap','local-edit','edits_excluding_Qwen'])][
        ['model','subset','higher','pairs','higher_rate','low','high','both_correct_rate']].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()

