"""Ablate information in both stages of the deployed bounded decision rule.

This evaluates cached expert outputs. It does not update the deployed weights.
All file references except the optional exporter are local to the analysis archive.
"""
import json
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
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from ai_cascade.fusion import Fusion, features, logit
from experiments import fit, replay
from experiments.analysis import cutoff, quality, read

# Predefined. All use the deployed PROBE, Effort, SwinV2 order, with the
# Effort branch skipped when no face is detected. No new hyperparameter search.
CONFIGS = [
    ('full',       'all',   'local'),
    ('norm_only',  'none',  'local'),
    ('head_only',  'all',   'global'),
    ('count_only', 'count', 'global'),
    ('count_ref',  'count', 'count'),
    ('route_ref',  'none',  'route'),
    ('scores',     'none',  'global'),
]
PANELS = ('primary','external','new')
AUX = {'all':list(range(7)), 'count':[0], 'none':[]}


def encode(pair, cols, size):
    """Expand the coefficient vector and remap split indices for the fixed interval evaluator."""
    lr, bst = pair
    ids = np.asarray(cols)
    center, scale, coef = np.zeros(size), np.ones(size), np.zeros(size)
    center[ids], scale[ids], coef[ids] = lr[0].mean_,lr[0].scale_,lr[1].coef_[0]
    spec = dict(mean=center, scale=scale, coefficients=coef, intercept=lr[1].intercept_.item(),
                base=bst._baseline_prediction.item(), trees=[])
    for stage in bst._predictors:
        tree=[]
        for n in stage[0].nodes:
            assert not n['is_categorical']
            j = -1 if n['is_leaf'] else int(ids[n['feature_idx']])
            tree.append([j,float(n['num_threshold']),int(n['left']),int(n['right']),float(n['value'])])
        spec['trees'].append(tree)
    return spec


def train_pair(x,y,w):
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=.25,max_iter=400))
    linear.fit(x,y,logisticregression__sample_weight=w)
    boost = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=6,min_samples_leaf=24,
             learning_rate=.055,l2_regularization=7,random_state=37).fit(x,y,sample_weight=w)
    return linear,boost


def refit(d,mode):
    """Rebuild the original four out-of-fold predictions for genuine references."""
    model = Fusion()
    x = d[fit.COLS].to_numpy(float)
    fold = d.head_fold.to_numpy()
    idx_core = np.flatnonzero(fold>=0)
    assert np.array_equal(idx_core, np.arange(899))
    y,w = d.label.to_numpy(), fit.weights(d.iloc[idx_core])
    raw = np.full(len(x),np.nan)
    for mask in (5,7):
        a = features(x,mask)
        cols = AUX[mode]+list(range(7,a.shape[1]))
        v = a[:,cols]
        applicable = (x[:,0]>0)==(mask==7)
        for k in (-1,0,1,2,3):
            idx = idx_core[fold[idx_core]!=k]
            heads = train_pair(v[idx],y[idx],w[idx])
            val = applicable & (fold==k)
            if val.any():
                raw[val] = sum(h.predict_proba(v[val])[:,1] for h in heads)/2
            if k==-1:
                model.config['heads'][str(mask)] = encode(heads,cols,a.shape[1])
    assert np.isfinite(raw).all()
    ids = d[d.reference].sort_values('ref_rank').index
    assert len(ids)==600 and not y[ids].any() and d.iloc[ids].photo.nunique()==600
    bank=model.bank
    bank['faces'] = x[ids,0]
    for j,s in [(2,x[ids,9]),(3,raw[ids])]:
        z=logit(s)
        if j==2 or mode=='all':
            np.testing.assert_allclose(z,bank['logits'+str(j)],rtol=0,atol=1e-8)
        bank['logits'+str(j)]=z
        bank['quantiles'+str(j)]=np.quantile(z,[.50,.95])
    return model


def normalization(model,x,mode):
    if mode=='local':
        return model.normalize(x[:,:7])
    bank=model.bank
    def bucket(a):
        if mode=='route':
            return (a>0).astype(int)
        if mode=='count':
            return a
        assert mode=='global'
        return np.zeros(len(a),int)
    group=bucket(x[:,0])
    refs=bucket(bank['faces'])
    out=np.empty((len(x),4))
    for k in np.unique(group):
        row=[]
        for j in ('2','3'):
            q=bank['quantiles'+j]
            if mode!='global':
                # Use every reference in a tied stratum, no arbitrary kNN tie break.
                raw=np.quantile(bank['logits'+j][refs==k],[.5,.95])
                q=.7*raw+.3*q
            row.extend([q[1],max(q[1]-q[0],.45)])
        out[group==k]=row
    return out


def evaluate(model,d,head,norm,*,bounds=False):
    x=d[fit.COLS].to_numpy(float)
    if head!='all' and norm!='local':
        x[:,1:7]=0.0
    if head=='none' and norm in ('route','global'):
        x[:,0]=(x[:,0]>0).astype(float)
    z=normalization(model,x,norm)
    lo,hi=model.interval(x,7,z)
    np.testing.assert_allclose(lo,hi,atol=1e-12)
    if not bounds:
        return lo
    after_probe=model.interval(x,4,z)
    after_effort=model.interval(x,6,z)
    for lower,upper in [after_probe,after_effort]:
        assert np.all(lower<=lo+1e-10) and np.all(lo<=upper+1e-10)
    return lo, after_probe, after_effort, x[:,0]>0


def exits(replay_data,t):
    score,(lp,hp),(le,he),face = replay_data
    # When no face is eligible, the second call (SwinV2) already finishes.
    first=(lp>t)|(hp<=t)
    second=~first & face & ((le>t)|(he<=t))
    eligible=2+face.astype(int)
    used=np.where(first,1,np.where(second,2,eligible))
    prediction=np.where(first,lp>t,np.where(second,le>t,score>t))
    changed=int((prediction!=(score>t)).sum())
    assert changed==0
    return dict(early=(first|second).mean(),first=first.sum(),second=second.sum(),
                calls=used.sum(),eligible=eligible.sum(),saved=1-used.sum()/eligible.sum(),
                changed=changed),used


def calibration(frame):
    views=pd.read_csv(HERE/'calibration.csv',float_precision='round_trip')
    ref=frame.merge(views,on='photo',how='left',validate='one_to_one',suffixes=('','_ref'))
    assert len(ref)==103 and ref.label.sum()==0
    np.testing.assert_allclose(ref.probe,ref.probe_ref,atol=1e-10,rtol=0)
    assert np.isfinite(ref[['probe_original','probe_cnn']]).all().all()
    return {k:ref.assign(probe=ref['probe_'+k]) for k in ('original','cnn')}


def paired_rows(d,score,t):
    f=d.assign(score=score)
    for family in ['face-swap','local-edit']:
        a=f[f.family==family]
        p=a[a.label==1].merge(a[a.label==0],on=['source','photo'],validate='many_to_one',suffixes=('_f','_r'))
        assert len(p)==a.label.sum() and (p.view_f==p.view_r).all()
        def info(name,u):
            higher=(u.score_f>u.score_r)
            both=(u.score_f>t)&(u.score_r<=t)
            return dict(subset=name,photos=u.photo.nunique(),pairs=len(u),higher=higher.sum(),
                        tied=(u.score_f==u.score_r).sum(),higher_rate=higher.mean(),
                        both_correct=both.sum(),both_correct_rate=both.mean())
        yield info(family,p)
        if family=='local-edit':
            yield info('edits_excluding_Qwen',p[p.source!='Qwen-Image-Edit-2511'])
        for src,q in p.groupby('source'):
            yield info(src,q)

def confidence(d,cache):
    # Keep correlated edits and originals together, including across sources.
    groups,photos=pd.factorize(d.photo)
    y=d.label.to_numpy(bool)
    eligible=2+(d.face_count.to_numpy()>0)
    ref,base_calls=cache['full']
    def sumby(v):
        return np.bincount(groups,weights=v.astype(float))
    denom=np.column_stack([sumby(np.ones(len(y))),sumby(y),sumby(~y),sumby(eligible)])
    rng=np.random.default_rng(42)
    reps=np.empty((2000,len(photos)),dtype=np.int16)
    for i in range(len(reps)):
        reps[i]=np.bincount(rng.integers(len(photos),size=len(photos)),minlength=len(photos))
    norms=reps @ denom
    for name,(pred,used) in cache.items():
        if name=='full':
            continue
        def delta(a,b):
            return sumby(a.astype(int)-b.astype(int))
        effect=np.column_stack([delta(pred==y,ref==y),delta(y&pred,y&ref),
                                delta(~y&pred,~y&ref),delta(base_calls,used)])
        raw=effect.sum(axis=0)/denom.sum(axis=0)
        ci=np.quantile((reps @ effect)/norms,[.025,.975],axis=0)
        for i,k in enumerate(['accuracy','recall','fpr','saved']):
            yield dict(variant=name,metric=k,difference=raw[i],lo=ci[0,i],hi=ci[1,i])


def main():
    data=fit.splits()
    controls=calibration(data['calibration'])
    sets={k:replay.inputs(k) for k in PANELS}
    original=read('cascade/panels.csv').set_index('panel')
    models={k:refit(data['fit'],k) for k in ('all','count','none')}
    print('Training and out-of-fold references checked.',flush=True)
    total, detail, paired, matched, scores_by_variant=[],[],[],[],{}
    for name,head,norm in CONFIGS:
        model=models[head]
        cuts={k:cutoff(evaluate(model,d,head,norm)) for k,d in controls.items()}
        if name=='full':
            np.testing.assert_allclose(cuts['original'],model.threshold,atol=1e-8,rtol=0)
        print(name,cuts,flush=True)
        for panel,d in sets.items():
            res=evaluate(model,d,head,norm,bounds=True)
            score=res[0]
            y=d.label.to_numpy(bool)
            if name=='full':
                np.testing.assert_allclose(score,d.expected_score,atol=1e-8,rtol=0)
            for calibration_mode,t in cuts.items():
                calls,used=exits(res,t)
                row=dict(variant=name,heads=head,normalization=norm,calibration=calibration_mode,
                         panel=panel,n=len(y),threshold=t,**quality(y,score,t),**calls)
                total.append(row)
                if name=='full' and calibration_mode=='original':
                    r=original.loc[panel]
                    for k in ('accuracy','recall','fpr','precision','calls','eligible','early','saved','changed'):
                        np.testing.assert_allclose(row[k],r[k],rtol=0,atol=1e-12)
                if calibration_mode=='original' and panel=='primary':
                    scores_by_variant[name]=(score>t,used)
                if calibration_mode=='original':
                    for col in ['family','source']:
                        for label,idx in d.groupby(col).indices.items():
                            if len(np.unique(y[idx]))==2:
                                detail.append(dict(variant=name,panel=panel,split=col,subset=label,
                                     n=len(idx),**quality(y[idx],score[idx],t)))
                    if panel=='primary':
                        for q in paired_rows(d,score,t):
                            paired.append(dict(variant=name,**q))
            # Diagnostic at a pooled test FPR. Never used to set a deployed threshold.
            mt=cutoff(score[~y])
            calls,_=exits(res,mt)
            matched.append(dict(variant=name,panel=panel,threshold=mt,
                           recall=(score[y]>mt).mean(),fpr=(score[~y]>mt).mean(),**calls))
    for k,records in [('overall',total),('breakdown',detail),('pairs',paired),
                      ('matched',matched),('paired-deltas',list(confidence(sets['primary'],scores_by_variant)))]:
        pd.DataFrame(records).to_csv(HERE/(k+'.csv'),index=False)
    print(pd.DataFrame(total).query("calibration=='original'")[[
           'variant','panel','accuracy','recall','fpr','precision','matched_recall','early','saved','changed'
          ]].round(5).to_string(index=False),flush=True)
    print('VERIFIED')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()

