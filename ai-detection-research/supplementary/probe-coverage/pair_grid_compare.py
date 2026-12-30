"""Paired CPU timing and fixed-threshold cascade evaluation for the five illustrated policies."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import panels as ps
from medium_analyze import T, ab, quality, changes
from medium_check import direct
from pair_compare import data

OUT=ps.HERE/'pairs'
MODES={'whole':1,'top2':2,'diverse':2,'top3':3,'all9':9}

def grids(d):
    # The integer position is row major on a regular 3 x 3 grid.
    scores=ps.read(OUT/'primary-views.csv').set_index('example_id')
    a=scores.loc[d.example_id,[f'v{j}' for j in range(9)]].copy()
    for r in ps.read(OUT/'third-scores.csv').itertuples():
        assert pd.isna(a.loc[r.example_id,f'v{r.crop}'])
        a.loc[r.example_id,f'v{r.crop}']=r.score
    assert a.isna().sum().sum()==1248
    add=ps.read(OUT/'grid-fill-cpu.csv')
    assert len(add)==1248
    for r in add.itertuples():
        assert pd.isna(a.loc[r.example_id,f'v{r.position}'])
        a.loc[r.example_id,f'v{r.position}']=r.score
    assert a.shape==(500,9) and np.isfinite(a).all().all()
    assert a.min().min()>=0 and a.max().max()<=1
    return a


def timing(k,d,reference,probe,decision,bank):
    r=ps.read(OUT/f'bench-{k}.csv')
    for key in ['example_id','label','stage']:
        np.testing.assert_array_equal(r[key],reference[key])
    assert len(r)==r.example_id.nunique()==120
    assert (r.n_views==MODES[k]).all() and (r.method==k).all()
    assert (r.wall_s>0).all() and (r.cpu_s>0).all()
    s=r[r.stage=='test']
    assert len(s)==100 and s.label.sum()==50
    idx=d.set_index('example_id').index.get_indexer(r.example_id)
    assert (idx>=0).all()
    np.testing.assert_array_equal(r.label,d.iloc[idx].label)
    match=np.array(r.score)
    if k=='all9':
        # Compare *each* of the 1,080 scores with an independent 9-view batch per image.
        audit=r[[f'v{j}' for j in range(9)]].to_numpy()
        np.testing.assert_allclose(audit,bank.to_numpy()[idx],rtol=0,atol=0.0003)
        np.testing.assert_allclose(audit.max(axis=1),match,rtol=0,atol=1.e-10)
    np.testing.assert_allclose(match,probe[idx],rtol=0,atol=0.0003)
    direct_scores=direct(d.iloc[idx],match)
    mismatch=int(((direct_scores>T)!=(decision[idx]>T)).sum())
    assert mismatch==0,(k,mismatch)
    return dict(n_timed=len(s),warmup=len(r)-len(s),mean_s=s.wall_s.mean(),p95_s=s.wall_s.quantile(.95),
                mean_thread_s=s.cpu_s.mean(),max_abs_error=np.max(np.abs(match-probe[idx])),decision_mismatches=mismatch)


def main():
    d,p,_,_=data()
    assert (d.width==512).all() and (d.height==512).all()
    assert (d.face_count==0).all() and d.label.sum()==289 and len(d)==500
    bank=grids(d)
    p['all9']=bank.max(axis=1).to_numpy()
    p['whole']=ps.read(ps.HERE/'medium/primary-scores.csv').set_index('example_id').loc[d.example_id,'whole'].to_numpy()
    y=d.label.to_numpy(bool)
    reference=ps.read(OUT/'selection-time.csv')
    reference=reference[reference.method=='current']
    previous=ps.read(OUT/'small-comparison.csv').set_index('policy')
    prior=ps.read(OUT/'small-predictions.csv')
    model=ab.Fusion()
    assert model.threshold==T
    out=d[['example_id','photo','label','source']].copy()
    rows=[]
    for k,n_views in MODES.items():
        probe=p[k]
        if k not in ('whole','all9'):
            assert (probe<=p['all9']+0.0003).all()
        ev=ab.evaluate(model,d.assign(probe=probe),'all','local',bounds=True)
        checks,calls=ab.exits(ev,T)
        assert checks['changed']==0
        score=ev[0]
        np.testing.assert_allclose(score,direct(d,probe),rtol=0,atol=1e-8)
        out[k+'_probe']=probe
        out[k+'_score']=score
        out[k+'_calls']=calls
        metrics=quality(y,score,T)
        if k in previous.index:
            for field in ('tp','fp','accuracy','recall','fpr'):
                assert abs(float(previous.loc[k,field])-metrics[field])<1e-8
        if k=='top3':np.testing.assert_allclose(score,prior.top3_score,rtol=0,atol=1e-8)
        times=timing(k,d,reference,probe,score,bank)
        rows.append(dict(policy=k,views=n_views,**times,**metrics))
    q=pd.DataFrame(rows)
    ci=pd.DataFrame([dict(policy=k,reference='all9',**m) for k in MODES if k!='all9'
                     for m in changes(d,out.all9_score.to_numpy(),out[k+'_score'].to_numpy())])
    print(q[['policy','tp','fp','recall','fpr','accuracy','mean_s','p95_s','decision_mismatches']].round(5).to_string(index=False))
    print(ci[ci.policy=='diverse'].round(4).to_string(index=False))
    q.to_csv(OUT/'grid-comparison.csv',index=False)
    ci.to_csv(OUT/'grid-intervals.csv',index=False)
    out.to_csv(OUT/'grid-predictions.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
