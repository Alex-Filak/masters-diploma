"""Paired frozen-cascade replay. Only medium no-face PROBE inputs may change."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import panels as ps
from analyze import ab, quality

OUT = ps.HERE / 'medium'
T = 0.3147090803648728

def changes(d, old, new, rnd=347, n=5000):
    # Paired cluster bootstrap. Real and edited variants of a photo move together.
    y = d.label.to_numpy(bool)
    g = pd.factorize(d.photo)[0]
    assert g.min() == 0
    m = g.max()+1
    vec = np.zeros((m,5),np.int32)
    delta = (new>T).astype(int)-(old>T).astype(int)
    np.add.at(vec,g,np.column_stack([y,~y,delta*y,delta*(~y),delta*(2*y.astype(int)-1)]))
    rng = np.random.default_rng(rnd)
    samples = np.vstack([vec[rng.integers(m,size=(min(100,n-i),m))].sum(1)
                         for i in range(0,n,100)])
    p,neg,dt,df,da=samples.T
    for metric,a,b in [('accuracy',da,p+neg),('recall',dt,p),('fpr',df,neg)]:
        use=b>0
        lo,hi=np.quantile(a[use]/b[use],[.025,.975])
        yield dict(metric=metric,lo=lo,hi=hi,n_clusters=m,replicates=int(use.sum()))

def replay(panel, model, prior, large):
    d=ps.archive(panel)
    ids=d[['example_id']]
    base=ids.merge(prior[prior.panel==panel],validate='one_to_one')
    assert len(base)==len(d) and np.array_equal(d.example_id,base.example_id)
    views=ids.merge(large[large.panel==panel],how='left',validate='one_to_one')
    med=ids.merge(ps.read(OUT/(panel+'-scores.csv')),how='left',validate='one_to_one')
    selected=((d.face_count==0) & (d[['width','height']].min(axis=1)>=336) &
              d[['width','height']].max(axis=1).between(337,671)).to_numpy()
    np.testing.assert_array_equal(selected,med.whole.notna())
    np.testing.assert_array_equal(selected,med.detail.notna())
    np.testing.assert_array_equal(d.eligible,views.whole.notna())
    assert not np.any(selected&d.eligible)
    big=d.eligible.to_numpy()
    local=d.family.eq('local-edit').to_numpy()
    d.loc[big,'probe']=np.maximum(views.whole[big],views.grid[big])
    candidates={'current':d.probe[selected].to_numpy(),
                'unified':np.maximum(med.whole[selected],med.detail[selected]).to_numpy()}
    if 'corner' in d.columns:
        # Diagnostic control, keep the same winning corner and replace only its opposite.
        first=np.array([getattr(r,r.corner) for r in d[selected].itertuples()])
        other=np.array([getattr(r,r.opposite) for r in d[selected].itertuples()])
        np.testing.assert_allclose(np.maximum(first,other),candidates['current'],atol=1.e-7)
        candidates['whole_corner']=np.maximum(med.whole[selected].to_numpy(),first)
    possible=2+d.face_count.gt(0).to_numpy(int)
    y=d.label.to_numpy(bool)
    out=d[['example_id','photo','family','source','label']].copy()
    out['panel']=panel
    out['medium']=selected
    for key,v in candidates.items():
        frame=d.copy()
        frame.loc[selected,'probe']=v
        value=ab.evaluate(model,frame,'all','local',bounds=True)
        checks,calls=ab.exits(value,T)
        assert checks['changed']==0
        if key=='current':
            np.testing.assert_allclose(value[0],base.grid,rtol=0,atol=1e-8)
            np.testing.assert_array_equal(calls,base.grid_calls)
        np.testing.assert_allclose(value[0][~selected],base.grid[~selected],rtol=0,atol=1e-8)
        out[key]=value[0]
        out[key+'_calls']=calls
        out[key+'_probe']=frame.probe
    groups={'all':np.ones(len(d),bool),'local':local,'medium':selected,'medium_local':selected&local,
            'generation':d.family.eq('generation').to_numpy(),'face':d.family.eq('face-swap').to_numpy()}
    for name,q in d.loc[selected].groupby('source'):
        groups['source/'+str(name)]=d.index.isin(q.index)
    results,ci=[],[]
    for name,q in groups.items():
        if not q.any():continue
        real=~y[q]
        old=out.current.to_numpy()[q]>T
        for key in candidates:
            z=out[key].to_numpy()[q]
            pred=z>T
            c=out[key+'_calls'].to_numpy()[q]
            results.append(dict(panel=panel,group=name,policy=key,**quality(y[q],z,T),
                gained=int((pred&~old&~real).sum()),lost=int((~pred&old&~real).sum()),
                new_fp=int((pred&~old&real).sum()),fixed_fp=int((~pred&old&real).sum()),
                early=(c<possible[q]).mean(),calls=int(c.sum()),possible=int(possible[q].sum()),
                saved=1-c.sum()/possible[q].sum()))
        if name in ('all','local','medium','medium_local') and (q&selected).any() and real.any() and (~real).any():
            for record in changes(d[q],out.current.to_numpy()[q],out.unified.to_numpy()[q]):
                ci.append(dict(panel=panel,group=name,**record))
    return out,results,ci

def main():
    panels=sys.argv[1:] or ps.NAMES
    model=ab.Fusion()
    assert model.threshold==T
    prior=ps.read(ps.HERE/'predictions.csv.gz')
    details=ps.read(ps.HERE/'details.csv.gz')
    allout,stats,ci=[],[],[]
    for panel in panels:
        o,res,ints=replay(panel,model,prior,details)
        allout.append(o)
        stats.extend(res)
        ci.extend(ints)
    table=pd.DataFrame(stats)
    prefix='' if len(panels)==len(ps.NAMES) else 'partial-'
    table.to_csv(OUT/(prefix+'quality.csv'),index=False)
    pd.DataFrame(ci).to_csv(OUT/(prefix+'intervals.csv'),index=False)
    pd.concat(allout).to_csv(OUT/(prefix+'predictions.csv.gz'),index=False,
                              compression=dict(method='gzip',mtime=0))
    print(table[(table.group=='all')|((table.panel=='primary')&table.group.isin(['local','medium_local']))][
        ['panel','group','policy','tp','fp','accuracy','recall','fpr','precision','matched_recall','early','calls']
        ].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
