"""Reproduce the nine-row slide from numeric archives. No fitting or threshold changes."""
from itertools import combinations
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import panels as ps
from pair_inputs import inputs, OUT, grid_positions, POLICIES
from pair_policy import overlap
from medium_analyze import T, ab, quality
from medium_check import direct


def data():
    d,m,scores,counts,_=inputs('primary')
    local=d.loc[m,'family'].eq('local-edit').to_numpy()
    d=d[m].loc[lambda t:t.family=='local-edit'].copy().reset_index(drop=True)
    assert (len(d),int(d.label.sum()))==(500,289)
    scores={k:x[local] for k,x in scores.items()}
    counts={k:np.asarray(x)[local] for k,x in counts.items()}
    plans=ps.read(OUT/'primary-plans.csv').set_index('example_id')
    views=ps.read(OUT/'primary-views.csv').set_index('example_id')
    added=ps.read(OUT/'third-scores.csv')
    assert len(added)==173 and added.example_id.is_unique
    for a in added.itertuples():
        assert pd.isna(views.loc[a.example_id,f'v{a.crop}'])
        views.loc[a.example_id,f'v{a.crop}']=a.score
    ids=d[['example_id']].copy()
    center,top3=[],[]
    for r in d.itertuples():
        i=r.example_id
        xy=grid_positions((r.width,r.height))
        assert len(set(xy))==len(xy)==9
        rr=plans.loc[i]
        order=sorted(range(9),key=lambda j:-rr[f's{j}'])
        assert list(map(int,rr.top2.split()))==order[:2]
        diag={tuple(sorted(map(int,rr.cover.split()))), tuple(sorted(map(int,rr.current.split())))}
        assert diag.issubset({(0,8),(2,6)})
        min_area=min(overlap(a,b) for a,b in combinations(xy,2))
        assert {k for k in combinations(range(9),2) if overlap(xy[k[0]],xy[k[1]])==min_area}=={(0,8),(2,6)}
        best=next(j for j in order if j!=4)
        ids.loc[r.Index,'center_detail']=best
        ids.loc[r.Index,'third']=order[2]
        v=views.loc[i]
        center.append(max(v.v4,v[f'v{best}']))
        raw=[v[f'v{j}'] for j in order[:3]]
        assert np.isfinite(raw+[v.v4,v[f'v{best}']]).all()
        top3.append(max(raw))
    ids=ids.astype(int)
    scores.update(center=np.array(center),top3=np.array(top3))
    counts.update(center=np.full(len(d),2),top3=np.full(len(d),3))
    return d,scores,counts,ids


def main():
    d,probes,counts,ids=data()
    y=d.label.to_numpy(bool)
    old=ps.read(OUT/'predictions.csv.gz')
    old=old[(old.panel=='primary') & old.medium & (old.family=='local-edit')]
    np.testing.assert_array_equal(old.example_id,d.example_id)
    prep=ps.read(OUT/'selection-time.csv')
    pair=ps.read(OUT/'paired-time.csv')
    for frame in [prep,pair]:
        for k,r in frame.groupby('method'):
            assert r.example_id.is_unique
            for stage,n in [('warmup',20),('test',100)]:
                q=r[r.stage==stage]
                assert len(q)==n and q.label.sum()==n//2
                assert set(q.example_id)==set(frame.loc[(frame.stage==stage)&(frame.method=='current'),'example_id'])
    anchors=pair[pair.stage=='test'].groupby('method').wall_s.mean()
    assert abs(anchors.current-6.00804183)<1e-6 and abs(anchors.extra-9.31282464)<1e-6
    model=ab.Fusion()
    assert model.threshold==T
    table=[]
    for k,p in probes.items():
        frame=d.assign(probe=p)
        prediction=ab.evaluate(model,frame,'all','local',bounds=True)
        checks,calls=ab.exits(prediction,T)
        assert checks['changed']==0
        z=prediction[0]
        np.testing.assert_allclose(z,direct(d,p),rtol=0,atol=1e-8)
        if k in POLICIES:
            np.testing.assert_allclose(z,old[k],rtol=0,atol=1e-8)
            np.testing.assert_array_equal(calls,old[k+'_calls'])
        else:
            ids[k+'_probe']=p
            ids[k+'_score']=z
            ids[k+'_calls']=calls
        t=prep[(prep.method==k)&(prep.stage=='test')]
        np.testing.assert_array_equal(t.views,pd.Series(counts[k],index=d.example_id).loc[t.example_id])
        third=int((counts[k]==3).sum())
        # Estimate PROBE time by batch size, including prep already in the paired runs.
        cost=anchors.current+(anchors.extra-anchors.current)*(third/len(y))
        table.append(dict(policy=k,**quality(y,z,T),third=third,calls=int(calls.sum()),
                          prep_ms=t.wall_ms.mean(),prep_cpu_ms=t.cpu_ms.mean(),
                          estimated_probe_s=cost))
    stats=pd.DataFrame(table)
    print(stats[['policy','tp','fp','recall','fpr','accuracy','third','prep_ms','estimated_probe_s']].round(4).to_string(index=False))
    stats.to_csv(OUT/'small-comparison.csv',index=False)
    ids.to_csv(OUT/'small-predictions.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
