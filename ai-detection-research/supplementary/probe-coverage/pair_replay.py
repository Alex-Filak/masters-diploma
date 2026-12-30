"""Compare policies with unchanged expert order, fusion, normalization and thresholds."""
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import panels as ps
from medium_analyze import T, changes, ab, quality
from pair_inputs import inputs, OUT

def replay(panel,model,previous):
    d,mask,probes,counts,coverage=inputs(panel)
    old=previous[previous.panel==panel].reset_index(drop=True)
    np.testing.assert_array_equal(d.example_id,old.example_id)
    np.testing.assert_array_equal(mask,old.medium)
    y=d.label.to_numpy(bool)
    local=d.family.eq('local-edit').to_numpy()
    possible=2+d.face_count.gt(0).to_numpy(int)
    out=d[['example_id','photo','family','source','label']].copy()
    out['panel']=panel
    out['medium']=mask
    d['probe']=old.current_probe.to_numpy()
    out['n_views']=1+((mask|d.eligible.to_numpy()).astype(int))
    stats,interval=[],[]
    groups={'all':np.ones(len(d),bool),'local':local,'medium':mask,'medium_local':mask&local,
            'generation':d.family.eq('generation').to_numpy(),'face':d.family.eq('face-swap').to_numpy()}
    for name,q in d.loc[mask].groupby('source'):
        groups['source/'+str(name)]=d.index.isin(q.index)
    for k,values in probes.items():
        frame=d.copy()
        frame.loc[mask,'probe']=values
        pred=ab.evaluate(model,frame,'all','local',bounds=True)
        checks,calls=ab.exits(pred,T)
        assert checks['changed']==0
        z=pred[0]
        if k in ('current','unified'):
            np.testing.assert_allclose(z,old[k],atol=1.e-8,rtol=0.)
            np.testing.assert_array_equal(calls,old[k+'_calls'])
        np.testing.assert_allclose(z[~mask],old.current[~mask],atol=1.e-8,rtol=0.)
        np.testing.assert_array_equal(calls[~mask],old.current_calls[~mask])
        out[k]=z
        out[k+'_calls']=calls
        out[k+'_probe']=frame.probe
        extra=np.zeros(len(d),int)
        extra[mask]=np.asarray(counts[k])-2
        if k=='extra':out['third_view']=extra
        for group,q in groups.items():
            if not q.any():continue
            base=out.current.to_numpy()[q]>T
            active=z[q]>T
            yy=y[q]
            metrics=quality(yy,z[q],T)
            stats.append(dict(panel=panel,group=group,policy=k,**metrics,
                gained=int((active&~base&yy).sum()),lost=int((~active&base&yy).sum()),
                new_fp=int((active&~base&~yy).sum()),fixed_fp=int((~active&base&~yy).sum()),
                early=(calls[q]<possible[q]).mean(),calls=int(calls[q].sum()),
                third=int(extra[q].sum()),possible=int(possible[q].sum()),
                native_coverage=np.mean(np.array(coverage[k])[q[mask]]) if k!='unified' and (q&mask).any() else np.nan))
            if k!='current' and group in ('all','local','medium','medium_local') and (q&mask).any() and yy.any() and (~yy).any():
                for v in changes(d[q],out.current.to_numpy()[q],z[q]):
                    interval.append(dict(panel=panel,group=group,policy=k,**v))
    return out,stats,interval

def main():
    panels=sys.argv[1:] or ps.NAMES
    model=ab.Fusion()
    assert model.threshold==T
    previous=ps.read(ps.HERE/'medium/predictions.csv.gz')
    allout,stats,ci=[],[],[]
    for name in panels:
        o,res,ints=replay(name,model,previous)
        allout.append(o)
        stats.extend(res)
        ci.extend(ints)
    table=pd.DataFrame(stats)
    prefix='' if len(panels)==len(ps.NAMES) else 'partial-'
    table.to_csv(OUT/(prefix+'quality.csv'),index=False)
    pd.DataFrame(ci).to_csv(OUT/(prefix+'intervals.csv'),index=False)
    pd.concat(allout).to_csv(OUT/(prefix+'predictions.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    print(table[table.group.isin(['all','medium_local'])][
        ['panel','group','policy','tp','fp','accuracy','recall','fpr','precision','matched_recall','early','calls','third']
        ].round(5).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
