"""Paired external evaluation. Reproduces all tables from the numerical archive."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'transfer-peers'))
from compare import ab,quality,PEERS

def bootstrap(d,group,scores,cuts,n=2000):
    # Entire clusters move together. Family-stratified sampling with shared draws.
    y=d.label.to_numpy(bool)
    code,_=pd.factorize(group)
    family=d.family.to_numpy()
    strata=[np.unique(code[family==k]) for k in sorted(set(family))]
    assert sum(map(len,strata))==len(set(code))
    rng=np.random.default_rng(20261223)
    count=np.zeros((n,len(set(code))),np.int16)
    for ids in strata:
        for i in range(n):
            np.add.at(count[i],rng.choice(ids,len(ids),replace=True),1)
    w=count[:,code]
    a=w.sum(axis=1)
    pos=w[:,y].sum(axis=1)
    neg=a-pos
    assert min(pos)>0 and min(neg)>0
    metrics={}
    for k,s in scores.items():
        good=(s>cuts[k])==y
        acc=w[:,good].sum(axis=1)/a
        j=np.argsort(-s[~y],kind="stable")
        # Score of the first negative beyond the 5% budget. Strict > handles ties.
        sz=np.cumsum(w[:,~y][:,j],axis=1,dtype=np.int32)
        cut=s[~y][j][(sz>(neg//20)[:,None]).argmax(axis=1)]
        matched=(w[:,y]*(s[y][None,:]>cut[:,None])).sum(axis=1)/pos
        metrics[k]={"accuracy":acc,"matched_recall":matched}
    point={k:quality(y,s,cuts[k]) for k,s in scores.items()}
    for k in ["full"]:
        for peer in [p for p in [*PEERS,"swinv2","scores"] if p in scores]:
            for name in metrics[k]:
                delta=metrics[k][name]-metrics[peer][name]
                lo,hi=np.quantile(delta,[.025,.975])
                yield dict(model=k,peer=peer,metric=name,delta=point[k][name]-point[peer][name],
                           lo=lo,hi=hi,clusters=len(set(code)),n_resamples=n)


def verify():
    spec=json.loads((HERE/'seal.json').read_text())
    for name,digest in {**spec['files'],'manifest.csv':spec['manifest_sha256']}.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    d=pd.read_csv(HERE/'manifest.csv')
    assert len(d)==spec['n']==900 and d.sha256.is_unique and d.pixel.is_unique
    assert d.groupby(['family','label']).size().tolist()==[150]*6
    groups=d.groupby('photo')
    assert groups.size().eq(2).all() and groups.label.sum().eq(1).all()
    assert groups[['width','height','family','method','base']].nunique().eq(1).all().all()
    return d

def load(d,name):
    x=pd.read_csv(HERE/(name+'.csv.gz'),float_precision='round_trip')
    assert x.example_id.equals(d.example_id) and x.sha256.equals(d.sha256)
    x=x.drop(columns=['example_id','sha256'])
    assert np.isfinite(x.to_numpy()).all()
    return x

def saved_controls(d):
    # Reconstruct the previously published score-only ablation from OLD train data.
    # No new examples are used for fitting, calibration, or model selection.
    m=ab.refit(ab.fit.splits()['fit'],'none')
    return ab.evaluate(m,d,'none','global')

def main():
    d=verify()
    d=pd.concat([d,load(d,'cascade')],axis=1)
    y=d.label.to_numpy(bool)
    cuts=pd.read_csv(HERE.parent/'transfer-peers/comparison.csv',float_precision='round_trip').query("panel=='validation'").set_index('model').fixed_cut.to_dict()
    m=ab.Fusion()
    assert cuts['full']==m.threshold
    result=ab.evaluate(m,d,'all','local',bounds=True)
    stats,used=ab.exits(result,m.threshold)
    scores={'full':result[0], 'swinv2':d.swinv2.to_numpy(), 'scores':saved_controls(d)}
    for peer in PEERS:
        scores[peer]=load(d,peer).score.to_numpy()
    full=result[0]
    eligible=2+result[3].astype(int)
    out=pd.DataFrame({'example_id':d.example_id,'photo':d.photo,'label':d.label,
                      'eligible':eligible,'used':used,**scores})
    out.to_csv(HERE/'decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    groups={'all':np.arange(len(d)),**d.groupby('family').indices,
            'without_face_swap':np.flatnonzero(d.family!='face-swap'),**d.groupby('method').indices}
    summary,detail,compute,pairs=[],[],[],[]
    for name,ids in groups.items():
        test=y[ids]
        calls,_=ab.exits((full[ids],tuple(v[ids] for v in result[1]),tuple(v[ids] for v in result[2]),result[3][ids]),m.threshold)
        assert calls['calls']==used[ids].sum()
        compute.append(dict(subset=name,n=len(ids),**calls))
        for key,s in scores.items():
            shared=ab.cutoff(s[~y])
            z=s[ids]
            quality_row=quality(test,z,cuts[key])
            row=dict(subset=name,model=key,**quality_row,recall_at_shared_r5=(z[test]>shared).mean(),
                     fpr_at_shared_r5=(z[~test]>shared).mean(),detected_at_shared_r5=(z[test]>shared).sum(),
                     false_at_shared_r5=(z[~test]>shared).sum())
            if name=='all':
                summary.append(row)
            else:
                detail.append(row)
            if name in ('face-swap','local-edit','Insertion','Removal','Replacement'):
                f=pd.DataFrame({'pair':d.photo.to_numpy()[ids],'label':test.astype(int),'value':z}).pivot(index='pair',columns='label',values='value')
                pairs.append(dict(subset=name,model=key,pairs=len(f),higher=int((f[1]>f[0]).sum()),
                       tied=int((f[1]==f[0]).sum()),both_correct=int(((f[1]>cuts[key])&(f[0]<=cuts[key])).sum())))
    df=pd.DataFrame(summary)
    interval=pd.DataFrame(bootstrap(d,d.photo,scores,cuts))
    for fn,data in [('comparison',df),('by-task',detail),('calls',compute),('pairs',pairs),('paired-differences',interval)]:
        pd.DataFrame(data).to_csv(HERE/(fn+'.csv'),index=False)
    print(df[['model','tp','fp','accuracy','recall','fpr','precision','matched_recall','matched_fpr','auroc']].round(4).to_string(index=False))
    print(stats)
    print(interval[['peer','metric','delta','lo','hi']].round(4).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
