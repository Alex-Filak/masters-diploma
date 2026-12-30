"""Paired analyses from the score files. No images, models on GPU or fitting needed."""
from panels import *
import sys
sys.path.insert(0,str(HERE.parent/'cascade-inputs'))
import run as ab
from threadpoolctl import threadpool_limits

K=('corner','grid','heat')
REPS=2000

def bootstrap(d,scores,t,point):
    # Draw photo clusters with replacement. All policies see identical draws.
    y=d.label.to_numpy(bool)
    ids=np.asarray(pd.factorize(d.photo)[0],dtype=int)
    assert min(ids)>=0
    m=max(ids)+1
    rng=np.random.default_rng(2160)
    metrics={k:[] for k in K}
    for l in range(0,REPS,200):
        b=min(200,REPS-l)
        samples=rng.integers(m,size=(b,m))
        counts=np.zeros((b,m),np.int16)
        np.add.at(counts,(np.arange(b)[:,None],samples),1)
        w=counts[:,ids]
        total=w.sum(1)
        pos=w[:,y].sum(1)
        neg=total-pos
        ok=(pos>0)&(neg>0)
        if not ok.any():continue
        pos=pos[ok];neg=neg[ok];total=total[ok];w=w[ok]
        for k in K:
            s=scores[k]
            flagged=s>t
            tp=w[:,y&flagged].sum(1);fp=w[:,~y&flagged].sum(1)
            real=s[~y]
            order=np.argsort(-real,kind='stable')
            cnt=np.cumsum(w[:,~y][:,order],axis=1,dtype=np.int32)
            cut=real[order][(cnt>(neg//20)[:,None]).argmax(axis=1)]
            matched=(w[:,y]*(s[y][None,:]>cut[:,None])).sum(1)/pos
            metrics[k].append(np.column_stack([(tp+neg-fp)/total,tp/pos,fp/neg,matched]))
    base=np.concatenate(metrics['corner'])
    for k in K[1:]:
        delta=np.concatenate(metrics[k])-base
        for j,name in enumerate(('accuracy','recall','fpr','matched_recall')):
            lo,hi=np.quantile(delta[:,j],[.025,.975])
            yield dict(policy=k,metric=name,delta=point[k][name]-point['corner'][name],lo=lo,hi=hi,
                       groups=m,samples=len(delta))

def quality(y,s,t):
    g=s>t
    if y.all() or not y.any():
        return dict(n=len(y),positive=int(y.sum()),tp=int((g&y).sum()),fp=int((g&~y).sum()),
            recall=g[y].mean() if y.any() else np.nan,fpr=g[~y].mean() if (~y).any() else np.nan)
    return dict(n=len(y),positive=int(y.sum()),tp=int((g&y).sum()),fp=int((g&~y).sum()),
                **ab.quality(y,s,t))

def main():
    det=read(HERE/'details.csv.gz')
    choices=read(HERE/'choices.csv.gz')
    model=ab.Fusion()
    t=model.threshold
    assert t==0.3147090803648728
    stats=[];interval=[];parity=[];raw=[];individual=[];breakdown=[]
    assert len(det)==len(choices)==sum(n[1] for n in N.values())
    for name in NAMES:
        d=archive(name)
        eligible=d.eligible.to_numpy(bool)
        dd=d[['example_id']].merge(det[det.panel==name],on='example_id',how='left',validate='one_to_one')
        np.testing.assert_array_equal(dd.whole.notna(),eligible)
        assert np.isfinite(dd.loc[eligible,['whole',*K]].to_numpy()).all()
        scores={};exits={};probs={}
        y=d.label.to_numpy(bool)
        for k in ('archived',*K):
            x=d.copy()
            if k!='archived':
                x.loc[eligible,'probe']=np.maximum(dd.loc[eligible,'whole'],dd.loc[eligible,k])
            replay=ab.evaluate(model,x,'all','local',bounds=True)
            probs[k]=x.probe.to_numpy()
            scores[k]=replay[0]
            c,used=ab.exits(replay,t)
            exits[k]=used
            if k=='archived' and 'expected_score' in d:
                np.testing.assert_allclose(scores[k],d.expected_score,atol=1.e-8,rtol=0.)
            assert c['changed']==0
            assert np.array_equal(scores[k][~eligible],scores['archived'][~eligible])
        if name=='primary':
            ref=quality(y,scores['archived'],t)
            assert ref['tp']==1495 and ref['fp']==100
        dif=np.abs(probs['corner'][eligible]-probs['archived'][eligible])
        parity.append(dict(panel=name,n=len(d),eligible=eligible.sum(),max_delta=dif.max(),
                      mean_delta=dif.mean(),above_1e_4=(dif>1e-4).sum(),
                      decision_differences=((scores['corner']>t)!=(scores['archived']>t)).sum()))
        individual.append(pd.DataFrame(dict(panel=name,example_id=d.example_id,photo=d.photo,label=y,eligible=eligible,
                                    **scores,**{k+'_calls':v for k,v in exits.items()})))
        local=d.family.eq('local-edit').to_numpy()
        total=2+d.face_count.gt(0).to_numpy(int)
        groups={'all':np.ones(len(d),bool),'local':local,'generation':d.family.eq('generation').to_numpy(),
                'face':d.family.eq('face-swap').to_numpy(),'eligible':eligible,
                'local_eligible':local&eligible,'generation_eligible':d.family.eq('generation').to_numpy()&eligible}
        for label,idx in groups.items():
            if not idx.any():continue
            base=scores['corner'][idx]>t
            yy=y[idx];q={}
            for k,sc in scores.items():
                pred=sc[idx]>t
                m=quality(yy,sc[idx],t)
                q[k]=m
                stats.append(dict(panel=name,subset=label,policy=k,**m,
                        gained=int((pred&~base&yy).sum()),lost=int((~pred&base&yy).sum()),
                        new_fp=int((pred&~base&~yy).sum()),fixed_fp=int((~pred&base&~yy).sum()),
                        calls=int(exits[k][idx].sum()),possible=int(total[idx].sum()),
                        saved=1-exits[k][idx].sum()/total[idx].sum(),early=(exits[k][idx]<total[idx]).mean(),
                        exit_mismatch=0))
                if (yy.any() and (~yy).any()):
                    a=probs[k][idx]
                    cut=ab.cutoff(a[~yy])
                    raw.append(dict(panel=name,subset=label,policy=k,**quality(yy,a,cut)))
            if label in ('all','local','local_eligible','generation') and yy.any() and (~yy).any() and (eligible&idx).any():
                for v in bootstrap(d[idx],{k:scores[k][idx] for k in K},t,q):
                    interval.append(dict(panel=name,subset=label,**v))
        for src,ids in d[eligible].groupby('source').indices.items():
            index=np.where(eligible)[0][ids]
            for k in K:
                breakdown.append(dict(panel=name,source=src,policy=k,**quality(y[index],scores[k][index],t)))
        print('analyzed',name,parity[-1],flush=True)
    table=pd.DataFrame(stats)
    for fn,vals in [('quality',stats),('probe_only',raw),('intervals',interval),('parity',parity),('by_source',breakdown)]:
        pd.DataFrame(vals).to_csv(HERE/(fn+'.csv'),index=False)
    pd.concat(individual,ignore_index=True).to_csv(HERE/'predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(table[(table.subset=='all')|((table.panel=='primary')&table.subset.isin(['local','local_eligible']))][
        ['panel','subset','policy','tp','fp','accuracy','recall','fpr','matched_recall','early','saved']].round(5).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
