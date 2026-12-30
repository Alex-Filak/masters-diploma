"""Re-weight the same held-out cases. No new predictions. Balanced labels within task."""
import csv, gzip, math
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
def read(n):
    f=gzip.open if n.endswith('gz') else open
    with f(HERE/n,'rt') as s: return list(csv.DictReader(s))

def main():
    data=read('decisions.csv.gz')
    d=read('manifest.csv')
    assert all(int(x['example_id'])==int(y['example_id']) and x['photo']==y['photo'] for x,y in zip(d,data,strict=True))
    y=np.array([int(x['label']) for x in d],bool)
    family=np.array([x['family'] for x in d])
    assert np.array_equal(family[::2],family[1::2])
    assert np.all(y[1::2]) and not y[::2].any()
    # Row 0 is the point estimate, rows 1..2000 are within-task resamples of pairs.
    rng=np.random.default_rng(20261223)
    n=2000
    count=np.zeros((n+1,len(d)//2),np.int16)
    count[0]=1
    for task in sorted(set(family)):
        ids=np.where(family[::2]==task)[0]
        assert len(ids)==150
        for i in range(1,n+1): np.add.at(count[i],rng.choice(ids,len(ids),replace=True),1)
    cuts={r['model']:float(r['fixed_cut']) for r in read('comparison.csv')}
    outputs=[]
    for a,b in [(0,1),(1,20),(1,10),(1,5),(1,3)]:
        # Integer weights avoid rounding errors in the 5% budget.
        w=count*np.where(family[::2]=='face-swap',2*a,b-a)[None,:]
        total=w.sum(1)
        assert np.all(total==300*b)
        scores={}
        for k in ('full','omniaid-dino-v2','venus','omniaid-clip-v2','swinv2','scores'):
            v=np.array([float(x[k]) for x in data])
            fixed=v>cuts[k]
            recall=w@fixed[y]/total
            fpr=w@fixed[~y]/total
            acc=(recall+1-fpr)/2
            idx=np.argsort(-v[~y],kind='stable')
            high=(np.cumsum(w[:,idx],axis=1)>(total//20)[:,None]).argmax(axis=1)
            t=v[~y][idx][high]
            matched=(w*(v[y][None,:]>t[:,None])).sum(1)/total
            actual=(w*(v[~y][None,:]>t[:,None])).sum(1)/total
            assert np.max(actual)<=.05
            scores[k]=(acc,matched)
            r=dict(swap_weight=a/b,model=k,accuracy=acc[0],recall=recall[0],fpr=fpr[0],
                   matched_recall=matched[0],matched_fpr=actual[0])
            for name,q,p in zip(('accuracy','matched_recall'),scores['full'],scores[k]):
                delta=q-p
                lo,hi=np.quantile(delta[1:],[.025,.975])
                r.update({name+'_full_minus_model':delta[0],name+'_lo':lo,name+'_hi':hi})
            outputs.append(r)
            if k=='omniaid-dino-v2': print(a/b,round(r['accuracy_full_minus_model'],4),round(r['matched_recall_full_minus_model'],4))
    with (HERE/'mixture.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=outputs[0])
        writer.writeheader()
        writer.writerows(outputs)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
