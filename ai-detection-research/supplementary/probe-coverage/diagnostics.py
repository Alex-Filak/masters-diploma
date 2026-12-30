"""Paired crop geometry, annotated-mask coverage, selector-only latency."""
from panels import *
import json

def ci(v):
    rng=np.random.default_rng(1327)
    a=np.asarray(v,float)
    return np.percentile(a[rng.integers(len(a),size=(3000,len(a)))].mean(axis=1),[2.5,97.5])

def main():
    choices=read(HERE/'choices.csv.gz')
    out=[]; masks=[]
    for panel in NAMES:
        d=archive(panel)
        sub=d[d.eligible].merge(choices[choices.panel==panel],on='example_id',validate='one_to_one')
        assert len(sub)==d.eligible.sum()
        for section,f in [('eligible',sub),('edited',sub.loc[(sub.family=='local-edit')&(sub.label==1)]),('mask',sub[sub.corner_coverage.notna()])]:
            if not len(f): continue
            for k in ['corner','grid','heat']:
                a=f[f.warmup==0]
                ms=a[k+'_ms']
                cpu=a[k+'_cpu_ms']
                delta=cpu-a.corner_cpu_ms
                rec=dict(panel=panel,subset=section,policy=k,n=len(f),
                         center=f[k+'_center'].mean(),corner=f[k+'_corner'].mean(),
                         exactly_same=((f[k+'_x']==f.corner_x)&(f[k+'_y']==f.corner_y)).mean(),
                         n_timed=len(a),cpu_mean_ms=cpu.mean(),cpu_p95_ms=cpu.quantile(.95),
                         wall_mean_ms=ms.mean(),wall_p95_ms=ms.quantile(.95),
                         cpu_delta_ms=delta.mean(),weighted_extra_ms=delta.mean()*len(f)/len(d))
                out.append(rec)
                if section=='mask':
                    q=f[k+'_coverage'].to_numpy()
                    miss=q==0
                    baseline=f.corner_coverage.to_numpy()
                    lo,hi=ci(q-baseline)
                    masks.append(dict(policy=k,images=len(q),missed=miss.sum(),rescued=((~miss)&(baseline==0)).sum(),
                                      new_misses=(miss&(baseline>0)).sum(),mean_coverage=q.mean(),
                                      better=(q>baseline).sum(),worse=(q<baseline).sum(),
                                      delta=(q-baseline).mean(),lo=lo,hi=hi))
    table=pd.DataFrame(out)
    table.to_csv(HERE/'selectors.csv',index=False)
    m=pd.DataFrame(masks)
    m.to_csv(HERE/'masks.csv',index=False)
    print(m.round(4).to_string(index=False))
    print(table.query("panel=='primary'").round(3).to_string(index=False))
if __name__=='__main__':main()
