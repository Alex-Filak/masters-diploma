"""Independent check of the no-face fusion path for changed examples, without sklearn."""
import json
import sys
import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree
import panels as ps

RES = ps.PK/'src/ai_cascade/resources'
OUT = ps.HERE/'medium'
CONFIG = json.loads((RES/'model.json').read_text())
T = CONFIG['threshold']

def logits(p):
    p=np.asarray(p).clip(1e-6,1-1e-6)
    return np.log(p/(1-p))

def direct(d,probe):
    """Traverse each tree to a single leaf using all available expert outputs."""
    assert (d.face_count==0).all()
    ctx=d[['face_count','contrast','sat','texture','edge','residual','grid']].to_numpy(float)
    head=CONFIG['heads']['5']
    s=logits(d.swinv2).clip(-12,12)
    p=logits(probe).clip(-12,12)
    x=np.column_stack([ctx,s,s.clip(min=0),p,p.clip(min=0)])
    lr=expit(head['intercept']+((x-head['mean'])/head['scale'])@np.asarray(head['coefficients']))
    def boosted(row):
        score=head['base']
        for tree in head['trees']:
            f,t,left,right,value=tree[0]
            while f>=0:
                f,t,left,right,value=tree[left if row[f]<=t else right]
            score+=value
        return expit(score)
    raw=(lr+np.array([boosted(row) for row in x]))/2
    with np.load(RES/'reference.npz',allow_pickle=False) as ref:
        query=((ctx-ref['center'])/ref['scale']).clip(-5,5)
        ids=cKDTree(ref['neighbors']).query(query,k=96)[1]
        def norm(v,k):
            q=.7*np.quantile(ref['logits'+k][ids],[.5,.95],axis=1)+.3*ref['quantiles'+k][:,None]
            return (logits(v)-q[1])/np.maximum(q[1]-q[0],.45)
        anchor=norm(probe,'2')
        merged=norm(raw,'3')
        return np.maximum(anchor-CONFIG['down'],np.minimum(merged,anchor+CONFIG['up']))

def stats(y,z):
    positive=z>T
    tp=sum(y&positive)
    fp=sum(~y&positive)
    boundary=np.sort(z[~y])[::-1][(~y).sum()//20]
    return (int(tp),int(fp),*((round(100*x,3)) for x in
            ((y==positive).mean(),positive[y].mean(),positive[~y].mean(),
             tp/max(tp+fp,1),(z[y]>boundary).mean())))

def run(name,old,final):
    d=ps.archive(name)
    v=ps.read(OUT/(name+'-scores.csv'))
    medium=(d.face_count==0)&(d[['width','height']].min(axis=1)>=336)&d[['width','height']].max(axis=1).between(337,671)
    a=d[medium]
    assert len(v)==len(a)
    np.testing.assert_array_equal(a.example_id,v.example_id)
    b=old[old.panel==name]
    np.testing.assert_array_equal(b.example_id,d.example_id)
    np.testing.assert_array_equal(b.label,d.label)
    original=b.grid.to_numpy()
    np.testing.assert_allclose(direct(a,a.probe),original[medium],rtol=0,atol=1.e-8)
    new=original.copy()
    new[medium]=direct(a,np.maximum(v.whole,v.detail))
    y=d.label.to_numpy(bool)
    if final is not None:
        stored=final[final.panel==name]
        np.testing.assert_array_equal(stored.example_id,d.example_id)
        np.testing.assert_allclose(new,stored.unified,atol=1e-8,rtol=0.)
    print(name,len(d),len(v))
    for k,index in [('all',np.ones(len(d),bool)),('local',d.family.eq('local-edit').to_numpy()),
                    ('medium',medium.to_numpy()),('medium_local',(medium&d.family.eq('local-edit')).to_numpy())]:
        if not index.any() or y[index].all() or not y[index].any():continue
        print(k,stats(y[index],original[index]),stats(y[index],new[index]))

if __name__=='__main__':
    old=ps.read(ps.HERE/'predictions.csv.gz')
    final=OUT/'predictions.csv.gz'
    print('TP FP Accuracy Recall FPR Precision Recall_at_5pct')
    for k in sys.argv[1:] or ps.NAMES:
        run(k,old,ps.read(final) if final.exists() else None)
