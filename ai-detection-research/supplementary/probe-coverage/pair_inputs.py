"""Verifiable paired inputs. Only the small, face-free branch differs."""
import sys
import numpy as np
from itertools import combinations
import panels as ps
from pair_policy import plans

sys.path.insert(0,str(ps.PK/'src/ai_cascade'))
from geometry import grid_positions

OUT=ps.HERE/'pairs'
POLICIES=('current','unified','top2','spread','diverse','cover','extra')

def area(boxes):
    total=0
    for n in range(1,len(boxes)+1):
        for part in combinations(boxes,n):
            x,y=zip(*part)
            total+=(-1)**(n+1)*max(0,336-max(x)+min(x))*max(0,336-max(y)+min(y))
    return total

def inputs(k,only_extra=False):
    d=ps.archive(k)
    mask=((d.face_count==0) & (d[['width','height']].min(axis=1)>=336)
          & d[['width','height']].max(axis=1).between(337,671)).to_numpy()
    a=d[mask]
    rank=ps.read(OUT/(k+'-plans.csv')).set_index('example_id')
    first=ps.read(ps.HERE/'medium'/(k+'-scores.csv')).set_index('example_id')
    np.testing.assert_array_equal(a.example_id,rank.index)
    np.testing.assert_array_equal(a.example_id,first.index)
    methods=('current','unified','extra') if only_extra else POLICIES
    if not only_extra:
        views=ps.read(OUT/(k+'-views.csv')).set_index('example_id')
        np.testing.assert_array_equal(a.example_id,views.index)
    results,counts,coverage=({z:[] for z in methods} for _ in range(3))
    for r in a.itertuples():
        i=r.example_id
        xy=grid_positions((r.width,r.height))
        rr=rank.loc[i]
        choices=plans((r.width,r.height),xy,[rr['s'+str(j)] for j in range(len(xy))])
        assert all(rr[p]==' '.join(map(str,j)) for p,j in choices.items())
        t=first.loc[i]
        assert xy[choices['top2'][0]]==(t.x,t.y)
        for key in methods:
            if key=='unified':
                count=2
                cov=1.0
                score=max(t.whole,t.detail)
            else:
                ids=choices[key]
                count=len(ids)
                cov=area([xy[j] for j in ids])/(r.width*r.height)
                assert 0<cov<=1
                if set(ids)==set(choices['current']):
                    score=r.probe
                elif key=='extra':
                    score=max(r.probe,t.detail)
                else:
                    v=views.loc[i]
                    raw=[v['v'+str(j)] for j in ids]
                    assert np.isfinite(raw).all()
                    score=max(raw)
            results[key].append(score)
            coverage[key].append(cov)
            counts[key].append(count)
    return d,mask,{k:np.asarray(v) for k,v in results.items()},counts,coverage
