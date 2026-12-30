"""Only score native PROBE views missing from earlier paired runs."""
from pathlib import Path
import sys
import time,os
import numpy as np
import pandas as pd

from pair_choose import OUT,ORDER
from selectors_full import HERE, normalize, torch, tile
import panels as ps
from ai_cascade.geometry import grid_positions
from ai_cascade.experts import probe_model
from scripts.adaptive_image_router.router_data import load_view
from pair_policy import plans

def source_data(k):
    d=ps.paths(k,medium=True)
    med=ps.read(HERE/'medium'/(k+'-scores.csv')).set_index('example_id')
    cached=ps.read(OUT/(k+'-plans.csv')).set_index('example_id')
    np.testing.assert_array_equal(d.example_id,med.index)
    np.testing.assert_array_equal(d.example_id,cached.index)
    if k in ('primary','external','new'):
        center=ps.read(ps.P/'orientation/coverage'/(k+'-views.csv')).set_index('idx')
    for r in d.itertuples():
        i=r.example_id
        xy=grid_positions((r.width,r.height))
        ranking=cached.loc[i]
        pair=plans((r.width,r.height),xy,[ranking['s'+str(j)] for j in range(len(xy))])
        assert all(' '.join(map(str,v))==ranking[s] for s,v in pair.items())
        current=pair['current']
        best=pair['top2'][0]
        assert xy[best]==(med.loc[i,'x'],med.loc[i,'y'])
        scores={best:med.loc[i,'detail']}
        if k in ('primary','external','new'):
            w,h=r.width-336,r.height-336
            for z,c in [((0,0),'tl'),((w,h),'br'),((w,0),'tr'),((0,h),'bl')]:
                scores[xy.index(z)]=getattr(r,c)
            if w==h==176:
                scores[xy.index((88,88))]=center.loc[i,'center']
            assert abs(max(scores[z] for z in current)-r.probe)<1e-6
        # Identical unordered inputs have the same maximum. If the grid winner is a
        # corner, the optional extra variant is also identical to current.
        assert (best not in current) or (len(pair['extra'])==2)
        need=set()
        for key,z in pair.items():
            if key=='extra' or set(z)==set(current):continue
            need.update(z)
        missing=sorted(need-set(scores))
        yield r,pair,xy,scores,missing

@torch.inference_mode()
def run():
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    model=probe_model(Path('models/social-local-edit/published-detectors'))
    for k in sys.argv[1:] or ORDER:
        rows=list(source_data(k))
        path=OUT/(k+'-views.csv')
        output=ps.read(path).to_dict('records') if path.exists() else []
        assert [x['example_id'] for x in output]==[r.example_id for r,*_ in rows[:len(output)]]
        pending=[]
        print(k,'missing',sum(len(row[-1]) for row in rows),'resume',len(output),flush=True)
        def dump():
            if pending:
                pred=model(torch.stack([x[-1] for x in pending])).flatten().numpy()
                assert np.isfinite(pred).all()
                for (idx,j,_),p in zip(pending,pred):
                    output[idx]['v'+str(j)]=float(p)
                pending.clear()
            pd.DataFrame(output).to_csv(path.with_suffix('.tmp'),index=False)
            path.with_suffix('.tmp').replace(path)
        for idx,(r,pair,xy,scores,missing) in enumerate(rows):
            if idx<len(output): continue
            rec=dict(example_id=r.example_id,n_new=len(missing))
            rec.update({'v'+str(j):v for j,v in scores.items()})
            output.append(rec)
            if missing:
                im=load_view(r.path,r.view)
                assert im.size==(r.width,r.height)
                for j in missing:
                    pending.append((idx,j,normalize(tile(im,xy[j]))))
            if len(pending)>=6 or idx%100==99:
                dump()
            if idx%100==99: print(k,idx+1,round(time.monotonic()-start,1),flush=True)
        dump()
        print('complete',k,len(output),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':run()
