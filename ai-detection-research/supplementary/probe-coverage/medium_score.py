"""FP32 PROBE for the extended grid. Reuse matching published views only."""
from pathlib import Path
import time, os, sys
import pandas as pd
import numpy as np
from selectors_full import HERE, Image, normalize, torch, tile
import panels as ps
from ai_cascade.experts import probe_model
from ai_cascade.grid import GridSelector
from scripts.adaptive_image_router.router_data import load_view

OUT = HERE / 'medium'
OUT.mkdir(exist_ok=True)
ORDER = ('primary', 'external', 'new', 'unseen', 'balanced')
SIZES = dict(primary=575,external=268,new=102,unseen=97,balanced=296)

def data(k):
    d = ps.paths(k, medium=True)
    assert len(d)==SIZES[k]
    if k in ('primary','external','new'):
        v = ps.read(ps.P / 'orientation/coverage' / (k+'-views.csv')).set_index('idx')
        assert v.loc[d.example_id,'gate'].all()
        d['whole'] = v.loc[d.example_id,'whole'].to_numpy()
        d['center'] = v.loc[d.example_id,'center'].to_numpy()
        assert np.isfinite(d[['whole','center']]).all().all()
    return d

def cached(r,xy):
    if r.panel not in ('primary','external','new'):
        return None,None
    x,y=xy
    w,h=r.width-336,r.height-336
    if x in (0,w) and y in (0,h):
        return r.whole, getattr(r, ('b' if y else 't')+('r' if x else 'l'))
    if w==h==176 and xy==(88,88):
        return r.whole, r.center
    return r.whole, None

@torch.inference_mode()
def run():
    start=time.monotonic()
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    selector=GridSelector()
    orig=ps.read(HERE/'medium-input-time.csv').set_index('example_id')
    model=probe_model(Path('models/social-local-edit/published-detectors'))
    print('CPU',torch.get_num_threads(),flush=True)
    for k in sys.argv[1:] or ORDER:
        d=data(k)
        path=OUT/(k+'-scores.csv')
        if path.exists():
            rec=ps.read(path).to_dict('records')
        else:
            rec=[]
        assert [x['example_id'] for x in rec]==list(d.example_id[:len(rec)])
        pending=[]
        audits={'whole':0,'corner':0,'center':0}
        def dump():
            if pending:
                scores=model(torch.stack([x[-1] for x in pending])).flatten().numpy()
                assert np.isfinite(scores).all()
                for (idx,key,_),v in zip(pending,scores):
                    row=rec[idx]
                    old=row[key]
                    if old is not None:
                        row[key+'_error']=abs(old-float(v))
                        assert row[key+'_error']<0.0003,(k,row)
                    else:
                        row[key]=float(v)
                pending.clear()
            pd.DataFrame(rec).to_csv(path.with_suffix('.tmp'),index=False)
            path.with_suffix('.tmp').replace(path)
        for i,r in enumerate(d.itertuples()):
            if i<len(rec):
                continue
            im=load_view(r.path,r.view)
            assert im.size==(r.width,r.height)
            x,y=xy=selector.best_grid_position(im)
            if k=='primary':
                assert tuple(orig.loc[r.example_id,['grid_x','grid_y']])==xy
            whole,detail=cached(r,xy)
            row=dict(example_id=r.example_id,x=x,y=y,whole=whole,detail=detail,
                     reused_whole=whole is not None,reused_detail=detail is not None,
                     whole_error=np.nan,detail_error=np.nan)
            rec.append(row)
            for key,tag in [('whole','whole'),('detail','center' if xy==(88,88) else 'corner')]:
                if row[key] is not None:
                    if audits[tag]>=4:continue
                    audits[tag]+=1
                view=im.resize((336,336),Image.Resampling.BICUBIC) if key=='whole' else tile(im,xy)
                pending.append((i,key,normalize(view)))
            if len(pending)>=5 or i%100==99:
                dump()
            if i%100==99:
                print(k,i+1,round(time.monotonic()-start,1),flush=True)
        dump()
        tab=ps.read(path)
        assert len(tab)==len(d) and np.isfinite(tab[['whole','detail']]).all().all()
        print('complete',k,len(tab),tab[['whole_error','detail_error']].max().to_dict(),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    run()
