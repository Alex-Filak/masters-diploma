"""Paired CPU timing on images where the optional extra native crop is distinct."""
from pathlib import Path
import time, csv
import numpy as np
from pair_choose import OUT, rank
from pair_policy import plans
import panels as ps
from selectors_full import normalize, torch, tile
from ai_cascade.experts import probe_batch, probe_model
from ai_cascade.grid import GridSelector
from scripts.adaptive_image_router.router_data import load_view

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=probe_model(Path('models/social-local-edit/published-detectors'))
    selector=GridSelector()
    d=ps.paths('primary',medium=True).merge(ps.read(OUT/'primary-plans.csv'),on='example_id',validate='one_to_one')
    d=d[d.extra.str.split().str.len()==3]
    assert len(d)==272
    rng=np.random.default_rng(6254)
    indices=np.stack([rng.choice(d.index[d.label==k],60,replace=False) for k in (0,1)],axis=1).ravel()
    assert len(set(indices))==120
    path=OUT/'paired-time.csv'
    with path.open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['example_id','label','stage','method','wall_s','cpu_s','probability'])
        for j,i in enumerate(indices):
            r=d.loc[i]
            im=load_view(r.path,r.view)
            for k in rng.permutation(['current','extra']):
                t,u=time.perf_counter(),time.thread_time()
                if k=='current':
                    inputs=probe_batch(im,False,selector)
                else:
                    xy,s=rank(selector.model,im)
                    choice=plans(im.size,xy,s)['extra']
                    inputs=torch.stack([normalize(tile(im,xy[g])) for g in choice])
                score=float(model(inputs).max())
                cpu,wall=time.thread_time()-u,time.perf_counter()-t
                assert len(inputs)==(2 if k=='current' else 3)
                if k=="current" and abs(score-r.probe)>0.0003: print("check",r.example_id,score,r.probe,flush=True)
                writer.writerow([r.example_id,r.label,'warmup' if j<20 else 'test',k,wall,cpu,score])
                stream.flush()
            if (j+1)%10==0:print(j+1,'of',len(indices),flush=True)

if __name__=='__main__':run()
