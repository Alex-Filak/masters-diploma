"""Paired one-thread PROBE benchmark on the exact slide-17 panel. No interpolated costs."""
from pathlib import Path
import os,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
    os.environ[key]='1'

import time,csv
import panels as ps
from pair_prep import prepare
from selectors_full import normalize,tile,torch,np,Image
from ai_cascade.experts import probe_model
from ai_cascade.grid import GridSelector
from ai_cascade.geometry import grid_positions
from scripts.adaptive_image_router.router_data import load_view

OUT=ps.HERE/'pairs'
MODES={'whole':1,'top2':2,'diverse':2,'top3':3,'all9':9}

def inputs(im,k,selector):
    if k=='whole':
        return normalize(im.resize((336,336),Image.Resampling.BICUBIC)).unsqueeze(0)
    if k=='all9':
        return torch.stack([normalize(tile(im,xy)) for xy in grid_positions(im.size)])
    return prepare(selector,im,k)[1]

@torch.inference_mode()
def run():
    core=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selector=GridSelector()
    model=probe_model(Path('models/social-local-edit/published-detectors'))
    d=ps.paths('primary',medium=True)
    d=d[d.family=='local-edit'].set_index('example_id')
    sampled=ps.read(OUT/'selection-time.csv')
    sampled=sampled[sampled.method=='current']
    assert len(sampled)==sampled.example_id.nunique()==120
    assert sampled.stage.tolist()==['warmup']*20+['test']*100
    assert sampled[sampled.stage=='test'].label.sum()==50
    modes=sys.argv[1:] or list(MODES)
    assert len(set(modes))==len(modes) and set(modes)<=MODES.keys()
    handles={}
    done={}
    writers={}
    for k in modes:
        path=OUT/f'bench-{k}.csv'
        old=ps.read(path) if path.exists() else None
        done[k]=len(old) if old is not None else 0
        if old is not None:
            np.testing.assert_array_equal(old.example_id,sampled.example_id.iloc[:len(old)])
        f=handles[k]=path.open('a',newline='')
        w=writers[k]=csv.writer(f)
        if not done[k]:
            w.writerow(['example_id','label','stage','method','wall_s','cpu_s','core','n_views','score']+['v'+str(i) for i in range(MODES[k])])
            f.flush()
    print('Modes',modes,'core',core,'resume',done,flush=True)
    rng=np.random.default_rng(132577)
    start=time.monotonic()
    for j,row in enumerate(sampled.itertuples()):
        i=row.example_id
        im=None
        for k in rng.permutation(list(MODES)):
            if k not in modes or j<done[k]:continue
            if im is None:
                r=d.loc[i]
                im=load_view(r.path,r.view)
                assert im.size==(512,512) and r.label==row.label
            t,u=time.perf_counter(),time.thread_time()
            x=inputs(im,k,selector)
            scores=model(x)
            score=float(scores.max())
            cpu,wall=time.thread_time()-u,time.perf_counter()-t
            assert len(scores)==MODES[k] and os.sched_getaffinity(0)=={core}
            assert torch.get_num_threads()==1 and torch.isfinite(scores).all()
            writers[k].writerow([i,row.label,row.stage,k,wall,cpu,core,len(x),score,*scores.tolist()])
            handles[k].flush()
            if j<2 or (j+1)%10==0:print(j+1,k,round(wall,3),round(time.monotonic()-start,1),flush=True)
            del x,scores
    for f in handles.values():f.close()

if __name__=='__main__':run()
