"""Single-thread input preparation timing for nine choices on the same 120 images."""
import csv, time
import panels as ps
from selectors_full import normalize, tile, torch, np, Image
from ai_cascade.grid import GridSelector
from ai_cascade.geometry import grid_positions, diverse_windows, context_windows
from ai_cascade.selector import extract
from pair_policy import overlap
from scripts.adaptive_image_router.router_data import load_view

OUT=ps.HERE/'pairs'
METHODS=('current','cover','top2','unified','center','spread','diverse','extra','top3')

def prepare(model,im,k):
    w,h=im.size
    if k in ('current','cover'):
        corners=[(0,0),(w-336,h-336),(w-336,0),(0,h-336)]
        if k=='current':
            a,b=model.choose(im)
        else:
            features=torch.from_numpy(extract(im)).unsqueeze(0)
            p=model.model(features)[0].sigmoid().tolist()
            a,b=(0,1) if p[0]+p[1]>=p[2]+p[3] else (2,3)
        coords=(corners[a],corners[b])
    else:
        xy,raw=model.rank_grid(im)
        s=raw.tolist()
        order=sorted(range(len(xy)),key=lambda i:-s[i])
        best=xy[order[0]]
        if k=='unified':
            coords=(None,best)
        elif k in ('top2','top3'):
            coords=tuple(xy[i] for i in order[:int(k[-1])])
        elif k=='center':
            coords=(xy[4],next(xy[i] for i in order if i!=4))
        elif k=='spread':
            coords=(best,min((xy[i] for i in order[1:]),key=lambda v:overlap(best,v)))
        elif k=='diverse':
            coords=diverse_windows(im.size,xy,s)
        elif k=='extra':
            coords=context_windows(im.size,xy,s)
        else: raise ValueError(k)
    inputs=torch.stack([normalize(tile(im,z) if z is not None else
                     im.resize((336,336),Image.Resampling.BICUBIC)) for z in coords])
    return coords,inputs

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selector=GridSelector()
    d=ps.paths('primary',medium=True)
    d=d[d.family=='local-edit']
    assert len(d)==500 and d.label.sum()==289
    cache=ps.read(OUT/'primary-plans.csv').set_index('example_id')
    rng=np.random.default_rng(4517)
    indices=np.stack([rng.choice(d.index[d.label==k],60,replace=False) for k in (0,1)],axis=1).ravel()
    assert len(set(indices))==120
    with (OUT/'selection-time.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['example_id','label','stage','method','wall_ms','cpu_ms','views'])
        for j,i in enumerate(indices):
            r=d.loc[i]
            im=load_view(r.path,r.view)
            xy=grid_positions(im.size)
            assert len(set(xy))==len(xy)==9
            rr=cache.loc[r.example_id]
            order=sorted(range(len(xy)),key=lambda g:-rr[f's{g}'])
            expected={k:set(map(int,rr[k].split())) for k in ['current','top2','diverse','cover','extra','spread']}
            expected.update(center={4,next(g for g in order if g!=4)},top3=set(order[:3]),unified={None,order[0]})
            for k in rng.permutation(METHODS):
                t,u=time.perf_counter(),time.thread_time()
                coords,inputs=prepare(selector,im,k)
                cpu,wall=1000*(time.thread_time()-u),1000*(time.perf_counter()-t)
                got={xy.index(pt) if pt is not None else None for pt in coords}
                assert got==expected[k] and len(inputs)==len(got),(r.example_id,k,got,expected[k])
                writer.writerow([r.example_id,r.label,'warmup' if j<20 else 'test',k,wall,cpu,len(inputs)])
                del inputs
            f.flush()
            if (j+1)%30==0:print(j+1,'of',len(indices),flush=True)

if __name__=='__main__':main()
