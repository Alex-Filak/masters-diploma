"""Freeze and time all candidate rankings before looking at pair outcomes."""
import time
import pandas as pd
import panels as ps
from selectors_full import HERE, Image, normalize, torch, np, tile
from ai_cascade.experts import probe_batch
from ai_cascade.selector import maps
from ai_cascade.grid import GridSelector
from ai_cascade.geometry import grid_positions
from scripts.adaptive_image_router.router_data import load_view
from pair_policy import plans

OUT = HERE / 'pairs'
OUT.mkdir(exist_ok=True)
ORDER = ('primary','external','new','unseen','balanced')

def rank(net, im):
    xy = grid_positions(im.size)
    t = torch.from_numpy(np.stack([maps(tile(im,r)) for r in xy]))
    z = net.model(((torch.log1p(t)-net.mean)/net.sd).permute(0,3,1,2))
    return xy, net.head(torch.cat([z.mean((2,3)),z.amax((2,3))],1)).flatten().tolist()

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selector = GridSelector()
    rng = np.random.default_rng(855)
    for k in ORDER:
        d=ps.paths(k, medium=True)
        local=ps.read(HERE/'medium'/(k+'-scores.csv')).set_index('example_id')
        records=list(d.itertuples())
        rng.shuffle(records)
        out=[]
        for i,r in enumerate((records[:20] if k=='primary' else [])+records):
            im=load_view(r.path,r.view)
            assert im.size==(r.width,r.height)
            rec=dict(example_id=r.example_id)
            for mode in (rng.permutation(['current','grid']) if k=='primary' else ['grid']):
                t=time.perf_counter()
                if mode=='current':
                    baseline=probe_batch(im,False,selector)
                    rec['base_ms']=1000*(time.perf_counter()-t)
                else:
                    xy,scores=rank(selector.model,im)
                    choices=plans(im.size,xy,scores)
                    rec['rank_ms']=1000*(time.perf_counter()-t)
                    if k=='primary':
                        for name in ('top2','spread','diverse','cover','extra'):
                            t=time.perf_counter()
                            batch = torch.stack([normalize(tile(im,xy[j])) for j in choices[name]])
                            rec[name+'_prep_ms']=rec['rank_ms']+1000*(time.perf_counter()-t)
            top=choices['top2'][0]
            assert xy[top]==tuple(local.loc[r.example_id,['x','y']]), (k,r.example_id)
            if k=='primary':
                ref=torch.stack([normalize(tile(im,xy[j])) for j in choices['current']])
                assert torch.equal(baseline,ref)
            if k=='primary' and i<20: continue
            rec.update({f's{j}':v for j,v in enumerate(scores)})
            rec.update({n:' '.join(map(str,v)) for n,v in choices.items()})
            out.append(rec)
        pd.DataFrame(out).sort_values('example_id').to_csv(OUT/(k+'-plans.csv'),index=False)
        print(k,len(out),flush=True)

if __name__=='__main__':
    run()
