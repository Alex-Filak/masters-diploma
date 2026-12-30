"""CPU input preparation only, original diagonal vs full frame + grid. No PROBE inference."""
import time
import panels as ps
from selectors_full import HERE, Image, normalize, torch, np
import pandas as pd
from ai_cascade.experts import probe_batch
from ai_cascade.grid import GridSelector
from ai_cascade.geometry import grid_positions
from scripts.adaptive_image_router.router_data import load_view

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selector = GridSelector()
    d = ps.read(ps.P / 'primary.csv')
    d = d[(d.role=='test') & (d.face_count==0) & (d.width>=336) & (d.height>=336)
          & d[['width','height']].max(axis=1).between(337,671)]
    assert len(d)==575
    rng = np.random.default_rng(216)
    rows = list(d.itertuples())
    rng.shuffle(rows)
    records = []
    for i, row in enumerate(rows[:20]+rows):
        im = load_view(row.path,row.view)
        assert im.size==(row.width,row.height)
        metrics = dict(example_id=row.Index,width=row.width,height=row.height,n=len(grid_positions(im.size)))
        for k in rng.permutation(['diagonal','grid']):
            t, u = time.perf_counter(), time.thread_time()
            if k=='diagonal':
                batch = probe_batch(im,False,selector)
            else:
                full = normalize(im.resize((336,336), Image.Resampling.BICUBIC))
                xy = selector.best_grid_position(im)
                x,y = xy
                detail = normalize(im.crop((x,y,x+336,y+336)))
                batch = torch.stack([full,detail])
            metrics[k+'_cpu_ms'] = (time.thread_time()-u)*1000
            metrics[k+'_ms'] = (time.perf_counter()-t)*1000
            assert tuple(batch.shape)==(2,3,336,336)
            del batch
        metrics['grid_x'],metrics['grid_y']=xy
        metrics['center']=int(x==round((im.width-336)/2) and y==round((im.height-336)/2))
        metrics['noncorner']=int(x not in (0,im.width-336) or y not in (0,im.height-336))
        if i>=20:
            records.append(metrics)
    t = pd.DataFrame(records)
    t.to_csv(HERE/'medium-input-time.csv',index=False)
    print(t[['diagonal_ms','grid_ms','diagonal_cpu_ms','grid_cpu_ms']].describe(percentiles=[.5,.95]))
    print('center and noncorner',t.center.sum(),t.noncorner.sum())
    print('ms per main test input', (t.grid_ms-t.diagonal_ms).sum()/4703)

if __name__=='__main__':
    run()
