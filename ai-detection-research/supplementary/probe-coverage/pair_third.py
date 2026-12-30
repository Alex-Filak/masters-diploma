"""Additional CPU scores for the third-ranked crop on the 500 eligible edit-test inputs."""
from pathlib import Path
import os, time
from selectors_full import normalize, tile, torch, np, HERE
from ai_cascade.experts import probe_model
from ai_cascade.geometry import grid_positions
from scripts.adaptive_image_router.router_data import load_view
import panels as ps
import pandas as pd

OUT = HERE/'pairs'

@torch.inference_mode()
def main():
    torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
    torch.set_num_interop_threads(1)
    d = ps.paths('primary',medium=True)
    d = d[d.family=='local-edit']
    assert len(d)==500
    plans=ps.read(OUT/'primary-plans.csv').set_index('example_id')
    cached=ps.read(OUT/'primary-views.csv').set_index('example_id')
    need=[]
    for r in d.itertuples():
        i=r.example_id
        xy=grid_positions((r.width,r.height))
        assert len(set(xy))==len(xy)==9
        row=plans.loc[i]
        ids=sorted(range(len(xy)), key=lambda j:-float(row[f's{j}']))
        assert list(map(int,row.top2.split()))==ids[:2]
        assert np.isfinite(cached.loc[i,'v4'])
        j=ids[2]
        if not np.isfinite(cached.loc[i,f'v{j}']):
            need.append((r,j,xy[j]))
    assert len(need)==173
    path=OUT/'third-scores.csv'
    out=ps.read(path).to_dict('records') if path.exists() else []
    assert [(a['example_id'],a['crop']) for a in out]==[(r.example_id,j) for r,j,_ in need[:len(out)]]
    print('Missing crops',len(need),'completed',len(out),flush=True)
    if len(out)==len(need):return
    model=probe_model(Path('models/social-local-edit/published-detectors'))
    start=time.monotonic()
    for b in range(len(out),len(need),6):
        group=need[b:b+6]
        views=[normalize(tile(load_view(r.path,r.view),xy)) for r,j,xy in group]
        scores=model(torch.stack(views)).flatten().numpy()
        assert len(scores)==len(group) and np.isfinite(scores).all()
        out.extend(dict(example_id=r.example_id,crop=j,score=float(p)) for (r,j,xy),p in zip(group,scores))
        pd.DataFrame(out).to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print(len(out),round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':main()
