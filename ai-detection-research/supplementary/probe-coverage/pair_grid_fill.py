"""Fill the missing cells of the 3x3 PROBE grid on the original 500 images."""
from pathlib import Path
import time,sys
import pandas as pd
import panels as ps
from selectors_full import normalize,tile,torch,np
from ai_cascade.experts import probe_model
from ai_cascade.geometry import grid_positions
from scripts.adaptive_image_router.router_data import load_view

OUT=ps.HERE/'pairs'

def baseline():
    old=ps.read(OUT/'primary-views.csv').set_index('example_id')
    extra=ps.read(OUT/'third-scores.csv')
    for a in extra.itertuples():
        assert pd.isna(old.loc[a.example_id,f'v{a.crop}'])
        old.loc[a.example_id,f'v{a.crop}']=a.score
    ids=ps.read(OUT/'small-predictions.csv').example_id
    values=old.loc[ids,[f'v{j}' for j in range(9)]].copy()
    assert values.shape==(500,9) and int(values.isna().sum().sum())==1248
    return values

@torch.inference_mode()
def run():
    device=sys.argv[1]
    assert device in ('cpu','cuda')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    d=ps.paths('primary',medium=True)
    d=d[d.family=='local-edit'].set_index('example_id')
    bank=baseline()
    np.testing.assert_array_equal(bank.index,d.index)
    o=OUT/f'grid-fill-{device}.csv'
    old=ps.read(o).to_dict('records') if o.exists() else []
    need=[(i,j) for i in d.index for j in range(9) if np.isnan(bank.loc[i,f'v{j}'])]
    assert [(a['example_id'],a['position']) for a in old]==need[:len(old)]
    model=probe_model(Path('models/social-local-edit/published-detectors')).to(device)
    print(len(need),'missing, device',device,'resume from',len(old),flush=True)
    t=time.monotonic()
    size=18 if device=='cuda' else 3
    for b in range(len(old),len(need),size):
        group=need[b:b+size]
        x=[]
        for i,j in group:
            if not x or ii!=i:
                r=d.loc[i]
                im=load_view(r.path,r.view)
                assert im.size==(512,512)
                xy=grid_positions(im.size)
                ii=i
            x.append(normalize(tile(im,xy[j])))
        values=model(torch.stack(x).to(device)).cpu().numpy()
        assert len(values)==len(group) and np.isfinite(values).all()
        old.extend(dict(example_id=i,position=j,score=float(p)) for (i,j),p in zip(group,values))
        if (b//size)%4==0 or len(old)==len(need):
            pd.DataFrame(old).to_csv(o.with_suffix('.tmp'),index=False)
            o.with_suffix('.tmp').replace(o)
            print(len(old),round(time.monotonic()-t,1),flush=True)
    assert len(old)==1248

if __name__=='__main__':run()
