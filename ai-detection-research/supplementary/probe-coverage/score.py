"""Paired FP32 PROBE scoring on identical full inputs and the three detail proposals."""
from selectors_full import *
import panels as ps
import pandas as pd
import time,os
from ai_cascade.experts import probe_model
from scripts.adaptive_image_router.router_data import load_view
from concurrent.futures import ThreadPoolExecutor

def inputs(r):
    im=load_view(r.path,r.view)
    assert im.size==(r.width,r.height)
    p={k:(getattr(r,k+'_x'),getattr(r,k+'_y')) for k in ('corner','grid','heat')}
    xy=list(dict.fromkeys(p.values()))
    whole=im.resize((336,336),Image.Resampling.BICUBIC)
    ims=[normalize(whole)]+[normalize(tile(im,z)) for z in xy]
    return ims,{k:1+xy.index(z) for k,z in p.items()}

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    data=ps.eligible()
    d=data.merge(ps.read(HERE/'choices.csv.gz'),on=['panel','example_id'],validate='one_to_one')
    assert len(d)==len(data)
    device='cuda'
    model=probe_model(Path('models/social-local-edit/published-detectors')).to(device)
    print(torch.cuda.get_device_name(0),len(d),flush=True)
    records=list(d.itertuples())
    out=[]
    t=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(0,len(d),24):
            block=records[i:i+24]
            group=list(pool.map(inputs,block))
            x=torch.stack([z for ims,_ in group for z in ims])
            scores=torch.cat([model(xb.to(device)).flatten().cpu() for xb in x.split(12)]).numpy().astype(float)
            assert np.isfinite(scores).all()
            j=0
            for r,(ims,locs) in zip(block,group):
                out.append(dict(panel=r.panel,example_id=r.example_id,whole=scores[j],**{k:scores[j+v] for k,v in locs.items()}))
                j+=len(ims)
            assert j==len(scores)
            if len(out)%240==0 or len(out)==len(d): print('scored',len(out),round(time.monotonic()-t,1),flush=True)
    df=pd.DataFrame(out)
    df.to_csv(HERE/'details.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print('max differences against archived PROBE scores',flush=True)
    print((np.maximum(df.whole,df.corner)-d.probe).abs().groupby(df.panel).describe().to_string(),flush=True)
if __name__=='__main__':main()
