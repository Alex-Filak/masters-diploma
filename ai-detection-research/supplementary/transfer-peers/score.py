"""On the experiment server, run as separate GPU processes for each architecture."""
from pathlib import Path
import sys, hashlib, json
from time import monotonic
import os

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path.cwd()))
from scripts.balanced_validation.freeze import load, signature, sha

OUT = Path(__file__).resolve().parent
M = Path("results/adaptive-image-router/ablation/probe-center")
B = Path("results/balanced-validation")


def manifest():
    datasets=[]
    for panel in ["validation", "external", "new", "jpeg65-extra"]:
        if panel in ("validation","jpeg65-extra"):
            assert sha((B/"manifest.csv").read_bytes()) == json.loads((B/"audit.json").read_text())["sha256"]
            d=pd.read_csv(B/"manifest.csv")
            if panel=="jpeg65-extra":
                d=d[d.family=="generation"].copy()
                d["view"]="jpeg65"
            d["pixel_expected"]=np.where(d.view=="native",d.pixel,d.q65_pixel)
            d["cluster_id"]=d.photo
        else:
            d=pd.read_csv(M/(panel+".csv")).rename(columns={"sha":"sha256"})
            d["example_id"]=np.arange(len(d))
            d["pixel_expected"]=""
            d["cluster_id"]=[sha(str(p).encode())[:20] for p in (d.cluster if panel=="external" else d.photo)]
            assert set(d.view)=={"native"}
        d["panel"]=panel
        datasets.append(d[["panel","example_id","path","view","label","family","cluster_id","sha256","pixel_expected"]])
    f=pd.concat(datasets,ignore_index=True)
    f["row_id"]=np.arange(len(f))
    assert len(f)==2920
    return f


@torch.inference_mode()
def main(model):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    d=manifest()
    if model=="venus":
        from scripts.social_head_to_head.venus import load as vload
        m,p,prompt,ids=vload("cuda")
        def predict(ims):
            batch=p(text=[prompt], images=ims, return_tensors="pt").to("cuda")
            logits=m(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            real,fake=logits[ids].tolist()
            return [fake-real]
        bs=1
    else:
        from scripts.social_head_to_head.score import get_model
        prep,head,kind=get_model(model,"cuda")
        assert kind=="batch"
        def predict(ims):
            return head(torch.stack([prep(im) for im in ims]).to("cuda")).flatten().float().tolist()
        bs=6 if "dino" in model else 8
    print(model,"Ready",len(d),flush=True)
    t=monotonic()
    path=OUT/(model+".csv")
    temp=path.with_suffix(".partial")
    first=0
    if temp.exists():
        cache=pd.read_csv(temp)
        first=len(cache)
        assert np.array_equal(cache.row_id.values,d.row_id.values[:first])
    for off in range(first,len(d),bs*24):
        part=d.iloc[off:off+bs*24]
        values=[]
        for i in range(0,len(part),bs):
            ims=[]
            for r in part.iloc[i:i+bs].itertuples():
                assert sha(Path(r.path).read_bytes())==r.sha256
                im=load(r.path,r.view)
                if r.pixel_expected:
                    assert signature(im)[0]==r.pixel_expected
                ims.append(im)
            values.extend(predict(ims))
        assert np.isfinite(values).all()
        cols=["row_id","panel","example_id","family","label","cluster_id"]
        part[cols].assign(score=values).to_csv(temp,mode="a",header=(off==0),index=False)
        print(model,off+len(part),len(d),round(monotonic()-t,1),flush=True)
    assert len(pd.read_csv(temp))==len(d)
    os.replace(temp,path)


if __name__=="__main__":
    main(sys.argv[1])
