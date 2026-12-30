"""Evaluate the frozen 1,200 examples. Run from the server project root inside Slurm."""
from pathlib import Path
from io import BytesIO
import sys
import time
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parents[1] / "src"), str(Path.cwd())]
from scripts.balanced_validation.freeze import load, signature, sha, read

B = Path("results/balanced-validation")
MANIFEST = "367830e3c8f4fd3e0cdd77ada577cd424014f0fb747b6a6b8015bb7d280736bd"
SIZE = (512, 512)
FILTER = Image.Resampling.LANCZOS


def pixels(row, mode):
    path = Path(row["path"])
    assert sha(path.read_bytes()) == row["sha256"]
    im = load(path, row["view"])
    assert signature(im)[0] == row["pixel" if row["view"] == "native" else "q65_pixel"]
    if mode == "original":
        return im
    if row["family"] == "generation":
        assert row["view"] == "native"
        return ImageOps.fit(im, SIZE, method=FILTER, centering=(.5, .5))
    assert row["view"] == "jpeg65"
    if row["family"] == "face-swap" or im.size == SIZE:
        return im
    assert row["family"] == "local-edit" and im.size == (1024, 1024)
    if mode == "before_jpeg":
        scaled = load(path, "native").resize(SIZE, FILTER)
        f = BytesIO()
        scaled.save(f, "JPEG", quality=65, subsampling=2)
        with Image.open(BytesIO(f.getvalue())) as jpeg:
            return jpeg.convert("RGB")
    return im.resize(SIZE, FILTER)


def data(model):
    assert sha((B/"manifest.csv").read_bytes()) == MANIFEST
    rows = read(B/"manifest.csv")
    assert len(rows) == 1200
    assert sorted(int(r["example_id"]) for r in rows) == list(range(1200))
    edits = [r for r in rows if r["family"]=="local-edit" and load(r["path"]).size!=(512,512)]
    assert len(edits)==100 and all(r["label"]=="1" for r in edits)
    items = [(r,"resized") for r in rows] + [(r,"before_jpeg") for r in edits]
    if model=="cascade":
        items += [(r,"original") for r in rows if r["family"]=="generation" or r in edits]
        assert len(items)==1800
    return items


def make_cascade():
    from ai_cascade.detector import FaceCrops, visual
    from ai_cascade.experts import ExpertBank, face_tensor, probe_batch
    from ai_cascade.fusion import CONTEXT
    bank=ExpertBank(Path("models"))
    finder=FaceCrops(Path("models/omniaid-face-yunet.onnx"))
    bank.load("swinv2")
    swin,processor=bank.model.to("cuda"),bank.processor
    bank.load("effort")
    vision,head=bank.model.to("cuda")
    bank.load("probe")
    probe,selector=bank.model.to("cuda"),bank.selector

    def predict(ims):
        faces,views,idx,out=[],[],[],[]
        for im in ims:
            boxes=finder.boxes(im)
            i,j=len(faces),len(views)
            faces.extend(face_tensor(im.crop(b)) for b in boxes)
            views.extend(probe_batch(im,bool(boxes),selector).unbind())
            idx.append((i,len(faces),j,len(views)))
            out.append(dict(zip(CONTEXT,[len(boxes),*map(float,visual(im))])))
        x=processor(images=ims,return_tensors="pt")["pixel_values"].cuda()
        sw=swin(pixel_values=x).logits.softmax(1)[:,0].cpu().numpy()
        if faces:
            emb=vision(pixel_values=torch.stack(faces).cuda()).pooler_output
            ef=head(emb).float().softmax(1)[:,1].cpu().numpy()
        pr=torch.cat([probe(t.cuda()).flatten() for t in torch.stack(views).split(8)]).cpu().numpy()
        for k,(i,j,u,v) in enumerate(idx):
            out[k].update(swinv2=float(sw[k]),effort=float(ef[i:j].max()) if j>i else 0.,
                          probe=float(pr[u:v].max()),probe_views=v-u)
        return out
    return 8,predict


def make_model(model):
    if model=="cascade":
        return make_cascade()
    if model=="venus":
        from scripts.social_head_to_head.venus import load as vload
        m,p,prompt,ids=vload("cuda")
        def predict(ims):
            batch=p(text=[prompt], images=ims,return_tensors="pt").to("cuda")
            logits=m(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
            real,fake=logits[ids].tolist()
            return [dict(score=fake-real)]
        return 1,predict
    from scripts.social_head_to_head.score import get_model
    assert model in ("omniaid-clip-v2","omniaid-dino-v2")
    prep,head,kind=get_model(model,"cuda")
    assert kind=="batch"
    def predict(ims):
        s=head(torch.stack([prep(im) for im in ims]).cuda()).flatten().float().tolist()
        return [dict(score=v) for v in s]
    return (6 if "dino" in model else 8),predict


@torch.inference_mode()
def main(model):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    items=data(model)
    target=OUT/(model+".csv.gz")
    if target.exists():
        assert len(pd.read_csv(target))==len(items)
        return
    bs,predict=make_model(model)
    print("Ready",model,len(items),torch.cuda.get_device_name(0),flush=True)
    t=time.monotonic()
    out=[]
    for i in range(0,len(items),bs):
        block=items[i:i+bs]
        ims=[pixels(r,mode) for r,mode in block]
        for (r,mode),im,pred in zip(block,ims,predict(ims),strict=True):
            info=dict(example_id=int(r["example_id"]),mode=mode,photo=r["photo"],
                      width=im.width,height=im.height,rgb_sha=signature(im)[0])
            assert all(np.isfinite(v) for v in pred.values())
            out.append({**info,**pred})
        if len(out)%120==0 or len(out)==len(items):
            print(model,len(out),len(items),round(time.monotonic()-t,1),flush=True)
    df=pd.DataFrame(out)
    assert len(df)==len(items) and not df.duplicated(["example_id","mode"]).any()
    tmp=target.with_suffix(".tmp")
    df.to_csv(tmp,index=False,compression={"method":"gzip","mtime":0})
    tmp.replace(target)


if __name__=="__main__":
    main(sys.argv[1])
