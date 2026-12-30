"""Evaluate the frozen models, saving scores for model selection only."""
import fcntl, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path[:0]=[str(Path("ai-detection-research/src").resolve()),str(Path.cwd())]
from freeze import O, read, sha, load, signature
from ai_cascade.detector import FaceCrops, visual
from ai_cascade.experts import ExpertBank, face_tensor, probe_batch, normalize
from ai_cascade.fusion import CONTEXT, EXPERTS

def write(frame, name):
    tmp=O/(name+".tmp")
    frame.to_csv(tmp,index=False,compression=dict(method="gzip",mtime=1))
    tmp.replace(O/(name+".csv.gz"))

@torch.inference_mode()
def score():
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cpu" if "--cpu" in sys.argv else "cuda"
    if device=="cuda":
        assert torch.cuda.is_available()
    hardware=torch.cuda.get_device_name(0) if device=="cuda" else "CPU (one thread)"
    print("Selected",device,"job",os.environ.get("SLURM_JOB_ID","container"),flush=True)
    root=Path("models")
    source=O/"manifest.csv"
    manifest=sha(source.read_bytes())
    assert manifest==json.loads((O/"audit.json").read_text())["sha256"]
    rows=read(source)
    assert len(rows)==1200
    data=rows+[dict(r,view="jpeg65") for r in rows if r["family"]=="generation"]
    assert len(data)==1600
    print("Device",hardware,"views",len(data),"manifest",manifest,flush=True)
    finder=FaceCrops(root/"omniaid-face-yunet.onnx")
    bank=ExpertBank(root)
    bank.load("swinv2")
    swin,processor=bank.model.to(device),bank.processor
    bank.load("effort")
    vision,head=bank.model.to(device)
    bank.load("probe")
    probe,selector=bank.model.to(device),bank.selector
    print("Models ready",flush=True)

    def evaluate(part):
        output=[]; ims=[]; fs=[]; views=[]; ids=[]
        for r in part:
            assert sha(Path(r["path"]).read_bytes())==r["sha256"]
            im=load(r["path"],r["view"])
            assert signature(im)[0]==r["pixel" if r["view"]=="native" else "q65_pixel"]
            faces=finder.boxes(im)
            rec={k:r[k] for k in ("photo","family","source","method","variant","view")}
            rec.update(example_id=int(r["example_id"]),label=int(r["label"]),width=im.width,height=im.height)
            rec.update(zip(CONTEXT,[len(faces), *map(float,visual(im))]))
            ims.append(im)
            fi=len(fs)
            fs.extend(face_tensor(im.crop(b)) for b in faces)
            single=probe_batch(im,True,selector)[0]
            idx=len(views)
            views.append(single)
            guided=probe_batch(im,bool(faces),selector)
            rec["probe_views"]=len(guided)
            if len(guided)==2:
                w,h=im.size
                views.append(normalize(im.crop((w-336,h-336,w,h))))
                views.extend(guided.unbind())
                fixed=[idx,idx+1]
                cnn=[idx+2,idx+3]
            else:
                assert torch.equal(single,guided[0])
                fixed=cnn=[idx]
            ids.append((fi,len(fs),idx,fixed,cnn))
            output.append(rec)
        x=processor(images=ims,return_tensors="pt")["pixel_values"].to(device)
        sw=swin(pixel_values=x).logits.softmax(1)[:,0].cpu().numpy()
        ef=np.array([])
        if fs:
            emb=vision(pixel_values=torch.stack(fs).to(device)).pooler_output
            ef=head(emb).float().softmax(1)[:,1].cpu().numpy()
        pr=torch.cat([probe(t.to(device)) for t in torch.stack(views).split(8)]).cpu().numpy()
        for i,(fi,fj,idx,fixed,cnn) in enumerate(ids):
            output[i].update(swinv2=float(sw[i]),effort=float(ef[fi:fj].max()) if fj>fi else 0.,
                             probe_single=float(pr[idx]),probe_fixed=float(pr[fixed].max()),probe=float(pr[cnn].max()))
        return output

    code=sha(Path(__file__).read_bytes()+device.encode())
    progress=O/("chunks-"+manifest[:12]+"-"+code[:12])
    progress.mkdir(exist_ok=True)
    all_scores=[]
    for offset in range(0,len(data),40):
        target=progress/f"{offset:04d}.json"
        if not target.exists():
            result=[]
            for j in range(offset,offset+40,8):
                result.extend(evaluate(data[j:j+8]))
            tmp=target.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(target)
        all_scores.extend(json.loads(target.read_text()))
        print("Scored",len(all_scores),"of",len(data),"in",round(time.monotonic()-start,1),"s",flush=True)
    scores=pd.DataFrame(all_scores)
    assert np.isfinite(scores[[*CONTEXT,*EXPERTS,"probe_single","probe_fixed"]]).all().all()
    assert not scores.duplicated(["example_id","view"]).any()
    for name,d in (("validation",scores.iloc[:1200]),("jpeg65",scores[scores["view"].eq("jpeg65")])):
        d=d.sort_values("example_id")
        assert len(d)==1200 and d.photo.nunique()==600 and d.example_id.nunique()==1200
        assert d.groupby(["family","label"]).size().eq(200).all() and d.groupby("photo").label.sum().eq(1).all()
        write(d,name)
        print(name,d.groupby(["family","label"])[["face_count","probe_views"]].mean(),flush=True)
    (O/"scored.tmp").write_text(json.dumps(dict(manifest=manifest,code=code,views=len(scores),
        device=hardware,torch=str(torch.__version__),seconds=time.monotonic()-start),indent=2)+"\n")

    (O/"scored.tmp").replace(O/"scored.json")

def main():
    with (O/"scoring.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Other device already scoring. Leaving without duplicating its work.",flush=True)
            return
        if (O/"scored.json").exists():
            run=json.loads((O/"scored.json").read_text())
            assert run["manifest"]==sha((O/"manifest.csv").read_bytes())
            assert all((O/(k+".csv.gz")).is_file() for k in ("validation","jpeg65"))
            print("Scoring previously completed on",run["device"],flush=True)
            return
        score()

if __name__=="__main__":
    main()
