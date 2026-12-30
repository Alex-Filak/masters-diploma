"""Score exactly the sealed views inside the research runtime on the server."""
from pathlib import Path
import sys,time,json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from io import BytesIO

OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(OUT.parents[1]/'src'),str(Path.cwd())]
from scripts.balanced_validation.freeze import signature,sha,read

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
    torch.set_float32_matmul_precision('highest')
    spec=json.loads((OUT/'seal.json').read_text())
    panel=OUT/'manifest.csv'
    assert sha(panel.read_bytes())==spec['manifest_sha256']
    for rel,digest in spec['files'].items():
        assert sha((OUT/rel).read_bytes())==digest,rel
    items=read(panel)
    assert len(items)==spec['n']==len(set(r['sha256'] for r in items))
    target=OUT/(model+'.csv.gz')
    if target.exists():
        df=pd.read_csv(target)
        assert df.sha256.tolist()==[r['sha256'] for r in items]
        print('Already present',target)
        return
    bs,predict=make_model(model)
    print('Ready',model,len(items),torch.cuda.get_device_name(0),flush=True)
    t=time.monotonic()
    out=[]
    for i in range(0,len(items),bs):
        block=items[i:i+bs]
        ims=[]
        for r in block:
            data=(Path('data/unseen-sources/images')/(r['example_id']+'.jpg')).read_bytes()
            assert sha(data)==r['sha256']
            im=Image.open(BytesIO(data)).convert('RGB')
            assert signature(im)[0]==r['pixel']
            ims.append(im)
        for r,pred in zip(block,predict(ims),strict=True):
            assert all(np.isfinite(v) for v in pred.values())
            out.append(dict(example_id=r['example_id'],sha256=r['sha256'],**pred))
        if len(out)%120==0 or len(out)==len(items):
            print(model,len(out),len(items),round(time.monotonic()-t,1),flush=True)
    df=pd.DataFrame(out)
    assert len(df)==len(items) and df.example_id.is_unique
    tmp=target.with_suffix('.tmp')
    df.to_csv(tmp,index=False,compression={'method':'gzip','mtime':0})
    tmp.replace(target)

if __name__=='__main__':
    main(sys.argv[1])
