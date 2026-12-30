"""Freeze balanced validation by photo group, using no detector scores."""
import csv, gzip, hashlib, json
from collections import defaultdict, Counter
from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

A=Path("results/adaptive-image-router")
N=Path("results/native-single-thread")
O=Path("results/balanced-validation")
D=Path("data")
cv2.setNumThreads(1)

def read(path):
    with (gzip.open(path,"rt",newline="") if str(path).endswith(".gz") else open(path,newline="")) as f:
        return list(csv.DictReader(f))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def key(x):
    return sha(("balanced-validation-v1/"+str(x)).encode())

def load(path,view="native"):
    with Image.open(path) as raw:
        im=ImageOps.exif_transpose(raw).convert("RGB")
    if view=="jpeg65":
        f=BytesIO()
        im.save(f,"JPEG",quality=65,subsampling=2)
        with Image.open(BytesIO(f.getvalue())) as r:
            im=r.convert("RGB")
    return im

def signature(im):
    x=np.array(im.convert("L").resize((32,32),Image.Resampling.LANCZOS)).astype("float32")
    z=cv2.dct(x)[:8,:8]
    return sha(str(im.size).encode()+im.tobytes()), int.from_bytes(np.packbits(z>np.median(z)).tobytes(),"big")

def write(path,rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if path.exists() and path.read_bytes()!=tmp.read_bytes():
        raise ValueError(f"Refusing to overwrite {path}")
    tmp.replace(path)

def refs():
    records=read(A/"review-20261213/hash-inventory.csv.gz")
    paths={r["path"] for r in records}
    assert len(records)==6700
    all_paths=set()
    for folder in (N/"cal200/panels",N/"panels"):
        for t in ["generation","edit","swap"]:
            all_paths.update(r["path"] for r in read(folder/(t+"-all.csv")))
    for name in ("external","new","primary"):
        all_paths.update(r["path"] for r in read(A/"ablation/probe-center"/(name+".csv")))
    all_paths.update(r["path"] for r in read(D/"confirmation-20261214/cal.csv"))
    # Exclude all available masks' original/edited images, including selector training.
    for file in ("data-diversity/cohorts.csv","removal-transfer/extra-pairs.csv"):
        for r in read(A/"region-scale"/file):
            if "arm" not in r or r["arm"] in {"four-expanded","validation","validation-extra"}:
                all_paths.update([r["original"],r["edit"]])
    for r in read(A/"dataset-inventory/membership.csv.gz"):
        if r["stage"] in {"fusion-cal-all-rows","patch-head-cal-genuine"} and r.get("path"):
            all_paths.add(r["path"])
    print("Archived hashes",len(records),"additional files",len(all_paths-paths),flush=True)
    by_path={r["path"]:(r["raw"],r["pixel"],int(r["h"])) for r in records}
    for path in sorted(all_paths-paths):
        if not path:
            continue
        by_path[path]=(sha(Path(path).read_bytes()),*signature(load(path)))
    return by_path

def candidates():
    # Keep one complete MLLMGen group per generation pair.
    by_id=defaultdict(dict)
    for r in read(D/"mixed-router/manifest.csv"):
        if r["source"]=="mllmgen":
            by_id[r["group"]][r["method"]]=r["path"]
    for g,v in by_id.items():
        if len(v)==4 and "real" in v and all(Path(p).is_file() for p in v.values()):
            for m in sorted(set(v)-{"real"}):
                yield ("generation",m,g,"MLLMGen",g.split("/")[0].split(":")[-1],v["real"],v[m],())
    # Retain InfoSwap and SimSwap pairs where the annotated IDs are disjoint.
    block=set()
    for f in (D/"social-local-edit/portrait-gate/draw.csv",D/"social-local-edit/portrait-gate/confirmation/draw.csv"):
        for r in read(f):
            block.update(r["ids"].split())
    for f in (D/"confirmation-20261214/manifest.csv",D/"confirmation-20261214/cal.csv"):
        block.update(r["photo"].split("/")[-1] for r in read(f) if r["family"]=="face-swap")
    for f in (N/"cal200/panels/swap-all.csv",N/"panels/swap-all.csv",D/"mixed-router/manifest.csv"):
        block.update(r["group"].split(":")[-1] for r in read(f) if r["group"].startswith("dgm4"))
    normal=read(D/"infoswap-normal/panel.csv")
    for r in normal:
        if r["method"]=="infoswap":
            block.update(r["identities"].split())
    by_id=defaultdict(dict)
    for r in read(D/"infoswap-study/holdout.csv")+ [i for i in normal if i["method"]=="simswap"]:
        if block.isdisjoint(r["identities"].split()):
            by_id[r["group"]][int(r["label"])]=r
    for g,v in by_id.items():
        if len(v)==2:
            yield ("face-swap",v[1]["method"],g,"DGM4","swap",v[0]["path"],v[1]["path"],tuple(v[1]["identities"].split()))
    for r in read(D/"social-local-edit/frozen-diagnostic/daily/manifest.csv"):
        if r["primary"]=="1" and r["editor"] in EDITORS:
            yield ("local-edit",r["editor"],"daily/"+r["group"],"DailyBench",r["action"],r["original"],r["edit"],())

EDITORS=("FLUX_Object","GPT-Image2","NanoBanana2","Step1X-Edit-v1p2")
GENERATORS=("gpt-image-2","nano-banana-2","flux.2")
def main():
    known=refs()
    raw,pix,ph=map(set,zip(*known.values()))
    pools=defaultdict(list)
    for row in candidates():
        pools[row[1]].append(row)
    for name,lst in pools.items():
        lst.sort(key=lambda i:key(i[2]+"/"+name))
    print("Candidate groups", {m:len(l) for m,l in pools.items()},flush=True)
    used=set()
    people=set()
    counts=Counter()
    rejected=Counter()
    rows=[]
    def attempt(row):
        family,method,group,source,kind,left,right,ids=row
        if group in used or not people.isdisjoint(ids):
            return False
        view="native" if family=="generation" else "jpeg65"
        pair=[]
        near=[]
        px=[]
        for label,path in enumerate((left,right)):
            if not Path(path).is_file():
                rejected["missing"]+=1
                return False
            digest=sha(Path(path).read_bytes())
            if digest in raw:
                rejected["bytes"]+=1
                return False
            orig=load(path)
            a,b=signature(orig)
            d,e=signature(load(path,"jpeg65"))
            if {a,d}.intersection(pix) or {a,d}.intersection(px):
                rejected["pixel"]+=1
                return False
            if any((h^b).bit_count()<=4 or (h^e).bit_count()<=4 for h in ph):
                rejected["near"]+=1
                return False
            near.extend([b,e])
            px.extend([a,d])
            pair.append(dict(photo=key(group)[:20],family=family,source=source,method=method,
                             variant=kind,label=label,view=view,path=path,original_id=group,
                             sha256=digest,pixel=a,phash=hex(b),q65_pixel=d,q65_phash=hex(e)))
        rows.extend(pair)
        raw.update(r["sha256"] for r in pair)
        pix.update(px)
        ph.update(near)
        used.add(group)
        people.update(ids)
        counts[method]+=1
        return True
    # Allocate 100 texture, 50 structure and 50 hybrid groups across generators.
    for category,quota in [("Texture Images",(34,33,33)),("Structure Images",(16,17,17)),("Hybrid Images",(17,17,16))]:
        for m,n in zip(GENERATORS,quota):
            done=0
            for row in pools[m]:
                if row[4]==category and attempt(row):
                    done+=1
                if done==n:
                    break
            if done!=n:
                print("Category shortfall",category,m,n,done,flush=True)
    for m,n in zip(GENERATORS,(67,67,66)):
        for row in pools[m]:
            if counts[m]>=n:
                break
            attempt(row)
        assert counts[m]==n,(m,n,counts)
    def take(m,n):
        for row in pools[m]:
            if counts[m]>=n:
                break
            attempt(row)
    take("infoswap",100)
    take("simswap",200-counts["infoswap"])
    # Give the least abundant editor first choice of shared base photos.
    for m in sorted(EDITORS,key=lambda e:len(pools[e])):
        take(m,50)
    for m in ("simswap","infoswap"):
        need=200-counts["simswap"]-counts["infoswap"]
        if need>0:
            take(m,counts[m]+need)
    while sum(counts[m] for m in EDITORS)<200:
        size=len(used)
        for m in sorted(EDITORS,key=lambda e:counts[e]):
            if sum(counts[e] for e in EDITORS)<200:
                take(m,counts[m]+1)
        if len(used)==size:
            break
    print("Selected",counts,"exclusions",rejected,flush=True)
    assert len(rows)==1200 and len(used)==600, (len(rows),counts)
    rows.sort(key=lambda i:key(i["photo"]+str(i["label"])))
    for i,r in enumerate(rows):
        r["example_id"]=i
    assert all(v==200 for v in Counter((r["family"],r["label"]) for r in rows).values())
    path=O/"manifest.csv"
    write(path,rows)
    summary=dict(sha256=sha(path.read_bytes()),reference_files=len(known),pairs=len(used),
                 pairs_by_method=dict(counts),rows=len(rows),rejected_attempts=dict(rejected))
    (O/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("LOCKED",summary,flush=True)

if __name__=="__main__":
    main()
