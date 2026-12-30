"""Audit only: compare the sealed 900 with older project inputs. Run inside the server job."""
from pathlib import Path
import sys,collections,json,hashlib
import numpy as np
from io import BytesIO
from PIL import Image,ImageOps
from multiprocessing import Pool
import cv2
sys.path.insert(0,str(Path.cwd()))
from scripts.balanced_validation.freeze import read,write,signature,sha,refs
A=Path('results/adaptive-image-router')
HERE=Path(__file__).resolve().parent
S=Path(sys.argv[1])
cv2.setNumThreads(1)
sift=cv2.SIFT_create(nfeatures=96)
def describe(path):
    b=Path(path).read_bytes()
    with Image.open(BytesIO(b)) as img:
        img=ImageOps.exif_transpose(img).convert("RGB")
    p,h=signature(img)
    im=np.asarray(img.convert("L").resize((256,256),Image.Resampling.LANCZOS))
    return sha(b),p,h,im

def rep(im):
    keys,desc=sift.detectAndCompute(im,None)
    a=np.zeros((72,130),np.float32)
    if keys:
        ii=np.argsort([-p.response for p in keys],kind='stable')[:72]
        a[:len(ii),:2]=[keys[i].pt for i in ii]
        d=desc[ii]
        a[:len(ii),2:]=np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1))
    return a
def index(path):
    b,p,h,im=describe(path)
    return b,p,h,im,rep(im)

def main():
    if not (S/'references.csv').exists():
        write(S/'references.csv',[dict(path=k,raw=v[0],pixel=v[1],h=v[2]) for k,v in refs().items()])
    order={x['path']:x for x in read(S/'references.csv')}
    assert len(order)==11785
    membership=read(A/'dataset-inventory/membership.csv.gz')
    tests=read(A/'ablation/probe-center/primary.csv')
    bal=read('results/balanced-validation/manifest.csv')
    old=collections.defaultdict(set)
    for r in membership:
        for col in ('path','original','edit'):
            if r[col]: old[r['stage']].add(r[col])
    for name,panel in [('primary',tests),('balanced',bal)]:
        for r in panel: old[name].add(r['path'])
    old['screening_and_archive']=set(order)
    combined=sorted(set.union(*old.values()))
    missing=[k for k in combined if not Path(k).is_file()]
    print('Paths',len(combined),'missing',len(missing),missing[:2],flush=True)
    assert not missing
    m=read(HERE.parent/'manifest.csv')
    assert len(m)==900 and sha((HERE.parent/'manifest.csv').read_bytes())=='8bc74a0096a6f3fdceae7314b8b00e9d4c76bacdf0aba117e1e11106b6a5ac93'
    new=['data/unseen-sources/images/'+r['example_id']+'.jpg' for r in m]
    files=combined+new
    raw=[]; pix=[]; hashes=[]
    feat=np.memmap(S/'descriptors',mode='w+',dtype='float32',shape=(len(files),72,130))
    thumbs=np.memmap(S/'thumbs',mode='w+',dtype='uint8',shape=(len(files),256,256))
    with Pool(5) as pool:
        for i,(b,p,h,img,f) in enumerate(pool.imap(index,files,chunksize=8)):
            raw.append(b);pix.append(p);hashes.append(h)
            if files[i] in order:
                x=order[files[i]]
                assert (b,p,h)==(x['raw'],x['pixel'],int(x['h'])),files[i]
            feat[i]=f;thumbs[i]=img
            if (i+1)%3000==0: print('verified',i+1,flush=True)
    feat.flush(); thumbs.flush()
    assert raw[-900:]==[x['sha256'] for x in m] and pix[-900:]==[x['pixel'] for x in m]
    hashq=hashes[-900:]
    mirrored=[signature(ImageOps.mirror(Image.open(k).convert('RGB')))[1] for k in new]
    names=[r['filename'] for r in read('data/unseen-sources/private.csv')]
    ids={Path(z).name for z in names}
    ix={k:i for i,k in enumerate(combined)}
    write(S/'paths.csv',[dict(path=k) for k in combined])
    pset=set(pix[-900:]);bset=set(raw[-900:]);oset={r['original_sha256'] for r in m}
    old['all']=set(combined)
    base=[]
    def distance(prior):
        # Exhaustive 64-bit distances on both input orientations
        a=np.array(prior,np.uint64)
        return np.array([np.bitwise_count(a^np.uint64(q)) for q in hashq+mirrored],np.uint8)
    d=distance(hashes[:-900])
    np.save(S/'dist.npy',d)
    np.save(S/'newh.npy',np.asarray(hashq+mirrored,np.uint64))
    for k,paths in old.items():
        I=[ix[v] for v in paths]
        sub=d[:,I]
        base.append(dict(subset=k,paths=len(paths),filenames=len({Path(v).name for v in paths}&ids),
                    identical_original=len(oset&{raw[i] for i in I}),identical_jpeg=len(bset&{raw[i] for i in I}),
                    identical_rgb=len(pset&{pix[i] for i in I}),min_phash=int(sub[:900].min()),
                    min_mirrored=int(sub[900:].min()),within_4=int((sub<=4).sum()),within_8=int((sub<=8).sum())))
    write(HERE/'index.csv',base)
    extra=distance([int(x['q65_phash'],16) for x in bal])
    report=dict(count=len(combined),primary=len(tests),balanced=len(bal),
               balanced_q65_pixel_matches=len(pset&{x['q65_pixel'] for x in bal}),
               balanced_q65_min=int(extra.min()),archive_512_pixel_matches=len(pset&{x['rgb_sha'] for x in read(HERE.parent.parent/'resize-512/cascade.csv.gz')}))
    (HERE/'coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,base[-1],flush=True)

if __name__=='__main__':main()
