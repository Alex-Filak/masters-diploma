"""Link DeepFakeFace outputs to the original *scene*, independently of scores."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import zipfile,cv2
import numpy as np
from edits import S,key
import csv
cv2.setNumThreads(1)
def decode(z,k,scale):
    im=cv2.imdecode(np.frombuffer(z.read(k),np.uint8),scale|cv2.IMREAD_IGNORE_ORIENTATION)
    return im

def feature(z,k):
    im=decode(z,k,cv2.IMREAD_REDUCED_COLOR_4)
    if im is None: return np.zeros(192,'float32')
    return cv2.resize(im,(8,8),interpolation=cv2.INTER_AREA).astype('float32').ravel()

def plane(z,k):
    return cv2.resize(decode(z,k,cv2.IMREAD_COLOR),(96,96),interpolation=cv2.INTER_AREA).astype('float32')

def join(src,targets):
    with zipfile.ZipFile(S/'wiki.zip') as wiki, zipfile.ZipFile(S/'insight.zip') as ins:
        x=np.stack([feature(wiki,i) for i in src])
        print('Indexed',x.shape,flush=True)
        a=(x*x).sum(1)
        used=set()
        for start in range(0,len(targets),100):
            batch=targets[start:start+100]
            q=np.stack([feature(ins,i) for i in batch])
            dist=np.sqrt(np.maximum(0,(q*q).sum(1)[:,None]+a[None,:]-2*q@x.T)/q.shape[1])
            ids=dist.argmin(1)
            second=np.partition(dist,1,axis=1)[:,1]
            for i,j in enumerate(ids):
                if dist[i,j]>22 or dist[i,j]>.70*second[i] or j in used: continue
                d=np.abs(plane(wiki,src[j])-plane(ins,batch[i])).mean(2)
                # Same-scene check: compare most of the picture, ignoring the 20% most changed pixels.
                err=np.mean(np.partition(d.ravel(),round(d.size*.8))[:round(d.size*.8)])
                if err>6: continue
                used.add(j)
                yield dict(real=src[j],fake=batch[i],nearest=dist[i,j],second=second[i],stable_mae=err,overall_mae=d.mean())

if __name__=='__main__':
    def listing(name):
        with zipfile.ZipFile(S/(name+'.zip')) as z:
            return sorted((i for i in z.namelist() if i.endswith('.jpg')),key=key)
    src,targets=listing('wiki'),listing('insight')
    print(len(src),len(targets),flush=True)
    out=S/'matches.csv'
    with out.with_suffix('.tmp').open('w',newline='') as f:
        for i,row in enumerate(join(src,targets[:4000]),1):
            if i==1:
                w=csv.DictWriter(f,fieldnames=row)
                w.writeheader()
            w.writerow(row)
            if i>=1400: break
    out.with_suffix('.tmp').replace(out)
    print('Same scenes',len(out.read_text().splitlines())-1,flush=True)
