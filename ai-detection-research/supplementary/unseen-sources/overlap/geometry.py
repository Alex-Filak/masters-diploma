"""Search all archived scenes with local descriptors, then check patch geometry."""
from index import *
import torch
torch.set_num_threads(2)
cv2.setRNGSeed(711)
D=72

def match(f,g):
    # Rootsift ratio, one vote per location, then affine geometry.
    f=f[f[:,2:].sum(1)>0]
    g=g[g[:,2:].sum(1)>0]
    if min(len(f),len(g))<4: return 0,0,0
    K=cv2.BFMatcher().knnMatch(f[:,2:].copy(),g[:,2:].copy(),k=2)
    choices=sorted((a.distance,a.queryIdx,a.trainIdx) for a,b in K if a.distance<.78*b.distance)
    l,r=set(),set()
    pairs=[]
    for _,i,j in choices:
        u,v=tuple(f[i,:2].round()),tuple(g[j,:2].round())
        if u in l or v in r: continue
        l.add(u);r.add(v)
        pairs.append((f[i,:2],g[j,:2]))
    if len(pairs)<4: return len(pairs),0,0
    a,b=np.array(pairs).transpose((1,0,2)).copy()
    M,t=cv2.estimateAffine2D(a,b,ransacReprojThreshold=3.,maxIters=300)
    if M is None: return len(pairs),0,0
    h=t.ravel().astype(bool)
    area=min(cv2.contourArea(cv2.convexHull(x[h])) for x in (a,b))/(256**2)
    return len(pairs),int(h.sum()),float(area)

def candidates(q,db):
    # Each descriptor is compared with all 72 keypoints from every image.
    ref=torch.as_tensor(db[:,:,2:].copy(),device='cuda',dtype=torch.float16).reshape(-1,128).T.contiguous()
    for start in range(0,len(q),8):
        x=torch.tensor(q[start:start+8,:,2:],device='cuda',dtype=torch.float16)
        v=x.reshape(-1,128)@ref
        best=v.reshape(len(x),D,len(db),D).amax(-1)
        rank=(best.float()-.9).clamp(min=0).square().sum(1)
        del v,best
        for rr in rank.topk(8,dim=1).indices.cpu().numpy():
            yield set(map(int,rr))

def main():
    np.random.seed(711)
    paths=read(S/'paths.csv')
    n=len(paths)
    fb=np.memmap(S/'descriptors',mode='r',dtype='float32',shape=(n+900,D,130))
    im=np.memmap(S/'thumbs',mode='r',dtype='uint8',shape=(n+900,256,256))
    dh=np.load(S/'dist.npy',mmap_mode='r')
    # Positive controls selected independently from the reference set.
    known=np.random.default_rng(711).choice(n,120,replace=False)
    def control(j):
        a=im[j,16:221,32:237]
        ok,b=cv2.imencode('.jpg',cv2.resize(a,(256,256)),[cv2.IMWRITE_JPEG_QUALITY,75])
        assert ok
        return rep(cv2.imdecode(b,cv2.IMREAD_GRAYSCALE))
    q=np.concatenate([fb[n:],np.stack([rep(np.ascontiguousarray(x[:,::-1])) for x in im[n:]]),np.stack([control(i) for i in known])])
    print(n,len(q),flush=True)
    total=hits=found=0
    rows=[]
    for k,c in enumerate(candidates(q,fb[:n])):
        if k<1800:
            c.update(np.argpartition(dh[k],2)[:3].tolist())
            c.update(np.where(dh[k]<=8)[0].tolist())
        else:
            i=known[k-1800]
            found+=int(i in c)
            hits+=int(i in c and match(q[k],fb[i])[1]>=6)
            continue
        total+=len(c)
        pairs=[]
        for j in sorted(c):
            good,inliers,area=match(q[k],fb[j])
            pairs.append((inliers,area,good,j))
        for inliers,area,good,j in sorted(pairs,reverse=True):
            if inliers>=4 or dh[k,j]<=8:
                rows.append(dict(query=k%900,mirror=int(k>=900),old_index=j,old_path_hash=sha(paths[j]['path'].encode()),
                            hamming=int(dh[k,j]),matches=good,inliers=inliers,area=area))
        if (k+1)%450==0:print('done',k+1,flush=True)
    report=dict(queries=900,orientations=2,files=n,verified_candidates=total,
                largest_consensus=max([r['inliers'] for r in rows]+[3]),at_least_six=sum(r['inliers']>=6 for r in rows),
                controls=len(known),retrieved=found,confirmed=hits)
    print(report,flush=True)
    (HERE/'geometry.json').write_text(json.dumps(report,indent=2)+'\n')
    if rows:write(HERE/'candidates.csv',rows)
if __name__=='__main__':main()
