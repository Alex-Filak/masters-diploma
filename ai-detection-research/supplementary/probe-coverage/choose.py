"""Evaluate the original, grid and dense policies before reading any new detector outcomes."""
from selectors_full import *
import panels as ps
from scripts.adaptive_image_router.router_data import load_view
import time,os
from time import perf_counter,thread_time
import pandas as pd
def generate(rows):
    net=MaskOppositeSelector()
    cnn=load_heat(HERE/'heat.npz')
    out=[]
    for i,r in enumerate(rows):
        im=load_view(r.path,r.view)
        assert im.size==(r.width,r.height)
        candidates={}
        d=dict(panel=r.panel,example_id=r.example_id,n_grid=len(grid_positions(im.size)))
        def measure(k):
            func,m={'corner':(corner_pick,net),'grid':(grid_pick,net),'heat':(heat_pick,cnn)}[k]
            t=perf_counter();u=thread_time()
            x,y=candidates[k]=func(im,m)
            d[k+'_cpu_ms']=1e3*(thread_time()-u)
            d[k+'_ms']=1e3*(perf_counter()-t)
            d[k+'_x'],d[k+'_y']=x,y
            d[k+'_center']=int(x<=im.width//2<x+336 and y<=im.height//2<y+336)
            d[k+'_corner']=int(x in (0,im.width-336) and y in (0,im.height-336))
        keys=['corner','grid','heat']
        if i==0:
            for k in keys:measure(k)
        for k in keys[i%3:]+keys[:i%3]:measure(k)
        if isinstance(r.corner,str):
            idx=('tl','br','tr','bl').index(r.corner)
            assert candidates['corner']==tuple(boxes(*im.size)[idx][:2]),(r.example_id,r.panel)
        if isinstance(r.mask,str) and r.mask:
            mask=np.asarray(Image.open(r.mask).convert('L'))>=128
            assert mask.shape==im.size[::-1] and mask.any()
            for k,(x,y) in candidates.items():
                d[k+'_coverage']=mask[y:y+336,x:x+336].sum()/mask.sum()
            d['oracle_coverage']=max(mask[y:y+336,x:x+336].sum() for x,y in grid_positions(im.size))/mask.sum()
        out.append(d)
        if (i+1)%200==0:print('selected',i+1,len(rows),flush=True)
    return pd.DataFrame(out)

def test():
    # Compare exact dense search with brute-force native bilinear interpolation.
    rng=np.random.default_rng(42)
    for w,h in ((336,713),(800,534),(1080,720),(1742,818),(512,336)):
        a=rng.random((24,24))
        x,y=window(a,w,h)
        z=cv2.integral(cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR))
        scores=z[336:,336:]+z[:-336,:-336]-z[:-336,336:]-z[336:,:-336]
        assert np.isclose(scores.max(),scores[y,x],rtol=1e-8)
        for j in (w,h):
            points=axis(j)
            assert points[0]==0 and points[-1]==j-336 and max(np.diff(points),default=0)<=336
if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    d=ps.eligible()
    print(d.groupby(['panel','family']).size().to_string(),flush=True)
    rows=list(d.itertuples())
    if '--check' in sys.argv: sys.exit(0)
    # Interleave panels with a fixed permutation for timing.
    np.random.default_rng(215).shuffle(rows)
    pre=generate(rows[:20])
    a=generate(rows[20:])
    df=pd.concat([pre.assign(warmup=1),a.assign(warmup=0)],ignore_index=True)
    assert df.corner_coverage.notna().sum()==81
    df.to_csv(HERE/'choices.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print('done',len(df),flush=True)
