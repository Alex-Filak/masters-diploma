"""Candidate selectors for the full-frame + detail branch only. No detector feedback."""
from pathlib import Path
import math,sys
import cv2,numpy as np,torch
from torch import nn
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parents[1]/'src'),str(Path.cwd())]
from ai_cascade.selector import MaskOppositeSelector, maps, boxes
from ai_cascade.experts import normalize

SIDE=336
cv2.setNumThreads(1)
def axis(d):
    assert d>=SIDE
    n=math.ceil(d/SIDE)
    if n==1: return [0]
    # Include the middle. Maximum gap is 336 pixels.
    n+=int(n%2==0)
    return [round(i*(d-SIDE)/(n-1)) for i in range(n)]

def grid_positions(size):
    w,h=size
    return [(x,y) for y in axis(h) for x in axis(w)]

def tile(im,xy):
    x,y=xy
    assert 0<=x<=im.width-SIDE and 0<=y<=im.height-SIDE
    return im.crop((x,y,x+SIDE,y+SIDE))

def corner_pick(im,net):
    return tuple(boxes(*im.size)[net.best_corner(im)][:2])

@torch.inference_mode()
def grid_pick(im,net):
    coords=grid_positions(im.size)
    # The archived ranker scores each tile independently before its final reshape.
    block=[]
    for start in range(0,len(coords),32):
        xx=np.stack([maps(tile(im,r)) for r in coords[start:start+32]])
        t=torch.from_numpy(xx)
        a=(torch.log1p(t)-net.model.mean)/net.model.sd
        z=net.model.model(a.permute(0,3,1,2))
        block.append(net.model.head(torch.cat([z.mean((2,3)),z.amax((2,3))],1)).flatten())
    return coords[int(torch.cat(block).argmax())]

def dense_maps(im):
    if max(im.size)>672:
        scale=672/max(im.size)
        im=im.resize(tuple(max(1,round(a*scale)) for a in im.size),Image.Resampling.BILINEAR)
    x = np.asarray(im)
    rgb = x.astype(np.float32)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    u = rgb[:, :, 0] - rgb[:, :, 1]
    v = rgb[:, :, 2] - rgb[:, :, 1]
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(y, cv2.CV_32F))
    lum = np.abs(y - cv2.GaussianBlur(y, (5, 5), 1))
    xx = np.abs(cv2.Sobel(y, cv2.CV_32F, 2, 0))
    yy = np.abs(cv2.Sobel(y, cv2.CV_32F, 0, 2))
    uu = np.abs(cv2.Laplacian(u, cv2.CV_32F))
    vv = np.abs(cv2.Laplacian(v, cv2.CV_32F))
    coarse = np.abs(y - cv2.GaussianBlur(y, (13, 13), 3))

    # Pool into 24x24 spatial cells using the same feature definitions as the original ranker.
    def pool(a):
        return cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA)

    def rate(a):
        return pool(a.astype(np.float32))

    def sd(a):
        return np.sqrt(np.maximum(pool(a * a) - pool(a) ** 2, 0.0))

    return np.stack(
        [
            pool(y),
            sd(y),
            pool(np.abs(u)),
            pool(np.abs(v)),
            sd(u),
            sd(v),
            pool(edge),
            sd(edge),
            pool(lap),
            sd(lap),
            pool(lum),
            pool(coarse),
            pool(uu + vv),
            pool(xx + yy),
            pool(np.abs(xx - yy)),
            pool(lap / (5 + edge)),
            pool(np.minimum(5.0, lum)),
            rate(lap < 1),
            rate(lap < 3),
            rate(lap > 15),
            rate(edge < 12),
            rate(edge > 80),
        ],
        axis=-1,
    )



class Heat(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(22))
        self.register_buffer('sd',torch.ones(22))
        self.net=nn.Sequential(nn.Conv2d(22,24,1),nn.SiLU(),
            nn.Conv2d(24,20,3,padding=1,padding_mode='replicate'),nn.SiLU(),
            nn.Conv2d(20,12,3,padding=1,padding_mode='replicate'),nn.SiLU(),
            nn.Conv2d(12,1,1))
    def forward(self,x):
        z=(torch.log1p(x)-self.mean)/self.sd
        return self.net(z.permute(0,3,1,2))[:,0]

def load_heat(path):
    m=Heat()
    with np.load(path,allow_pickle=False) as d:
        m.load_state_dict({k:torch.from_numpy(d[k]) for k in d.files})
    return m.eval()

def window(values,w,h):
    # Bilinear interpolation is separable. Sum 336 rows/columns successively,
    # evaluating every valid integer location without storing a native heatmap.
    def integral(z,dim):
        x=cv2.resize(z,(dim,z.shape[0]),interpolation=cv2.INTER_LINEAR)
        c=np.pad(np.cumsum(x,axis=1,dtype=np.float64),((0,0),(1,0)))
        return (c[:,SIDE:]-c[:,:-SIDE]).T.copy()
    horizontal=integral(np.ascontiguousarray(values,dtype=np.float64),w)
    best=(-np.inf,0,0)
    for i in range(0,len(horizontal),256):
        z=integral(horizontal[i:i+256],h)
        y,x=np.unravel_index(z.argmax(),z.shape)
        if z[y,x]>best[0]: best=(z[y,x],int(x+i),int(y))
    return best[1:]

@torch.inference_mode()
def heat_pick(im,net):
    h=net(torch.from_numpy(dense_maps(im))[None]).sigmoid()[0].numpy()
    return window(h,*im.size)

