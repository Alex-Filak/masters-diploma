"""Join the published score archives to server image paths by frozen row order."""
from pathlib import Path
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent
PK=HERE.parents[1]
P=Path('results/adaptive-image-router/ablation/probe-center')
B=Path('results/balanced-validation')
U=HERE.parent/'unseen-sources'
NAMES=('primary','balanced','unseen','external','new')
N={'primary':(4703,1718),'balanced':(1200,287),'unseen':(900,41),'external':(960,149),'new':(360,72)}
def read(p):
    return pd.read_csv(p,float_precision='round_trip')
def archive(k):
    if k in ('primary','external','new'):
        d=read(PK/'results/cascade'/(k+'.csv.gz'))
    elif k=='balanced':
        a=HERE.parent/'balanced-validation/results/validation.csv.gz'
        d=read(a if a.exists() else B/'validation.csv.gz')
    else:
        d=read(U/'manifest.csv').merge(read(U/'cascade.csv.gz'),on=['example_id','sha256'],validate='one_to_one')
    assert len(d)==N[k][0] and d.example_id.is_unique and d.example_id.is_monotonic_increasing
    ok=(d.face_count==0)&(d[['width','height']].min(axis=1)>=336)&(d[['width','height']].max(axis=1)>=672)
    assert ok.sum()==N[k][1]
    d['eligible']=ok
    return d

def paths(k, medium=False):
    d=archive(k)
    if k in ('primary','external','new'):
        f=read(P/(k+'.csv'))
        if k=='primary':
            np.testing.assert_array_equal(f.index[f.role=='test'],d.example_id)
            f=f[f.role=='test'].reset_index(drop=True)
        for col in ['label','family','width','height','face_count']:
            np.testing.assert_array_equal(f[col],d[col],err_msg=col+' '+k)
        np.testing.assert_allclose(f.swinv2,d.swinv2,atol=1e-6)
        d['path']=f.path
        d['view']=f.view
        if k=='primary':
            d['mask']=[str(Path(s).parent.parent/'mask'/Path(s).name.split('_flux1filldev_')[0]) if u=='TGIF2-FLUX-Fill' and y else ''
                       for s,u,y in zip(f.path,f.source,f.label)]
    elif k=='balanced':
        f=read(B/'manifest.csv')
        for col in ['label','family','photo','example_id','view']:
            np.testing.assert_array_equal(f[col],d[col])
        d['path']=f.path
    else:
        d['path']=['data/unseen-sources/images/%04d.jpg'%i for i in d.index]
        d['view']='native'
    d['panel']=k
    if medium:
        edge=d[["width","height"]]
        return d[(d.face_count==0)&(edge.min(axis=1)>=336)&edge.max(axis=1).between(337,671)].copy()
    return d[d.eligible].copy()
def eligible():
    d=pd.concat([paths(k) for k in NAMES],ignore_index=True)
    assert len(d)==2267
    return d
