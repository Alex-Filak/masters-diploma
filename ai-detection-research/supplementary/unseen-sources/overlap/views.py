"""Check images after the old pipeline's JPEG and WebP preprocessing too."""
from index import *
from scripts.adaptive_image_router.router_data import load_view
def view(row):
    p,v=row
    return signature(load_view(p,v))

if __name__=='__main__':
    new=read(HERE.parent/'manifest.csv')
    s={i['pixel'] for i in new}
    m=read(A/'dataset-inventory/membership.csv.gz')
    stages=['fusion-fit-total','fusion-selection','comparison-cal-genuine','comparison-test']
    views=sorted({(x['path'],x['view']) for x in m if x['stage'] in stages})
    assert all(v in {'native','instagram','jpeg65','webp50'} for p,v in views)
    with Pool(4) as pool:
        out=dict(zip(views,pool.imap(view,views,chunksize=8),strict=True))
    print(len(out),flush=True)
    hh=np.load(S/'newh.npy')
    rows=[]
    for k in stages:
        z=[out[(x['path'],x['view'])] for x in m if x['stage']==k]
        a=np.array([v[1] for v in z],np.uint64)
        nearest=[int(np.bitwise_count(a^q).min()) for q in hh]
        rows.append(dict(role=k,views=len(z),identical_rgb=len(s&{v[0] for v in z}),min_phash=min(nearest[:900]),min_mirror=min(nearest[900:])))
    print(rows)
    write(HERE/'views.csv',rows)
