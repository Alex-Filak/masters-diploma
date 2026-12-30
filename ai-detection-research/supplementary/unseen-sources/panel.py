"""Build the external evaluation panel without loading a detector or reading a new score."""
import sys,collections,json,zipfile
from pathlib import Path
from io import BytesIO
import pyarrow.parquet as pq
from PIL import Image,ImageOps
from edits import S,original,pick,key
sys.path.insert(0,str(Path.cwd()))
from scripts.balanced_validation.freeze import signature,read,sha,write

OUT=Path(__file__).resolve().parent
DATA=S.parent
IM=DATA/'images'
SIZE=336
N=150
G={4:'Midjourney',6:'SD15',8:'Wukong'}
F=Image.Resampling.LANCZOS
def image(b,rotate=True):
    with Image.open(BytesIO(b)) as im:
        return (ImageOps.exif_transpose(im) if rotate else im).convert('RGB')

def generation():
    by=collections.defaultdict(list)
    for batch in pq.ParquetFile(S/'gen0.parquet').iter_batches(48):
        for r in batch.to_pylist():
            g=r['generator']
            if g in G or g==0:
                assert r['label']==int(g!=0)
                c=r['image']
                by[g].append((c['path'],c['bytes']))
    def valid(real):
        for n,b in sorted(by[real],key=lambda t:key(t[0])):
            if min(Image.open(BytesIO(b)).size)>=SIZE:
                yield (n,b)
    reals=iter(valid(0))
    for g,m in G.items():
        for fake in valid(g):
            yield m,'Tiny-GenImage','ImageNet',next(reals),fake,{}
def edits():
    for x in pick(60):
        name=x['name']
        a=S/'Real'/original(name)
        b=S/'Tamper'/name
        assert a.exists() and b.exists()
        yield x['subtype'],'MLLM-Edit',x['dataset'],(a.name,a.read_bytes()),(b.name,b.read_bytes()),{}
def face():
    with zipfile.ZipFile(S/'wiki.zip') as wiki, zipfile.ZipFile(S/'insight.zip') as ins:
        for x in read(S/'matches.csv'):
            a,b=x['real'],x['fake']
            yield 'InsightFace','DeepFakeFace','IMDB-WIKI',(a,wiki.read(a)),(b,ins.read(b)),x
def packet(fam,a,b):
    if fam=='generation':
        return [ImageOps.fit(x,(SIZE,SIZE),method=F) for x in (a,b)]
    if fam=='face-swap':
        if min(*a.size,*b.size)<SIZE: return
        return [x.resize((SIZE,SIZE),F) for x in (a,b)]
    if abs((a.width/a.height)/(b.width/b.height)-1)>.05: return
    w,h=min(a.width,b.width),min(a.height,b.height)
    if min(w,h)<256: return
    scale=min(1.,1024/max(w,h))
    return [x.resize((round(w*scale),round(h*scale)),F) for x in (a,b)]
def jpeg(x):
    buf=BytesIO()
    x.save(buf,'JPEG',quality=90,subsampling=2)
    return buf.getvalue()

def build(preview=False):
    prior=read(S/'references.csv')
    raw={x['raw'] for x in prior}
    pixels={x['pixel'] for x in prior}
    pixels.update(r['rgb_sha'] for r in read(OUT.parent/'resize-512/cascade.csv.gz'))
    prev={int(x['phash']) for x in prior}
    # Radius-four matches must share at least one of five disjoint bit segments.
    buckets=collections.defaultdict(set)
    def bins(h):
        return [(i,(h>>i)&8191) for i in range(0,64,13)]
    def include(h):
        for k in bins(h): buckets[k].add(h)
    def seen(h):
        return any((h^g).bit_count()<=4 for k in bins(h) for g in buckets[k])
    for h in prev: include(h)
    rows,private,ids=[],[],set()
    reject=collections.Counter()
    if not preview: IM.mkdir(exist_ok=True)
    for fam,gen,quota in [('generation',generation,N//3),('local-edit',edits,N//3),('face-swap',face,N)]:
        if preview and fam=='face-swap' and not (S/'matches.csv').exists(): continue
        counter=collections.Counter()
        for kind,src,base,real,fake,meta in gen():
            if counter[kind]>=quota: continue
            if fam=='face-swap':
                identity=Path(real[0]).name.split('_')[0]
                if identity in ids: continue
            pair=[real,fake]
            orig=[image(b,fam!='face-swap') for n,b in pair]
            views=packet(fam,*orig)
            if not views:
                reject[fam+'-size']+=1
                continue
            assert views[0].size==views[1].size
            data=[jpeg(x) for x in views]
            initial=[signature(x) for x in orig]
            final=[signature(image(x)) for x in data]
            sigs=initial+final
            rawhash=[sha(b) for _,b in pair]+[sha(b) for b in data]
            if final[0][0]==final[1][0]:
                reject['identical']+=1
                continue
            if any(k in raw for k in rawhash) or any(p in pixels or seen(h) for p,h in sigs):
                reject[fam+'-overlap']+=1
                continue
            for p,h in sigs:
                pixels.add(p)
                include(h)
            raw.update(rawhash)
            if fam=='face-swap': ids.add(identity)
            counter[kind]+=1
            photo='source-%04d'%(len(rows)//2)
            for y,(name,_) in enumerate(pair):
                eid='%04d'%len(rows)
                rows.append(dict(example_id=eid,photo=photo,family=fam,source=src,base=base,
                                 method=kind,label=y,width=views[y].width,height=views[y].height,
                                 original_sha256=rawhash[y],sha256=rawhash[2+y],pixel=final[y][0],
                                 scene_error=meta.get('stable_mae','')))
                private.append(dict(example_id=eid,source=src,filename=name))
                if not preview: (IM/(eid+'.jpg')).write_bytes(data[y])
            if sum(counter.values())==N: break
        print(fam,dict(counter),dict(reject),flush=True)
        if not preview: assert sum(counter.values())==N
    if preview: return
    assert len(rows)==6*N
    write(DATA/'private.csv',private)
    write(OUT/'manifest.csv',rows)
    pin=['evaluate.py','panel.py','scenes.py','edits.py','fetch.sh','references.py','../transfer-peers/comparison.csv','../cascade-inputs/run.py',
         '../../src/ai_cascade/fusion.py','../../src/ai_cascade/detector.py','../../src/ai_cascade/experts.py','../../src/ai_cascade/selector.py']
    pin+=['../../src/ai_cascade/resources/'+p for p in ('model.json','reference.npz','selector.npz','weights.json')]
    seal=dict(n=len(rows),manifest_sha256=sha((OUT/'manifest.csv').read_bytes()),historical_records=len(prior),rejected=reject,
              files={p:sha((OUT/p).read_bytes()) for p in pin})
    (OUT/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    print('SEALED',len(rows),seal['manifest_sha256'],flush=True)
if __name__=='__main__':
    build('--preview' in sys.argv)
