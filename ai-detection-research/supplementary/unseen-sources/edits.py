"""Public MLLM-Edit, natural originals and their BAGEL edits only."""
from pathlib import Path
import urllib.request as ur
import urllib.error
import time, csv, concurrent.futures, hashlib, sys, collections
S=Path('data/unseen-sources/stage')
U='https://huggingface.co/datasets/Zegkim/MLLM-Edit/resolve/f5c7e1a233a0135b76c1a04e4dc85234e0561145/MLLM-Edit-v1/Natural/BAGEL/'
def get(n):
    p=S/n
    if p.exists(): return True
    p.parent.mkdir(parents=True,exist_ok=True)
    for i in range(4):
        try:
            with ur.urlopen(U+n,timeout=60) as f: b=f.read()
            assert not n.endswith(('.png','.jpg')) or b.startswith((b'\x89PNG',b'\xff\xd8'))
            p.write_bytes(b)
            return True
        except Exception as e:
            if isinstance(e,urllib.error.HTTPError) and e.code==404:
                if n.startswith('Real/') and n.endswith('.png'): return get(n[:-4]+'.jpg')
                print('Not found',n,flush=True)
                return False
            if i==3: print(n,str(e)[:76],flush=True)
            else: time.sleep(2**i*2)
    return False
def key(n): return hashlib.sha256(('unseen-v1/'+n).encode()).hexdigest()
def original(name):
    if any(t in name for t in ('_Chameleon_','_OpenImages_','_SEED-Data-Edit_')):
        return name[:-4]+'.jpg'
    return name

def pick(limit):
    rows=list(csv.DictReader((S/'BAGEL.csv').open(encoding='utf-8-sig')))
    by=collections.defaultdict(list)
    for x in sorted(rows,key=lambda x:key(x['name'])):
        if x['dataset'] in ('AFHQv2','sun397','chameleon','seeddata','lsun','OpenImagesV7'):
            by[x['subtype']].append(x)
    return [by[t][i] for i in range(limit) for t in sorted(by)]
if __name__=='__main__':
    assert get('BAGEL.csv')
    files=[kind+'/'+(original(x['name']) if kind=='Real' else x['name']) for x in pick(int(sys.argv[1])) for kind in ('Real','Tamper')]
    with concurrent.futures.ThreadPoolExecutor(7) as ex:
        for i,k in enumerate(ex.map(get,files),1):
            if i%30==0: print('Downloaded',i,'of',len(files),flush=True)

