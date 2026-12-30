from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from scripts.balanced_validation.freeze import refs,read,write
out=Path('data/unseen-sources/stage/references.csv')
rows=[dict(raw=a,pixel=b,phash=str(c)) for a,b,c in refs().values()]
for r in read('results/balanced-validation/manifest.csv'):
    for pre in ('','q65_'):
        rows.append(dict(raw=r['sha256'],pixel=r[pre+'pixel'],phash=str(int(r[pre+'phash'],16))))
write(out,rows)
print(len(rows),flush=True)
