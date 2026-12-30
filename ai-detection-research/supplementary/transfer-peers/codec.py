"""Additional archived JPEG / WebP cases on the 360 images, run on the original server."""
import pandas as pd
import numpy as np
from compare import HERE, ab, get_inputs, quality
from pathlib import Path
from hashlib import sha256
m=Path("results/adaptive-image-router/ablation/probe-center")
base=get_inputs("new")
thresholds={"full":ab.Fusion().threshold, "omniaid-dino-v2":.41249454, "swinv2":.018052515}
cases=[]
for view in ("new","jpeg65","webp50"):
    d=pd.read_csv(m/(view+".csv"))
    t=pd.read_csv(m/"orientation/select2"/(view+"-guided.csv"),index_col=0)
    assert d.index.equals(t.index)
    photo=d.photo.map(lambda p:sha256(p.encode()).hexdigest()[:20])
    assert base.photo.equals(photo) and d.label.equals(base.label) and d.family.equals(base.family)
    if view=="new":
        np.testing.assert_allclose(t.score,base.expected_score,atol=1e-8)
    for k,s in {"full":t.score,"omniaid-dino-v2":d.dino,"swinv2":d.swinv2}.items():
        cases.append(dict(panel=view,model=k,n=len(d),**quality(d.label.to_numpy(bool),s.to_numpy(),thresholds[k])))
out=pd.DataFrame(cases)
out.to_csv(HERE/"reencoded360.csv",index=False)
print(out[["panel","model","tp","fp","accuracy","recall","fpr","matched_recall"]].round(4).to_string(index=False))

