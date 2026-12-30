"""Recreate the calibration columns from the original server archives on Nostradamus."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
cache = Path("results/adaptive-image-router/ablation/probe-center")
v = cache / "orientation/select2"
p = pd.read_csv(cache / "primary.csv")
cal = p.query("role=='cal'").copy()
assert len(cal)==103 and (cal.label==0).all()
def uid(s):
    return sha256(str(s).encode()).hexdigest()[:20]
cal["photo"] = cal.photo.map(uid)
cal["probe_original"] = cal.probe
use = cal.face_count.eq(0) & cal.second.notna()
cal.loc[use, "probe_original"] = np.maximum(cal.loc[use,"probe"],cal.loc[use,"second"])
cal["probe_cnn"] = cal.probe.copy()
choices = pd.read_csv(v / "primary-choices.csv",index_col=0)
corners = pd.read_csv(v / "primary-scores.csv",index_col=0)
assert choices.index.equals(corners.index)
print("Calibration IDs, second candidates, available",len(cal),use.sum(),sum(cal.index[use].isin(choices.index)))
if cal.index[use].isin(choices.index).all():
    for idx in cal.index[use]:
        assert corners.at[idx,'path']==cal.at[idx,'path']
        c = choices.at[idx,'mask_opposite_first']
        o = choices.at[idx,'mask_opposite_second']
        other = cal.at[idx,'probe'] if max(cal.at[idx,'width'],cal.at[idx,'height'])>=672 else corners.at[idx,o]
        cal.at[idx,'probe_cnn'] = max(other, corners.at[idx,c])
else:
    cal["probe_cnn"]=np.nan
dst = cal[['photo','probe','probe_original','probe_cnn']]
assert dst.photo.is_unique
dst.to_csv(here/'calibration.csv',index=False)
print(dst.describe().to_string())
