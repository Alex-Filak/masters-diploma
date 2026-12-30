"""Reproduce the head-to-head comparison from the saved numerical files. No images needed."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
PK=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"cascade-inputs"))
import run as ab

B=Path(os.environ.get("BALANCED_RESULTS",str(HERE.parent/"balanced-validation/results")))
if not B.is_dir():
    B=Path("results/balanced-validation")
PEERS=["omniaid-dino-v2","omniaid-clip-v2","venus"]
PANELS=["validation","external","new","jpeg65"]


def get_inputs(panel):
    if panel in ("validation","jpeg65"):
        return pd.read_csv(B/(panel+".csv.gz"),float_precision="round_trip")
    return ab.replay.inputs(panel)


def get_peer(panel,d,peer):
    s=pd.read_csv(HERE/(peer+".csv"),float_precision="round_trip")
    assert len(s)==2920 and np.array_equal(s.row_id,np.arange(len(s)))
    if panel=="jpeg65":
        keep=(s.panel=="jpeg65-extra")|((s.panel=="validation")&(s.family!="generation"))
    else:
        keep=s.panel==panel
    sub=s[keep].set_index("example_id",verify_integrity=True).loc[d.example_id]
    assert len(sub)==len(d) and np.isfinite(sub.score).all()
    for col in ["label","family"]:
        np.testing.assert_array_equal(sub[col].to_numpy(),d[col].to_numpy())
    if panel!="external":
        np.testing.assert_array_equal(sub.cluster_id.to_numpy(),d.photo.to_numpy())
    return sub.score.to_numpy(),sub.cluster_id.to_numpy()


def fit_variants():
    split=ab.fit.splits()
    calibration=ab.calibration(split["calibration"])["original"]
    models={k:ab.refit(split["fit"],k) for k in ["all","none"]}
    configs={k:(models[h],h,n) for k,h,n in ab.CONFIGS if k in ["full","norm_only","scores","route_ref"]}
    cuts={k:ab.cutoff(ab.evaluate(m,calibration,h,n)) for k,(m,h,n) in configs.items()}
    cuts["swinv2"]=ab.cutoff(split["calibration"].swinv2)
    ref=ab.read("runtime/competitors.csv").query("panel=='pooled'").set_index("model")
    for p in PEERS:
        cuts[p]=ref.loc["Venus-DefakerOne2" if p=="venus" else p,"cut"]
    return configs,cuts


def quality(y,s,t):
    out=ab.quality(y,s,t)
    g=s>t
    assert out["matched_fpr"]<=.05+1e-10
    return dict(pos=int(y.sum()),neg=int((~y).sum()),tp=int((g&y).sum()),fp=int((g&~y).sum()),
                fixed_cut=t,r5_cut=ab.cutoff(s[~y]),**out)


def bootstrap(d,group,scores,cuts,n=2000):
    # Entire clusters move together. Family-stratified sampling with shared draws.
    y=d.label.to_numpy(bool)
    code,_=pd.factorize(group)
    family=d.family.to_numpy()
    strata=[np.unique(code[family==k]) for k in sorted(set(family))]
    assert sum(map(len,strata))==len(set(code))
    rng=np.random.default_rng(20261223)
    count=np.zeros((n,len(set(code))),np.int16)
    for ids in strata:
        for i in range(n):
            np.add.at(count[i],rng.choice(ids,len(ids),replace=True),1)
    w=count[:,code]
    a=w.sum(axis=1)
    pos=w[:,y].sum(axis=1)
    neg=a-pos
    assert min(pos)>0 and min(neg)>0
    metrics={}
    for k,s in scores.items():
        good=(s>cuts[k])==y
        acc=w[:,good].sum(axis=1)/a
        j=np.argsort(-s[~y],kind="stable")
        # Score of the first negative beyond the 5% budget. Strict > handles ties.
        sz=np.cumsum(w[:,~y][:,j],axis=1,dtype=np.int32)
        cut=s[~y][j][(sz>(neg//20)[:,None]).argmax(axis=1)]
        matched=(w[:,y]*(s[y][None,:]>cut[:,None])).sum(axis=1)/pos
        metrics[k]={"accuracy":acc,"matched_recall":matched}
    point={k:quality(y,s,cuts[k]) for k,s in scores.items()}
    for k in ["full","norm_only","scores"]:
        for peer in [p for p in [*PEERS,"swinv2"] if p in scores]:
            for name in metrics[k]:
                delta=metrics[k][name]-metrics[peer][name]
                lo,hi=np.quantile(delta,[.025,.975])
                yield dict(model=k,peer=peer,metric=name,delta=point[k][name]-point[peer][name],
                           lo=lo,hi=hi,clusters=len(set(code)),n_resamples=n)

def main():
    variants,cuts=fit_variants()
    summary,detail,intervals=[],[],[]
    preview="--preview" in sys.argv
    prefix="partial-" if preview else ""
    prior=ab.read("cascade/panels.csv").set_index("panel")
    for panel in PANELS:
        d=get_inputs(panel)
        y=d.label.to_numpy(bool)
        scores={"swinv2":d.swinv2.to_numpy()}
        for name,(m,h,n) in variants.items():
            scores[name]=ab.evaluate(m,d,h,n)
        if panel in ("external","new"):
            np.testing.assert_allclose(scores["full"],d.expected_score,atol=1e-8,rtol=0)
        elif panel=="validation":
            ref=quality(y,scores["full"],cuts["full"])
            assert ref["tp"]==228 and ref["fp"]==47 and round(600*ref["matched_recall"])==176
        ids=None
        for k in PEERS:
            if preview and not (HERE/(k+".csv")).is_file():
                continue
            scores[k],clusters=get_peer(panel,d,k)
            if ids is not None:
                np.testing.assert_array_equal(ids,clusters)
            ids=clusters
        for k,s in scores.items():
            t=cuts[k]
            overall=quality(y,s,t)
            if k=="full" and panel in ("external","new"):
                for col in ["accuracy","recall","fpr"]:
                    np.testing.assert_allclose(overall[col],prior.loc[panel,col])
            if panel=="new" and k=="omniaid-dino-v2":
                assert (overall["tp"],overall["fp"])==(76,23)
            summary.append(dict(panel=panel,model=k,n=len(d),**overall))
            pooled_cut=ab.cutoff(s[~y])
            groups=d.groupby("family").indices.copy()
            groups["without_face_swap"]=np.flatnonzero(d.family!="face-swap")
            for family,ii in groups.items():
                yg,sg=y[ii],s[ii]
                detail.append(dict(panel=panel,model=k,family=family,
                        recall_at_pooled_cut=(sg[yg]>pooled_cut).mean(),
                        fpr_at_pooled_cut=(sg[~yg]>pooled_cut).mean(),
                        **quality(yg,sg,t)))
        if ids is not None:
            for q in bootstrap(d,ids,scores,cuts):
                intervals.append(dict(panel=panel,**q))
    table=pd.DataFrame(summary)
    print(table[["panel","model","tp","fp","accuracy","recall","fpr","matched_recall","matched_fpr"]].round(4).to_string(index=False))
    folder=HERE if not preview else Path(sys.argv[sys.argv.index("--preview")+1])
    table.to_csv(folder/(prefix+"comparison.csv"),index=False)
    pd.DataFrame(detail).to_csv(folder/(prefix+"by-task.csv"),index=False)
    pd.DataFrame(intervals).to_csv(folder/(prefix+"paired-differences.csv"),index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

