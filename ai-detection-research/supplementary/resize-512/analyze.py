"""Report frozen operating points and post-hoc matched FPR on paired, fixed image IDs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"transfer-peers"))
import compare as previous
from compare import ab
COLS=ab.fit.COLS+["probe_views"]
NAMES=["full","norm_only","scores","route_ref","swinv2",*previous.PEERS]


def read_scores(name):
    f=pd.read_csv(HERE/(name+".csv.gz"),float_precision="round_trip")
    assert not f.duplicated(["mode","example_id"]).any()
    return {k:d.set_index("example_id").sort_index() for k,d in f.groupby("mode")}


def frames(preview):
    data=previous.get_inputs("validation").sort_values("example_id").reset_index(drop=True)
    data.index=data.example_id.to_numpy()
    assert data.index.tolist()==list(range(1200))
    assert data.groupby(["family","label"]).size().eq(200).all()
    assert data.groupby("photo").label.sum().eq(1).all() and data.photo.nunique()==600
    gen=data.family.eq("generation")
    local=data.family.eq("local-edit")
    large=local & data.width.eq(1024)
    changed=gen|large
    assert large.sum()==100 and data.loc[large,"label"].eq(1).all()
    assert changed.sum()==500
    tables=read_scores("cascade")
    meta=["photo","width","height","rgb_sha"]
    assert tables["resized"].index.equals(data.index)
    assert tables["before_jpeg"].index.equals(data[large].index)
    assert tables["original"].index.equals(data[changed].index)
    for k,t in tables.items():
        assert t.photo.equals(data.loc[t.index,"photo"])
    resized=tables["resized"]
    assert resized.loc[gen|local,["width","height"]].eq(512).all().all()
    assert (resized.loc[~changed,["width","height"]]==data.loc[~changed,["width","height"]]).all().all()
    assert (tables["original"][["width","height"]]==data.loc[changed,["width","height"]]).all().all()
    assert (resized.loc[changed,"rgb_sha"]!=tables["original"].rgb_sha).all()
    assert np.isfinite(resized[COLS]).all().all()
    peers=[]
    for peer in previous.PEERS:
        if preview and not (HERE/(peer+".csv.gz")).exists():
            continue
        scores=read_scores(peer)
        assert set(scores)=={"resized","before_jpeg"}
        for k,t in scores.items():
            pd.testing.assert_frame_equal(t[meta],tables[k][meta])
            tables[k][peer]=t.score
        data[peer]=previous.get_peer("validation",data,peer)[0]
        tables["original"][peer]=data.loc[changed,peer]
        peers.append(peer)
    def overlay(d,source):
        out=d.copy()
        cols=["width","height",*COLS,*peers]
        out.loc[source.index,cols]=source[cols]
        return out
    test=overlay(data,resized)
    gpu_base=overlay(test,tables["original"])
    assert np.isfinite(test[COLS+peers]).all().all()
    return dict(archive=data,original=gpu_base,resized=test,
                before_jpeg=overlay(test,tables["before_jpeg"]),
                edits_only=overlay(gpu_base,resized.loc[large]),
                generation_only=overlay(gpu_base,resized.loc[gen])),peers,changed


def boot(d,all_scores,cuts,reps=2000):
    # Pair by photo, stratified by task. Redraw the same pairs for all systems and views.
    groups,photos=pd.factorize(d.photo)
    assert len(photos)==600 and d.groupby("photo").family.nunique().max()==1
    rng=np.random.default_rng(20261223)
    count=np.zeros((reps,len(photos)),dtype=np.int16)
    for task in sorted(d.family.unique()):
        ids=np.unique(groups[d.family.eq(task)])
        assert len(ids)==200
        count[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=reps)
    w=count[:,groups]
    y=d.label.to_numpy(bool)
    assert np.all(w[:,y].sum(1)==600) and np.all(w[:,~y].sum(1)==600)
    def draws(s,t):
        flag=s>t
        j=np.argsort(-s[~y],kind="stable")
        cum=np.cumsum(w[:,~y][:,j],axis=1,dtype=np.int32)
        cut=s[~y][j][(cum>30).argmax(axis=1)]
        return dict(accuracy=w[:,flag==y].sum(1)/1200,recall=w[:,flag&y].sum(1)/600,
                    fpr=w[:,flag&~y].sum(1)/600,matched_recall=(w[:,y]*(s[y][None,:]>cut[:,None])).sum(1)/600)
    sims={}
    points={}
    for panel in ["original","resized","before_jpeg"]:
        for k,s in all_scores[panel].items():
            sims[panel,k]=draws(s,cuts[k])
            points[panel,k]=previous.quality(y,s,cuts[k])
    contrasts=[]
    for k in all_scores["resized"]:
        contrasts.append(("resized",k,"original",k))
        if k!="full":
            contrasts.append(("resized","full","resized",k))
    contrasts.append(("before_jpeg","full","resized","full"))
    for a,m,b,p in contrasts:
        for metric in sims[a,m]:
            delta=sims[a,m][metric]-sims[b,p][metric]
            lo,hi=np.quantile(delta,[.025,.975])
            yield dict(panel=a,model=m,reference_panel=b,reference_model=p,metric=metric,
                       diff=points[a,m][metric]-points[b,p][metric],low=lo,high=hi,reps=reps)

def main():
    preview="--preview" in sys.argv
    panels,peers,changed=frames(preview)
    models,cuts=previous.fit_variants()
    prior=pd.read_csv(HERE.parent/"transfer-peers/comparison.csv").query("panel=='validation'").set_index("model")
    quality,task,execution,parity,flows=[],[],[],[],[]
    all_scores={}
    for panel,d in panels.items():
        scores={k:d[k].to_numpy(float) for k in ["swinv2",*peers]}
        y=d.label.to_numpy(bool)
        for k,(m,h,n) in models.items():
            res=ab.evaluate(m,d,h,n,bounds=True)
            calls,_=ab.exits(res,cuts[k])
            execution.append(dict(panel=panel,model=k,n=len(d),two_inputs=int(d.probe_views.eq(2).sum()),**calls))
            scores[k]=res[0]
        all_scores[panel]=scores
        subsets=d.groupby("family").indices
        subsets["without_swaps"]=np.flatnonzero(d.family.ne("face-swap"))
        for k,s in scores.items():
            t=cuts[k]
            result=previous.quality(y,s,t)
            if panel=="archive":
                for metric in result:
                    np.testing.assert_allclose(result[metric],prior.loc[k,metric],rtol=0,atol=1e-8)
            diag=result["r5_cut"]
            quality.append(dict(panel=panel,model=k,**result,matched_tp=int(((s>diag)&y).sum()),
                                matched_fp=int(((s>diag)&~y).sum())))
            for label,idx in subsets.items():
                yg,sg=y[idx],s[idx]
                task.append(dict(panel=panel,model=k,task=label,**previous.quality(yg,sg,t),
                                pooled_tp=int(((sg>diag)&yg).sum()),pooled_fp=int(((sg>diag)&~yg).sum())))
    base=panels["original"]
    test=panels["resized"]
    for k,s in all_scores["original"].items():
        t=cuts[k]
        for tag,mask in [("unchanged",~changed),("changed",changed)]:
            cur=s[mask]
            old=all_scores["archive"][k][mask]
            parity.append(dict(model=k,subset=tag,n=len(cur),max_abs_delta=float(abs(cur-old).max()),
                               mean_abs_delta=float(abs(cur-old).mean()),different=int(((old>t)!=(cur>t)).sum())))
        for (f,l),g in base.groupby(["family","label"]):
            idx=g.index
            y0=s[idx]>t
            y1=all_scores["resized"][k][idx]>t
            flows.append(dict(model=k,task=f,label=l,n=len(g),original=int(y0.sum()),resized=int(y1.sum()),
                              gained=int((~y0&y1).sum()),lost=int((y0&~y1).sum())))
    counts=pd.DataFrame(quality)
    print(counts[counts.panel.isin(["original","resized","before_jpeg"])][
        ["panel","model","tp","fp","accuracy","recall","fpr","matched_recall","matched_fpr"]].round(5).to_string(index=False))
    print(pd.DataFrame(parity).to_string(index=False))
    print(pd.DataFrame(execution).query("model=='full'").to_string(index=False))
    if not preview:
        per_method=[]
        fixed=cuts["full"]
        for (f,method),part in base.loc[base.label.eq(1)].groupby(["family","method"]):
            prob={k:all_scores[k]["full"][part.index]>fixed for k in ("original","resized","before_jpeg")}
            per_method.append(dict(task=f,method=method,n=len(part),
                                   **{k:int(v.sum()) for k,v in prob.items()},
                                   gained=int((~prob["original"]&prob["resized"]).sum()),
                                   lost=int((prob["original"]&~prob["resized"]).sum())))
        pd.DataFrame(per_method).to_csv(HERE/"method_counts.csv",index=False)
        tables=dict(summary=quality,by_task=task,cascade=execution,parity=parity,changes=flows,
                    intervals=list(boot(test,all_scores,cuts)))
        for k,records in tables.items():
            pd.DataFrame(records).to_csv(HERE/(k+".csv"),index=False)
        print("VERIFIED",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
