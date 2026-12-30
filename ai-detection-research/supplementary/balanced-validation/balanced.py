"""Reproduce the balanced panel analysis with the existing ai-detection-research package.
Run from the root of deepfake-routing. Raw images are never opened here.
"""
from pathlib import Path
import hashlib, itertools, json, os, sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PK=Path(os.environ.get("CASCADE_PACKAGE","ai-detection-research")).resolve()
sys.path[:0]=[str(PK/"src"),str(PK),str(Path.cwd())]
from ai_cascade.fusion import Fusion, logit
from experiments import fit, replay
from experiments.analysis import cutoff, rates, quality, read

O=Path(os.environ.get("BALANCED_RESULTS","results/balanced-validation"))
FAMILIES=("generation","face-swap","local-edit")
METHODS=("bounded","confidence","ridge","trees","mlp")
ORDERS=["".join(z) for z in itertools.permutations("PES")]
SUBSETS=(1,2,4,3,5,6,7)
DIMS=["generation","face-swap","local-edit"]
COUNT=replay.COUNT

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(table,filename):
    f=O/filename
    tmp=f.with_suffix(".tmp")
    table.to_csv(tmp,index=False,compression=dict(method="gzip",mtime=1) if filename.endswith(".gz") else None)
    tmp.replace(f)

def stats(d, yhat):
    y=d.label.to_numpy(bool)
    results=rates(y,yhat)
    tp=int((y&yhat).sum())
    fp=int((~y&yhat).sum())
    results.update(n=len(y),tp=tp,fp=fp,fn=int(y.sum())-tp,tn=int((~y).sum())-fp,
                   f1=2*tp/max(1,tp+fp+int(y.sum())))
    for fam in FAMILIES:
        results[fam]=float(yhat[(d.family.to_numpy()==fam)&y].mean())
    results["macro"]=float(np.mean([results[k] for k in FAMILIES]))
    return results

def model_fit(train):
    x=train[fit.COLS].to_numpy(float)
    ref=x[train.reference]
    q=np.array([np.quantile(logit((ref[ref[:,0]>0] if j==1 else ref)[:,7+j]),[.5,.95]) for j in range(3)])
    scale=(q[:,1],np.maximum(q[:,1]-q[:,0],.45))
    heads={mask:fit.fit_pair(x,train.label.to_numpy(),fit.weights(train),mask)
           for mask in SUBSETS if mask.bit_count()>1}
    return scale,heads

def all_scores(frame,fitted):
    scale,heads=fitted
    x=frame[fit.COLS].to_numpy(float)
    for mask in SUBSETS:
        for method,s in fit.predictions(x,mask,heads.get(mask),scale).items():
            assert np.isfinite(s).all()
            yield (mask,method),s

def subset(mask):
    return "+".join(k for i,k in enumerate(("SwinV2","Effort","PROBE")) if mask&(1<<i))

def selection(d,fit_result,controls):
    y=d.label.to_numpy(bool)
    scores=dict(all_scores(d.assign(probe=d.probe_single),fit_result))
    rows=[]
    for (m,method),s in scores.items():
        t=cutoff(s[~y])
        fixed=cutoff(controls[m,method])
        a=stats(d,s>t)
        assert a["fp"]<=30 and abs(a["macro"]-a["recall"])<1e-12
        r=quality(y,s,fixed)
        rows.append(dict(mask=m,subset=subset(m),method=method,validation_threshold=t,**a,
                         auroc=r["auroc"],calibration_threshold=fixed,
                         **{"fixed_"+k:r[k] for k in ("accuracy","recall","precision","fpr")}))
    # Each stratum has exactly 200 positives. Integer TP avoids floating-point tie breaks.
    table=pd.DataFrame(rows).sort_values("tp",ascending=False,kind="stable").reset_index(drop=True)
    table["winner"]=~table["mask"].duplicated()
    table["accuracy_winner"]=~table.sort_values("accuracy",ascending=False,kind="stable")["mask"].duplicated()
    table["best_overall"]=table.index==0
    table["best_accuracy"]=table.accuracy.eq(table.accuracy.max())
    assert len(table)==15
    return table,scores

def holdout(d,fit_result,sel):
    scores=dict(all_scores(d,fit_result))
    rows=[]
    for r in sel.itertuples():
        s=scores[r.mask,r.method]
        t=r.calibration_threshold
        for label,idx in [("pooled",np.ones(len(d),bool))]+[(f,d.family.eq(f).to_numpy()) for f in FAMILIES]:
            metrics=quality(d.label.to_numpy()[idx],s[idx],t)
            alt=rates(d.label.to_numpy()[idx],s[idx]>r.validation_threshold)
            rows.append(dict(mask=r.mask,subset=r.subset,method=r.method,panel=label,winner=r.winner,
                             best_overall=r.best_overall,threshold=t,**metrics,
                             **{"transferred_"+k:v for k,v in alt.items()}))
    table=pd.DataFrame(rows)
    old=read("fusion/one-crop-all.csv")
    merged=table.merge(old,on=["panel","mask","method"],validate="one_to_one")
    assert len(merged)==60
    for col in ("accuracy","recall","fpr","precision","matched_recall"):
        np.testing.assert_allclose(merged[col+"_x"],merged[col+"_y"],atol=1e-10)
    return table

def export_controllers(label,d,x,model):
    """Only this step needs the original server models. Cache numeric outputs for replay."""
    path=O/(label+"-controllers.npz")
    key=hashlib.sha256(np.ascontiguousarray(x,dtype="float64").tobytes()).hexdigest()
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if str(z["digest"])==key:
                return dict(z)
    import pickle
    sys.path.insert(0,str(Path("scripts/adaptive_image_router/ablation").resolve()))
    import order_stop_grid as og
    from common import read_policy
    with (og.DEST/"controllers.pkl").open("rb") as f:
        env=pickle.load(f)
    bundle=read_policy()[0]["model"]
    assert abs(model.threshold-env["cut"])<1e-12
    data={"digest":np.asarray(key)}
    for policy in METHODS[1:]:
        state=og.prepare(policy,x,env,bundle)
        assert np.array_equal(state["ref"],model.interval(x,7)[0]>model.threshold)
        for mask,(decision,confidence) in state["lut"].items():
            data[f"{policy}_{mask}_decision"]=decision
            data[f"{policy}_{mask}_confidence"]=confidence
    np.savez_compressed(path,**data)
    return data

def make_replay(name,d):
    x=d[fit.COLS].to_numpy(float)
    f=Fusion()
    if "expected_score" not in d:
        d=d.assign(expected_score=f.interval(x,7)[0])
    r=replay.Replay(d)
    r.alternatives=export_controllers(name,d,x,f)
    return r

def sweep(r,method,order):
    """Scan all attainable cutoffs, including never exit. Zero development disagreements only."""
    if method=="bounded":
        return .5
    seen=np.zeros_like(r.end)
    stages=[]
    for key in order:
        bit=replay.BITS[key]
        live=(r.end&bit)!=0
        seen[live]|=bit
        for mask in np.unique(seen[live&(seen!=r.end)]):
            p,c=r.partial(method,mask)
            ids=np.flatnonzero(live&(seen==mask)&(seen!=r.end))
            stages.append((ids,np.asarray(p[ids],bool),np.asarray(c[ids],float),int(COUNT[mask])))
    cf=np.concatenate([s[2] for s in stages])
    assert np.isfinite(cf).all()
    thresholds=np.unique(np.r_[cf,np.inf])[::-1]
    best=(np.inf,0)
    for i in range(0,len(thresholds),128):
        ts=thresholds[i:i+128]
        active=np.ones((len(ts),len(r.end)),bool)
        errors=np.zeros(len(ts),int)
        saved=np.zeros(len(ts),int)
        for ids,p,c,k in stages:
            take=active[:,ids]&(c[None,:]>=ts[:,None])
            errors+=(take&(p!=r.ref[ids])).sum(axis=1)
            saved+=(take*(COUNT[r.end[ids]]-k)).sum(axis=1)
            active[:,ids]&=~take
        feasible=np.flatnonzero(errors==0)
        if len(feasible):
            j=feasible[np.argmax(saved[feasible])]
            best=min(best,(-int(saved[j]),-float(ts[j])))
    t=-best[1]
    flags,use=r.run(order,method,t)
    assert np.array_equal(flags,r.ref) and COUNT[use].sum()-COUNT[r.end].sum()==best[0]
    return t

def grid(r,d,selection=None):
    rows=[];uses={};frozen=selection is not None
    if frozen:
        lookup=selection.set_index(["policy","order"])
    def add(policy,order,t,flags,use,winner):
        calls=COUNT[use]
        changed=int((flags!=r.ref).sum())
        if policy in ("bounded","anchor") or not frozen:
            assert changed==0
        eligible=int(COUNT[r.end].sum())
        rows.append(dict(policy=policy,order=order,threshold=t,eligible=eligible,
                         calls=int(calls.sum()),saved=1-calls.sum()/eligible,
                         early=(use!=r.end).mean(),mean_calls=calls.mean(),
                         early_count=int((use!=r.end).sum()),changed=changed,winner=winner,
                         **stats(d,flags)))
        uses[policy,order]=calls
    for policy in METHODS:
        start=len(rows)
        for order in ORDERS:
            if frozen:
                point=lookup.loc[policy,order]
                t=point.threshold
                win=bool(point.winner)
            else:
                t=sweep(r,policy,order)
                win=False
            flags,use=r.run(order,policy,t)
            add(policy,order,t,flags,use,win)
        if not frozen:
            min(rows[start:],key=lambda a:a["calls"])["winner"]=True
    add("exhaustive","all",np.nan,r.ref,r.end,False)
    z=(logit(r.x[:,9])-r.norm[:,0])/r.norm[:,1]
    cfg=r.policy.config
    take=(z-cfg["down"]>r.policy.threshold+1e-8)|(z+cfg["up"]<=r.policy.threshold-1e-8)
    flags=np.where(take,z>r.policy.threshold,r.ref)
    add("anchor","P",np.nan,flags,np.where(take,4,r.end),False)
    t=pd.DataFrame(rows)
    assert len(t)==32 and t.winner.sum()==5
    return t,uses

def views(d):
    y=d.label.to_numpy(bool)
    model=Fusion()
    rows=[]
    for field in ("probe_single","probe_fixed","probe"):
        x=d.assign(probe=d[field])[fit.COLS].to_numpy(float)
        for label,s in (("PROBE",x[:,9]),("bounded",model.interval(x,7)[0])):
            threshold=cutoff(s[~y])
            rows.append(dict(input=field,model=label,threshold=threshold,
                             **(stats(d,s>threshold)|quality(y,s,threshold))))
    return pd.DataFrame(rows)

def bootstrap(d,sel,scores,grid_df,uses):
    # Stratified resampling of original/positive pairs. Model rankings stay fixed.
    rng=np.random.default_rng(20261220)
    pairs=[]
    for fam in FAMILIES:
        ids=d[d.family.eq(fam)].reset_index().pivot(index="photo",columns="label",values="index")
        assert ids.shape==(200,2) and not ids.isna().any().any()
        pairs.append(ids[[0,1]].to_numpy(dtype=int))
    groups=np.vstack(pairs)
    rows=[]
    def point(label,delta):
        low,high=np.quantile(delta,[.025,.975])
        rows.append(dict(comparison=label,estimate=float(delta[0]),low=float(low),high=float(high),replicates=len(delta)-1))
    top=sel.iloc[0]
    runner=sel.iloc[1]
    pool=[(int(w["mask"]),w.method) for w in [top,runner]]
    pool.extend([(7,"logistic"),(7,"blend")])
    blocks={k:[] for k in set(pool)}
    bounded=grid_df[grid_df.policy.eq("bounded")].sort_values("calls",kind="stable")
    a,b=bounded.order.iloc[:2]
    calls=uses["bounded",b]-uses["bounded",a]
    saved=[]
    for batch in range(41):
        pick=np.arange(600)[None,:] if batch==0 else (rng.integers(0,200,size=(50,3,200))+np.arange(3)[None,:,None]*200).reshape(50,600)
        ids=groups[pick]
        saved.extend(calls[ids].mean(axis=(1,2)))
        for k in blocks:
            s=scores[k][ids]
            t=np.partition(s[:,:,0],569,axis=1)[:,569]
            blocks[k].extend((s[:,:,1]>t[:,None]).mean(axis=1))
    for a1,b1 in (pool[:2],pool[2:]):
        point(f"Recall {subset(a1[0])} {a1[1]} minus {subset(b1[0])} {b1[1]}",np.array(blocks[a1])-np.array(blocks[b1]))
    point(f"Calls saved per image for {a} versus {b}",np.asarray(saved))
    return pd.DataFrame(rows).drop_duplicates()

def frame(name):
    if name in ("validation","jpeg65"):
        d=pd.read_csv(O/(name+".csv.gz"),float_precision="round_trip")
        assert len(d)==1200 and d.photo.nunique()==600 and d.example_id.nunique()==1200
        assert d.groupby(["family","label"]).size().to_list()==[200]*6
        assert d.groupby("photo").label.sum().eq(1).all() and d.groupby("photo").family.nunique().eq(1).all()
        return d
    return read(f"cascade/{name}.csv.gz",float_precision="round_trip")

def report(audit,selections,orders,hold,results,ci):
    lines=["# Balanced validation", "",
           "Reanalysis of the frozen detectors. This is a new selection set from previously studied sources.",
           "The 103 genuine calibration controls and all test panels stayed separate. Results are retrospective.",
           "",f"Manifest SHA-256 `{audit['sha256']}`. {audit['pairs']} pairs, 200 for each task.",
           "", "Positive counts by model", ""]
    lines.extend(f"- {k} {v}" for k,v in audit["pairs_by_method"].items())
    def table(headers,rows):
        lines.extend(["","| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|"])
        lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)
        lines.append("")
    def rates_of(z):
        return [f"{getattr(z,k):.2%}" for k in ("accuracy","recall","fpr","precision")]
    def order_table(t):
        table(["Policy","Order","Calls","Early exits","Calls saved","Changed","Accuracy","Recall","FPR","Precision"],
              [[r.policy,r.order,r.calls,f"{r.early:.2%}",f"{r.saved:.2%}",r.changed,*rates_of(r)]
               for r in t.itertuples() if r.winner or r.policy in ("anchor","exhaustive")])
    for key in ["validation","jpeg65"]:
        label="Primary selection" if key=="validation" else "JPEG Q65 sensitivity on the same images"
        t=selections[key]
        lines.extend(["## "+label,"","One-view fusion. One shared cutoff per candidate permits at most 30 false positives among 600 genuine images.",
                      "Rank by mean Recall across tasks. Accuracy is shown separately. The two rankings can differ when scores tie at the cutoff."])
        table(["Subset","Fusion","Accuracy","Recall","FPR","Precision","TP","FP"],
              [[r.subset,r.method,*rates_of(r),r.tp,r.fp] for r in t.itertuples()])
        z=t.iloc[0]
        acc=t.loc[t.accuracy.idxmax()]
        lines.extend([f"Recall leader is {z.subset} with {z.method}. Accuracy leader is {acc.subset} with {acc.method}.","",
                      "Execution order and stopping on the fixed bounded model with CNN-selected views.",
                      "P is PROBE, E is Effort, S is SwinV2. Effort requires a detected face. Each policy minimizes calls among settings with zero validation decision changes."])
        order_table(orders[key])
    lines.extend(["## Paired validation uncertainty","","Stratified bootstrap, 2,000 replicates. The two models in each comparison are fixed. Intervals are descriptive after selection."])
    table(["Contrast","Difference","95% interval"],[[r.comparison,f"{r.estimate:.4f}",f"[{r.low:.4f}, {r.high:.4f}]"] for r in ci.itertuples()])
    lines.extend(["## Test after locking selection","","One-view experts and fusion with the 103-image calibration thresholds."])
    table(["Subset","Fusion","Accuracy","Recall","FPR","Precision","Recall at 5% FPR"],
          [[r.subset,r.method,*rates_of(r),f"{r.matched_recall:.2%}"] for r in hold.itertuples() if r.winner and r.panel=="pooled"])
    lines.extend(["The bounded model is a separate fixed decision function. All call reductions below use exhaustive evaluation of that same function as the denominator. They do not measure latency."])
    for key,t in results.items():
        lines.append(f"### {key}, {int(t.n.iloc[0])} images")
        order_table(t)
    lines.extend(["Cross-checks include archived calibrated results for all 15 fusion candidates and the deployed bounded order on all three panels.",
                  "The JPEG sensitivity run did not influence the locked selection."])
    meta=json.loads((O/"scored.json").read_text())
    lines.insert(4,f"Validation inference used {meta['device']} in FP32. Test results are based on the original archived scores.")
    return "\n".join(lines)+"\n"

def main():
    audit=json.loads((O/"audit.json").read_text())
    assert audit["sha256"]==json.loads((O/"scored.json").read_text())["manifest"]
    if (O/"manifest.csv").is_file():
        assert digest(O/"manifest.csv")==audit["sha256"]
    splits=fit.splits()
    controls=splits["calibration"]
    assert len(controls)==103 and controls.label.eq(0).all() and len(splits["fit"])==2189
    fitted=model_fit(splits["fit"])
    calibration=dict(all_scores(controls,fitted))
    chosen={};orders={}; locked={}
    print("Frozen training rows",len(splits["fit"]),"controls",len(controls),flush=True)
    for name in ("validation","jpeg65"):
        d=frame(name)
        if name=="validation":
            identity=d[["example_id","photo","family","label"]].copy()
        else:
            assert d[identity.columns].equals(identity) and d["view"].eq("jpeg65").all()
        sel,scores=selection(d,fitted,calibration)
        save(sel,name+"-fusion.csv")
        chosen[name]=sel
        save(views(d),name+"-views.csv")
        print(name,"selection",sel.iloc[0][["subset","method","accuracy","recall","fpr"]].to_dict(),flush=True)
        r=make_replay(name,d)
        grid_df,uses=grid(r,d)
        save(grid_df,name+"-orders.csv")
        orders[name]=grid_df
        print(name,grid_df[grid_df.winner][["policy","order","calls","saved"]].to_string(index=False),flush=True)
        if name=="validation":
            ci=bootstrap(d,sel,scores,grid_df,uses)
            save(ci,"paired.csv")
        for suffix in ("-fusion.csv","-orders.csv",".csv.gz","-views.csv"):
            locked[name+suffix]=digest(O/(name+suffix))
    # No held-out scores enter any selection. Persist choices before evaluating.
    freeze=json.dumps(dict(manifest=audit["sha256"],selection_files=locked),indent=2)+"\n"
    (O/"choices.json").write_text(freeze)
    print("Choices locked",digest(O/"choices.json"),flush=True)
    h=holdout(splits["test"],fitted,chosen["validation"])
    save(h,"test-fusion.csv")
    archived=read("cascade/panels.csv").set_index("panel")
    results={}
    for name in ("primary","external","new"):
        d=frame(name)
        r=make_replay(name,d)
        t,_=grid(r,d,orders["validation"])
        a=t[(t.policy=="bounded")&(t.order=="PES")].iloc[0]
        for col in ("n","calls","accuracy","recall","precision","early","fpr","saved"):
            np.testing.assert_allclose(a[col],archived.loc[name,col],atol=1e-10)
        save(t,name+"-orders.csv")
        results[name]=t
        print(name,t.loc[t.winner,["policy","order","calls","changed","saved","accuracy"]].to_string(index=False),flush=True)
    for path,sig in locked.items():
        assert digest(O/path)==sig
    doc=report(audit,chosen,orders,h,results,ci)
    (O/"SUMMARY.md").write_text(doc)
    (O/"COMPLETE.json").write_text(json.dumps(dict(manifest=audit["sha256"],choices=digest(O/"choices.json"),
       report=digest(O/"SUMMARY.md"),code=digest(__file__)),indent=2)+"\n")
    print("COMPLETE",O/"SUMMARY.md",flush=True)

if __name__=="__main__":
    import fcntl
    with (O/"selection.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (O/"scored.json").is_file() and (O/"scoring.lock").exists():
            with (O/"scoring.lock").open("a") as score_lock:
                try:
                    fcntl.flock(score_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    print("Other scoring job owns the selection run")
                    sys.exit(0)
        main()
