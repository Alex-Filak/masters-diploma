"""Reuse the size control in balanced-validation/sensitivity.py on the same pair IDs."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare import HERE, get_inputs, get_peer, ab, PEERS, fit_variants


def weighted(d,score):
    y=d.label.to_numpy(bool)
    w=1.0/(6*d.groupby(["family","label"]).label.transform("size").to_numpy())
    ii=np.argsort(-score[~y])
    j=np.flatnonzero(np.cumsum(w[~y][ii]) > .05*w[~y].sum()+1e-12)[0]
    t=score[~y][ii[j]]
    flag=score>t
    return dict(n=len(d),cut=t,recall=np.average(flag[y],weights=w[y]),
                fpr=np.average(flag[~y],weights=w[~y]),accuracy=np.average(y==flag,weights=w))


def main():
    variants,_=fit_variants()
    records=[]
    for panel in ["validation","external","new","jpeg65"]:
        d=get_inputs(panel)
        assert d.groupby("photo").size().eq(2).all() and d.groupby("photo").label.sum().eq(1).all()
        side=np.maximum(d.width,d.height)>=672
        same=side.groupby(d.photo).transform("nunique").eq(1).to_numpy()
        if panel=="validation":
            assert same.sum()==724
        data={k:get_peer(panel,d,k)[0] for k in PEERS}
        data["swinv2"]=d.swinv2.to_numpy()
        data["size"]=np.minimum(d.width,d.height).to_numpy()
        for k,(m,h,n) in variants.items():
            data[k]=ab.evaluate(m,d,h,n)
        for group,mask in [("all",np.ones(len(d),bool)),("same_side",same)]:
            for k,score in data.items():
                res=weighted(d.loc[mask],score[mask])
                records.append(dict(panel=panel,subset=group,model=k,**res))
    table=pd.DataFrame(records)
    ref=table.query("model=='full' and panel=='validation' and subset=='same_side'").iloc[0]
    assert abs(ref.recall-.21290322580645157)<1e-9
    table.to_csv(HERE/"threshold-control.csv",index=False)
    print(table.query("panel=='validation' and subset=='same_side'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
