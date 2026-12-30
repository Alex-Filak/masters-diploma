"""Paired sensitivity to removing the summary features. No external fitting."""
from analyze import HERE, ab, verify, load, quality, threadpool_limits, np, pd
from compare import get_inputs

def main():
    d=verify()
    d=pd.concat([d,load(d,'cascade')],axis=1)
    cuts=pd.read_csv(HERE.parent/'transfer-peers/comparison.csv',float_precision='round_trip').query("panel=='validation'").set_index('model').fixed_cut.to_dict()
    m=ab.refit(ab.fit.splits()['fit'],'none')
    ref=get_inputs('validation')
    prior=quality(ref.label.to_numpy(bool),ab.evaluate(m,ref,'none','global'),cuts['scores'])
    assert (prior['tp'],prior['fp'])==(217,45)
    out=[]
    results={}
    for name,obj,features,norm in [('full',ab.Fusion(),'all','local'),('scores',m,'none','global')]:
        pred=ab.evaluate(obj,d,features,norm,bounds=True)
        for family,ii in {'all':np.arange(len(d)),**d.groupby('family').indices}.items():
            s,(lo,hi),(a,b),face=pred
            stats,used=ab.exits((s[ii],(lo[ii],hi[ii]),(a[ii],b[ii]),face[ii]),cuts[name])
            y=d.label.to_numpy(dtype=bool)[ii]
            out.append(dict(model=name,family=family,**quality(y,s[ii],cuts[name]),**stats))
        results[name]=pred[0]>cuts[name]
    rows=pd.DataFrame(out)
    print(rows[['model','family','tp','fp','matched_recall','saved','changed']].round(4).to_string(index=False))
    rows.to_csv(HERE/'control.csv',index=False)
    y=d.label.to_numpy(bool)
    print('Fixed threshold changes (corrected, introduced):',
          int(((results['full']!=y)&(results['scores']==y)).sum()),
          int(((results['full']==y)&(results['scores']!=y)).sum()))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
