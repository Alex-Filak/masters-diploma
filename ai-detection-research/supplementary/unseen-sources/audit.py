"""Cross-check vectorized replay against the actual, one-image-at-a-time stopping rule."""
from analyze import HERE, ab, verify, load, saved_controls, quality, threadpool_limits, np, pd
from ai_cascade.fusion import CONTEXT
import json

def main():
    d=verify()
    d=pd.concat([d,load(d,'cascade')],axis=1)
    model=ab.Fusion()
    res=ab.evaluate(model,d,'all','local',bounds=True)
    stats,counts=ab.exits(res,model.threshold)
    checks=[]
    for i,r in d.iterrows():
        c=r[list(CONTEXT)].to_numpy(float)
        called=[]
        def ask(k):
            called.append(k)
            return r[k]
        early=model.decide(c,ask)
        full=model.decide(c,lambda k:r[k],exhaustive=True)
        assert [x['expert'] for x in full['trace']][:len(called)]==called
        assert early['flagged']==full['flagged']==bool(res[0][i]>model.threshold)
        assert len(called)==counts[i] and len(full['trace'])==2+int(r.face_count>0)
        np.testing.assert_allclose(full['full_score'],res[0][i],atol=1e-10,rtol=0)
        checks.append((len(called),len(full['trace']),int(early['early'])))
    n,all_calls,early=np.sum(checks,axis=0).tolist()
    assert n==stats['calls'] and all_calls==stats['eligible']
    report=dict(examples=len(checks),early=early,executed_in_replay=n,eligible=all_calls,
                skipped=all_calls-n,mismatches=0)
    print(report,flush=True)
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    y=d.label.to_numpy(bool)
    for k,s,t in [('full',res[0],model.threshold),('control',saved_controls(d),0.3043650371270692)]:
        print(k,quality(y,s,t),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
