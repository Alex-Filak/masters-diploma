"""Independent, single-path verification using SciPy, NumPy and the saved estimates."""
import sys
import numpy as np
from medium_check import ps, direct, T
from pair_inputs import inputs,OUT

def check(k,partial=False):
    d,mask,probes,counts,coverage=inputs(k,partial)
    y=d.label.to_numpy(bool)
    local=d.family.eq('local-edit').to_numpy()
    prior=ps.read(ps.HERE/'medium/predictions.csv.gz')
    prior=prior[prior.panel==k]
    np.testing.assert_array_equal(prior.example_id,d.example_id)
    old=prior.current.to_numpy()
    final=None
    if not partial and (OUT/'predictions.csv.gz').exists():
        final=ps.read(OUT/'predictions.csv.gz')
        final=final[final.panel==k]
        np.testing.assert_array_equal(final.example_id,d.example_id)
    for name,p in probes.items():
        score=old.copy()
        score[mask]=direct(d[mask],p)
        if name in ('current','unified'):
            np.testing.assert_allclose(score,prior[name],rtol=0,atol=1.e-8)
        if final is not None:
            np.testing.assert_allclose(score,final[name],rtol=0,atol=1.e-8)
        result=score>T
        cut=np.sort(score[~y])[::-1][(~y).sum()//20]
        print(k,name,'TP/FP',int((result&y).sum()),int((result&~y).sum()),'medium-edit',
            int((result&mask&local&y).sum()),int((result&mask&local&~y).sum()),
            'R@5',round(100*(score[y]>cut).mean(),2),'third',counts[name].count(3))

if __name__=='__main__':
    args=[x for x in sys.argv[1:] if x!='--extra-only']
    for k in args or ps.NAMES:
        check(k,'--extra-only' in sys.argv)
