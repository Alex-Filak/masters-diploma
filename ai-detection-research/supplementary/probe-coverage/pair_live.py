"""Test the opt-in grid implementation and compare its CPU path with the experiment."""
from pathlib import Path
import runpy
import sys
import unittest

import panels as ps

sys.path[:0]=[str(ps.PK/'src'),str(Path.cwd())]
import cv2
import torch
from PIL import Image

from ai_cascade.pipeline import Detector
from ai_cascade.geometry import grid_positions
from ai_cascade.experts import normalize, probe_batch
from ai_cascade.grid import GridContextSelector, GridDiverseSelector, GridSelector
from scripts.adaptive_image_router.router_data import load_view


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tests=unittest.defaultTestLoader.discover(str(ps.PK/'tests'),pattern='test_grid.py')
    result=unittest.TextTestRunner(verbosity=2).run(tests)
    assert result.wasSuccessful() and not result.skipped
    for cmd in ('predict','benchmark'):
        sys.argv=[cmd,'--help']
        try:
            if cmd=='predict':
                runpy.run_module('ai_cascade',run_name='__main__')
            else:
                runpy.run_path(str(ps.PK/'tools/benchmark.py'),run_name='__main__')
        except SystemExit as exc:
            assert exc.code==0
    for key,net in [('extra',GridContextSelector()),('diverse',GridDiverseSelector())]:
        compare(key,net)
    print('passed',flush=True)


def compare(key,net):
    orig=GridSelector()
    for size,faces in [((336,336),False),((310,480),False),((512,512),True),
                       ((672,336),False),((1024,1024),True),((1024,1024),False)]:
        image=Image.new('RGB',size)
        assert torch.equal(probe_batch(image,faces,net),probe_batch(image,faces,orig))
    for k in ps.NAMES:
        expected=ps.read(ps.HERE/'pairs'/(k+'-plans.csv')).set_index('example_id')
        count=third=0
        for r in ps.paths(k,medium=True).itertuples():
            im=load_view(r.path,r.view)
            batch=probe_batch(im,False,net)
            grid=grid_positions(im.size)
            windows=[grid[int(j)] for j in expected.at[r.example_id,key].split()]
            assert list(net.last_windows)==windows and len(batch)==len(windows)
            if count%60==0:
                for t,(x,y) in zip(batch,windows):
                    assert torch.equal(t,normalize(im.crop((x,y,x+336,y+336))))
            count+=1
            third+=len(windows)==3
        assert count==len(expected)
        print(key,k,count,'matched, three views',third,flush=True)
    data=ps.paths('primary',medium=True).set_index('example_id')
    large=ps.paths('primary').set_index('example_id')
    from pair_inputs import inputs
    d,mask,probes,_,_=inputs('primary')
    scores=dict(zip(d.example_id[mask],probes[key]))
    with Detector('models',crop_policy='grid-'+key) as model:
        for i in [3806,1466,4231]:
            row=(large if i==4231 else data).loc[i]
            im=load_view(row.path,row.view)
            res=model.predict(im)
            assert res['probe_views']==(3 if i==3806 and key=='extra' else 2) and res['faces']==0
            saved=0.9879469275 if i==4231 else scores[i]
            assert abs(saved-res['trace'][0]['score'])<0.0003
            if i==3806: assert res['flagged']
            print(i,res,flush=True)

if __name__=='__main__':main()
