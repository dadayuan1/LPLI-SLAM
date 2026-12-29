"""Offline checks. No bag, network or hardware needed."""
import ast
import io
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import yaml

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'scripts'),str(root/'replay/common')]
from prepare import calibration, stage_loop
from settings import PROFILES, render
from correction_lifetime import CorrectionLifetime, within_step
from inertial_publication import InertialPublication
from guarded_runtime import GuardedOutput
from snapshot import copy_prefix

for folder in ('replay','loop','tests','scripts'):
    for path in (root/folder).rglob('*.py'):
        ast.parse(path.read_text(),filename=str(path))
for path in (root/'scripts').glob('*.sh'):
    subprocess.run(['bash','-n',path],check=True)
for name in PROFILES:
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        render(root, name, folder)
        cal,info,guide=calibration(folder)
        base=yaml.safe_load((folder/'base-dense.yaml').read_text())['/**']['ros__parameters']
    from november import VOXELS
    preset = VOXELS.get(name, (.5, .1)) if (root/"NOVEMBER_PRESET").exists() else (.5, .1)
    assert [base[k] for k in ('cube_side_length','filter_size_surf','filter_size_map')]==[1000,*preset]
    assert 1<=base['preprocess']['scan_line']<=128 and base['point_filter_num']>0
    assert guide['visual.line_features'] and guide['visual.remote_dense_query']
ttl=CorrectionLifetime(2)
assert ttl.candidate(10,5)==20 and ttl.candidate(24,5)==28
try: ttl.candidate(24,5)
except ValueError: pass
else: raise AssertionError('duplicate BA source')
assert not within_step([0,np.nan,0],np.zeros(3),.08)
assert not within_step([0,.081,0],np.zeros(3),.08)
v=np.array([1.,0.,0.])
assert InertialPublication.project(v,-v)==0 and InertialPublication.project(v,3*v)==1
class Log:
    def writerow(self,_): pass
class Guard:
    def step(self,stamp,native,proposal):return proposal,1.,0.
class Parent:
    def due(self,raw):return 0
guard=GuardedOutput.__new__(GuardedOutput)
guard.guard=Guard();guard.original=guard.trace=Log();guard.parent=Parent()
guard.accumulated=np.ones(3);guard.previous=np.zeros(3);guard.vector=lambda _:()
for state in ('metric_step_rejected','disabled','carrying'):
    result=guard.apply(1,1,np.eye(4),v,np.eye(4),2,1,1,state=state,limit=.08)
    np.testing.assert_allclose(result[:3,3],.08*v if state=='carrying' else np.zeros(3))
with TemporaryDirectory() as d:
    folder=Path(d)
    source=folder/'source';source.write_bytes(b'abc\ndef')
    copy_prefix(source,folder/'ok',4)
    for n in (5,9):
        try:copy_prefix(source,folder/'bad',n)
        except RuntimeError:pass
        else:raise AssertionError('partial snapshot accepted')
    stage_loop(folder/'loop', Path(sys.argv[1]).resolve())
    subprocess.run([sys.executable, '-B', '-c',
                    'from lvi_loop import direct, single_loop, seq_policy'],
                   check=True, cwd=folder/'loop',
                   env=dict(os.environ, LVI_LIB_DIR=str(Path(sys.argv[1]).resolve()/'lib')))
print('PASS configs, scripts, snapshot boundaries, BA guards and loop tests')

from export_trajectory import camera_rows, unique_index
import json
assert unique_index([10000,20000],12000)==0
for stamp in (0,11000):
    try:unique_index([10000,12000],stamp)
    except ValueError:pass
    else:raise AssertionError('ambiguous or missing pose accepted')
with TemporaryDirectory() as d:
    folder=Path(d)/'data'
    folder.mkdir()
    T=np.eye(4)
    T[0,3]=1
    (folder/'calibration.json').write_text(json.dumps(dict(T_BC=T.tolist(),intrinsics=[10,11,12,13])))
    (folder/'states.csv').write_text('stamp_ns,px,py,pz,qx,qy,qz,qw\n10000,0,2,3,0,0,1,0\n')
    (folder/'keyframes.csv').write_text('stamp_ns,map_id,kf_id,fx,fy,cx,cy\n10009,0,1,10,11,12,13\n')
    row=camera_rows(folder.parent)[0]
    np.testing.assert_allclose(row[:7],[10000,10009,0,1,-1,2,3])
print('PASS camera transform and unique integer timestamp join')
