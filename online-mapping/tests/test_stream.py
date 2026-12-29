"""End-to-end checks of the C++ publisher, acquisition and immutable history."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from blocks import solution
from cloud import Recording, capture, header, history_budget
from stream import Rows, scans
from scan_log import record, replay

PUBLISH = r"""
#include "online_ring.hpp"
#include <array>
#include <vector>
struct Return {float x, y, z, intensity;};
int main(){
    online_cloud::Publisher sender;
    std::vector<std::array<float,3>> pts{{0,0,.3f},{0,0,2},{0,.3f,2}};
    std::vector<Return> raw{{0,0,.3f,1},{NAN,0,0,99},{0,0,2,20},{0,.3f,2,33}};
    for (int i=1; i<=3; ++i) sender.publish(i*1000000000ULL,pts,raw);
}
"""


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.exe = Path(cls.tmp.name)/'publish'
        subprocess.run(['c++','-std=c++17','-x','c++','-','-I',
                        str(HERE.parent/'lvi/src/fast_lio/src'),'-o',str(cls.exe)],
                       input=PUBLISH, text=True, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = d = Path(tmp.name)/"run"
        for parent in ['replay','data','loop/history']:
            (d/parent).mkdir(parents=True)
        (d/'exit-code.txt').write_text('0\n')
        (d/'data/states.csv').write_text('stamp_ns,px,py,pz,qx,qy,qz,qw\n'+
            ''.join(f'{i*10**9},0,0,0,0,0,0,1\n' for i in [1,2,3]))
        (d/'data/posterior_map_pipeline.csv').write_text('stamp_ns\n1000000000\n2000000000\n3000000000\n')
        cfg = json.loads((HERE.parent/'lvi/loop/examples/manifest.json').read_text())
        cfg.update(profile='oxford', replay_bag=str(d), feedback=False)
        (d/'manifest.json').write_text(json.dumps(cfg))
        (d/'stamps.txt').write_text('0\n1000000000\n3000000000\n')
        self.cal = dict(T_BC=np.eye(4).tolist(), T_BL=np.eye(4).tolist(),
                        intrinsics=[400,400,360,270])
        (d/'data/calibration.json').write_text(json.dumps(self.cal))
        with closing(sqlite3.connect(d/'full.db3')) as db:
            db.executescript("""
                CREATE TABLE topics(id, name, type, serialization_format);
                INSERT INTO topics VALUES(1,'/hilti/image','sensor_msgs/msg/Image','cdr');
                CREATE TABLE messages(topic_id,timestamp,data);
            """)
            for i in [1,3]:
                img = (b'\x00\x01\0\0' + struct.pack('<iII4xIII', i,0,1,540,720,6)
                       + b'mono8\0\0\0' + struct.pack('<II',720,720*540)
                       + bytes([i*25])*(720*540))
                db.execute('INSERT INTO messages VALUES(1,?,?)',(i*10**9,img))
            db.commit()

    def publish(self):
        subprocess.run([self.exe], cwd=self.run_dir/'replay', check=True,
                       env=dict(os.environ,LVI_ONLINE_RING='1'))

    def test_capture_and_restore(self):
        self.publish()
        root = self.run_dir
        path = root/'loop/history/map-epoch-1.npz'
        corrected = np.stack([np.eye(4),np.eye(4)])
        corrected[1,0,3]=.12
        for p,final in [(path,False),(path.with_name('map-epoch-1-final.npz'),True)]:
            np.savez(p,epoch=1,final=final,kf_ids=[3,4],
                     kf_stamp_ns=[10**9+400,3*10**9],kf_world=corrected)
        rec = Recording(root/'cloud',profile='oxford',minimum=.8,limit=40)
        with closing(rec.photo):
            capture(root,rec)
        reloaded = Recording(root/'cloud',replay=True)
        with closing(reloaded.photo):
            self.assertEqual([r['has_image'] for r in reloaded.rows],[1,0,1])
            self.assertEqual([r['end_point'] for r in reloaded.rows],[2,4,6])
            np.testing.assert_array_equal(reloaded.intensity, [20,33]*3)
            np.testing.assert_allclose(reloaded.points[0,:12].view('f4'), [0,0,2])
            self.assertEqual(reloaded.rows[0]['direct'],2)
            self.assertEqual(reloaded.rows[1]['direct'],0)
            self.assertEqual(reloaded.rows[0]['end_photo'],reloaded.rows[1]['end_photo'])
            self.assertEqual(reloaded.corrections[-1]['rows'][1][:3],[4,4,2])
            self.assertAlmostEqual(reloaded.corrections[-1]['rows'][1][6],.12)
            self.assertEqual(len(reloaded.corrections),2)
            with self.assertRaises(ValueError):
                solution(path,reloaded.rows[:1]+reloaded.rows[2:],
                         self.cal,2,False)
        with (root/'replay/deskew.ring').open('rb') as ring:
            self.assertEqual(ring.read(8),b'\0'*8)

    def test_standalone_replay(self):
        self.publish()
        run = self.run_dir
        record(run.parent)
        with (run.parent/'index.csv').open() as f:
            self.assertEqual(len(f.readlines()),4)
        path = run/'loop/history'
        for final in (False,True):
            np.savez(path/('map-epoch-1-final.npz' if final else 'map-epoch-1.npz'),
                     epoch=1,final=final,kf_ids=[0],kf_stamp_ns=[10**9],
                     kf_world=np.eye(4)[None],last_frame_stamp_ns=3*10**9)
        rec = Recording(run.parent/'map',profile='oxford',minimum=.8,limit=40,low_load=True)
        rec.log_rate = 100.
        with closing(rec.photo):
            capture(run,rec)
        self.assertEqual([c['scan'] for c in rec.corrections],[3,3])
        with closing((rec.root/'replay.csv').open()) as f:
            self.assertEqual(len(f.readlines()),4)
        loaded = Recording(rec.root,replay=True)
        with closing(loaded.photo):
            self.assertEqual(loaded.log_rate,100.)
            self.assertEqual(loaded.rows[-1]['end_point'],6)
            self.assertEqual(loaded.rows[1]['has_image'],0)
            np.testing.assert_array_equal(loaded.intensity,[20,33]*3)
        (run.parent/'io.done').write_text('1')
        with self.assertRaises(ValueError):
            next(replay(run,rec.root,1))

    def test_optional_load_shedding(self):
        self.assertEqual(history_budget(0,20,False,200),144000)
        self.assertEqual(history_budget(0,20,True,0),48000)
        self.assertEqual(history_budget(1,20,True,0),12000)
        self.assertEqual(history_budget(0,20,True,52),0)
        self.assertEqual(history_budget(3,20,False,0),0)

    def test_alignment(self):
        for corrected in (True,False):
            for count in (0,1,10**9):
                self.assertEqual(len(header(count,corrected))%4,0)

    def test_partial_row(self):
        p = self.run_dir/'row.csv'
        p.write_bytes(b'x,y\n1,')
        reader = Rows(p)
        self.assertFalse(list(reader.take()))
        with p.open('ab') as f:
            f.write(b'3\n')
        self.assertEqual(list(reader.take()),[dict(x='1',y='3')])
        self.assertFalse(list(reader.take()))

    def test_mismatch_fails_closed(self):
        self.publish()
        p = self.run_dir/'data/states.csv'
        p.write_text(p.read_text().replace('1000000000','1000030000'))
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            list(scans(self.run_dir))


if __name__=='__main__':
    unittest.main()
