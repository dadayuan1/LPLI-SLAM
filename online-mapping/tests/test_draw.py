"""CPU cloud views preserve history and apply gray observations by point id."""
import ctypes as ct
from pathlib import Path
from contextlib import closing
import json
import sys
from tempfile import TemporaryFile
import threading
from types import SimpleNamespace
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from draw_api import Table, View, camera_projection, newest_first


SOURCE = Path(__file__).resolve().parents[1]/"draw.cpp"
BACKGROUND = [28, 22, 16]
MATRIX = np.eye(3, 4, dtype=np.float32)


def points(*rows):
    result = np.empty((len(rows), 16), np.uint8)
    for i, (x, y, z, color) in enumerate(rows):
        result[i, :12].view(np.float32)[:] = (x, y, z)
        result[i, 12:] = color
    return result


class CloudDrawTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            lib = Path(tmp)/'renderer.so'
            subprocess.run(['c++', '-std=c++17', '-O3', '-fPIC', '-shared',
                            str(SOURCE), '-o', str(lib)], check=True)
            cls.lib = ct.CDLL(str(lib))
        ptr, num = ct.c_void_p, ct.c_int
        cls.lib.draw_create.restype = ptr
        cls.lib.draw_free.argtypes = [ptr]
        cls.lib.draw_free.restype = None
        cls.lib.draw_frame.argtypes = [ptr, ptr, ptr, num, ptr, num, ptr, num,
                                      num, ct.c_float, num, num, ptr]
        cls.lib.draw_camera.argtypes = cls.lib.draw_frame.argtypes

    def setUp(self):
        self.handle = self.lib.draw_create()
        self.assertTrue(self.handle)
        self.addCleanup(self.lib.draw_free, self.handle)
        self.out = np.empty((7, 9, 3), np.uint8)

    def frame(self, data, colors, *, events=(), top=np.inf, size=1, fast=0,
              matrix=MATRIX, camera=False):
        self.assertEqual(data.shape, (len(colors), 16))
        colors = np.ascontiguousarray(colors, np.uint16)
        changes = np.asarray(events, np.uint32).reshape(-1, 2)
        draw = self.lib.draw_camera if camera else self.lib.draw_frame
        return draw(self.handle, data.ctypes.data, colors.ctypes.data, len(data),
                    changes.ctypes.data if changes.size else None, len(changes),
                    matrix.ctypes.data, self.out.shape[1], self.out.shape[0],
                    top, size, fast, self.out.ctypes.data)

    def test_incremental_occlusion_and_late_updates(self):
        data = points((1.9, 2.5, 1., [10, 20, 30, 0]),
                      (1., 2., .98, [33, 44, 55, 0]),
                      (3., 5., .1, [65, 65, 65, 1]),
                      (3., 5., .12, [70, 80, 90, 0]),
                      (1., 2., 1.03, [1, 2, 3, 0]),
                      (6., 1., 0., [120, 171, 195, 0]))
        self.assertEqual(self.frame(data[:4], [0]*4), 4)
        self.assertEqual(self.out[2, 1].tolist(), [30, 20, 10])
        self.assertEqual(self.out[5, 3].tolist(), [65]*3)
        self.assertEqual(self.frame(data[:4], [0, 1, 0, 0], events=[(1, 0)]), 0)
        self.assertEqual(self.out[2, 1].tolist(), [0]*3)
        colors = [0, 1, 0, 0, 0, 256]
        self.assertEqual(self.frame(data, colors, events=[(5, 255)]), 2)
        self.assertEqual(self.out[2, 1].tolist(), [3, 2, 1])
        self.assertEqual(self.out[1, 6].tolist(), [255]*3)
        self.assertEqual(self.out[5, 3].tolist(), [65]*3)
        # Neither an old event nor an old depth may leak into the rewound view.
        self.assertEqual(self.frame(data[:4], [0]*4), 4)
        self.assertEqual(self.out[2, 1].tolist(), [30, 20, 10])
        self.assertEqual(self.out[1, 6].tolist(), BACKGROUND)

    def test_latest_color_at_equal_depth_matches_fresh_projection(self):
        data = points((2., 3., 1., [9, 42, 5, 0]), (2., 3., 1., [10, 10, 10, 1]))
        self.assertEqual(self.frame(data, [0, 11]), 2)
        self.assertEqual(self.out[3, 2].tolist(), [10]*3)
        self.assertEqual(self.frame(data, [201, 11], events=[(0, 200)]), 0)
        changed = self.out.copy()
        self.assertEqual(changed[3, 2].tolist(), [200]*3)
        self.assertEqual(self.frame(data, [201, 11], fast=1), 2)
        self.assertEqual(self.frame(data, [201, 11]), 2)
        np.testing.assert_array_equal(self.out, changed)

    def test_clip_transform_and_width(self):
        data = points((3., 3., -.9, [20, 32, 45, 0]), (-.2, 1., 0., [10, 20, 30, 0]))
        for size in (1, 2, 3, 5):
            self.assertEqual(self.frame(data, [0]*2, size=size), 2 if size == 1 else 0)
            self.assertEqual(np.any(self.out != BACKGROUND, axis=2).sum(), size*size)
        self.assertEqual(self.frame(data, [0]*2, top=.75), 2)
        self.assertTrue(np.all(self.out == BACKGROUND))
        moved = MATRIX.copy()
        moved[:, 3] = [5., 3., 0.]
        self.assertEqual(self.frame(data, [0]*2, matrix=moved, size=5), 2)
        self.assertEqual(self.out[-1, -1].tolist(), [45, 32, 20])
        self.assertTrue(np.all(self.out[:, 0] == BACKGROUND))
        self.assertEqual(self.frame(data, [0]*2, matrix=moved, size=4), -1)
        self.assertEqual(self.frame(data[:0], []), 0)
        self.assertTrue(np.all(self.out == BACKGROUND))

    def test_motion_preserves_latest_scan_then_refines(self):
        n = 1_400_000
        data = np.zeros((n, 16), np.uint8)
        colors = np.zeros(n, np.uint16)
        data[-1] = points((5., 4., 1., [10, 20, 30, 0]))[0]
        drawn = self.frame(data, colors, fast=1)
        self.assertGreaterEqual(drawn, 175_000)
        self.assertLess(drawn, n)
        self.assertEqual(self.out[4, 5].tolist(), [30, 20, 10])
        colors[0] = 256
        self.assertEqual(self.frame(data, colors, fast=1, events=[(0, 255)]), drawn)
        self.assertEqual(self.out[0, 0].tolist(), [255]*3)
        self.assertEqual(self.frame(data, colors), n)
        self.assertEqual(self.frame(data, colors), 0)
        self.assertEqual(self.out[0, 0].tolist(), [255]*3)

    def test_camera_near_plane_floor_and_projection_change(self):
        data = points((6.8, 4.8, 2., [10, 20, 30, 0]),
                      (-1., -1., -1., [11, 11, 11, 1]),
                      (.11, .11, .05, [22, 22, 22, 1]),
                      (.03, .02, .01, [33, 33, 33, 1]),
                      (-.02, 4., 2., [44, 44, 44, 1]))
        colors = [0]*len(data)
        self.assertEqual(self.frame(data, colors), len(data))
        self.assertEqual(self.out[4, 6].tolist(), [30, 20, 10])
        # The identical matrix means different things in the two modes.
        self.assertEqual(self.frame(data, colors, camera=True), len(data))
        self.assertEqual(self.out[2, 3].tolist(), [30, 20, 10])
        self.assertEqual(np.any(self.out != BACKGROUND, axis=2).sum(), 1)
        self.assertEqual(self.frame(data, colors, camera=True, size=3), 0)
        self.assertEqual(np.any(self.out != BACKGROUND, axis=2).sum(), 9)
        self.assertEqual(self.frame(data, colors), len(data))
        self.assertEqual(self.out[2, 3].tolist(), BACKGROUND)
        self.assertEqual(self.out[4, 6].tolist(), [30, 20, 10])

    def test_camera_depth_preference_and_recolor(self):
        # Optical depth is world x, while clipping height remains -world z.
        mat = MATRIX[[1, 2, 0]].copy()
        mat[1, 3] = 6.
        data = points((2., 6.8, -1.2, [12, 34, 56, 0]),
                      (2.02, 6.8, -1., [120, 171, 195, 0]),
                      (1.96, 6.8, -1.1, [7, 8, 9, 0]))
        self.assertEqual(self.frame(data[:2], [0, 0], matrix=mat, camera=True), 2)
        self.assertEqual(self.out[2, 3].tolist(), [56, 34, 12])
        self.assertEqual(self.frame(data[:2], [0, 130], matrix=mat, camera=True,
                                    events=[(1, 129)]), 0)
        self.assertEqual(self.out[2, 3].tolist(), [129]*3)
        self.assertEqual(self.frame(data, [0, 130, 0], matrix=mat, camera=True), 1)
        self.assertEqual(self.out[2, 3].tolist(), [9, 8, 7])
        self.assertEqual(self.frame(data, [0, 130, 0], matrix=mat, camera=True, top=1.), 3)
        self.assertEqual(self.out[2, 3].tolist(), [129]*3)

    def test_camera_and_map_share_motion_sample_updates(self):
        n = 1_200_000
        data = np.zeros((n, 16), np.uint8)
        data[0] = points((6.8, 4.8, 2., [10, 20, 30, 0]))[0]
        colors = np.zeros(n, np.uint16)
        drawn = self.frame(data, colors, fast=1)
        self.assertLess(drawn, n)
        colors[0] = 73
        self.assertEqual(self.frame(data, colors, fast=1, camera=True, events=[(0, 72)]), drawn)
        self.assertEqual(self.out[2, 3].tolist(), [72]*3)
        self.assertEqual(self.frame(data, colors, fast=1), drawn)
        self.assertEqual(self.out[4, 6].tolist(), [72]*3)
        self.assertEqual(self.frame(data, colors, camera=True), n)
        self.assertEqual(self.out[2, 3].tolist(), [72]*3)


    def mapped(self, data, *, transforms=(), mode=0, hide=False, intensity=None,
               colors=None, events=(), fast=0, top=np.inf, camera=0):
        p,i = ct.c_void_p,ct.c_int
        self.lib.draw_blocks.argtypes = self.lib.draw_frame.argtypes+[p,p,i,p,i,i,i]
        intensity = np.zeros(len(data), 'f') if intensity is None else np.array(intensity, 'f')
        colors = np.zeros(len(data),'<u2') if colors is None else np.array(colors,'<u2')
        pairs = np.array(events,'<u4').reshape(-1,2)
        starts = np.array([t[0] for t in transforms],'<u4')
        mats = np.array([t[1] for t in transforms],'<f4')
        return self.lib.draw_blocks(self.handle,data.ctypes.data,colors.ctypes.data,len(data),
            pairs.ctypes.data,len(pairs),MATRIX.ctypes.data,self.out.shape[1],self.out.shape[0],
            top,1,fast,self.out.ctypes.data,starts.ctypes.data,mats.ctypes.data,len(starts),
            intensity.ctypes.data,mode,int(hide),camera)

    def test_corrected_intervals_recolor_and_visibility(self):
        data = points((1.,2.,0.,[120,171,195,0]),(3.,4.,0.,[120,171,195,0]))
        copy = data.copy()
        correction = MATRIX.copy()
        correction[:,3] = [2.,1.,-1.]
        active = [(0,MATRIX),(1,correction)]
        self.assertEqual(self.mapped(data),2)
        self.assertEqual(self.mapped(data,transforms=active),2)
        self.assertEqual(self.out[4,3].tolist(),BACKGROUND)
        self.assertEqual(self.out[5,5].tolist(),[195,171,120])
        self.assertEqual(self.out[2,1].tolist(),[195,171,120])
        self.assertEqual(self.mapped(data,transforms=active,hide=True),2)
        self.assertTrue((self.out==BACKGROUND).all())
        self.assertEqual(self.mapped(data,transforms=active,hide=True,events=[[1,0]],colors=[0,1]),0)
        self.assertEqual(self.out[5,5].tolist(),[0,0,0])
        self.assertEqual(self.mapped(data,transforms=active,mode=1,intensity=[10,90]),2)
        self.assertEqual(self.out[5,5].tolist(),[90,90,90])
        self.assertEqual(self.mapped(data,transforms=active,mode=2),2)
        self.assertNotEqual(self.out[2,1].tolist(),self.out[5,5].tolist())
        self.assertEqual(self.mapped(data,transforms=active,top=.7),2)
        self.assertEqual(self.out[5,5].tolist(),BACKGROUND)
        self.assertEqual(self.mapped(data),2)
        self.assertEqual(self.out[4,3].tolist(),[195,171,120])
        self.assertTrue(np.array_equal(data,copy))
        self.assertEqual(self.mapped(data,transforms=[(1,MATRIX)]),-1)
        self.assertEqual(self.mapped(data,transforms=[(0,MATRIX),(0,MATRIX)]),-1)
        self.assertEqual(self.mapped(data,transforms=[(0,MATRIX),(2,MATRIX)]),-1)

    def test_static_restoration_matches_full_reprojection(self):
        data = np.zeros((2_005_021,16),np.uint8)
        data[212] = points((3.,2.,1.,[74,74,74,1]))[0]
        active = [(0,MATRIX)]
        self.lib.draw_pending.argtypes=[ct.c_void_p]
        self.assertLess(self.mapped(data,transforms=active,fast=2),len(data))
        self.assertEqual(self.lib.draw_pending(self.handle),len(data))
        self.assertEqual(self.mapped(data,transforms=active,fast=2),2_000_000)
        self.assertEqual(self.mapped(data,transforms=active,fast=2),5_021)
        self.assertEqual(self.lib.draw_pending(self.handle),0)
        final = self.out.copy()
        self.assertEqual(self.mapped(data,transforms=active),0)
        self.assertEqual(self.mapped(data),len(data))
        np.testing.assert_array_equal(self.out,final)


def matrix(tx):
    value = MATRIX.copy()
    value[:,3] = [tx,0,0]
    return value.ravel().tolist()


class GraphTest(unittest.TestCase):
    def test_rebase_absolute_newest_first_across_changed_boundaries(self):
        old = Table([[1,0,0,*matrix(1)],[2,6,2,*matrix(2)]])
        latest = Table([[11,0,0,*matrix(5)],[22,3,1,*matrix(6)],[33,9,3,*matrix(7)]])
        for step,boundary,want in [(1,3,[1,1,2,7]),(2,1,[1,6,6,7]),(3,0,[5,6,6,7])]:
            table,start = newest_first(old,latest,step,3)
            self.assertEqual(start,boundary)
            track = table.trajectory(0,[[0.,0.,0.]]*4)
            self.assertEqual([p[0] for p in track],want)
            self.assertEqual([table.at(i)[0,3] for i in range(4)],want)
            starts,transforms = table.arrays(10)
            for i in range(4):
                self.assertEqual(transforms[starts.searchsorted(i*3,side='right')-1,0,3],want[i])

    def test_empty_scan_and_camera_pose(self):
        rot = MATRIX.copy()
        rot[:,:3] = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        rot[:,3] = [.2,.5,1.1]
        table = Table([[1,0,0,*matrix(3)],[2,0,1,*rot.ravel()]])
        self.assertEqual(table.arrays(2)[0].tolist(),[0])
        self.assertEqual(table.trajectory(1,[[2.,-1.,-3.]]),[[-.8,-2.5,-4.1]])
        t = table.at(1)
        intr = [355.,351.,356.,281.]
        native = camera_projection(720,540,np.eye(4),intr)
        corrected = camera_projection(720,540,t,intr)
        np.testing.assert_allclose(corrected@t,native,atol=.0001)

    def test_epoch_zero_no_fake_loop_and_rebased_camera_alignment(self):
        original = np.eye(4)
        samples = [(0.,0.,1.,[105]*3+[1]),(.1,.1,2.,[211]*3+[1])]
        rows = [dict(stamp_ns=1,points=2,end_point=2,updated=0,end_event=0,
                     end_photo=0,px=0.,py=0.,pz=0.,dx=0.,dy=0.,dz=-1.,gray=2,
                     optics=(original,[355.,355.,360.,270.]),painted=True)]
        with TemporaryFile() as camera:
            d = SimpleNamespace(rows=rows,points=points(*samples),events=np.empty((0,2),'<u4'),
                corrections=[],profile='lab',failure=False,track=[[0.,0.,0.]],done=True,
                photo=camera,changed=threading.Condition())
            q = dict(w=720,h=540,size=3,scan=1,after=0,known=0,focus=[0,0,0],
                     yaw=0,pitch=1,span=10,top=1,fast=False,cut=True,follow=True)
            with closing(View(d)) as view:
                before = bytes(view.render(q)[1])
                d.corrections.append(dict(epoch=0,scan=1,final=True,rows=[[1,0,0,*matrix(2)]]))
                meta,after,_ = view.render(q)
                self.assertEqual(bytes(after),before)
                self.assertEqual(json.loads(meta)['delta'],[[2.,0.,0.]])
                self.assertFalse(json.loads(meta)['animating'])
                self.assertEqual(json.loads(meta)['batches'],0)

    def test_live_two_phase_and_graph_only_progress(self):
        rows = [dict(stamp_ns=100000000*i,points=1,end_point=i,updated=0,end_event=0,
                     end_photo=0,px=i,py=0.,pz=0.,dx=0.,dy=1.,dz=0.,gray=0,painted=False)
                for i in [1,2,3]]
        with TemporaryFile() as camera:
            d = SimpleNamespace(rows=rows,points=points(*[(0,0,1,[120,171,195,0])]*3),
                events=np.array([[0,250]],'<u4'),corrections=[],profile='oxford',failure=False,
                track=[[1.,0,0],[2.,0,0],[3.,0,0]],done=False,photo=camera,changed=threading.Condition())
            q = dict(w=120,h=90,size=1,scan=0,after=0,known=0,focus=[0,0,0],
                     yaw=0,pitch=1,span=10,top=1,fast=False,cut=True,follow=False)
            with closing(View(d)) as view:
                def draw():
                    meta,img,photo = view.render(q)
                    info = json.loads(meta)
                    if 'scan' in info:
                        q.update(known=info['last'],after=info['scan'],generation=info['generation'],
                                 version=info['version'],step=info['step'],event=info['added'],
                                 painted=info['painted'],animating=info['animating'])
                    return info
                first = draw()
                self.assertEqual((first['scan'],first['painted'],first['photo']),(3,False,False))
                rows[-1].update(painted=True,end_event=1,gray=1,direct_total=1)
                painted = draw()
                self.assertEqual((painted['scan'],painted['painted'],painted['gray']),(3,True,1))
                self.assertEqual(view.colors.tolist(),[251,0,0])
                d.corrections.append(dict(epoch=1,scan=3,final=False,rows=[
                    [i,i,i,*matrix(10)] for i in range(3)]))
                for step in range(1,4):
                    m = draw()
                    self.assertEqual((m['step'],m['boundary'],m['known']),(step,3-step,0))
                    self.assertEqual(m['delta'][2][0],13)
                    self.assertEqual(m['delta'][0][0],11 if step==3 else 1)
                self.assertNotIn('scan',draw())
                q.update(scan=3,correction='before')
                self.assertEqual(draw()['delta'],d.track)
                q.update(scan=3,correction='after')
                self.assertEqual(draw()['delta'][0][0],11)
                d.corrections.append(dict(d.corrections[-1],final=True))
                q.update(scan=3,correction='replay',version=0,step=0)
                self.assertEqual(draw()['delta'][0][0],1)
                self.assertEqual(draw()['delta'][1][0],12)
                self.assertEqual(draw()['delta'][0][0],11)
                q.update(scan=1)
                self.assertEqual(draw()['version'],0)
                self.assertEqual(view.colors.tolist(),[0,0,0])


if __name__ == '__main__':
    unittest.main()
