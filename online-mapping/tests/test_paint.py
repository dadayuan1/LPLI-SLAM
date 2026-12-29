"""Per-return gray projection and delayed observation, without a data set."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paint_api import Paint


IDENTITY = np.eye(4)
TURN = np.diag([-1., 1., -1., 1.])
BACK = [120, 171, 195, 0]


class CloudPaintTest(unittest.TestCase):
    def new_map(self, extrinsic=IDENTITY):
        self.paint = Paint(dict(T_BC=IDENTITY, T_BL=extrinsic,
                                intrinsics=[300, 300, 360, 270]))
        self.addCleanup(self.paint.close)

    def step(self, xyz, camera=IDENTITY, gray=31):
        dst = np.empty((len(xyz), 16), np.uint8)
        photo = gray if isinstance(gray, np.ndarray) else np.full((540, 720), gray, np.uint8)
        direct, events = self.paint.add(np.asarray(xyz), camera, photo, dst)
        self.assertEqual(direct, int(dst[:,15].sum()))
        return dst[:, :12].view('<f4'), dst[:, 12:].tolist(), events.tolist()

    def test_old_xyz_crosses_three_grid_faces_and_samples_own_uv(self):
        self.new_map()
        # Behind the first camera. World XYZ crosses the zero planes on
        # both horizontal axes and the 2 m boundary on the third.
        xyz, colors, events = self.step([[-.005,.005,-2]], TURN)
        np.testing.assert_allclose(xyz, [[.005,.005,2]])
        self.assertEqual((colors, events), ([BACK], []))
        photo = np.zeros((540,720), np.uint8)
        photo[270:272,360:362] = [[0,80],[40,120]]
        # Current return is black. The old one projects at (360.75,270.75)
        # and bilinear interpolation there yields 90, even on the same frame.
        _, colors, events = self.step([[-.005,-.005,1.999]], gray=photo)
        self.assertEqual(colors, [[0,0,0,1]])
        self.assertEqual(events, [[0,90]])
        self.assertEqual(self.step([[0,0,2]], gray=255)[2], [])
        self.assertEqual(self.step([[0,0,-2]], TURN)[2], [])

    def test_occlusion_and_later_unobstructed_frame(self):
        self.new_map()
        # A nearer return two pixels to the right occludes the rear point.
        _, colors, events = self.step([[0,0,2],[2/300,0,1]])
        self.assertEqual((colors, events), ([BACK,[31,31,31,1]], []))
        _, colors, events = self.step([[0,0,2],[0,0,1]], gray=92)
        self.assertEqual((colors, events), ([BACK,[92,92,92,1]], []))
        # Repeated laser hits must not duplicate the two history events.
        _, _, events = self.step([[0,0,2]]*3, gray=0)
        self.assertEqual(sorted(events), [[0,0],[2,0]])
        self.assertEqual(self.step([[0,0,2]], gray=99)[2], [])

    def test_nearby_cell_does_not_replace_laser_depth_support(self):
        self.new_map()
        self.step([[-.018,0,-1],[0,0,-1.033]], TURN)
        # Same spatial cell. First old point lies five pixels away. The
        # second projects to the right pixel but is 33 mm behind it.
        self.assertEqual(self.step([[0,0,1]])[2], [])
        self.assertEqual(self.step([[.018,0,1]], gray=70)[2], [[0,70]])
        self.assertEqual(self.step([[0,0,1.033]], gray=80)[2], [[1,80]])

    def test_current_pose_and_nonidentity_lidar_extrinsic(self):
        ext = np.eye(4)
        ext[:3,3] = [.4,.3,.05]
        self.new_map(ext)
        camera = TURN.copy()
        camera[:3,3] = [2.,0.,1.]
        xyz, colors, _ = self.step([[-.4,-.3,-2.05]], camera)
        np.testing.assert_allclose(xyz, [[2,0,3]], atol=1e-6)
        self.assertEqual(colors, [BACK])
        camera = IDENTITY.copy()
        camera[:3,3] = [1.,0.,1.]
        photo = np.zeros((540,720), np.uint8)
        photo[:,509:512] = 148
        _, colors, events = self.step([[.6,-.3,1.95]], camera, photo)
        self.assertEqual((colors,events), ([[148,148,148,1]], [[0,148]]))

    def test_full_history_ids_survive_bounded_revisit_and_recycling(self):
        self.new_map()
        n = 150003
        hidden = np.tile([0.,0.,-2.], (n,1))
        self.step(hidden, TURN)
        first = self.step([[0,0,2]], gray=22)[2]
        self.assertTrue(0 < len(first) <= 144000)
        second = self.step([[0,0,2]], gray=44)[2]
        self.assertTrue(second)
        np.testing.assert_array_equal(np.array(first+second)[:,0], np.arange(n))
        self.assertEqual(self.step([[0,0,2]])[2], [])
        self.step(hidden[:99], TURN)
        again = self.step([[0,0,2]], gray=51)[2]
        self.assertEqual(again, [[i,51] for i in range(n+3,n+3+99)])

    @staticmethod
    def correction(epoch, first, second, split=1):
        return dict(epoch=epoch, final=False, scan=2,
                    rows=[[17, 0, 0, *first[:3].reshape(-1)],
                          [24, split, 1, *second[:3].reshape(-1)]])

    def ready(self, world, photo=None, camera=IDENTITY, epoch=None, budget=144000):
        points = np.array(world, np.float32).reshape(-1, 3)
        dst = np.empty((len(points), 16), np.uint8)
        dst[:, :12].view('<f4')[:] = points
        dst[:, 12:] = BACK
        dst.setflags(write=False)
        before = dst.copy()
        direct, hist, now = self.paint.add(None, camera, photo, dst, epoch, budget, world_ready=True)
        np.testing.assert_array_equal(before, dst)
        self.assertEqual(len(now), direct)
        self.assertLessEqual(len(hist), budget)
        self.assertEqual(hist.dtype, np.uint32)
        self.assertEqual(now.dtype, np.uint32)
        return hist.tolist(), now.tolist()

    def test_two_block_camera_and_history_rotations_and_translation(self):
        self.new_map()
        # First and current blocks are in different native frames. In the
        # corrected frame their true laser returns project to the same surface.
        ca = TURN.copy()
        ca[:3, 3] = [3., -2., .75]
        cb = IDENTITY.copy()
        cb[:3, :3] = [[0,-1,0],[1,0,0],[0,0,1]]
        cb[:3, 3] = [-4., 2., 1.]
        camera = TURN.copy()
        camera[:3, 3] = [1., 2., 3.]
        seen = np.array([.005, .005, 2., 1.])
        prior = (np.linalg.inv(ca) @ cb @ camera @ seen)[:3]
        self.assertEqual(self.ready([prior]), ([], []))
        # Native history is outside this camera. Current sample is black.
        # Corrected projection at (360.75,270.75) interpolates to 90.
        photo = np.zeros((540,720), np.uint8)
        photo[270:272,360:362] = [[0,80],[40,120]]
        result = self.ready([[1., 2., 1.]], photo, camera, self.correction(1,ca,cb))
        self.assertEqual(result, ([[0,90]], [[1,0]]))
        again = self.ready([[1., 2., 1.]], photo, camera, self.correction(2,ca,cb))
        self.assertEqual(again, ([], [[2,0]]))

    def test_new_epoch_replaces_old_transform_without_cumulative_error(self):
        self.new_map()
        xyz = [[0.,0.,2.]]
        photo = np.full((540, 720), 99, np.uint8)
        self.ready(xyz)
        displaced = IDENTITY.copy()
        displaced[2,3] = .20
        first = self.correction(1, displaced, IDENTITY)
        # The uncorrected point is a perfect match, but corrected Z is 2.2 m.
        self.assertEqual(self.ready(xyz, photo, epoch=first), ([], [[1,99]]))
        second = self.correction(2, IDENTITY, IDENTITY)
        self.assertEqual(self.ready(xyz, photo, epoch=second), ([[0,99]], [[2,99]]))
        self.assertEqual(self.ready(xyz, photo, epoch=first), ([], [[3,99]]))

    def test_hierarchical_culling_matches_dense_projection_under_a_loop(self):
        self.new_map()
        # A grid of isolated support measurements spans the camera field.
        # Small depth perturbations are valid. Unsupported foreground and
        # occluded background are rejected, as are points outside the camera.
        yy, xx = np.mgrid[4:540:9, 4:720:9].reshape(2, -1)
        rays = np.c_[(xx-360)/300, (yy-270)/300, np.ones(len(xx))]
        rng = np.random.default_rng(82)
        z = rng.uniform(.45, 9., len(xx))
        dz = rng.choice([-.12,-.01,.01,.12], size=len(z))
        target = rays*z[:,None]
        old = np.r_[rays*(z+dz)[:,None], rays*-2., rays+[40.,0.,0.]]
        ca, cb, camera = [np.eye(4) for _ in range(3)]
        for m in [ca,cb,camera]:
            rot, _ = np.linalg.qr(rng.normal(size=(3,3)))
            m[:3, :3] = rot
            m[:3,3] = rng.uniform(-2., 2., 3)
        m = np.linalg.inv(ca) @ cb @ camera
        self.ready(old @ m[:3,:3].T + m[:3,3])
        visible = target @ camera[:3,:3].T + camera[:3,3]
        photo = np.full((540,720),127,np.uint8)
        hist, now = self.ready(visible,photo,camera,self.correction(7,ca,cb,len(old)))
        self.assertEqual(len(now),len(visible))
        ids = sorted(i for i,_ in hist)
        self.assertEqual(ids,np.flatnonzero(np.abs(dz)<.025).tolist())

    def test_zero_and_partial_budget_and_black_grayscale(self):
        self.new_map()
        xyz = [[0.,0.,2.]]
        photo = np.zeros((540, 720), np.uint8)
        self.ready(xyz*35)
        self.assertEqual(self.ready(xyz, photo, budget=0), ([], [[35,0]]))
        hist = []
        for i in range(5):
            old, now = self.ready(xyz, photo, budget=7)
            hist += old
            self.assertEqual(now, [[36+i,0]])
        self.assertEqual(hist, [[i,0] for i in range(35)])

    def test_mismatched_snapshot_and_invalid_rotation(self):
        self.new_map()
        xyz = [[0.,0.,2.]]
        self.ready(xyz)
        with self.assertRaises(ValueError):
            self.ready(xyz, epoch=self.correction(1, IDENTITY, IDENTITY, split=2))
        with self.assertRaises(ValueError):
            self.ready(xyz, epoch=self.correction(1, IDENTITY, np.diag([-1.,1.,1.,1.])))
        with self.assertRaises(ValueError):
            self.ready(xyz, budget=144001)

    def test_maximum_slot_and_no_overwrite(self):
        self.new_map()
        count = (4*1024*1024-32)//16
        self.assertEqual(count, 262142)
        guarded = np.full((count+2,16), 219, np.uint8)
        xyz = np.tile([0.,0.,2.], (count+1,1)).astype(np.float32)
        photo = np.full((540,720), 42, np.uint8)
        n, events = self.paint.add(xyz[:-1], IDENTITY, photo, guarded[1:-1])
        self.assertEqual((n,len(events)), (count,0))
        np.testing.assert_array_equal(guarded[[0,-1]], np.full((2,16),219,np.uint8))
        np.testing.assert_array_equal(guarded[1:-1,:12].view('<f4'), xyz[:-1])
        self.assertTrue(np.all(guarded[1:-1,12:] == [42,42,42,1]))
        with self.assertRaises(ValueError):
            self.paint.add(xyz, IDENTITY, photo, guarded[1:])
        # Exercise the same capacity with no exposure and all IDs indexed.
        n, events = self.paint.add(xyz[:-1], IDENTITY, None, np.empty_like(guarded[1:-1]))
        self.assertEqual((n,len(events)), (0,0))
        _, old, now = self.paint.add(xyz[:1], IDENTITY, photo, guarded[1:2], world_ready=True)
        self.assertEqual((len(old), now.tolist()), (144000, [[2*count,42]]))
        np.testing.assert_array_equal(old[:,0], np.arange(count,count+144000))

    def test_invalid_input_is_rejected(self):
        self.new_map()
        with self.assertRaises((ValueError, RuntimeError)):
            self.step([[np.nan,0,1]])
        self.paint.close()
        with self.assertRaises(ValueError):
            self.step([[0,0,1]])


if __name__ == '__main__':
    unittest.main()
