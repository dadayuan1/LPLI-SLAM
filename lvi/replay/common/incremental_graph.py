"""Append newly arrived pose-graph factors and reuse their linearizations."""

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from native_kernels import solve_normal
from pose_graph import cross


class LinearFactors:
    def __init__(self, dimension):
        self.dimension = dimension
        self.rows = []
        self.columns = []
        self.values = []
        self.target = []

    def append(self, parts, target, inverse_sigma):
        start = len(self.target)
        self.target.extend(np.asarray(target) * inverse_sigma)
        for node, column, block in parts:
            if node == 0:
                continue
            i, j = np.nonzero(block)
            self.rows.extend((start + i).tolist())
            self.columns.extend(((node - 1) * self.dimension + column + j).tolist())
            self.values.extend((block[i, j] * inverse_sigma).tolist())

    def matrix(self, size):
        return sparse.csr_matrix((self.values, (self.rows, self.columns)),
                                 shape=(len(self.target), size))


class IncrementalGraph:
    """Use the same three IRLS passes, warming from the previous prefix."""

    def __init__(self, config):
        self.config = config
        self.dimension = 6 if config['attitude'] else 3
        self.odometry = LinearFactors(self.dimension)
        self.visual = LinearFactors(self.dimension)
        self.visual_groups = []
        self.group_count = 0
        self.state = np.empty(0)
        self.eye = np.eye(3)
        self.zero = np.zeros(3)

    def advance(self, poses, stamps, links):
        j = len(poses) - 1
        if j == 0:
            return np.zeros(self.dimension)
        cfg = self.config
        eye, zero = self.eye, self.zero
        dt = (stamps[j] - stamps[j - 1]) * 1e-9
        displacement = poses[j][:3] - poses[j - 1][:3]
        sigma = cfg['odom_pos_m'] * np.sqrt(.35 + dt + 1.5 * np.linalg.norm(displacement))
        blocks = [(j - 1, 0, -eye), (j, 0, eye)]
        if cfg['attitude']:
            blocks.append((j - 1, 3, cross(displacement)))
            self.odometry.append([(j - 1, 3, -eye), (j, 3, eye)], zero, 1 / cfg['odom_angle'])
            self.odometry.append([(j, 3, eye)], zero, 1 / cfg['absolute_angle'])
        self.odometry.append(blocks, zero, 1 / sigma)

        for link in links:
            i = link.i
            assert link.j == j and i < j
            start = len(self.visual.target)
            source = Rotation.from_quat(poses[i][3:])
            translation = source.apply([link.x, link.y, link.z])
            expected = poses[j][:3] - poses[i][:3]
            sigma = (link.pos_sigma if hasattr(link, 'pos_sigma') else
                     cfg['visual_pos_m'] * (1. + 15. * link.dual_disagreement_m) *
                     np.clip(np.sqrt(45 / min(link.support0, link.support1)), .5, 1.65))
            if link.gap_s < cfg['min_gap']:
                sigma *= cfg.get('short_sigma_gain', 1.)
            blocks = [(i, 0, -eye), (j, 0, eye)]
            if cfg['attitude']:
                blocks.append((i, 3, cross(translation)))
                relative = Rotation.from_quat([link.qx, link.qy, link.qz, link.qw])
                target = Rotation.from_quat(poses[j][3:])
                rotation = (source * relative * target.inv()).as_rotvec()
                angle_sigma = (link.rot_sigma if hasattr(link, 'rot_sigma') else
                               cfg['visual_angle'] * sigma / cfg['visual_pos_m'])
                self.visual.append([(i, 3, -eye), (j, 3, eye)], rotation, 1 / angle_sigma)
            self.visual.append(blocks, translation - expected, 1 / sigma)
            self.visual_groups.extend([self.group_count] * (len(self.visual.target) - start))
            self.group_count += 1
        self.state = np.r_[self.state, np.zeros(self.dimension)]
        if not self.group_count:
            return self.state[-self.dimension:].copy()

        odometry = self.odometry.matrix(self.state.size)
        visual = self.visual.matrix(self.state.size)
        normal = (odometry.T @ odometry).tocsc()
        target = np.asarray(self.visual.target)
        groups = np.asarray(self.visual_groups, dtype=np.int32)
        solve_normal(normal, visual, target, groups, self.group_count, cfg['robust_norm'], self.state)
        return self.state[-self.dimension:].copy()
