"""Body IMU preintegration between two exposure timestamps.

T_WB rotates body vectors into the native world frame.  dR is R_i.T @ R_j.
dv and dp integrate specific force expressed in the initial body frame.  The
caller supplies world gravity and the initial velocity when forming residuals.
Bias is frozen at the first exposure.  All public times are integer ns.
"""
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class _Rows:
    """Newline-terminated numeric CSV rows. A partial writer row stays pending."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.inode = None
        self.columns = {}

    def update(self, consume, clear):
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        identity = (st.st_dev, st.st_ino)
        if self.inode != identity or st.st_size < self.offset:
            self.inode, self.offset, self.columns = identity, 0, {}
            clear()
        if self.offset == st.st_size:
            return
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                self.offset += len(line)
                parts = line.rstrip(b'\r\n').split(b',')
                if not self.columns:
                    self.columns = {name.decode(): i for i, name in enumerate(parts)}
                elif len(parts) == len(self.columns):
                    consume(self.columns, parts)
                elif len(parts) > 1:
                    raise ValueError(f'{self.path}: incomplete numerical row')


class Inertial:
    """Read raw IMU and ESIKF state ledgers as they are published by one run."""

    def __init__(self, data_folder):
        folder = Path(data_folder)
        self._imu = _Rows(folder / 'imu.csv')
        self._states = _Rows(folder / 'states.csv')
        self._times, self._values = [], []
        self._state_times, self._state_values = [], {}
        calibration = folder / 'calibration.json'
        noise = json.loads(calibration.read_text()).get('imu_sample_variance', {}) if calibration.exists() else {}
        # The native calibration records variance per sample at nominal 200 Hz.
        self._q_gyro = float(noise.get('gyro', 0)) / 200.
        self._q_acc = float(noise.get('acc', 0)) / 200.
        self._refresh_imu()
        self._refresh_states()

    def _refresh_imu(self):
        def clear():
            self._times.clear()
            self._values.clear()

        def consume(col, row):
            t = int(row[col['stamp_ns']])
            if self._times and t <= self._times[-1]:
                raise ValueError('IMU timestamps must increase strictly')
            self._times.append(t)
            self._values.append(tuple(float(row[col[k]]) for k in ('wx', 'wy', 'wz', 'ax', 'ay', 'az')))

        self._imu.update(consume, clear)

    def _refresh_states(self):
        def clear():
            self._state_times.clear()
            self._state_values.clear()

        def consume(col, row):
            t = int(row[col['stamp_ns']])
            # Missing P in a reduced diagnostic ledger still uses the floors.
            def bias_sigma(start):
                names = [f'P{i}_{i}' for i in range(start, start + 3)]
                return np.sqrt(max(0., *(float(row[col[name]]) if name in col else 0. for name in names)))

            def vector(prefix):
                return np.array([float(row[col[prefix + axis]]) for axis in 'xyz'])

            if t not in self._state_values:
                if self._state_times and t < self._state_times[-1]:
                    raise ValueError('state ledger timestamps must be ordered')
                self._state_times.append(t)
            self._state_values[t] = (vector('v'), vector('bg'), vector('ba'), vector('g'),
                                     float(row[col['accel_scale']]), bias_sigma(15), bias_sigma(18))

        self._states.update(consume, clear)

    def _state(self, t):
        self._refresh_states()
        if t in self._state_values:
            return self._state_values[t]
        # Old ROS KF ledgers serialize stamps via double seconds. The raw IMU
        # integration limits remain the exact supplied exposure timestamps.
        pos = bisect_left(self._state_times, t)
        near = self._state_times[max(0, pos-1):pos+1]
        if near:
            nearest = min(near, key=lambda s: abs(s-t))
            if abs(nearest-t) <= 2000:
                return self._state_values[nearest]
        return None

    def velocity(self, stamp_ns):
        """Native initial velocity in world axes, or None when unavailable."""
        s = self._state(int(stamp_ns))
        return None if s is None else s[0].copy()

    def between(self, t1_ns, t2_ns):
        """Preintegrate with measured samples bracketing both time boundaries.

        Missing starting calibration state, missing IMU coverage, nonfinite
        measurements, or a gap >4 nominal periods (and <=25 ms maximum
        tolerated interval) suppress this individual factor.
        """
        a, b = int(t1_ns), int(t2_ns)
        if b <= a:
            return None
        state = self._state(a)
        if state is None:
            return None
        _, bg, ba, gravity, scale, bg_sigma, ba_sigma = state
        self._refresh_imu()
        lo, hi = bisect_right(self._times, a)-1, bisect_left(self._times, b)
        if lo < 0 or hi >= len(self._times):
            return None
        raw_ns = np.array(self._times[lo:hi+1], dtype=np.int64)
        periods = np.diff(self._times[max(0,lo-64):lo+1])
        if len(periods) < 4:
            periods = np.diff(raw_ns)
        gap_limit = min(25_000_000., 4. * np.median(periods))
        if np.any(np.diff(raw_ns) > gap_limit):
            return None
        raw = np.asarray(self._values[lo:hi+1])
        if (not np.isfinite(raw).all() or not np.isfinite(np.r_[bg, ba, gravity, scale, bg_sigma, ba_sigma]).all()
                or scale <= 0):
            return None
        # Integer differences are exact before converting to seconds. Avoid
        # linear interpolation on epoch timestamps stored as doubles.
        dt = (b-a)*1e-9
        sample = raw.copy()
        if a != raw_ns[0]:
            sample[0] = raw[0] + (raw[1]-raw[0]) * ((a-raw_ns[0])/(raw_ns[1]-raw_ns[0]))
        if b != raw_ns[-1]:
            sample[-1] = raw[-2] + (raw[-1]-raw[-2]) * ((b-raw_ns[-2])/(raw_ns[-1]-raw_ns[-2]))
        raw_ns[0], raw_ns[-1] = a, b
        h = np.diff(raw_ns)*1e-9
        mid = (sample[1:] + sample[:-1])*.5
        phi = (mid[:, :3] - bg)*h[:, None]
        full = Rotation.from_rotvec(phi).as_matrix()
        half = Rotation.from_rotvec(.5*phi).as_matrix()
        rotations = np.empty((len(h)+1, 3, 3))
        rotations[0] = np.eye(3)
        for i, step in enumerate(full):
            rotations[i+1] = rotations[i] @ step
        specific = np.einsum('nij,nj->ni', half, mid[:, 3:]*scale-ba)
        delta_v = np.einsum('nij,nj->ni', rotations[:-1], specific) * h[:, None]
        remaining = (b-raw_ns[:-1])*1e-9 - h*.5
        # Effective standard deviations for a frozen-bias graph sharing the
        # filter's IMU. Account for bias, modeled sample noise and conservative
        # endpoint/model floors, independent of dataset and evaluation truth.
        r_var = self._q_gyro*dt + (bg_sigma*dt)**2
        a_var = self._q_acc*dt + (ba_sigma*dt)**2
        return dict(dt=dt, dR=rotations[-1], dp=remaining @ delta_v, dv=delta_v.sum(axis=0),
                    g=gravity.copy(), bg=bg.copy(), ba=ba.copy(), accel_scale=scale,
                    sigma_R=np.sqrt(np.deg2rad(.20)**2 + r_var),
                    sigma_p=np.sqrt(.010**2 + (.015*dt)**2 + .25*a_var*dt**2),
                    sigma_v=np.sqrt(.040**2 + (.030*dt)**2 + a_var),
                    n_intervals=len(h), max_interval_s=float(max(h)))
