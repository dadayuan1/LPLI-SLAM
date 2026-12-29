"""Keyframe-source expiry in sensor time and a metric bound on the delivered position."""
from collections import deque
from statistics import median
import numpy as np


def within_step(position, native, limit):
    shift=np.asarray(position)-np.asarray(native)
    return bool(np.isfinite(shift).all() and np.linalg.norm(shift)<=limit)


class CorrectionLifetime:
    def __init__(self, stride):
        self.stride=stride
        self.intervals=deque(maxlen=5)
        self.last_ns=None
        self.valid_ns=0

    def candidate(self, stamp_ns, exposure_interval_ns):
        if self.last_ns is not None:
            interval=stamp_ns-self.last_ns
            if interval<=0:
                raise ValueError('BA source exposure time must advance')
            self.intervals.append(interval)
        self.last_ns=stamp_ns
        cadence=median(self.intervals) if self.intervals else self.stride*exposure_interval_ns
        self.valid_ns=round(2*cadence)
        return self.valid_ns
