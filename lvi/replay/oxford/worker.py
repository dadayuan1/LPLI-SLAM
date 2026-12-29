"""Run the shared Ceres window on committed map exports and exposure-aligned scans."""
from bisect import bisect_right
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import monotonic, sleep

import numpy as np

from snapshot import create

POSITION = ('px', 'py', 'pz')


class JointWorker:
    def __init__(self, output, settings, imu_stamps, log):
        self.output = output
        self.settings = settings
        self.imu_stamps = imu_stamps
        self.in_memory = settings.get('fast_front',False) or settings.get('balanced',False)
        if self.in_memory:
            self.control = Path(tempfile.mkdtemp(prefix='lvi-joint-ba-',dir='/dev/shm'))
        else:
            self.control = output / 'worker'
            self.control.mkdir()
        self.result = output / 'ba'
        self.result.mkdir()
        self.process = None
        self.log = log
        self.vote = None
        if settings.get('validated_tracks'):
            from track_vote import TrackVote
            self.vote = TrackVote()
        self.track_step = np.zeros(3)
        self.track_support = 0
        self.sequence = 0
        self.initial_prior_ns = None
        self.previous = None
        self.output_cursor = None

    def close(self):
        if self.process is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.output_cursor is not None:
            self.output_cursor.close()
        if self.in_memory:
            shutil.rmtree(self.control)

    def solve(self, marker):
        start = monotonic()
        self.sequence += 1
        stamp = int(marker['stamp_ns'])
        kid = int(marker['kf_id'])
        index = bisect_right(self.imu_stamps, stamp)
        if index == len(self.imu_stamps):
            raise RuntimeError('Joint BA keyframe lacks a real IMU boundary')
        directory = self.control / str(self.sequence)
        create(self.output/'data', directory, kid, self.imu_stamps[index])
        # Use a physical filter posterior and its covariance at the graph boundary.
        calfile=directory/'calibration.json'
        calibration=json.loads(calfile.read_text())
        if self.initial_prior_ns is None:
            with (directory/'keyframes.csv').open() as f:
                first=min(int(r['stamp_ns']) for r in csv.DictReader(f)
                          if int(r['stamp_ns'])>calibration['bootstrap_stamp_ns'])
            with (directory/'states.csv').open() as f:
                self.initial_prior_ns=max(int(r['stamp_ns']) for r in csv.DictReader(f)
                                          if int(r['stamp_ns'])<first-2000)
            (self.output/'incumbent_initial_prior.json').write_text(json.dumps(
                dict(configured_ns=calibration['bootstrap_stamp_ns'],prior_ns=self.initial_prior_ns,first_kf_ns=first)))
        calibration['bootstrap_stamp_ns']=self.initial_prior_ns
        calfile.write_text(json.dumps(calibration))
        next_link = self.control/"next"
        next_link.symlink_to(directory)
        next_link.replace(self.control/'current')
        if self.previous:
            shutil.rmtree(self.previous)
        self.previous = directory
        if self.process is None:
            env = os.environ.copy()
            env['LVI_BA_RADAR_REFERENCE']=str(int(self.settings.get('reference',False)))
            env.update(LVI_ASYNC_BA='1', LVI_BA_FAST_CONTROL='1', LVI_BA_TOTAL_MAIN_ITERATIONS='6',
                       LVI_BA_CORRELATED_LINE_DEPTH='1', LVI_BA_RECORDED_FRONTEND='1',
                       LVI_BA_DEPTH_WEIGHT=str(self.settings['point_depth_weight']),
                       LVI_BA_ATTITUDE_ANCHOR_RAD=str(self.settings['attitude_sigma_rad']),
                       LVI_BA_ABSOLUTE_ANCHOR_M=str(self.settings['pose_sigma_m']))
            command = [os.environ['LVI_LIVE_BA_BINARY'],
                       '--data', str(self.control/'current'), '--out', str(self.result),
                       '--mode', 'point-lines', '--point-aliases', '--window', '10',
                       '--max-iterations', '6','--live-control',str(self.control),
                       '--radar-scans',str(self.output/'scans'),
                       '--radar-voxel',str(self.settings['radar_voxel_m']),
                       '--radar-sigma',str(self.settings['radar_sigma_m'])]
            if self.settings.get('balanced'):
                command=['nice','-n','5',*command]
            self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        request = self.control/'request.tmp'
        request.write_text(f'{self.sequence} {kid}\n')
        request.replace(self.control/'request')
        for _ in range(10000):
            status = self.process.poll()
            if status is not None:
                raise RuntimeError(f'Joint BA solver stopped with code {status}')
            ready = self.control/'ready'
            if ready.is_file():
                parts = ready.read_text().split()
                if parts and int(parts[0]) == self.sequence:
                    break
            sleep(.002)
        else:
            raise TimeoutError('Timed out waiting for joint BA result')
        if int(parts[1]) != kid or int(parts[2]) != stamp:
            raise RuntimeError('Joint BA returned a different keyframe')
        if self.output_cursor is None:
            self.output_cursor = (self.result/'causal.csv').open()
            self.causal = csv.DictReader(self.output_cursor)
        latest = None
        for row in self.causal:
            latest = row
        if latest is None or int(latest['stamp_ns']) != stamp:
            raise RuntimeError('Joint BA result was incomplete')
        accepted = bool(int(parts[3]))
        candidate = np.array([float(latest[k]) for k in POSITION])
        if self.vote is not None:
            self.track_step,self.track_support = self.vote.update(directory,self.output/'scans',kid)
        return accepted, candidate, np.array([float(latest[k]) for k in ('qx','qy','qz','qw')]), (monotonic()-start)*1000
