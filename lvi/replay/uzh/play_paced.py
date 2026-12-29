"""Observe the native UZH publishers, keeping the BA worker outside the sensor publisher process."""
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

import rclpy
from joint_replay import Replay

class UzhReplay(Replay):
    def due(self,raw):
        return self.scheduled[raw]

    def run(self,bag,log):
        driver=subprocess.Popen([sys.executable,str(Path(__file__).with_name('sensors.py')),str(bag)])
        try:
            exposures=self.output/'exposures.csv'
            deadline=monotonic()+45
            while driver.poll() is None:
                if monotonic()>deadline:raise TimeoutError('Missing exposure schedule')
                if exposures.is_file():
                    with exposures.open() as f:
                        rows=list(csv.DictReader(f))
                    if len(rows)==len(self.stamps) and rows[-1]['scheduled_mono_ns']:
                        break
                sleep(.02)
            else:raise RuntimeError('UZH sensor process exited before exposure schedule')
            self.scheduled={int(r['raw']):int(r['scheduled_mono_ns'])*1e-9 for r in rows}
            self.dispatched=self.scheduled # true source publish times are joined after the run
            deadline=self.due(len(self.stamps))+110
            while self.raw_written<len(self.stamps) or self.resolved_through<len(self.stamps) or self.joint_job or (self.general and self.general.pending()):
                if not self.node.count_publishers('/Odometry') and self.raw_written>4 and self.raw_written<len(self.stamps):
                    raise RuntimeError(f'Odometry publisher stopped after frame {self.raw_written}')
                if driver.poll() not in (None,0) or monotonic()>deadline:
                    raise RuntimeError(f'Incomplete UZH replay raw={self.raw_written} scans={self.resolved_through}')
                rclpy.spin_once(self.node,timeout_sec=.002)
                self.collect()
                if self.raw_written and self.raw_written%100==0 and self.frames!=self.raw_written:
                    self.frames=self.raw_written
                    print('input frame',self.frames,flush=True)
            if driver.wait(timeout=40)!=0:raise RuntimeError('Sensor publisher failed')
            with (self.output/'image_published.csv').open() as f:
                for raw,r in enumerate(csv.DictReader(f),1):
                    self.arrivals.writerow([raw,int(r['stamp_ns']),self.due(raw),int(r['begin_mono_ns'])*1e-9])
            print('COMPLETE images',len(self.stamps),flush=True)
        finally:
            if driver.poll() is None:
                driver.terminate();driver.wait(timeout=10)
            if self.joint:self.joint.close()

if __name__=='__main__':
    trial=Path(__file__).resolve().parents[1]
    m=json.loads((trial/'manifest.json').read_text());bag=Path(sys.argv[1])
    rclpy.init()
    with ExitStack() as log:
        observer=UzhReplay(bag/'full.db3',log,Path(m['output']),m['joint_ba'],int(os.environ['LVI_TEST_END_NS']))
        try:observer.run(bag,log)
        finally:observer.node.destroy_node();rclpy.shutdown()
    import pandas as pd
    directory=Path(m['output'])
    lat=pd.read_csv(directory/'realtime_latency.csv')
    src=pd.read_csv(directory/'source_arrivals.csv').set_index('raw')
    lat['dispatch_wait_ms']=((src.dispatch_monotonic-src.arrival_monotonic)*1000).loc[lat.raw].to_numpy()
    lat.to_csv(directory/'realtime_latency.csv',index=False)
