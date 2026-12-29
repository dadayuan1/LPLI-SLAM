"""LPLI-SLAM online point map. Acquisition never waits for shading or display."""
import argparse
from contextlib import closing
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import struct
import sys
import tempfile
import threading
import time
import webbrowser

import cv2
import numpy as np

from blocks import Graph, restore
from scan_log import replay as log_scans
from draw_api import View, compact
from paint_api import Paint, build
from stream import Rows, camera_pose, native, scans, world

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools'))
from export_semantic_inputs import decode_lab_image, topic, message
sys.path.insert(0, str(HERE.parent/'lvi'/'loop'))
from lvi_loop.manifest import loop_settings

LIMIT = 1_000_000_000  # sparse mappings, no in-memory point-count eviction
FIELDS = ('scan stamp_ns received_ns start_ns published_ns backlog points direct updated '
          'end_point end_event end_photo raw_points has_image copy_ns laser_ns paint_epoch '
          'budget waiting px py pz dx dy dz').split()
CAMERA_FIELDS = ['stamp_ns','fx','fy','cx','cy'] + [f't{i}{j}' for i in range(3) for j in range(4)]
CLOUD = 'points.ply'
EVENTS = 'updates.bin'


def require(ok):
    if not ok:
        raise ValueError('Invalid map stream, timestamp or buffer')


def header(n, corrected=False):
    # Float32 XYZ must start at an aligned offset in the memory-mapped PLY.
    frame = 'corrected' if corrected else 'native   '
    return (f'ply\nformat binary_little_endian 1.0\n'
            f'comment LPLI-SLAM {frame} world coordinates in meters, unmerged returns\n'
            f'comment observed 0 = blue fallback, 1 = image luminance\n'
            f'element vertex {n:012d}\n'
            f'property float x\nproperty float y\nproperty float z\nproperty uchar red\n'
            f'property uchar green\nproperty uchar blue\nproperty uchar observed\nend_header\n').encode()


def optics(root):
    with (root/'optics.csv').open() as f:
        for raw in csv.DictReader(f):
            values = np.array([float(raw[k]) for k in CAMERA_FIELDS[1:]])
            cam = np.eye(4)
            cam[:3] = values[4:].reshape(3,4)
            yield int(raw['stamp_ns']),cam,values[:4]

def check_optics(r, pose):
    stamp,cam,k = pose
    require(stamp == r['stamp_ns'] and np.isfinite(cam).all() and np.isfinite(k).all()
            and len(k) == 4 and min(k[:2]) > 0)
    R = cam[:3,:3]
    require(np.allclose(R.T @ R,np.eye(3),atol=1e-5) and np.linalg.det(R) > 0)
    # Only accept a pose associated with the same recorded camera and world frame.
    actual = np.r_[cam[:3,3],cam[:3,2]] * [1,-1,-1,1,-1,-1]
    require(np.allclose(actual,[r[x] for x in FIELDS[-6:]],atol=1e-5,rtol=0))
    return cam,k



class Recording:
    """Append points and attach color events via separate committed prefixes."""
    def __init__(self, root, replay=False, profile='lab', minimum=0., limit=LIMIT, low_load=False):
        self.root = Path(root)
        self.rows, self.track, self.corrections = [], [], []
        self.changed = threading.Condition()
        self.done = replay
        self.failure = False
        self.drained = False
        self.painted_count = 0
        self.profile = profile
        self.minimum = minimum
        self.limit = limit
        self.low_load = low_load and not replay
        self.dispatch_ms = 0.
        self.log_rate = None
        if replay:
            self._load()
            return
        require(0 < limit <= LIMIT and 0 <= minimum < 50)
        self.root.mkdir(parents=True)
        (self.root/'corrections.jsonl').touch(exist_ok=False)
        self.points = np.memmap(root/CLOUD,'u1','w+',offset=len(header(0)),shape=(limit,16))
        self.events = np.memmap(root/EVENTS,'<u4','w+',shape=(limit,2))
        self.intensity = np.memmap(root/'intensity.f32','<f4','w+',shape=(limit,))
        self.photo = (root/'camera.bin').open('x+b',buffering=0)

    def _load(self):
        root = self.root
        meta = json.loads((root/'summary.json').read_text())
        self.profile,self.minimum=meta['profile'],meta['minimum_m']
        self.log_rate = meta.get('log_rate')
        require(self.profile in ('lab','oxford','synthetic') and meta['format']==2)
        total = count = offset = direct = stamp = 0
        poses = optics(root)
        with (root/'frames.csv').open() as fp:
            for raw in csv.DictReader(fp):
                r={k:(float(raw[k]) if k in FIELDS[-6:] else int(raw[k])) for k in FIELDS}
                require(r['scan']==len(self.rows)+1 and stamp < r['stamp_ns']
                        and 0<=r['direct']<=r['points']<=r['raw_points'] and 0<=r['updated']<=total
                        and r['has_image'] in (0,1) and all(math.isfinite(v) for v in r.values()))
                delta=r['end_photo']-offset
                require((0<delta<=2**21) if r['has_image'] else delta==0)
                total+=r['points']
                count+=r['direct']+r['updated']
                direct+=r['direct']
                stamp,offset=r['stamp_ns'],r['end_photo']
                require(0<=total==r['end_point']<=LIMIT and count==r['end_event']<=total)
                r.update(optics=check_optics(r,next(poses)),painted=True,gray=count,direct_total=direct)
                self.track.append([r[k] for k in ('px','py','pz')])
                self.rows.append(r)
        require(next(poses,None) is None and 0<total==meta['points'] and count==meta['gray']
                and len(self.rows)==int((root/'complete').read_text())==meta['scans'])
        with (root/CLOUD).open('rb') as f:
            require(f.read(len(header(total))) == header(total))
        require((root/CLOUD).stat().st_size == len(header(total))+total*16 and
                (root/EVENTS).stat().st_size == 8*count and (root/'camera.bin').stat().st_size == offset
                and (root/'intensity.f32').stat().st_size==4*total)
        self.points = np.memmap(root/CLOUD,'u1','r',offset=len(header(total)),shape=(total,16))
        self.events = np.memmap(root/EVENTS,'<u4','r',shape=(count,2)) if count else np.empty((0,2),'<u4')
        self.intensity = np.memmap(root/'intensity.f32','<f4','r',shape=(total,))
        self.painted_count=len(self.rows)
        restore(self)
        self.photo = (root/'camera.bin').open('rb')

    def append(self,r):
        with self.changed:
            prev = self.rows[-1] if self.rows else {}
            r.update(painted=False,direct=0,updated=0,backlog=len(self.rows)-self.painted_count,
                     **{k:prev.get(k,0) for k in ('direct_total','end_event','gray','end_photo')})
            self.track.append([r[k] for k in ('px','py','pz')])
            r['laser_ns']=time.time_ns()
            self.rows.append(r)
            self.changed.notify_all()

    def finish(self):
        r=self.rows[-1]
        n,u=r['end_point'],r['end_event']
        require(n and self.painted_count==len(self.rows))
        for name,length in [(CLOUD,len(header(n))+16*n),(EVENTS,8*u),('intensity.f32',4*n)]:
            with (self.root/name).open('r+b') as f:
                if name==CLOUD:
                    f.write(header(n))
                f.truncate(length)
        summary=dict(format=2,low_load=self.low_load,log_rate=self.log_rate,profile=self.profile,minimum_m=self.minimum,scans=len(self.rows),points=n,
                     gray=u,direct=r['direct_total'],raw_points=sum(t['raw_points'] for t in self.rows),
                     images=sum(t['has_image'] for t in self.rows),peak_backlog=max(t['backlog'] for t in self.rows),
                     corrections=len(self.corrections),done_ns=time.time_ns())
        (self.root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        (self.root/'complete').write_text(str(len(self.rows))+'\n')
        with self.changed:
            self.done=True
            self.changed.notify_all()


def history_budget(pending, cost_ms, low_load, dispatch_ms):
    """Shed only optional revisits. Never delay a scan to wait for load information."""
    if pending >= 3 or (low_load and dispatch_ms > 50):
        return 0
    if low_load:
        return 12000 if pending or cost_ms > 40 or dispatch_ms > 10 else 48000
    return 36000 if pending or cost_ms > 65 else 144000


def shade(rec,cal,bag,errors):
    """The PLY doubles as the work queue. Backlog retains indices, never another cloud."""
    try:
        with closing(sqlite3.connect(bag.as_uri()+'?mode=ro&immutable=1',uri=True)) as db, \
                closing(Paint(cal)) as paint, (rec.root/'frames.csv').open('x',buffering=1) as log:
            sensor = topic(db,'/hilti/image','sensor_msgs/msg/Image')
            out=csv.writer(log)
            out.writerow(FIELDS)
            point=event=index=direct_total=0
            cost=0.
            while True:
                with rec.changed:
                    rec.changed.wait_for(lambda: index<len(rec.rows) or rec.drained or rec.failure)
                    if rec.failure or index==len(rec.rows):
                        return
                    r=rec.rows[index]
                    pending=len(rec.rows)-index-1
                    table=rec.corrections[-1] if rec.corrections else None
                start=time.time_ns()
                # Yield historical work first. Never skip an image or its own scan.
                budget=history_budget(pending,cost,rec.low_load,rec.dispatch_ms)
                image=None
                if r['has_image']:
                    image=decode_lab_image(message(db,sensor,r['stamp_ns']))
                end=r['end_point']
                direct,old,new=paint.add(None,r['optics'][0],image,rec.points[point:end],
                                         table,budget,world_ready=True)
                require(direct==len(new) and event+len(old)+direct<=end)
                for batch in (new,old):
                    rec.events[event:event+len(batch)]=batch
                    event+=len(batch)
                direct_total+=direct
                point=end
                if image is not None:
                    ok,jpg=cv2.imencode('.jpg',cv2.flip(image,-1),[cv2.IMWRITE_JPEG_QUALITY,85])
                    require(ok and rec.photo.write(jpg)==jpg.nbytes)
                pos=rec.photo.tell()
                with rec.changed:
                    r.update(direct=direct,updated=len(old),painted=True,start_ns=start,budget=budget,
                             paint_epoch=table['epoch'] if table else 0,waiting=pending,
                             backlog=len(rec.rows)-index-1)
                    for tail in rec.rows[index:]:
                        tail.update(end_event=event,gray=event,direct_total=direct_total,end_photo=pos)
                    index+=1
                    rec.painted_count=index
                    r['published_ns']=time.time_ns()
                    rec.changed.notify_all()
                cost=.8*cost+.2*(r['published_ns']-start)/1e6
                out.writerow([r[k] for k in FIELDS])
                if index%250==0:
                    print('Map',index,'points',point,'gray',event,'queue',r['backlog'],flush=True)
    except Exception as exc:
        errors.append(exc)
        with rec.changed:
            rec.failure=True
            rec.changed.notify_all()


def capture(run,rec):
    deadline=time.monotonic()+240
    while not all(p.is_file() for p in (run/'data/calibration.json',run/'manifest.json',run/'stamps.txt')):
        if time.monotonic()>deadline:
            raise TimeoutError('Localization did not publish the calibration')
        time.sleep(.035)
    cfg=json.loads((run/'manifest.json').read_text())
    require(cfg['profile']==rec.profile and not cfg.get('feedback'))
    require(loop_settings(cfg, recording=rec.log_rate is not None) is not None)
    cal=json.loads((run/'data/calibration.json').read_text())
    stamps=set(map(int,(run/'stamps.txt').read_text().splitlines()[1:]))
    bag=(Path(cfg['replay_bag'])/'full.db3').resolve(strict=True)
    graph=Graph(run,rec,cal)
    source=(scans(run,rec.low_load) if rec.log_rate is None else log_scans(run,rec.root,rec.log_rate))
    timings=Rows(run/'realtime_latency.csv')
    display=np.array([1,-1,-1])
    errors=[]
    worker=threading.Thread(target=shade,args=(rec,cal,bag,errors),daemon=True)
    worker.start()
    point=0
    try:
        with (rec.root/'optics.csv').open('x',buffering=1) as opt:
            writer=csv.writer(opt)
            writer.writerow(CAMERA_FIELDS)
            for seq,(stamp,pose,xyz,strength,copy,received) in enumerate(source,1):
                if rec.low_load and rec.log_rate is None:
                    for timing in timings.take():
                        rec.dispatch_ms=float(timing['dispatch_wait_ms'])
                if errors:
                    raise errors[0]
                require(point+len(xyz)<=rec.limit)
                cam=camera_pose(pose,cal)
                world_lidar=cam @ np.linalg.inv(cal['T_BC']) @ cal['T_BL']
                n=world(xyz,strength,world_lidar,rec.minimum,rec.points[point:point+len(xyz)],
                        rec.intensity[point:point+len(xyz)])
                point+=n
                r=dict(scan=seq,stamp_ns=stamp,received_ns=received,copy_ns=copy,
                       raw_points=len(xyz),points=n,end_point=point,has_image=int(stamp in stamps),
                       optics=(cam,cal['intrinsics']))
                r.update(zip(FIELDS[-6:],np.r_[cam[:3,3]*display,cam[:3,2]*display]))
                writer.writerow([stamp,*cal['intrinsics'],*cam[:3].ravel()])
                rec.append(r)
                graph.update()
        graph.update(True)
        with (run/'data/posterior_map_pipeline.csv').open() as pipeline:
            require([int(row['stamp_ns']) for row in csv.DictReader(pipeline)] ==
                    [row['stamp_ns'] for row in rec.rows])
    except BaseException:
        rec.failure=True
        raise
    finally:
        with rec.changed:
            rec.drained=True
            rec.changed.notify_all()
        worker.join()
    if errors:
        raise errors[0]
    rec.finish()


class PrivateHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 5
    # Browsers pull many small deltas in order on one persistent connection.
    disable_nagle_algorithm = True

    def log_message(self, *args):
        # The path includes a private per-session capability.
        pass

    def headers_for(self, kind, length):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy',
                         "default-src 'none'; connect-src 'self'; img-src blob: data:; "
                         "script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass
class Handler(PrivateHandler):
    def allow(self, endpoint):
        return (self.headers.get_all('Host')==[self.server.host] and
                self.headers.get('Sec-Fetch-Site')!='cross-site' and
                self.path==self.server.prefix+endpoint)

    def do_GET(self):
        if not self.allow(''):
            self.send_error(404)
            return
        page = self.server.page
        self.headers_for('text/html; charset=utf-8',len(page))
        self.wfile.write(page)

    def do_POST(self):
        if (not self.allow('draw') or self.headers.get_all('Origin')!=['http://'+self.server.host]
                or self.headers.get('Content-Type')!='application/json' or self.headers.get('Transfer-Encoding')):
            self.close_connection = True
            self.send_error(403)
            return
        try:
            n = int(self.headers.get('Content-Length','0'))
            require(0<n<=2048)
            meta, picture, photo = self.server.view.render(json.loads(self.rfile.read(n)))
        except (KeyError,TypeError,ValueError,OverflowError,RecursionError):
            self.close_connection = True
            self.send_error(400)
            return
        except RuntimeError:
            self.send_error(503)
            return
        self.headers_for('application/octet-stream',4+len(meta)+len(picture)+len(photo))
        self.wfile.write(struct.pack('<I',len(meta))+meta)
        if len(picture):
            self.wfile.write(picture)
            self.wfile.write(photo)


def serve(args, rec, view):
    with ThreadingHTTPServer(('127.0.0.1',0), Handler) as server:
        server.view = view
        server.prefix = '/' + secrets.token_urlsafe(24) + '/'
        server.host = f'127.0.0.1:{server.server_port}'
        server.page = (HERE/'viewer.html').read_bytes()
        url = 'http://'+server.host+server.prefix
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with tempfile.NamedTemporaryFile(dir=rec.root,mode='w',delete=False) as f:
                f.write(url+'\n')
            os.replace(f.name,rec.root/'url.txt')
            print('Local viewer URL written to',rec.root/'url.txt',flush=True)
            if args.open:
                webbrowser.open(url)
            if args.run:
                capture(args.run,rec)
            if args.stay or not args.run:
                print('Recording ready. Ctrl+C stops the local viewer.',flush=True)
                threading.Event().wait()
            else:
                time.sleep(args.grace)
        except KeyboardInterrupt:
            if not rec.done:
                raise
        except Exception:
            rec.failure = True
            raise
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='Recording directory')
    parser.add_argument('--run',type=Path,help='Read the full-scan ring into a new recording')
    parser.add_argument('--from-log',action='store_true',help='Replay completed --record-only input, no ROS')
    parser.add_argument('--rate',type=float,help='Sensor time multiplier for --from-log (default 1)')
    parser.add_argument('--open',action='store_true')
    parser.add_argument('--stay',action='store_true')
    parser.add_argument('--low-load',action='store_true',help='Limit live refresh and optional historical shading')
    parser.add_argument('--grace',type=int,default=10)
    parser.add_argument("--profile", choices=["lab","oxford"],default="lab")
    parser.add_argument("--minimum",type=float)
    args = parser.parse_args()
    if args.from_log and not args.run:
        parser.error('--from-log needs --run pointing to the recorded run/')
    if args.rate is not None and (not args.from_log or not .01<=args.rate<=100):
        parser.error('--rate is for --from-log only (0.01 to 100)')
    if args.from_log and not (args.run.parent/'io.done').is_file():
        parser.error('Missing io.done, run the --record-only stage first')
    os.umask(0o077)
    cv2.setNumThreads(1)
    if args.run:
        native()
        build('paint')
    minimum = (.8 if args.profile=='lab' else 0.) if args.minimum is None else args.minimum
    rec = Recording(args.directory,replay=not args.run,profile=args.profile,minimum=minimum,low_load=args.low_load)
    if args.from_log:
        rec.log_rate=args.rate or 1.
    try:
        with closing(View(rec)) as view:
            serve(args,rec,view)
    finally:
        rec.photo.close()


if __name__=='__main__':
    main()
