"""Single-view incremental renderer. Never rebase stored native returns."""
import ctypes as ct
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
DISPLAY = np.array([1., -1., -1.])
MODES = ('gray', 'intensity', 'height')
IDENTITY = np.eye(4)
MAX_SCANS = 2**31-1


def require(valid):
    if not valid:
        raise ValueError('Invalid point view or correction table')


def compact(obj):
    return json.dumps(obj, allow_nan=False, separators=(',', ':')).encode()


@lru_cache(None)
def build(kind='draw'):
    require(kind == 'draw')
    p, i = ct.c_void_p, ct.c_int
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'draw.so'
        subprocess.run(['c++', '-std=c++17', '-O3', '-march=native', '-fPIC', '-shared',
                        str(HERE/'draw.cpp'), '-o', str(path)], check=True)
        lib = ct.CDLL(str(path))
    lib.draw_create.argtypes, lib.draw_create.restype = [], p
    lib.draw_free.argtypes, lib.draw_free.restype = [p], None
    lib.draw_reset.argtypes, lib.draw_reset.restype = [p], None
    lib.draw_pending.argtypes, lib.draw_pending.restype = [p], ct.c_uint32
    args = [p,p,p,i,p,i,p,i,i,ct.c_float,i,i,p]
    lib.draw_frame.argtypes = lib.draw_camera.argtypes = args
    lib.draw_blocks.argtypes = args + [p,p,i,p,i,i,i]
    return lib


def projection(w, h, yaw, pitch, span, focus):
    c, s, a, b = math.cos(yaw), math.sin(yaw), math.sin(pitch), math.cos(pitch)
    scale = min(w,h)/span
    axes = np.array([[c,s,0],[-s*a,c*a,b],[s*b,-c*b,a]])*np.array([scale,-scale,1])[:,None]
    return np.ascontiguousarray(np.c_[axes*DISPLAY, [w*.5,h*.5,0]-axes@focus], np.float32)


def camera_projection(w, h, cam, intr):
    """Match the 180°-rotated preview at the original optical pixel centres."""
    fx,fy,cx,cy = intr
    require(w*3 == h*4 and min(fx,fy) > 0)
    display = np.array([[-fx,0,720-.5-cx],[0,-fy,540-.5-cy],[0,0,1.]])
    display[:2] *= w/720.
    return np.ascontiguousarray(display @ np.linalg.inv(cam)[:3], np.float32)


class Table:
    """Disjoint half-open intervals. Native PLY IDs and scan offsets start at zero."""
    def __init__(self, rows=()):
        if not len(rows):
            rows = [[0,0,0,*IDENTITY[:3].ravel()]]
        a = np.asarray(rows, np.float64)
        require(a.ndim == 2 and a.shape[1] == 15 and np.isfinite(a).all())
        offsets = a[:,1:3]
        require(np.all((offsets>=0) & (offsets<=MAX_SCANS) & (offsets==np.floor(offsets)))
                and not offsets[0].any() and np.all(np.diff(offsets[:,0])>=0)
                and np.all(np.diff(offsets[:,1])>0))
        self.rows = a
        self.scans = np.ascontiguousarray(a[:,2], np.int64)
        self.matrices = np.ascontiguousarray(a[:,3:].reshape(-1,3,4))
        # Zero returns are possible with a near cut. Preserve every scan for
        # trajectory purposes, but omit empty point ranges in the native ABI.
        occupied = np.r_[np.diff(offsets[:,0])>0, True]
        self.starts = np.ascontiguousarray(a[occupied,1], '<u4')
        self.transforms = np.ascontiguousarray(self.matrices[occupied], '<f4')

    def arrays(self, count):
        stop = self.starts.searchsorted(count)
        return self.starts[:stop], self.transforms[:stop]

    def at(self, scan):
        t = np.eye(4)
        t[:3] = self.matrices[self.scans.searchsorted(scan, side='right')-1]
        return t

    def trajectory(self, start, path):
        if not path:
            return []
        idx = np.searchsorted(self.scans,np.arange(start,start+len(path)),side='right')-1
        native = np.asarray(path, np.float64)*DISPLAY
        t = self.matrices[idx]
        result = (np.einsum('nij,nj->ni', t[:,:,:3], native)+t[:,:,3])*DISPLAY
        return np.round(result, 5).tolist()


def newest_first(previous, current, step, batches):
    """Apply current matrices to newest intervals, keep old prefix in its old graph."""
    require(0 < step <= batches)
    if step == batches:
        return current, 0
    split = len(current.rows)*(batches-step)//batches
    boundary = int(current.scans[split])
    if not boundary:
        return current, 0
    old = previous.rows[previous.scans < boundary] if previous else [[0,0,0,*IDENTITY[:3].ravel()]]
    return Table(np.vstack((old,current.rows[split:]))),boundary


class View:
    def __init__(self, rec):
        self.rec = rec
        self.lock = threading.Lock()
        self.lib = build('draw')
        self.handle = self.lib.draw_create()
        if not self.handle:
            raise MemoryError('Draw cache')
        self.colors = np.zeros(len(rec.points), '<u2')
        self.cursor = 0
        self.tables = {}

    def close(self):
        with self.lock:
            if self.handle:
                self.lib.draw_free(self.handle)
                self.handle = None

    def recolor(self, end, count):
        if end < self.cursor:
            # A scan with no retained returns may still recolor older points.
            # Its undo therefore cannot rely on a decrease in point count.
            self.lib.draw_reset(self.handle)
        lo, hi = sorted((end,self.cursor))
        for i in range(lo,hi,512*1024):
            events = self.rec.events[i:min(hi,i+512*1024)]
            require(events[:,0].max() < (count if end>self.cursor else len(self.colors))
                    and events[:,1].max() <= 255)
            self.colors[events[:,0]] = events[:,1]+1 if end>self.cursor else 0
        previous, self.cursor = self.cursor, end
        return self.rec.events[previous:end]

    def _graph(self, graphs, index, q, done):
        """Each browser sends its last rendered version and step, independently."""
        mode = q.get('correction','auto')
        version, step = q.get('version',0), q.get('step',0)
        require(mode in ('auto','before','after','replay')
                and type(version)==int and type(step)==int and step>=0 and version>=0)
        eligible = [i for i,r in enumerate(graphs) if len(r['rows']) and r['scan']<=index]
        if not eligible:
            return None,0,0,0,0,0,False
        last = eligible[-1]
        graph = graphs[last]
        current = self._table(graphs,last)
        epoch = int(graph['epoch'])
        # Epoch zero holds the terminal pose table for a run with no loops.
        # Adopt its coordinates silently instead of animating a false closure.
        if epoch == 0:
            return current,last+1,0,0,0,epoch,False
        # Timeline rewind must not show a future graph. Before shows raw
        # odometry and after applies the full latest eligible table.
        batches = min(16,len(current.rows))
        if mode == 'before':
            return None,last+1,0,batches,0,epoch,False
        same = version == last+1
        advance = mode == 'replay' or (mode == 'auto' and (not done or q.get('playing')
                                                        or (same and 0<step<batches)))
        if (mode == 'auto' and last and version == last and step > 0
                and graphs[last-1]['epoch']==epoch and graph.get('final')):
            # A final snapshot can add keyframes to the same graph. Complete
            # the old sweep if still active, otherwise adopt the extension.
            old_batches = min(16,len(graphs[last-1]['rows']))
            advance = step < old_batches
            same = True
        new_step = min(step+1,batches) if same and advance else (1 if advance else batches)
        old = None
        if new_step < batches:
            # Replay compares with the previous *epoch*. The final table for
            # this epoch may be identical to its immediately preceding snapshot.
            previous = next((i for i in reversed(eligible[:-1]) if graphs[i]['epoch']!=epoch),None)
            if previous is not None:
                old = self._table(graphs,previous)
        table, boundary = newest_first(old,current,new_step,batches)
        return table,last+1,new_step,batches,boundary,epoch,new_step<batches

    def _table(self, graphs, index):
        if index not in self.tables:
            self.tables[index] = Table(graphs[index]['rows'])
            if len(self.tables)>4:
                del self.tables[next(iter(self.tables))]
        return self.tables[index]

    def render(self, q):
        data = self.rec
        require(isinstance(q,dict))
        w,h,size,t,after,known = [q[k] for k in ('w','h','size','scan','after','known')]
        require(all(type(i)==int for i in (w,h,t,size,after,known)) and 32<=w<=4096
                and 32<=h<=4096 and w*h<=8410000 and size in (1,2,3,5)
                and 0<=t<=MAX_SCANS and 0<=after<=MAX_SCANS and 0<=known<=MAX_SCANS)
        focus = q['focus']
        yaw,pitch,span,top = [q[k] for k in ('yaw','pitch','span','top')]
        require(isinstance(focus,list) and len(focus)==3 and
                all(type(x) in (float,int) and abs(x)<=10000 for x in [yaw,pitch,span,top,*focus])
                and .1<=span<=2000)
        require(all(type(q[k])==bool for k in ('fast','cut','follow')))
        require(all(type(q.get(k,False))==bool for k in ('chase','hide','playing','poll')))
        mode = q.get('color','gray')
        intensity = getattr(data,'intensity',None)
        require(mode in MODES and (mode!='intensity' or intensity is not None))
        def unchanged():
            # Each scan can trigger two redraws, first raw and then with
            # photo/gray events. Also notice graph-only or terminal changes.
            if not data.rows or after != len(data.rows):
                return False
            r = data.rows[-1]
            return (q.get('event',-1)==r['end_event'] and q.get('painted')==r.get('painted',True)
                    and q.get('generation',-1)==len(getattr(data,'corrections',()))
                    and not q.get('animating') and not q.get('pending'))
        with data.changed:
            if not t and after==len(data.rows) and not data.done and not data.failure and (not after or unchanged()):
                data.changed.wait(.065)
            available = len(data.rows)
            done = data.done
            if data.failure:
                raise RuntimeError('Mapping stopped')
            profile = getattr(data,'profile','lab')
            if q.get('poll') or not available or (not t and unchanged()):
                return compact(dict(last=available,done=done,profile=profile)), b'', b''
            index = min(t or available,available)
            row = dict(data.rows[index-1])
            graphs = tuple(getattr(data,'corrections',()))
            painted_count = getattr(data,'painted_count',available)
            offset = data.rows[index-2]['end_photo'] if index>1 else 0
            following_stamp = data.rows[index]['stamp_ns'] if index<available else None
        count, event = row['end_point'], row['end_event']
        require(0<=count<=min(len(self.colors),MAX_SCANS) and 0<=event<=len(data.events))
        if intensity is not None:
            require(intensity.dtype==np.dtype('<f4') and intensity.flags.c_contiguous
                    and intensity.ndim==1 and len(intensity)>=count)
        painted = bool(row.get('painted',True))
        start = time.perf_counter()
        with self.lock:
            require(self.handle)
            table,version,step,batches,boundary,epoch,animating = self._graph(graphs,index,q,done)
            # Send the whole path only when its transform changes. Extra
            # positions let the client rewind without a second graph request.
            if (q.get('version',0),q.get('step',0)) != (version,step) or known>available:
                known = 0
            path = data.track[known:available]
            delta = table.trajectory(known,path) if table else path
            pose = table.at(index-1) if table else IDENTITY
            pos = np.array([row[k] for k in ('px','py','pz')])
            direction = np.array([row[k] for k in ('dx','dy','dz')])
            pos = (pose[:3,:3]@(pos*DISPLAY)+pose[:3,3])*DISPLAY
            direction = (pose[:3,:3]@(direction*DISPLAY))*DISPLAY
            optical = q['follow'] and 'optics' in row
            if q['follow'] or q.get('chase'):
                yaw = math.atan2(-direction[0],direction[1])
                focus = (pos+direction*.85).tolist()
            if optical:
                camera,k = row['optics']
                mat = camera_projection(w,h,pose@camera,k)
            else:
                mat = projection(w,h,yaw,pitch,span,focus)
            fast = q['fast'] or animating
            # Recover from an interactive preview without one very large
            # reprojection blocking the next live scan.
            strategy = 1 if fast else (2 if not done and not t else 0)
            bgr = np.empty((h,w,3),'u1')
            changes = self.recolor(event,count)
            starts,transforms = table.arrays(count) if table else (None,None)
            touched = self.lib.draw_blocks(
                self.handle,data.points.ctypes.data,self.colors.ctypes.data,count,
                changes.ctypes.data,len(changes),mat.ctypes.data,w,h,
                top if q['cut'] and not optical else math.inf,size,strategy,bgr.ctypes.data,
                starts.ctypes.data if table else None,transforms.ctypes.data if table else None,
                len(starts) if table else 0,intensity.ctypes.data if intensity is not None else None,
                MODES.index(mode),int(q.get('hide',False)),int(optical))
            require(touched>=0)
            pending = self.lib.draw_pending(self.handle)
        photo = (os.pread(data.photo.fileno(),row['end_photo']-offset,offset)
                 if painted and row.get('has_image',True) else b'')
        ok,jpeg = cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,92])
        require(ok)
        elapsed = (time.perf_counter()-start)*1e3
        total_direct = int(row.get('direct_total',max(0,row['gray']-event)))
        info = dict(scan=index,profile=profile,fromLog=getattr(data,'log_rate',None) is not None,lowLoad=getattr(data,"low_load",False),optical=optical,calibrated='optics' in row,
                    last=available,done=done,count=count,gray=row['gray'],added=event,
                    directTotal=total_direct,painted=painted,paintedCount=painted_count,
                    backlog=max(0,available-painted_count),queue=int(row.get('backlog',0)),
                    version=version,step=step,batches=batches,boundary=boundary,
                    epoch=epoch,animating=animating,generation=len(graphs),
                    intensity=intensity is not None,photo=bool(photo),pending=pending,
                    new=row['updated'],points=row['points'],sec=(row['stamp_ns']-data.rows[0]['stamp_ns'])*1e-9,
                    period=((following_stamp-row['stamp_ns'])/1e6 if following_stamp else 100),
                    delta=delta,known=known,direction=direction.tolist(),focus=focus,
                    yaw=yaw,fast=fast,drawn=touched,ms=round(elapsed,2),bytes=jpeg.nbytes)
        return compact(info),memoryview(jpeg),photo
