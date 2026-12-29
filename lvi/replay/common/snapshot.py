"""Immutable prefix snapshots; source export-ready offsets are authoritative."""
from pathlib import Path
import csv,json,os,shutil
FILES={'keyframes.csv':'keyframes_end','point_observations.csv':'point_observations_end','point_depths.csv':'point_depths_end','line_observations.csv':'line_observations_end','line_depths.csv':'line_depths_end','point_aliases.csv':'point_aliases_end','line_aliases.csv':'line_aliases_end'}
index={}
def prefix(path,cutoff):
 key=str(path);entry=index.get(key)
 with path.open('rb') as f:
  header=f.readline();col=header.decode().strip().split(',').index('stamp_ns')
  offset,last,prior=entry if entry else (len(header),None,-1)
  if cutoff<prior:raise RuntimeError('Nonmonotonic snapshot cutoff')
  f.seek(offset)
  while True:
   start=f.tell();line=f.readline()
   if not line or not line.endswith(b'\n'):break
   ns=int(line.split(b',')[col])
   if ns>cutoff:break
   offset=f.tell();last=ns
 index[key]=(offset,last,cutoff)
 return offset,last

def copy_prefix(src,dst,size):
 with src.open('rb') as f,dst.open('wb') as g:
  left=size
  while left:
   b=f.read(min(left,1024*1024))
   if not b:raise RuntimeError('Truncated snapshot source')
   g.write(b);left-=len(b)
  if size:
   f.seek(size-1)
   if f.read(1)!=b'\n':raise RuntimeError('Partial export row')

def create(source,dest,kid,imu_available_ns):
 source=Path(source);dest=Path(dest)
 with (source/'keyframe_ready.csv').open() as f:ready=[r for r in csv.DictReader(f) if int(r['kf_id'])==kid and r['stage'] in ('point','line')]
 if {r['stage'] for r in ready} != {'point','line'}:raise RuntimeError('Incomplete joint map commit')
 marker=max(ready,key=lambda r:int(r['ready_steady_ns']));stamp=int(marker['stamp_ns'])
 if imu_available_ns<=stamp:raise ValueError("Expected IMU sample after keyframe")
 temp=dest.with_name(dest.name+'.building');temp.mkdir(parents=True,exist_ok=False);sizes={}
 try:
  for name,key in FILES.items():
   size=int(marker[key]);copy_prefix(source/name,temp/name,size);sizes[name]=size
  for name in ['states.csv','state_metadata.csv','imu.csv']:
   cutoff=imu_available_ns if name=='imu.csv' else stamp+2000
   size,last=prefix(source/name,cutoff)
   if last is None or (last<stamp if name=='imu.csv' else abs(last-stamp)>2000):raise RuntimeError('Missing anchor or IMU bracket '+name)
   copy_prefix(source/name,temp/name,size);sizes[name]=size
  shutil.copy2(source/'calibration.json',temp/'calibration.json')
  manifest={'kf_id':kid,'stamp_ns':stamp,'map_id':int(marker['map_id']),'watermark':marker,'imu_available_ns':imu_available_ns,'prefix_bytes':sizes}
  (temp/'snapshot.json').write_text(json.dumps(manifest,indent=2));os.rename(temp,dest)
 except BaseException:
  shutil.rmtree(temp);raise
 return manifest
