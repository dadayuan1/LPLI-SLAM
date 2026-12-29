"""Check a completed replay without reference poses or sensor assets."""
import argparse
from collections import Counter
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
from export_trajectory import camera_rows, rows, pose, unique_index

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'loop'))
from lvi_loop.manifest import loop_settings


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def visual_gap(native, residuals):
    """Longest run of exposures with neither point nor line support after bootstrap."""
    lookup = {r['stamp_ns']: r for r in residuals}
    first = start = worst = None
    length = longest = 0
    for row in native:
        r = lookup[row['stamp_ns']]
        frame = int(row['raw'])
        if int(r['visual_points']) or int(r['visual_lines']):
            if first is None:
                first = frame
            length = 0
        elif first is not None:
            if not length:
                start = frame
            length += 1
            if length > longest:
                worst, longest = start, length
    check(first is not None, 'No exposure with visual support')
    return dict(first_visual_raw=first, longest_visual_gap=longest, gap_start_raw=worst)


def check_policy(summary, max_visual_gap=None, require_loop=False):
    if max_visual_gap is not None:
        check(summary['longest_visual_gap'] <= max_visual_gap, 'Visual gap exceeds requested limit')
    if require_loop:
        check(summary.get('epochs', 0) >= 1, 'Expected a committed loop')


def verify_ba(run, cfg):
    active = cfg['joint_ba']['enabled']
    check(not cfg['feedback'], 'Feedback must stay off')
    effective = run/'effective_ba.json'
    if active or effective.exists() or cfg['profile'] != 'indoor02':
        switches = json.loads(effective.read_text())
        check(switches['feedback'] is False and switches['joint_solver'] is active
              and switches['output_correction'] is active
              and switches['metric_solver'] is (active and cfg['joint_ba'].get('causal_monocular_lever_ba', False))
              and switches['reference'] is (active and cfg['joint_ba'].get('reference', False)), 'BA mode mismatch')
    if not active:
        check(not any((run/f).exists() for f in ('realtime_states.csv', 'joint_timing.csv',
                  'solver.log', 'reference_timing.csv', 'ba/phase_timing.csv')), 'Unexpected BA output')


def verify_loop(run, cfg, local, summary):
    opts = loop_settings(cfg, recording=True)
    if opts is not None:
        loop = json.loads((run/'loop/run.json').read_text())
        check(loop['complete'] and loop['poses']==len(local) and not loop['dropped']
              and loop['registered']==loop['submitted']==loop['kfs']==summary['keyframes'],
              f"Loop incomplete, registered={loop['registered']} submitted={loop['submitted']} "
              f"dropped={loop['dropped'][:8]}")
        check(not cfg['feedback'], 'Loop isolation')
        check(opts['pose_source']==('local_ba' if cfg['joint_ba']['enabled'] else 'native'), 'Pose source')
        evidence = json.loads((run/'loop/input_proof.json').read_text())
        check(evidence['front_reused'] and evidence['scans']==loop['kfs'], 'Missing frontend scans')
        check(evidence['pnp_only'] and evidence['verification']=='postfit_planes_fixed_through_graph',
              'Unexpected registration protocol')
        with (run/'loop/events.jsonl').open() as f:
            events = [json.loads(line) for line in f]
        check([e['epoch'] for e in events]==list(range(1,loop['epochs']+1)), 'Loop event sequence')
        for event in events:
            check(event['accepted'] is True and event['graph_nn_calls'] == 0
                  and all(math.isfinite(event[k]) for k in ('cost_before', 'cost_after',
                          'holdout_before_m', 'holdout_after_m')), 'Invalid committed edge')
        check(sum(e['drift_check']['accepted'] for e in events)==loop['guard_epochs'], 'Guarded event count')
        with (run/'loop/fits.jsonl').open() as f:
            fits = [json.loads(line) for line in f]
        check(len(fits)==evidence['registration_calls'], 'Registration count')
        with (run/'loop/jobs.jsonl').open() as f:
            jobs = [json.loads(line) for line in f]
        check(len(jobs)==loop['kfs'] and all(j.get('orb_status') == 'ok' for j in jobs),
              'Incomplete loop jobs')
        # A fixed held-out plane set is acquired after registration and logged on the pair.
        with (run/'loop/pairs.jsonl').open() as f:
            held = [json.loads(line).get('held_total', 0) for line in f]
        check(sum(f['batches'] for f in fits) + sum(n > 0 for n in held) == evidence['batches']
              and sum(f['queries'] for f in fits) + sum(held) == evidence['queries'], 'Tree accounting')
        memory = json.loads((run/'loop/memory.json').read_text())
        check(not memory['history_feedback'] and memory['archive_error'] is None, 'History export')
        ready = [[r[k] for k in ('map_id','kf_id','stamp_ns','stage')]
                 for r in rows(run/'data/keyframe_ready.csv') if r['stage'] in ('point','line')]
        with (run/'data/loop_retired_ids.csv').open() as f:
            check([r[:4] for r in csv.reader(f)]==ready and len(ready)==2*loop['kfs'], 'MP stage mismatch')
        snapshots = {(r[0],r[1],r[2]) for r in ready}
        check(len(snapshots)==loop['kfs'] and len(set(map(tuple,ready)))==len(ready), 'Duplicate stage')
        stamps = {int(k):int(t) for m,k,t in snapshots if m=='0'}
        check(len(stamps)==loop['kfs'] and sorted(stamps)==[j['kf_id'] for j in jobs]
              and all(abs(stamps[j['kf_id']]-j['stamp_ns']) <= 2000 for j in jobs), 'Loop job timebase')
        recovered = loop.get('recovered_images', [])
        jobs_by_id = {j['kf_id']:j['stamp_ns'] for j in jobs}
        check(len({k for k,t in recovered})==len(recovered)
              and all(k in jobs_by_id and jobs_by_id[k]==t for k,t in recovered),
              'Invalid replay camera recovery')
        summary['recovered_images'] = len(recovered)
        exports = list(rows(run/'loop/bow_export.csv'))
        check(len(exports) == loop['kfs'], 'BoW export incomplete')
        bow = {(r['kf_id'],r['stamp_ns']) for r in exports}
        check(bow=={(k,t) for _,k,t in snapshots}, 'BoW export incomplete')
        for name, limit in [('online', loop['epochs']), ('guarded', loop['guard_epochs'])]:
            output = list(rows(run/'loop'/(name+'_poses.csv')))
            check([int(r['stamp_ns']) for r in output]==[int(r['stamp_ns']) for r in local], 'Loop pose timestamps')
            last = 0
            for row, reference in zip(output, local):
                transform = pose(row)
                if int(row['map_epoch']) == 0:
                    check(np.allclose(transform, pose(reference), atol=1e-7, rtol=0), 'Pose changed before loop')
                check(last<=int(row['map_epoch'])<=limit, 'Invalid map epoch')
                last = int(row['map_epoch'])
            summary[name + '_published_epoch'] = last
        nodes = np.load(run/'loop/final_nodes.npy', allow_pickle=False)
        check(nodes.shape==(loop['kfs'],4,4) and np.isfinite(nodes).all(), 'Invalid final graph')
        summary.update(loop='on',epochs=loop['epochs'],guard_epochs=loop['guard_epochs'],
                       scans=evidence['scans'], registrations=evidence['registration_calls'],
                       tree_batches=evidence['batches'], tree_queries=evidence['queries'])
    else:
        check(not any((run/path).exists() for path in ('backend','loop','data/loop_retired_ids.csv')),
              'Unexpected loop output in off mode')


def verify(run):
    check((run/'exit-code.txt').read_text().strip()=='0', 'Run failed')
    cfg = json.loads((run/'manifest.json').read_text())
    times = list(map(int,(run/'stamps.txt').read_text().splitlines()))
    n = cfg['frames']
    check(len(times)==n+1 and all(a<b for a,b in zip(times,times[1:])), 'Timebase')
    native = list(rows(run/'native_states.csv'))
    first = int(native[0]['raw'])
    check(first>=1 and (first==4 or cfg['profile']=='indoor02'), 'Unexpected initial frame')
    check([int(r['raw']) for r in native]==list(range(first,n+1)), 'Missing exposure posterior')
    states = {}
    for r in rows(run/'data/states.csv'):
        t = int(r['stamp_ns'])
        check(not states or t>next(reversed(states)), 'Unordered state')
        check(len(r)==550 and all(math.isfinite(float(v)) for v in r.values()), 'State schema or values')
        states[t] = pose(r)
    stamps = list(states)
    for i,r in enumerate(native,first):
        check(int(r['stamp_ns'])==times[i], 'Exposure time')
        j = unique_index(stamps,times[i])
        check(np.allclose(states[stamps[j]],pose(r),atol=1e-7,rtol=0), 'Published pose differs from filter')
    summary = dict(profile=cfg['profile'],frames=n,first=first,poses=len(native),
                   states=len(states),keyframes=len(camera_rows(run)))
    verify_ba(run, cfg)

    summary['local_ba'] = cfg['joint_ba']['enabled']
    summary['loop'] = 'off'
    accepted = 0
    if cfg['joint_ba']['enabled']:
        rt = list(rows(run/'realtime_states.csv'))
        check(len(rt)==len(native), 'Incomplete realtime trajectory')
        delta = []
        for a,b in zip(native,rt):
            check(a['stamp_ns']==b['stamp_ns'] and a['raw']==b['raw'], 'Misaligned realtime pose')
            diff = pose(a)-pose(b)
            check(np.max(np.abs(diff[:3,:3]))<1e-7, 'Unexpected orientation correction')
            delta.append(np.linalg.norm(diff[:3,3]))
        check(max(delta)<=cfg['joint_ba']['max_position_step_m']+1e-8, 'Position correction bound')
        jobs = list(rows(run/'joint_timing.csv'))
        accepted = sum(int(r['accepted']) for r in jobs)
        summary.update(jobs=len(jobs),accepted=accepted,max_delta_m=round(max(delta),6))
    predictions = list(rows(run/'data/exposure_prediction_audit.csv'))
    check([int(r['exposure_ns']) for r in predictions]==times[2:], 'Prediction coverage')
    for i,r in enumerate(predictions,2):
        check(int(r['expected_anchor_ns'])==times[i-1] and r['request_source']=='exposure_event',
              'Prediction provenance')
        if int(r['valid']):
            check(times[i-1]-2000<=int(r['anchor_ns'])<times[i]-2000, 'Anchor outside interval')
    valid = [r for r in predictions if int(r['valid'])]
    for r in valid:
        check(int(r['anchor_ns']) < int(r['exposure_ns']) < int(r['last_real_imu_ns'])
              and float(r['max_gap_ms'])<=25 and r['request_source']=='exposure_event','Prediction leakage or gap')
    check(valid, 'No valid preview')
    for r in rows(run/'data/imu_boundary_audit.csv'):
        check(int(r['left_real_ns'])<=int(r['exposure_ns'])<int(r['first_after_ns'])
              and 0<=float(r['alpha'])<=1 and r['integration_tail_ns']==r['exposure_ns'],'IMU bracket')
    residuals = list(rows(run/'replay/residual_sources.csv'))
    check([int(r['stamp_ns']) for r in residuals]==stamps, 'Residual coverage')
    for channel in ('lidar_rows','visual_points','visual_lines'):
        summary[channel] = sum(int(r[channel])>0 for r in residuals)
        check(summary[channel]>0, 'No contributions from '+channel)
    summary.update(visual_gap(native, residuals))
    with (run/'replay/normalized_weights.csv').open() as f:
        count = 0
        for t,k,total,s,lo,hi in csv.reader(f):
            check(0<float(lo)<=float(hi)<math.inf and 0<float(total)<math.inf
                  and int(k)>0 and math.isclose(float(s),int(k),rel_tol=1e-8),'LiDAR weights')
            if cfg.get("benchmark_preset") == "exposure-20261130":
                check(float(lo)==float(hi)==1.0, "Historical replay requires uniform LiDAR weights")
            count += 1
        check(count>0,'Empty LiDAR weight log')
    summary.update(predictions=len(predictions),valid=len(valid),weight_rows=count)
    verify_loop(run, cfg, rt if cfg['joint_ba']['enabled'] else native, summary)
    summary['rejections'] = dict(Counter(r['prediction_status'] for r in predictions if r['valid']=='0'))
    timings = list(rows(run/'realtime_latency.csv'))
    check([r['raw'] for r in timings] == [r['raw'] for r in native], 'Latency frame mismatch')
    ms = [float(r['exposure_to_esikf_ms']) for r in timings]
    summary['peak_latency_ms'] = round(max(ms), 3)
    profile = run/'data/radar_map_profile.csv'
    if profile.exists():
        inserts = {r['stamp_ns']:float(r['insert_ms']) for r in rows(profile)}
        exposed = [(inserts[r['stamp_ns']], int(r['raw'])) for r in native if r['stamp_ns'] in inserts]
        if exposed:
            check(all(math.isfinite(x) and x >= 0 for x, _ in exposed), 'Invalid insertion time')
            peak, raw = max(exposed)
            summary.update(peak_insert_ms=round(peak, 3), peak_insert_raw=raw)
    check(len(ms)==len(native) and np.isfinite(ms).all(), 'Missing timing')
    summary['elapsed_ms_p50_p95'] = [round(i,2) for i in np.percentile(ms,[50,95])]
    summary['over_100_ms'] = sum(t>100 for t in ms)
    if cfg['joint_ba']['enabled']:
        iters = [int(r['main_iterations']) for r in rows(run/'ba/phase_timing.csv')]
        summary['peak_main_iterations'] = max(iters,default=0)
        check(summary['peak_main_iterations']<=6,'BA budget exceeded')
    t = [int(r['stamp_ns']) for r in rows(run/'data/imu.csv')]
    summary['max_imu_interval_ms'] = round(max(b-a for a,b in zip(t,t[1:]))/1e6,5)
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path,nargs='+')
    ap.add_argument('--max-visual-gap', type=int, help='Maximum consecutive unsupported exposures after visual initialization')
    ap.add_argument('--require-loop', action='store_true', help='Expect at least one commit on a known revisit')
    args = ap.parse_args()
    if args.max_visual_gap is not None and args.max_visual_gap < 0:
        ap.error('Visual gap limit must be non-negative')
    for run in args.run:
        summary = verify(run)
        print(json.dumps(summary, allow_nan=False), flush=True)
        check_policy(summary, args.max_visual_gap, args.require_loop)
