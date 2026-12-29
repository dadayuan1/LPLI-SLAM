"""ROS2 loop sidecar using live camera images, committed keyframes, local scans and exposure-time odometry or BA poses."""

import csv
import os
from collections import OrderedDict, deque

from lvi_loop.probe_clock import mark as _tm

# Change this process before creating ROS, OpenMP and executive threads.
# Keep the input subscriptions and the guarded pose publisher at normal priority.
if __name__ == "__main__" and os.environ.get("LVI_LOOP_CPUS"):
    os.sched_setaffinity(0, {int(i) for i in os.environ["LVI_LOOP_CPUS"].split(",")})
    print("Loop CPU set", sorted(os.sched_getaffinity(0)), flush=True)
import json
import sys
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import monotonic, monotonic_ns

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2

from lvi_loop.keyframe_cloud import KeyframeCloud
from lvi_loop.manifest import loop_settings
from lvi_loop.ready_event import ReadyEvent
from lvi_loop.replay_frame import read_exposure
from lvi_loop.stream_io import FIELDS, pack, save_json
from lvi_loop.visual import keyframe_bow


def ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


class LiveImages:
    def __init__(self):
        self.lock = Lock()
        self.frames = OrderedDict()
        self.committed = {}

    @staticmethod
    def pixels(m):
        if m.encoding not in ("mono8", "8UC1"):
            raise ValueError(m.encoding)
        return np.asarray(m.data, dtype=np.uint8).reshape(m.height, m.step)[:, : m.width].copy()

    def receive(self, m):
        frame = self.pixels(m)
        with self.lock:
            self.frames[ns(m)] = frame
            while len(self.frames) > 64:
                self.frames.popitem(last=False)

    def retain(self, stamp, im):
        with self.lock:
            self.committed[stamp] = im

    def release(self, stamp):
        # Retention protects queued jobs, not completed keyframes.
        with self.lock:
            self.committed.pop(stamp)

    def read(self, stamp):
        with self.lock:
            if stamp in self.committed:
                return self.committed[stamp]
            return self.frames[stamp]

    def close(self):
        pass


class Sidecar:
    def __init__(self, trial):
        cfg = json.loads((trial / "manifest.json").read_text())
        opts = loop_settings(cfg)
        if opts is None:
            raise ValueError("Loop closure is disabled")
        if (
            cfg.get("feedback")
            or os.environ.get("LVI_HISTORY_DIR")
            or os.environ.get("LVI_BA_FEEDBACK_DIR")
        ):
            raise RuntimeError("one-way backend cannot start with feedback enabled")
        self.source = Path(cfg["output"])
        self.out = self.source / "loop"
        self.out.mkdir()
        cal = json.loads((self.source / "data/calibration.json").read_text())
        self.K = cal["intrinsics"]
        self.cal = cal
        self.images = LiveImages()
        self.replay_bag = cfg.get("replay_bag") if "frames" in cfg else None
        self.recovered_images = []
        self.bow_dir = trial / "control/kf_bow"
        from lvi_loop import direct, single_loop

        self.tree = direct.bind(single_loop, cal["T_BL"], self.out)
        self.module = single_loop.SingleLoop(trial, cal["T_BC"], image_provider=self.images)
        self.module.graph.batch_enabled = True
        self.node = rclpy.create_node("lvi_global_loop")
        self.read_lbd = None
        self.node.create_subscription(Image, "/hilti/image", self.on_image, qos_profile_sensor_data)
        if opts["pose_source"] == "native":
            from nav_msgs.msg import Odometry

            # Oxford publishes extra LiDAR-only bridge states between images.
            # Use the replay schedule, not image callback order, as the clock.
            self.exposure_ns = None
            if "frames" in cfg:
                timeline = (self.source / "stamps.txt").read_text().splitlines()
                self.exposure_ns = set(map(int, timeline[1:]))
                if len(self.exposure_ns) != cfg["frames"]:
                    raise ValueError("Invalid exposure schedule")
            self.node.create_subscription(Odometry, "/Odometry", self.on_native, 100)
        elif opts["pose_source"] == "local_ba":
            self.node.create_subscription(PoseStamped, "/lvi/local_ba_pose", self.on_pose, 30)
        else:
            raise ValueError("Unsupported local pose source")
        scan_cfg = opts["keyframe_cloud"]
        self.loop_cloud = KeyframeCloud(cal["T_BL"], **scan_cfg)
        (self.out / "scans").mkdir()
        self.node.create_subscription(PointCloud2, "/cloud_registered_body", self.on_cloud, 10)
        self.pub = self.node.create_publisher(PoseStamped, "/lvi/loop/map_pose", 30)
        self.guard_pub = self.node.create_publisher(PoseStamped, "/lvi/loop/guarded_map_pose", 30)
        self.tf = self.node.create_publisher(TransformStamped, "/lvi/loop/map_to_odom", 5)
        self.lock = Lock()
        self.C = np.eye(4)
        self.epoch = 0
        self.guard_C = np.eye(4)
        self.guard_epoch = 0
        # Committed KFs must survive a slow registration, including their image
        # and the native BoW before its transport slot can be reused.
        self.queue = Queue()
        self.history_view = None
        self.resident = None
        self.accepted_notices = deque()
        self.accepted_pub = None
        from std_msgs.msg import String

        from lvi_loop.pose_map import LocalArchive, PoseMap
        from lvi_loop.resident_map import Archive

        self.accepted_pub = self.node.create_publisher(String, "/lvi/loop/accepted", 5)
        self.resident = LocalArchive(self.source)
        self.history_view = PoseMap(Archive(self.out))
        self.bind_history()
        self.error = None
        self.nkf = 0
        self.nposes = 0
        self.dropped = []
        self.history = OrderedDict()
        self.markers = {}
        self.ready = deque()
        self.registered = set()
        self.submitted = 0
        self.cursor = None
        self.writer_file = (self.out / "online_poses.csv").open("w", buffering=1)
        self.writer = csv.writer(self.writer_file)
        self.writer.writerow(["stamp_ns", "map_epoch", "publish_monotonic_ns", *FIELDS])
        self.guard_file = (self.out / "guarded_poses.csv").open("w", buffering=1)
        self.guard_writer = csv.writer(self.guard_file)
        self.guard_writer.writerow(["stamp_ns", "map_epoch", "publish_monotonic_ns", *FIELDS])
        self.thread = Thread(target=self.work, daemon=True)
        self.thread.start()
        self.kf_guard = self.node.create_guard_condition(self.on_kf_commit)
        self.commit_event = ReadyEvent(
            self.source / "data/keyframe_ready.csv", self.kf_guard.trigger
        )
        (self.out / "READY").touch()

    def bind_history(self):
        if hasattr(self.module, "lines"):
            from lvi_loop.pose_map import ReadOnlyLBD

            self.module.lines.log = self.resident
            self.read_lbd = ReadOnlyLBD()
            self.module.lines.submit_descriptors = self.read_lbd.submit

    def on_kf_commit(self):
        if self.commit_event.error:
            raise RuntimeError("Keyframe event failure") from self.commit_event.error
        self.poll()

    def on_cloud(self, m):
        self.loop_cloud.receive(m)
        if self.ready:
            self.submit_ready()

    def on_image(self, m):
        self.images.receive(m)
        if self.ready:
            self.submit_ready()

    def publish_notices(self, notices):
        # Called only from the ROS executor thread, after releasing the pose lock.
        if not notices:
            return
        from std_msgs.msg import String

        for notice in notices:
            self.accepted_pub.publish(String(data=json.dumps(notice)))

    def on_native(self, m):
        if self.exposure_ns is not None and ns(m) not in self.exposure_ns:
            return
        self.on_pose(PoseStamped(header=m.header, pose=m.pose.pose))

    def on_pose(self, m):
        stamp = ns(m)
        _tm("pose_begin", stamp)
        if self.history and stamp <= next(reversed(self.history)):
            raise ValueError("out-of-order local pose")
        t = m.pose.position
        q = m.pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = [t.x, t.y, t.z]
        self.history[stamp] = T
        while len(self.history) > 128:
            self.history.popitem(last=False)
        with self.lock:
            C, epoch = self.C, self.epoch
            guard_C, guard_epoch = self.guard_C, self.guard_epoch
            notices = tuple(self.accepted_notices)
            self.accepted_notices.clear()
        self.publish_notices(notices)
        vals = pack(C @ T)
        pose = PoseStamped()
        pose.header.stamp = m.header.stamp
        pose.header.frame_id = "lvi_map"
        p = pose.pose.position
        r = pose.pose.orientation
        p.x, p.y, p.z, r.x, r.y, r.z, r.w = vals
        self.pub.publish(pose)
        msg = TransformStamped()
        msg.header = pose.header
        msg.child_frame_id = m.header.frame_id
        p = msg.transform.translation
        r = msg.transform.rotation
        p.x, p.y, p.z, r.x, r.y, r.z, r.w = pack(C)
        self.tf.publish(msg)
        self.writer.writerow([stamp, epoch, round(monotonic() * 1e9), *vals])
        guard_vals = pack(guard_C @ T)
        p = pose.pose.position
        r = pose.pose.orientation
        p.x, p.y, p.z, r.x, r.y, r.z, r.w = guard_vals
        self.guard_pub.publish(pose)
        self.guard_writer.writerow([stamp, guard_epoch, round(monotonic() * 1e9), *guard_vals])
        _tm("pose_end", stamp)
        self.nposes += 1
        if self.ready:
            self.submit_ready()

    def poll(self, final=False):
        if self.error:
            raise RuntimeError("Loop backend failed") from self.error
        f = self.source / "data/keyframe_ready.csv"
        if self.cursor is None:
            if not f.is_file() or not f.stat().st_size:
                return
            self.cursor = f.open()
            header = self.cursor.readline()
            if not header.endswith("\n"):
                self.cursor.close()
                self.cursor = None
                if final:
                    raise RuntimeError("Incomplete keyframe header")
                return
            self.cols = header.strip().split(",")
        from types import SimpleNamespace

        while True:
            offset = self.cursor.tell()
            line = self.cursor.readline()
            if not line.endswith("\n"):
                self.cursor.seek(offset)
                break
            r = dict(zip(self.cols, line.strip().split(",")))
            if r["stage"] not in ("point", "line"):
                continue
            key = (int(r["map_id"]), int(r["kf_id"]))
            if key[0] != 0:
                raise RuntimeError("Map epoch changed, restart local and global epoch together")
            if key in self.registered and key not in self.markers:
                continue
            self.registered.add(key)
            stages = self.markers.setdefault(key, set())
            stages.add(r["stage"])
            if len(stages) == 2:
                self.ready.append(
                    SimpleNamespace(**{k: (v if k == "stage" else int(v)) for k, v in r.items()})
                )
                del self.markers[key]
        self.submit_ready(final)

    def submit_ready(self, final=False):
        while self.ready and self.history:
            m = self.ready[0]
            s = m.stamp_ns
            best = min(self.history, key=lambda x: abs(x - s))
            cloud = self.loop_cloud.get(best)
            if abs(best - s) > 2000 or cloud is None:
                if not final and next(reversed(self.history)) - s < 3e9:
                    break
                self.dropped.append([m.kf_id, "missing_pose_or_scan"])
                self.ready.popleft()
                continue
            with self.images.lock:
                im = self.images.frames.get(best)
            if im is None:
                if not final and next(reversed(self.history)) - s < 0.5e9:
                    break
                # Best-effort DDS can lose an image at startup. Only the
                # replay backend has a second copy. Never delay the publisher.
                msg = read_exposure(self.replay_bag, best, lambda b: deserialize_message(b, Image))
                if msg is None:
                    self.dropped.append([m.kf_id, "missing_camera"])
                    self.ready.popleft()
                    continue
                im = self.images.pixels(msg)
                self.recovered_images.append([m.kf_id, best])
            self.ready.popleft()
            self.images.retain(best, im)
            orb = None
            read_ms = 0.0
            if self.bow_dir:
                before = monotonic()
                orb = keyframe_bow.read(self.bow_dir, m.map_id, m.kf_id, best)
                read_ms = (monotonic() - before) * 1000
                _tm("read_orb")
            _tm("enqueue", m.kf_id)
            self.queue.put((m, best, self.history[best], monotonic(), cloud, orb, read_ms))
            self.submitted += 1

    def settle(self):
        self.poll(final=True)
        while self.ready:
            self.dropped.append([self.ready.popleft().kf_id, "stop_missing_pose"])
        for (_, kid), stages in sorted(self.markers.items()):
            self.dropped.append(
                [kid, "stop_missing_" + "_".join(sorted({"point", "line"} - stages))]
            )
        self.markers.clear()
        if self.cursor and self.cursor.read():
            raise RuntimeError("Incomplete final keyframe record")
        self.queue.put(None, timeout=5)
        self.thread.join(timeout=12)
        if self.thread.is_alive() or self.error:
            raise RuntimeError("Backend drain failed") from self.error
        if self.nkf != self.submitted or self.nkf + len(self.dropped) != len(self.registered):
            raise RuntimeError("Loop job accounting mismatch")

        # No new pose may arrive after STOP. Send final commit metadata exactly
        # once, without synthesizing a map pose, TF, or another camera sample.
        with self.lock:
            notices = tuple(self.accepted_notices)
            self.accepted_notices.clear()
        self.publish_notices(notices)

    def commit_event_result(self, C, e, fe, job=None):
        """Apply one optimized graph epoch. A delayed edge may end before this KF."""
        gate = dict(accepted=True, reason="reserved_scans_and_graph")
        e["drift_check"] = gate
        if gate["accepted"] and self.resident:
            t0 = monotonic_ns()
            generation = self.resident.freeze(
                self.module.index, self.module.graph.world, self.guard_epoch + 1
            )
            _tm("view_request_ready")
        with self.lock:
            self.C = C.copy()
            self.epoch += 1
            e["epoch"] = self.epoch
            if gate["accepted"]:
                self.guard_C = C.copy()
                self.guard_epoch += 1
                if self.resident:
                    ready_ns = self.history_view.swap(generation)
                _tm("global_commit")
                if self.history_view:
                    # Geometry uses the measured pair, timing uses the selection window.
                    notice = {
                        k: int(e[k])
                        for k in (
                            "i",
                            "j",
                            "stamp_i",
                            "stamp_j",
                            "confirmed_kf",
                            "confirmed_stamp",
                            "commit_kf",
                            "commit_stamp",
                        )
                        if k in e
                    }
                    notice.update(
                        Z=np.asarray(e["Z"]).tolist(), epoch=self.guard_epoch, drift_check=gate
                    )
                    self.accepted_notices.append(notice)
        if self.resident and gate["accepted"]:
            self.history_view.persist(generation, ready_ns)
            _tm("view_sent", self.guard_epoch)
            timing = job if job is not None else e
            timing["history_submit_ms"] = (monotonic_ns() - t0) / 1e6
        save_json(fe, e)
        _tm("event_written")

    def work(self):
        if os.environ.get("LVI_LOOP_CPUS"):
            # Linux nice applies only to this worker and the workers it creates.
            print("Loop worker nice", os.nice(2), flush=True)
        try:
            with (
                (self.out / "events.jsonl").open("w", buffering=1) as fe,
                (self.out / "jobs.jsonl").open("w", buffering=1) as fj,
                (self.out / "pairs.jsonl").open("w", buffering=1) as fp,
            ):
                while True:
                    item = self.queue.get()
                    if item is None:
                        # Drain a confirmed but incomplete lookahead window on the
                        # sole graph writer, before the event stream is closed.
                        flush = getattr(self.module, "flush_selection", None)
                        if flush is not None:
                            t0 = monotonic_ns()
                            e = flush()
                            if e is not None:
                                e["selection_flush_ms"] = (monotonic_ns() - t0) / 1e6
                                e["end_of_stream"] = True
                                self.commit_event_result(self.module.graph.map_from_odom(), e, fe)
                        break
                    m, s, T, received, cloud, orb, read_ms = item
                    _tm("dequeue", m.kf_id)
                    start = monotonic()
                    native_points = self.tree.sample(s)
                    points = native_points.astype("<f4")
                    _tm("sample")
                    t0 = monotonic_ns()
                    self.resident.ingest(m, s, points, self.images.read(s), orb)
                    _tm("resident_ingest", m.kf_id)
                    self.history_view.scan(s, points)
                    _tm("scan_submit", s)
                    depth = self.resident.birth_samples(m.kf_id)
                    _tm("birth_samples")
                    ingest_ms = (monotonic_ns() - t0) / 1e6
                    _tm("cache_submit")
                    try:
                        C, e, pairs, j = self.module.observe(
                            m.kf_id, s, T, self.K, native_points, depth, orb=orb
                        )
                    finally:
                        if self.resident:
                            self.resident.release(m.kf_id)
                        self.images.release(s)
                    _tm("loop_return")
                    if self.resident:
                        j["history_ingest_ms"] = ingest_ms
                    if orb is not None:
                        if self.module.visual.extractor is not None:
                            raise RuntimeError("Unexpected online ORB extractor")
                        j.update(
                            orb_source="keyframe",
                            orb_status=orb.status,
                            orb_count=len(orb.xy),
                            orb_nodes=int(np.count_nonzero(orb.nodes != keyframe_bow.NO_NODE))
                            if orb.nodes is not None
                            else 0,
                            bow_words=len(orb.words),
                            bow_read_ms=read_ms,
                        )
                    # Don't pin the final camera packet in a blocked queue.get().
                    del item, orb, cloud, depth
                    if e is not None:
                        self.commit_event_result(C, e, fe, j)
                    _tm("job_timed")
                    j.update(
                        total_ms=(monotonic() - received) * 1000,
                        queue_wait_ms=(start - received) * 1000,
                        queued_after=self.queue.qsize(),
                    )
                    save_json(fj, j)
                    for p in pairs:
                        save_json(fp, p)
                    self.nkf += 1
                    _tm("job_end", m.kf_id)
        except BaseException as e:
            self.error = e

    def run(self):
        try:
            while not (self.out / "STOP").exists():
                rclpy.spin_once(self.node, timeout_sec=0.01)
                if self.error:
                    raise RuntimeError("Loop backend failed") from self.error
            # Drain DDS samples already sent by the local publisher before the STOP marker.
            for _ in range(20):
                rclpy.spin_once(self.node, timeout_sec=0.01)
            self.commit_event.close()
            self.settle()
            _tm("flush_begin")
            if not self.nposes or not self.nkf:
                raise RuntimeError("Missing local poses or keyframes")
            if self.history_view:
                self.resident.poses.through(None)
                self.history_view.submit(
                    self.resident.freeze(
                        self.module.index, self.module.graph.world, self.guard_epoch, final=True
                    )
                )
                self.history_view.close()
                _tm("flush_end")
                import resource

                counts = self.resident.counts()
                counts.update(
                    lazy_geometry=True,
                    history_mask=0,
                    history_feedback=False,
                    indexed_orb_frames=len(self.module.visual.frames),
                    retained_camera_frames=len(self.images.committed),
                )
                counts.update(
                    archive_error=self.history_view.archive_error,
                    poses=len(self.resident.poses._index),
                    snapshots=self.history_view.records,
                    sidecar_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                (self.out / "memory.json").write_text(json.dumps(counts, indent=2) + "\n")
            if self.bow_dir and (self.bow_dir / "export.csv").is_file():
                (self.out / "bow_export.csv").write_text(
                    "kf_id,stamp_ns,export_ns\n" + (self.bow_dir / "export.csv").read_text()
                )
            (self.out / "run.json").write_text(
                json.dumps(
                    dict(
                        poses=self.nposes,
                        kfs=self.nkf,
                        registered=len(self.registered),
                        submitted=self.submitted,
                        dropped=self.dropped,
                        recovered_images=self.recovered_images,
                        all_registered_retained=not self.dropped,
                        epochs=self.epoch,
                        guard_epochs=self.guard_epoch,
                        complete=True,
                    )
                )
            )
        finally:
            self.commit_event.close()
            if self.history_view:
                self.history_view.close()
            if self.read_lbd:
                self.read_lbd.close()
            self.writer_file.close()
            self.guard_file.close()
            if self.cursor:
                self.cursor.close()
            self.node.destroy_node()
            self.module.visual.close()
            if hasattr(self, "tree"):
                np.save(self.out / "final_nodes.npy", np.asarray(self.module.graph.world))
                self.tree.close()


if __name__ == "__main__":
    rclpy.init()
    cv2.setNumThreads(1)
    try:
        from rclpy.utilities import remove_ros_args

        args = remove_ros_args(args=sys.argv)
        if len(args) != 2:
            raise SystemExit("usage: python -m lvi_loop.sidecar TRIAL [--ros-args ...]")
        Sidecar(Path(args[1])).run()
    finally:
        rclpy.try_shutdown()
