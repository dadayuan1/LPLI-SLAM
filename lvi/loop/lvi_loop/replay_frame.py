"""Recover one lost camera message from its exact replay exposure only."""

from contextlib import closing
from pathlib import Path
import sqlite3


def read_exposure(bag, stamp_ns, decode):
    if not bag:
        return None
    db = (Path(bag) / "full.db3").resolve()
    # No nearest-neighbor lookup. Reject duplicates, clock mismatches and
    # malformed images rather than substituting a different exposure.
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute(
            "SELECT m.data FROM messages AS m JOIN topics AS t ON m.topic_id=t.id "
            "WHERE t.name='/hilti/image' AND t.type='sensor_msgs/msg/Image' "
            "AND t.serialization_format='cdr' AND m.timestamp=? LIMIT 2",
            (int(stamp_ns),),
        ).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError("Ambiguous replay camera exposure")
    msg = decode(rows[0][0])
    t = msg.header.stamp
    if t.sec * 1_000_000_000 + t.nanosec != stamp_ns:
        raise ValueError("Replay camera header and exposure disagree")
    if (msg.encoding not in ("mono8", "8UC1") or not 0 < msg.width <= msg.step
            or msg.height <= 0 or len(msg.data) != msg.height * msg.step):
        raise ValueError("Invalid replay camera frame")
    return msg
