"""Exercise the KF handoff without ROS, the bag or the vocabulary."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from lvi_loop.visual import keyframe_bow as wire
from lvi_loop.visual.place import VisualPlace


def test_handoff():
    p = np.zeros(2, wire.POINT)
    p["uv"] = [[20, 30], [45, 29]]
    p["desc"][0, :] = 150
    words = np.array([(4, 0, 0.25), (15, 0, 0.75)], wire.WORD)
    t = 1720000000000000000
    header = wire.HEADER.pack(1, 0, 4, t, len(p), len(words))
    data = header + p.tobytes() + words.tobytes()
    with TemporaryDirectory() as directory:
        file = Path(directory) / "4.bow"

        def read():
            return wire.read(directory, 0, 4, t)

        assert read().status == "missing"
        file.write_bytes(data)
        assert wire.read(directory, 0, 68, t).status == "identity"
        assert wire.read(directory, 1, 4, t).status == "identity"
        assert wire.read(directory, 0, 4, t - 2001).status == "identity"
        good = wire.read(directory, 0, 4, t + 128)
        assert good.status == "ok" and not good.xy.flags.writeable
        assert good.nodes is None
        nodes = np.array([15, wire.NO_NODE], dtype=wire.NODE)
        v2 = (
            wire.HEADER.pack(2, 0, 4, t, len(p), len(words))
            + data[wire.HEADER.size :]
            + nodes.tobytes()
        )
        file.write_bytes(v2)
        decoded = read()
        assert decoded.status == "ok" and not decoded.nodes.flags.writeable
        np.testing.assert_array_equal(decoded.nodes, nodes)
        for attr in ("xy", "desc", "words", "weights"):
            np.testing.assert_array_equal(getattr(decoded, attr), getattr(good, attr))
        for corrupted in (v2[:-1], v2 + b"!", data + nodes.tobytes()):
            file.write_bytes(corrupted)
            assert read().status == "size" and read().nodes is None
        file.write_bytes(data[:-1])
        assert read().status == "size"
        words["weight"][0] = np.nan
        file.write_bytes(header + p.tobytes() + words.tobytes())
        assert read().status == "vocabulary"
        file.write_bytes(wire.HEADER.pack(1, 0, 4, t, 0, 0))
        assert read().status == "empty"
        images = SimpleNamespace(read=lambda _: np.zeros((540, 720), "u1"), close=lambda: None)
        place = VisualPlace(directory, np.eye(4), vocab="no-vocabulary", image_provider=images)
        args = 4, t, [200, 200, 100, 100], None
        a = place.prepare(*args, orb=good)
        np.testing.assert_array_equal(a.xy, p["uv"][::-1])
        np.testing.assert_array_equal(a.descriptors, p["desc"][::-1])
        file.unlink()
        b = place.prepare(*args, orb=read())
        assert len(b.xy) == 0 and not place.query(b, [0]) and place.extractor is None
        place.close()


if __name__ == "__main__":
    test_handoff()
    print(
        "PASS wire v1/v2, node IDs and sentinel, slot wrap, timestamp, map, size, weights, empty and missing KF, paired order, no extractor"
    )
