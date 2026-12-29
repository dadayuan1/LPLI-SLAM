"""The offline viewer must not publish arbitrary metadata from a map export."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from semantic_mapping.viewer import write_viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name)
        self.output = self.source / "preview" / "index.html"
        self.events = [
            dict(kf=5, oid="a", name="另一名称", description="private description"),
            dict(kf=2, oid="a", name="含 <&> 的名称 </script><script>alert(0)</script>"),
            dict(kf=1, oid=None, name="deferred"),
        ]
        self.arrays = dict(
            a_xyz=np.array([[4., 5., 6.], [1., 2., 3.]]),
            a_time=np.array([[5, 5, 1], [2, 5, 2]]),
        )

    def export(self):
        (self.source / "map.json").write_text(json.dumps(self.events), encoding="utf-8")
        np.savez_compressed(self.source / "map-voxels.npz", **self.arrays)
        write_viewer(self.source, self.output)
        html = self.output.read_text(encoding="utf-8")
        self.assertNotIn("private description", html)
        self.assertNotIn("deferred", html)
        self.assertNotIn(str(self.source), html)
        self.assertNotIn("<script>alert", html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("script src=", html)
        return json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])

    def test_filter_payload_and_untrusted_names(self):
        payload = self.export()
        self.assertEqual((payload["start"], payload["end"]), (1, 5))
        obj, = payload["objects"]
        self.assertEqual(obj["id"], "a")
        self.assertEqual(obj["names"], [self.events[1]["name"], self.events[0]["name"]])
        self.assertEqual(obj["frames"], [2, 5])
        self.assertEqual(obj["first"], [2, 5])
        self.assertEqual(obj["xyz"], [1, 2, 3, 4, 5, 6])

    def test_no_written_objects(self):
        self.events = self.events[-1:]
        self.arrays.clear()
        self.assertEqual(self.export(), {"start": 1, "end": 1, "objects": []})

    def test_mismatched_arrays(self):
        self.arrays.pop("a_time")
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.export()

    def test_invalid_coordinates(self):
        self.arrays["a_xyz"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            self.export()

    def test_times_outside_writes(self):
        self.arrays["a_time"][0, 0] = 3
        with self.assertRaisesRegex(ValueError, "times"):
            self.export()

    def test_output_cannot_overwrite_input_json(self):
        with self.assertRaisesRegex(ValueError, "html"):
            write_viewer(self.source, self.source / "map.json")

    def test_notes_are_explicit_and_map_specific(self):
        from semantic_mapping.cache import digest, dump
        self.export()
        notes = self.source / "notes.json"
        dump(notes, dict(map_sha256=digest(self.source / "map.json"),
                         objects={"a": "复核 </script><script>alert(0)</script>"}))
        output = self.source / "new.html"
        write_viewer(self.source, output, notes=notes)
        self.assertIn("复核", output.read_text())
        self.assertNotIn("<script>alert", output.read_text())
        (self.source / "map.json").write_text(json.dumps(self.events) + " ")
        with self.assertRaisesRegex(ValueError, "different map"):
            write_viewer(self.source, self.source / "check.html", notes=notes)
