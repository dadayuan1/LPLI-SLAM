"""Exercise multi-stage jobs using synthetic source files. No remote service."""
import json
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from semantic_mapping.__main__ import parser, run
from semantic_mapping.cache import digest, dump, read
from semantic_mapping import vlm


class AutomaticTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.export = self.root / "input"
        self.out = self.root / "output"
        self.masks = self.root / "external"
        self.masks.mkdir()
        raw = self.export / "raw"
        raw.mkdir(parents=True)
        shape = (540, 720)
        image = np.zeros(shape, np.uint8)
        image[0, 0] = 235
        masks = np.zeros((3, *shape), dtype=bool)
        masks[0, 22:73, 58:204] = True
        masks[1, 40:58, 72:103] = True  # Drop this duplicate without renumbering #3.
        masks[2, 121:201, 383:430] = True
        for i in (7, 8):
            self.assertTrue(cv2.imwrite(str(raw / f"kf{i:03}.png"), image))
            np.savez_compressed(self.masks / f"kf{i:03}-masks.npz", masks=masks)
        (self.export / "frames.csv").write_text("image,kf_id,image_stamp_ns\nkf007.png,7,101\nkf008.png,8,201\n")
        (self.export / "cameras.csv").write_text("map_id,kf_id,stamp_ns,tx,ty,tz\n"
                                                 "4,7,101,0,0,0\n4,8,201,0,0,1\n")
        dump(self.export / "source.json", dict(
            map_id=4, pose="native T_WC", keyframes=2, raw={p.name: digest(p) for p in raw.iterdir()},
            tables={p.name: digest(p) for p in self.export.glob("*.csv")}))
        self.flags = ["--masks", self.masks, "--stage", "annotate", "--send-images"]

    def job(self, *flags):
        return run(parser().parse_args(list(map(str, ("auto", "--handoff", self.export,
                                                     "--out", self.out, *flags)))))

    def reply(self, upright, numbered, frame, ids, **kwargs):
        self.assertEqual(ids, [1, 3])
        self.assertEqual(cv2.imread(str(upright), 0)[-1, -1], 235)
        self.assertTrue(numbered.is_file())
        return vlm.validate_reply(dict(frame=frame, items=[
            dict(mask_id=i, name="板", description="平面", context="", semantic_layer="object",
                 extent="whole", relation="none", parent_mask_id=None) for i in ids]), frame, ids)

    def test_resume_includes_provenance_and_skips_validated_frames(self):
        calls = []

        def interrupted(upright, numbered, frame, *args, **kwargs):
            calls.append(frame)
            if frame == "kf008":
                raise OSError("interrupted")
            return self.reply(upright, numbered, frame, *args, **kwargs)

        with patch.object(vlm, "annotate", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.job(*self.flags)
        self.assertEqual(calls, ["kf007", "kf008"])
        self.assertFalse((self.out / "annotations/kf008.json").exists())
        path = self.out / "annotations/kf007.json"
        item = read(path)
        self.assertEqual((item["exposure_ns"], item["map_id"]), (101, 4))
        self.assertEqual(item["image_sha256"], digest(self.export / "raw/kf007.png"))
        self.assertEqual(item["sam_sha256"], digest(self.masks / "kf007-masks.npz"))
        with patch.object(vlm, "annotate", side_effect=self.reply) as request:
            self.assertEqual(self.job(*self.flags, "--resume")["vlm_calls"], 1)
            self.assertEqual(request.call_args.args[2], "kf008")
            self.assertEqual(self.job(*self.flags[:-1], "--resume")["vlm_calls"], 0)
            request.assert_called_once()
            with self.assertRaisesRegex(ValueError, "changed VLM"):
                self.job(*self.flags, "--resume", "--vlm-model", "other")
            path.write_text(path.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                self.job(*self.flags, "--resume")
        self.assertFalse(list(self.out.rglob("*.png")))

    def test_range_and_retry(self):
        calls = []

        def transient(*args, **kwargs):
            calls.append(args[2])
            if len(calls) == 1:
                raise ValueError("bad JSON")
            return self.reply(*args, **kwargs)

        with patch.object(vlm, "annotate", side_effect=transient), patch("time.sleep"):
            result = self.job(*self.flags, "--start-kf", 8, "--limit", 1, "--retries", 1)
        self.assertEqual(calls, ["kf008", "kf008"])
        self.assertEqual(result["vlm_calls"], 2)
        self.assertFalse((self.out / "annotations/kf007.json").exists())

    def test_no_implicit_upload_or_unbound_photos(self):
        with patch.object(vlm, "annotate") as request:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.job(*self.flags[:-1], "--send")
            with self.assertRaisesRegex(ValueError, "send-images"):
                self.job(*self.flags[:-1])
            with self.assertRaisesRegex(ValueError, "limit"):
                self.job(*self.flags, "--limit", 3)
            (self.export / "raw/kf008.png").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "source or checkpoint"):
                self.job(*self.flags)
            request.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_reject_masks_from_another_exposure(self):
        (self.masks / "frames.csv").write_text("kf_id,image_stamp_ns\n7,101\n8,202\n")
        with patch.object(vlm, "annotate") as request, self.assertRaisesRegex(ValueError, "timestamps"):
            self.job(*self.flags)
        request.assert_not_called()

    def test_recover_interrupted_frame_publication(self):
        with patch.object(vlm, "annotate", side_effect=self.reply):
            with patch("os.link", side_effect=OSError("interrupted")), self.assertRaises(OSError):
                self.job(*self.flags)
            self.assertEqual(self.job(*self.flags, "--resume")["vlm_calls"], 2)

    def test_segment_process_then_annotate(self):
        # Stand in for the separate interpreter and exercise the JSON line transport.
        program = self.root / "local-sam"
        program.write_text(f"#!{sys.executable}\n" + """
import json, shutil, sys
from pathlib import Path
for line in sys.stdin:
    cmd = json.loads(line)
    tag = Path(cmd["image"]).stem
    src = Path(__file__).parent / "external" / (tag + "-masks.npz")
    shutil.copyfile(src, cmd["out"])
    print(json.dumps(dict(ok=True, count=3)), flush=True)
""")
        program.chmod(0o700)
        flags = ["--sam-python", program, "--sam-weights", self.root / "unused.pt"]
        with patch.object(vlm, "annotate", side_effect=self.reply) as request:
            result = self.job(*flags, "--stage", "segment")
            self.assertEqual(result["segmented"], 2)
            request.assert_not_called()
            program.unlink()
            result = self.job(*flags, "--stage", "annotate", "--resume", "--send-images",
                              "--vlm-model", "selected-after-local-run")
            self.assertEqual((result["segmented"], result["vlm_calls"]), (0, 2))
            (self.out / "masks/kf008-masks.npz").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                self.job(*flags, "--stage", "annotate", "--resume", "--send-images",
                         "--vlm-model", "selected-after-local-run")
            self.assertEqual(request.call_count, 2)

    def test_empty_segmentation_does_not_launch_cli(self):
        np.savez_compressed(self.masks / "kf007-masks.npz", masks=np.zeros((0, 540, 720), bool))
        with patch("semantic_mapping.vlm.subprocess.run") as request:
            self.assertEqual(self.job(*self.flags, "--limit", 1)["vlm_calls"], 0)
            request.assert_not_called()
        self.assertEqual(read(self.out / "annotations/kf007.json")["items"], [])


if __name__ == "__main__":
    unittest.main()
