"""Exercise the worker protocol and model boundary without an inference install."""

from contextlib import nullcontext
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from semantic_mapping import sam_worker as worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weights = self.root / "sam2.1_hiera_large.pt"
        self.image = self.root / "raw.png"
        self.out = self.root / "mask.npz"
        gray = np.zeros((540, 720), np.uint8)
        gray[0, 1] = 255
        self.assertTrue(cv2.imwrite(str(self.image), gray))

    def invoke(self, *args, lines=""):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ), patch.multiple(sys, stdin=io.StringIO(lines),
                                                     stdout=stdout, stderr=stderr):
            status = worker.main(["--weights", str(self.weights), *map(str, args)])
        return status, [json.loads(line) for line in stdout.getvalue().splitlines()]

    def test_check_local_weights_before_import(self):
        with patch.object(worker, "version") as lookup:
            with self.assertRaisesRegex(ValueError, "local"):
                worker.load_segmenter(self.weights, 1)
            self.weights.write_bytes(b"not a checkpoint")
            code, replies = self.invoke("--image", self.image, "--out", self.out)
            self.assertEqual(code, 1)
            self.assertFalse(replies[0]["ok"])
            self.assertIn("SHA-256", replies[0]["error"])
            lookup.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_meta_runtime_rejects_missing_and_changed_files(self):
        spec = SimpleNamespace(origin=str(self.root / "__init__.py"))
        with patch.object(worker, "find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Meta SAM"):
                worker.check_runtime()
        with patch.object(worker, "find_spec", return_value=spec), \
                patch.object(worker, "version", return_value="1.0"), \
                patch.object(worker, "SAM_FILES", {"model.py": sha256(b"verified").hexdigest()}):
            target = self.root / "model.py"
            for contents in (None, b"modified"):
                if contents is not None:
                    target.write_bytes(contents)
                with self.assertRaisesRegex(RuntimeError, "model.py"):
                    worker.check_runtime()
            target.write_bytes(b"verified")
            worker.check_runtime()

    def test_meta_cpu_settings_rgb_and_empty_frame(self):
        self.weights.write_bytes(b"test")
        torch = SimpleNamespace(inference_mode=nullcontext, set_num_threads=Mock())
        build = Mock()
        create = Mock()
        mask = np.ones(worker.SHAPE, bool)
        generate = create.return_value.generate
        generate.side_effect = [[{"segmentation": mask}], []]
        modules = {"torch": torch, "sam2.build_sam": SimpleNamespace(build_sam2=build),
                   "sam2.automatic_mask_generator": SimpleNamespace(SAM2AutomaticMaskGenerator=create)}
        with patch.dict(sys.modules, modules), patch.object(worker, "check_runtime"), \
                patch.object(worker, "SAM_SHA256", sha256(b"test").hexdigest()):
            segment = worker.load_segmenter(self.weights, 2)
            bgr = np.full((*worker.SHAPE, 3), [10, 20, 30], np.uint8)
            np.testing.assert_array_equal(segment(bgr), mask[None])
            self.assertEqual(segment(bgr).shape, (0, 540, 720))
        rgb = generate.call_args.args[0]
        self.assertTrue(rgb.flags.c_contiguous)
        self.assertEqual(rgb[0, 0].tolist(), [30, 20, 10])
        torch.set_num_threads.assert_called_once_with(2)
        build.assert_called_once_with(worker.SAM_CONFIG, ckpt_path=str(self.weights),
                                      device="cpu", mode="eval")
        create.assert_called_once_with(build.return_value, points_per_side=14, points_per_batch=24,
                                       pred_iou_thresh=.72, stability_score_thresh=.88,
                                       output_mode="binary_mask", min_mask_region_area=0)

    def test_stream_reuses_model_and_writes_only_upright_masks(self):
        def load(path, threads):
            self.assertEqual((path, threads), (self.weights, 1))
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
            print("library diagnostic")
            return lambda upright: (upright[:, :, 0] == 255)[None]

        paths = [self.out, self.root / "next.npz"]
        stream = "".join(json.dumps(dict(image=str(self.image), out=str(p))) + "\n" for p in paths)
        with patch.object(worker, "load_segmenter", side_effect=load) as factory:
            code, replies = self.invoke("--threads", "1", lines=stream)
            factory.assert_called_once()
        self.assertEqual(code, 0)
        self.assertEqual(replies, [{"ok": True, "count": 1}] * 2)
        for out in paths:
            with np.load(out, allow_pickle=False) as z:
                self.assertEqual(z.files, ["masks"])
                mask = z["masks"]
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, (1, 540, 720))
            self.assertEqual(mask.sum(), 1)
            self.assertTrue(mask[0, -1, -2])

    def test_malformed_request_and_eof_do_not_load_model(self):
        with patch.object(worker, "load_segmenter") as factory:
            self.assertEqual(self.invoke(), (0, []))
            code, replies = self.invoke(lines='{"image":"input.png","out":"result.npz"}\n')
            self.assertEqual(code, 1)
            self.assertFalse(replies[0]["ok"])
            factory.assert_not_called()

    def test_single_empty_result_and_no_overwrite(self):
        with patch.object(worker, "load_segmenter", return_value=lambda _: np.empty((0, 540, 720), bool)):
            args = ("--image", self.image, "--out", self.out)
            self.assertEqual(self.invoke(*args), (0, [{"ok": True, "count": 0}]))
            before = self.out.read_bytes()
            self.assertEqual(self.invoke(*args)[0], 1)
            self.assertEqual(before, self.out.read_bytes())
        with np.load(self.out, allow_pickle=False) as data:
            self.assertEqual(data["masks"].shape, (0, 540, 720))

    def test_failed_frame_leaves_no_completed_output(self):
        for invalid in (np.zeros((1, 540, 720), np.uint8), np.zeros((1, 720, 540), bool)):
            with self.assertRaisesRegex(ValueError, "masks"):
                worker.save_frame(lambda _: invalid, self.image, self.out)
        valid = Mock(return_value=np.empty((0, 540, 720), bool))
        with patch.object(np, "savez_compressed", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                worker.save_frame(valid, self.image, self.out)
        self.assertTrue(cv2.imwrite(str(self.image), np.zeros((720, 540), np.uint8)))
        with self.assertRaisesRegex(ValueError, "720 by 540"):
            worker.save_frame(valid, self.image, self.out)
        self.assertEqual(list(self.root.iterdir()), [self.image])


if __name__ == "__main__":
    unittest.main()
