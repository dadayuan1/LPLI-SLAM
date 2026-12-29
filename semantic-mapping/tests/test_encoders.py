"""Check the adapter contract without importing or running inference libraries."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from semantic_mapping import encoders


class EncoderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(encoders._load_text.cache_clear)
        self.root = Path(tmp.name)
        self.roots = [
            dict(mask_id=7, name="桌", description="方形桌面"),
            dict(mask_id=2, name="椅", description="木质椅背"),
        ]

    def test_text_batches_and_keys(self):
        source, output = self.root / "roots.json", self.root / "out.npz"
        source.write_text(json.dumps(self.roots), encoding="utf-8")
        first = np.eye(2)
        second = -first
        with patch.object(encoders, "_load_text", return_value=(None, None)), \
                patch.object(encoders, "_encode_batch", side_effect=[first, second]) as encode:
            encoders.main(["text", str(source), str(self.root), str(output), "--kf", "0"])
        self.assertEqual([c.args[0] for c in encode.call_args_list],
                         [["椅", "桌"], ["木质椅背", "方形桌面"]])
        with np.load(output, allow_pickle=False) as z:
            self.assertEqual(z.files, ["kf000_02_vectors", "kf000_07_vectors", "text_sha256"])
            self.assertEqual(z["text_sha256"].item(), encoders.text_digest(self.roots[::-1]))
            pair = z["kf000_07_vectors"]
            self.assertEqual(pair.dtype, np.float32)
            np.testing.assert_array_equal(pair, [[0, 1], [0, -1]])

    def test_invalid_inputs_before_model_load(self):
        self.assertEqual(encoders.encode_texts([], self.root), {})
        for rows in (self.roots * 2, [dict(self.roots[0], mask_id=True)],
                     [dict(self.roots[0], description=" ")]):
            with self.assertRaises(ValueError):
                encoders.encode_texts(rows, self.root)
        with self.assertRaises(FileNotFoundError):
            encoders.encode_texts(self.roots, self.root)

    def test_invalid_embeddings(self):
        with patch.object(encoders, "_load_text", return_value=(None, None)), \
                patch.object(encoders, "_encode_batch", return_value=np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                encoders.encode_texts(self.roots, self.root)

    def test_text_local_only_and_cls(self):
        (self.root / "model.safetensors").touch()
        tokenizer, model = MagicMock(), MagicMock()
        tokenizer.return_value = {}
        model.eval.return_value = model
        model.return_value.last_hidden_state = np.array([[[1., 0.], [0., 1.]]])
        transformers = MagicMock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers.AutoModel.from_pretrained.return_value = model
        torch = MagicMock()
        torch.nn.functional.normalize.return_value.cpu.return_value.numpy.return_value = np.eye(1, 2)
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            encoders.encode_texts(self.roots[:1], self.root)
        for loader in (transformers.AutoTokenizer, transformers.AutoModel):
            options = loader.from_pretrained.call_args.kwargs
            self.assertTrue(options["local_files_only"])
            self.assertFalse(options["trust_remote_code"])
        self.assertTrue(transformers.AutoModel.from_pretrained.call_args.kwargs["use_safetensors"])
        np.testing.assert_array_equal(torch.nn.functional.normalize.call_args.args[0], [[1., 0.]])

    def test_png_order_flip_and_overlap(self):
        import cv2
        bank = self.root / "masks"
        bank.mkdir()
        for i in reversed(range(1, 11)):
            mask = np.zeros((4, 12), np.uint8)
            mask[0, 0] = 1
            mask[1, i] = 255
            self.assertTrue(cv2.imwrite(str(bank / f"{i}.png"), mask))
        out = self.root / "bank.npz"
        encoders.main(["masks", str(bank), str(out), "--orientation", "raw"])
        with np.load(out, allow_pickle=False) as data:
            masks = data["masks"]
        self.assertEqual(masks.shape, (10, 4, 12))
        self.assertEqual(masks.dtype, np.bool_)
        self.assertTrue(masks[:, -1, -1].all())
        self.assertTrue(masks[9, -2, 1])
        np.testing.assert_array_equal(encoders.import_masks(bank, "upright"),
                                      masks[:, ::-1, ::-1])

    def test_reject_nonbinary_or_ambiguous_masks(self):
        import cv2
        image = np.zeros((3, 5), np.uint8)
        for i, files in enumerate([{}, {"02": image}, {"1": image, "01": image},
                                   {"1": image+5}, {"1": image, "2": image.T},
                                   {"1": image, "bad": image}]):
            directory = self.root / str(i)
            directory.mkdir()
            for name, pixels in files.items():
                cv2.imwrite(str(directory / f"{name}.png"), pixels)
            with self.assertRaises(ValueError):
                encoders.import_masks(directory, "upright")
