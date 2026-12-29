"""Generate sheets from synthetic pixels only."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from semantic_mapping.annotate import _layout, write_sheet
from semantic_mapping.masks import prepare_masks


class TestSheets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.image = root / "raw.png"
        self.bank = root / "masks.npz"
        self.out = root / "sheet"
        self.raw = np.zeros((96, 320, 3), np.uint8)
        self.raw[:8, :8] = (22, 42, 52)
        self.assertTrue(cv2.imwrite(str(self.image), self.raw))

    def test_original_ids_and_template(self):
        masks = np.zeros((4, 96, 320), bool)
        masks[0, 20:60, 10:50] = True
        masks[1, 21:55, 12:40] = True  # Contained in #1.
        masks[2, 20:40, 120:145] = True
        np.savez(self.bank, masks=masks)
        target = write_sheet(self.image, self.bank, 4, self.out)
        self.assertEqual(target.name, "kf004.json")
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"upright.png", "numbered.png", "prompt.txt", "kf004.json"})
        upright = cv2.imread(str(self.out / "upright.png"))
        np.testing.assert_array_equal(upright, self.raw[::-1, ::-1])
        self.assertGreater(cv2.imread(str(self.out / "numbered.png")).shape[1], 640)
        prompt = (self.out / "prompt.txt").read_text(encoding="utf-8")
        self.assertIn("[1, 3]", prompt)
        sheet = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual([x["mask_id"] for x in sheet["items"]], [1, 3])
        with self.assertRaises(ValueError):
            prepare_masks(4, masks, sheet)
        for row in sheet["items"]:
            row.update(name="椅子", description="直背", semantic_layer="object", extent="whole")
        merged, _, _ = prepare_masks(4, masks, sheet)
        np.testing.assert_array_equal(merged[3], masks[2])
        with self.assertRaises(FileExistsError):
            write_sheet(self.image, self.bank, 4, self.out)

    def test_crowded_edges_and_tiny_regions(self):
        masks = np.zeros((7, 25, 32), bool)
        for i in range(7):
            masks[i, 0, i] = True
        labels = _layout(masks, list(range(1, 8)), 20)
        self.assertEqual(len(labels), 7)
        for i, (mid, anchor, center) in enumerate(labels):
            self.assertTrue(masks[mid - 1, anchor[1], anchor[0]])
            for _, _, prev in labels[:i]:
                self.assertGreater(np.linalg.norm(np.subtract(center, prev)), 20)

    def test_reject_wrong_mask_bank_before_output(self):
        for masks in (np.zeros((1, 96, 320), np.uint8), np.zeros((2, 320, 96), bool)):
            np.savez(self.bank, masks=masks)
            with self.assertRaises(ValueError):
                write_sheet(self.image, self.bank, 0, self.out)
            self.assertFalse(self.out.exists())

    def test_empty_bank(self):
        np.savez(self.bank, masks=np.zeros((0, 96, 320), bool))
        target = write_sheet(self.image, self.bank, 0, self.out)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")),
                         {"frame": "kf000", "items": []})


if __name__ == "__main__":
    unittest.main()
