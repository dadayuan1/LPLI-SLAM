"""Data-free integration, ID assignment, provenance, and tamper checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_mapping.association import DEFAULT, LEGACY
from semantic_mapping.cache import Observation, dump, fingerprint, frames, read, text_digest
from semantic_mapping.demo import demo
from semantic_mapping.frontend import aligned_frames, check_binding, load_features
from semantic_mapping.mapper import Mapper
from semantic_mapping.masks import prepare_masks
from semantic_mapping.products import build, export_ply, verify, verify_cache


class MaskGraphTests(unittest.TestCase):
    def setUp(self):
        self.bank = np.eye(4, dtype=bool).reshape(4, 2, 2)
        self.items = [dict(mask_id=i, name=f"part {i}", description=f"self {i}",
                           extent="partial" if i in (1, 4) else "part",
                           relation="none" if i in (1, 4) else "part_of",
                           parent_mask_id=None if i in (1, 4) else i-1,
                           semantic_layer="object" if i != 4 else "structure")
                      for i in range(1, 5)]
        self.response = dict(frame="kf007", items=self.items)

    def test_transitive_union_keeps_root_text(self):
        masks, roots, audit = prepare_masks(7, self.bank, self.response)
        self.assertEqual(list(masks), [1])
        self.assertEqual(masks[1].sum(), 3)
        self.assertEqual(roots[0]["description"], "self 1")
        self.assertEqual(audit["groups"], {"1": [1, 2, 3], "4": [4]})

    def test_reject_cycle_missing_duplicate_and_wrong_frame(self):
        for field in (dict(parent_mask_id=3), dict(parent_mask_id=7), dict(mask_id=4),
                      dict(relation="bad"), dict(name=" ")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                items = [dict(x) for x in self.items]
                items[1].update(field)
                prepare_masks(7, self.bank, dict(frame="kf007", items=items))
        with self.assertRaises(ValueError):
            prepare_masks(8, self.bank, self.response)

    def test_empty_bank(self):
        masks, roots, info = prepare_masks(0, self.bank[:0], dict(frame="kf000", items=[]))
        self.assertEqual((masks, roots, info["roots"]), ({}, [], 0))


def obs(mid, xs):
    return Observation(mid, "test", "same", "normal" if xs else "image",
                       [len(xs)] if xs else [], np.array([[x, 0., 0.] for x in xs]).reshape(-1, 3),
                       np.eye(2, dtype=np.float32))


def meta(k):
    return dict(kf=k, raw=2, kept=2, roots=2)


class MapTests(unittest.TestCase):
    def test_first_voxel_negative_floor_repeated_hits(self):
        model = Mapper()
        model.step(meta(5), [obs(1, [-.001, .001, .002])])
        model.step(meta(6), [obs(2, [.002, .003])])
        self.assertEqual(len(model.objects), 1)
        obj = model.objects["O001"]
        np.testing.assert_array_equal(obj.xyz[:, 0], [-.001, .001])
        np.testing.assert_array_equal(obj.times, [[5, 5, 1], [5, 6, 2]])
        self.assertEqual(model.events[-1]["refreshed"], 1)

    def test_same_frame_cannot_see_new_ids(self):
        model = Mapper()
        model.step(meta(0), [obs(2, [0.]), obs(1, [0.])])
        self.assertEqual([r["oid"] for r in model.events], ["O001", "O002"])
        self.assertEqual(model.trace, {"kf000_02": {}, "kf000_01": {}})
        for k, rows in ((0, []), (2, []), (1, [obs(1, []), obs(1, [])])):
            with self.assertRaises(ValueError):
                model.step(meta(k), rows)

    def test_bad_arrays(self):
        for o in (obs(1, [np.nan]), obs(2, [.0]), obs(3, [.0])):
            if o.mid == 2:
                o.vectors *= 2
            elif o.mid == 3:
                o.counts = []
            with self.assertRaises(ValueError):
                o.check()


class FilesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.cache = self.out / "cache"

    def test_demo_comparison_and_export(self):
        summary = demo(self.out)
        self.assertEqual([summary[k] for k in ("objects", "merged", "hold_empty")], [2, 3, 1])
        other = self.root / "other"
        build(self.cache, other, DEFAULT)
        self.assertTrue(verify(other, self.out / "map")["exact"])
        with self.assertRaises(FileExistsError):
            build(self.cache, other, LEGACY)
        rows = (self.out / "objects.ply").read_text().splitlines()
        self.assertEqual(len(rows) - rows.index("end_header") - 1, summary["voxels"])
        self.assertTrue((self.out / "index.html").stat().st_size > 1000)
        with np.load(other / "map-voxels.npz") as z:
            arrays = dict(z)
        arrays["O001_time"][0, 2] = 0
        np.savez(other / "map-voxels.npz", **arrays)
        with self.assertRaises(ValueError):
            verify(other, self.out / "map")
        with self.assertRaises(ValueError):
            export_ply(other, other / "bad.ply")

    def test_verify_observations(self):
        demo(self.out)
        demo(self.root / "other")
        other = self.root / "other" / "cache"
        report = verify_cache(self.cache, other)
        self.assertEqual(read(self.cache / "manifest.json")["schema"], 2)
        self.assertEqual((report["arrays"], report["masks_compared"]), (12, 0))
        for path in self.cache.glob("kf*.npz"):
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(set(z.files), {f"{path.stem}_{i:02}_{suffix}"
                                                 for i in (1, 2) for suffix in ("points", "vectors")})
        with self.assertRaises(ValueError):
            verify_cache(self.cache, self.cache)
        meta = other / "kf000.json"
        meta.write_text(meta.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "digest"):
            verify_cache(self.cache, other)

    def make_v1(self, name, fill):
        path = self.root / name
        demo(path)
        cache = path / "cache"
        for file in cache.glob("kf*.npz"):
            with np.load(file, allow_pickle=False) as z:
                data = dict(z)
            for i in (1, 2):
                data[f"{file.stem}_{i:02}_mask"] = np.full((80, 160), fill, dtype=bool)
            np.savez_compressed(file, **data)
        manifest = cache / "manifest.json"
        manifest.unlink()
        dump(manifest, dict(schema=1, files=fingerprint(cache)))
        return cache

    def test_legacy_cache_build_and_comparison(self):
        demo(self.out)
        old = self.make_v1("old", True)
        for lhs, rhs in ((self.cache, old), (old, self.cache)):
            report = verify_cache(lhs, rhs)
            self.assertEqual((report["arrays"], report["masks_compared"]), (12, 0))
        build(old, self.root / "rebuilt", DEFAULT)
        self.assertTrue(verify(self.root / "rebuilt", self.out / "map")["exact"])
        other = self.make_v1("different", False)
        with self.assertRaisesRegex(ValueError, "array mismatch: .*_mask"):
            verify_cache(old, other)

    def test_reject_partial_cache_even_with_valid_digest(self):
        demo(self.out)
        old = self.make_v1("old", True)
        for directory, schema, missing in ((old, 1, "mask"), (self.cache, 2, "points")):
            with self.subTest(schema=schema):
                file = directory / "kf000.npz"
                with np.load(file, allow_pickle=False) as z:
                    data = dict(z)
                del data["kf000_01_" + missing]
                np.savez_compressed(file, **data)
                manifest = directory / "manifest.json"
                manifest.unlink()
                dump(manifest, dict(schema=schema, files=fingerprint(directory)))
                with self.assertRaisesRegex(ValueError, "wrong array keys"):
                    list(frames(directory))
                with self.assertRaisesRegex(ValueError, "wrong array keys"):
                    verify_cache(self.cache, old)

    def test_tampering_and_missing_frames(self):
        demo(self.out)
        f = self.cache / "kf001.json"
        f.write_text(f.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "digest"):
            list(frames(self.cache, allow_unsealed=True))
        f.rename(self.cache / "other.json")
        with self.assertRaisesRegex(ValueError, "paired"):
            list(frames(self.cache))
        (self.cache / "kf001.npz").rename(self.cache / "other.npz")
        with self.assertRaisesRegex(ValueError, "contiguous"):
            list(frames(self.cache))

    def test_legacy_requires_explicit_opt_in(self):
        demo(self.out)
        (self.cache / "manifest.json").rename(self.cache / "backup.json")
        with self.assertRaisesRegex(ValueError, "manifest"):
            list(frames(self.cache))
        self.assertEqual(len(list(frames(self.cache, allow_unsealed=True))), 3)

    def test_timestamp_and_map(self):
        a, b = self.root / "a", self.root / "b"
        a.write_text("kf_id,image_stamp_ns\n0,1629000000000000032\n")
        b.write_text("map_id,kf_id,stamp_ns,tx,ty,tz\n4,0,1629000000000000000,0,0,0\n")
        self.assertEqual(aligned_frames(a, b, 4)[0][1], 1629000000000000032)
        with self.assertRaises(ValueError):
            aligned_frames(a, b, 0)
        a.write_text("kf_id,image_stamp_ns\n0,1629000000000001001\n")
        with self.assertRaises(ValueError):
            aligned_frames(a, b, 4)
        old = dict(kf=5, lidar=dict(scans=dict(stamps=[10, 20])), sam_sha256="abc")
        check_binding(old, 5, 20, 0, "abc")
        for args in ((5, 21, 0, "abc"), (5, 20, 1, "abc"), (5, 20, 0, "def")):
            with self.assertRaises(ValueError):
                check_binding(old, *args)

    def test_vector_key_and_text_binding(self):
        path = self.root / "kf000.npz"
        rows = [dict(mask_id=1, name="板", description="圆角板")]
        response = dict(exposure_ns=30, sam_sha256="x", items=rows)
        args = path, 0, 30, 0, dict(sam_sha256="x"), response
        np.savez(path, kf000_01_vectors=np.eye(2), text_sha256=text_digest(rows))
        self.assertEqual(set(load_features(*args)), {1})
        rows[0]["name"] = "其他物体"
        with self.assertRaises(ValueError):
            load_features(*args)
        np.savez(path, kf000_01_backup_vectors=np.eye(2), text_sha256=text_digest(rows))
        with self.assertRaises(ValueError):
            load_features(*args)


if __name__ == "__main__":
    unittest.main()
