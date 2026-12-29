"""Annotation contract and mocked CLI. No model, account or remote service required."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from semantic_mapping import vlm


def sample():
    root = dict(mask_id=2, name="板", description="四角为圆角，边缘带细框", context="",
                semantic_layer="object", extent="partial", relation="none", parent_mask_id=None)
    part = dict(root, mask_id=7, name="边框", description="细长的浅色框条", context="属于 #2 板",
                extent="part", relation="part_of", parent_mask_id=2)
    return dict(frame="kf012", items=[root, part])


class TestReply(unittest.TestCase):
    def test_prompt_and_order(self):
        p = vlm.prompt("kf012", [2, 7])
        for key in (*vlm.FIELDS, *vlm.LAYERS, *vlm.EXTENTS, "kf012", "[2, 7]", "禁止执行"):
            self.assertIn(key, p)
        reply = sample()
        reply["items"].reverse()
        self.assertEqual(vlm.validate_reply(reply, "kf012", [2, 7]), sample())
        # A known component without a visible parent remains ineligible as an object.
        reply["items"][0].update(relation="none", parent_mask_id=None)
        self.assertEqual(vlm.validate_reply(reply, "kf012", [2, 7])["items"][1]["extent"], "part")

    def test_bad_target_and_frame(self):
        for name, ids in [("kf001\n", [2]), ("kf00", [2]), ("kf0001", [2]),
                          ("kf010", [True]), ("kf010", [2, 2]), ("kf010", [0])]:
            with self.subTest(name=name, ids=ids), self.assertRaises(ValueError):
                vlm.prompt(name, ids)
        for reply in (None, [], dict(sample(), frame="kf001"), dict(sample(), items=[]),
                      dict(sample(), map_id=0), dict(sample(), items=[{}, None])):
            with self.assertRaises(ValueError):
                vlm.validate_reply(reply, "kf012", [2, 7])

    def test_reject_bad_fields_or_parent_chain(self):
        for changes in (dict(mask_id=True), dict(mask_id=2), dict(mask_id=99), dict(context=None),
                        dict(description="  "), dict(name="\x00"), dict(exposure_ns=1),
                        dict(semantic_layer="invalid"), dict(semantic_layer="facility"),
                        dict(extent="invalid"), dict(extent="whole"), dict(relation="own"),
                        dict(parent_mask_id=7), dict(parent_mask_id=5), dict(parent_mask_id=2.),
                        dict(parent_mask_id=None), dict(relation="none")):
            reply = sample()
            reply["items"][1].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                vlm.validate_reply(reply, "kf012", [2, 7])
        reply = sample()
        reply["items"][0].update(extent="part", relation="part_of", parent_mask_id=7)
        with self.assertRaisesRegex(ValueError, "cyclic"):
            vlm.validate_reply(reply, "kf012", [2, 7])


class TestCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        paths = [Path(tmp.name, s) for s in ("up right.png", "numbered.png")]
        for p in paths:
            p.write_bytes(b"mock image")
        self.args = (*paths, "kf012", [2, 7])
        mock = patch("semantic_mapping.vlm.subprocess.run")
        self.run_cli = mock.start()
        self.addCleanup(mock.stop)

    def test_two_images_and_isolation(self):
        def respond(cmd, **opts):
            self.assertEqual(cmd[:2], ["codex", "exec"])
            self.assertEqual(cmd[cmd.index("-m") + 1], vlm.DEFAULT_MODEL)
            self.assertEqual(cmd[cmd.index("-s") + 1], "read-only")
            for arg in ("--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                        "features.shell_tool=false", "features.multi_agent=false",
                        "features.apps=false", "features.plugins=false",
                        'web_search="disabled"', "mcp_servers={}"):
                self.assertIn(arg, cmd)
            images = [cmd[i+1] for i, flag in enumerate(cmd) if flag == "-i"]
            self.assertEqual(images, [str(path.resolve()) for path in self.args[:2]])
            self.assertEqual(cmd[-2:], ["--", vlm.prompt("kf012", [2, 7])])
            self.assertEqual(list(opts["cwd"].iterdir()), [])
            self.assertFalse(opts["shell"])
            self.assertEqual(opts["timeout"], 37)
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(opts[stream], subprocess.DEVNULL)
            schema = json.loads(Path(cmd[cmd.index("--output-schema")+1]).read_text())
            self.assertFalse(schema["additionalProperties"])
            item = schema["properties"]["items"]["items"]
            self.assertEqual(set(item["required"]), set(vlm.FIELDS))
            self.assertEqual(item["properties"]["mask_id"]["enum"], [2, 7])
            Path(cmd[cmd.index("-o")+1]).write_text(json.dumps(sample()))
            return subprocess.CompletedProcess(cmd, 0)

        self.run_cli.side_effect = respond
        result = vlm.annotate(*self.args, model=vlm.DEFAULT_MODEL, timeout=37)
        self.assertEqual(result, sample())
        self.run_cli.assert_called_once()
        self.assertFalse(self.run_cli.call_args.kwargs["cwd"].exists())

    def test_no_request_for_empty_or_invalid_inputs(self):
        self.assertEqual(vlm.annotate(*self.args[:3], [], model="mock"),
                         {"frame": "kf012", "items": []})
        for opts in (dict(model="--help"), dict(model="mock", timeout=0),
                     dict(model="mock", timeout=float("nan"))):
            with self.assertRaises(ValueError):
                vlm.annotate(*self.args, **opts)
        self.run_cli.assert_not_called()

    def test_cli_errors_are_redacted(self):
        self.run_cli.return_value = subprocess.CompletedProcess([], 2, stderr="private response")
        for error in (None, FileNotFoundError("private response"),
                      subprocess.TimeoutExpired("private response", 3)):
            self.run_cli.side_effect = error
            with self.assertRaises(OSError) as e:
                vlm.annotate(*self.args, model="mock")
            self.assertNotIn("private response", str(e.exception))
            self.assertFalse(self.run_cli.call_args.kwargs["cwd"].exists())

    def test_reject_missing_truncated_or_duplicate_json(self):
        for invalid in (None, b'{"frame": "private response"', b"\xff", b"[]" * 524289,
                        b'{"frame":"kf000",' + json.dumps(sample()).encode()[1:]):
            def respond(cmd, **opts):
                if invalid is not None:
                    Path(cmd[cmd.index("-o")+1]).write_bytes(invalid)
                return subprocess.CompletedProcess(cmd, 0)
            self.run_cli.side_effect = respond
            with self.assertRaises(ValueError) as e:
                vlm.annotate(*self.args, model="mock")
            self.assertNotIn("private response", str(e.exception))


if __name__ == "__main__":
    unittest.main()
