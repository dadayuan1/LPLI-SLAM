"""Validate replay settings and the interface shared by both build profiles."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"scripts"), str(root/"loop")]
from lvi_loop.manifest import loop_settings
from prepare import configure_ba, loop_config
from settings import PROFILES, render

for site in PROFILES:
    config = loop_config(site)
    with TemporaryDirectory() as tmp:
        local = render(root, site, Path(tmp))["joint_ba"]
    opts = config["loop"]
    assert loop_settings(config) == opts
    assert loop_settings(config, recording=True) == opts
    assert "loop_experiment" not in config
    assert local["enabled"] is False
    disabled = {"joint_ba": local.copy()}
    configure_ba(disabled, site)
    assert not any(disabled["joint_ba"][k] for k in (
        "enabled", "reference", "validated_tracks", "causal_monocular_lever_ba"))
    if site != "indoor02":
        enabled = {"joint_ba": local.copy()}
        configure_ba(enabled, site, True)
        assert enabled["joint_ba"] == dict(local, enabled=True)
        assert loop_config(site, True)["loop"]["pose_source"] == "local_ba"
    else:
        try:
            configure_ba({"joint_ba": local.copy()}, site, True)
        except ValueError:
            pass
        else:
            raise AssertionError("Indoor02 BA should be rejected")
    assert "output" not in config
    assert "method" not in opts and opts["history_mask"] == 0
    assert opts["pose_source"] == ("local_ba" if local["enabled"] else "native")
    assert opts["frontend_bow"] and opts["historical_map_view"] and opts["batch_graph"]
    assert config["spatial_search"]["pnp"] == dict(rotation_prior="adaptive", retirements="kf_stage_v1")
# A new run has a single on/off switch. A saved run can be read without
# using an old experiment name to select code or changing its manifest.
assert loop_settings({}) is None
active = loop_config("lab")
only = active["loop"]
archived = dict(loop_experiment=dict(only, method="archived"), spatial_search=active["spatial_search"])
assert loop_settings(archived, recording=True) == only
assert "method" in archived["loop_experiment"]
for invalid, replay in (
    (archived, False),
    (dict(archived, loop=only), True),
    (dict(active, loop=dict(only, method="other")), False),
    (dict(active, loop=dict(only, history_mask=1)), True),
    (dict(active, loop=dict(only, batch_graph=False)), False),
    (dict(active, loop=dict(only, pose_source="unknown")), True),
    (dict(archived, spatial_search={}), True),
    (dict(archived, loop_experiment=dict(archived["loop_experiment"], keyframe_cloud={})), True),
):
    try:
        loop_settings(invalid, recording=replay)
    except ValueError:
        continue
    raise AssertionError("Unexpected loop configuration accepted")

assert not (root/"loop/sidecar.py").exists()
assert not (root/"src/hooks/keyframe_bow.cpp").exists()
print("PASS loop closure frontend contract for four profiles")

# Only the assembled tree contains the locked upstream code. The extra
# traversal is maintained in this repo and must be checkable on its own.
delta = root/"loop/adapters/ikd"
digests = json.loads((delta/"sha256.json").read_text())
assert set(digests) == {"ikd_Tree.h", "ikd_Tree.cpp", "exact_five.inc"}
assert hashlib.sha256((delta/"exact_five.inc").read_bytes()).hexdigest() == digests["exact_five.inc"]
