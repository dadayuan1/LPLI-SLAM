"""Check the effective launch files for all four public sensor templates."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare import calibration
from settings import PROFILES, check_sensor, render, sensor_input

CAMERAS = {
    "lab": (720, 540, 10),
    "oxford": (720, 540, 5),
    "uzh": (720, 540, 10),
    "indoor02": (960, 540, 15),
}
FILES = {
    "base-dense.yaml", "fast.yaml", "guide.yaml", "profile.json",
    "calibration.json", "camera.yaml", "calib_3_cam0-1-camchain-imucam.yaml",
}


def launch_params(folder):
    # ROS allows both dotted and nested names. Resolve both before applying
    # the parameter file precedence from scripts/session.sh.
    merged = {}

    def apply(values, prefix=""):
        for key, value in values.items():
            if isinstance(value, dict):
                apply(value, prefix + key + ".")
            else:
                merged[prefix + key] = value

    for name in ("base-dense.yaml", "fast.yaml"):
        apply(yaml.safe_load((folder / name).read_text())["/**"]["ros__parameters"])
    return merged


def check_site(root, site, wait_ms):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        profile = render(root, site, folder)
        assert {p.name for p in folder.iterdir()} == FILES, site
        assert profile == json.loads((folder / "profile.json").read_text()), site
        cal, info, guide = calibration(folder)
        assert cal.get("example_only") is True, site
        camera = yaml.safe_load((folder / "camera.yaml").read_text().split("\n", 1)[1])
        width, height, fps = CAMERAS[site]
        assert info["resolution"] == [width, height], site
        assert (camera["Camera.width"], camera["Camera.height"]) == (width, height), site
        assert (camera["Camera1.width"], camera["Camera1.height"]) == (width, height), site
        assert camera["Camera.fps"] == fps, site

        params = launch_params(folder)
        assert params["lvi_joint.exposure_framed"] is True, site
        assert params["lvi_joint.prepare_early"] is True, site
        assert params["lvi_joint.wait_ms"] == wait_ms, site
        assert params["mapping.match_point_stride"] == 5, site
        assert params["preprocess.blind"] == 0.5, site
        assert params["preprocess.scan_line"] == (128 if site == "indoor02" else 64), site
        assert profile["joint_ba"]["point_stride"] == 2, site
        assert profile["visual_point_weight"] == profile["visual_line_weight"] == 96.0, site
        assert guide["visual.elsed.gradient_threshold"] == 70, site
        assert guide["visual.line.keyframe_min_length_px"] == 35.0, site
        assert "initial_span_last_frame" not in profile, site
        assert profile["initial_depth_span_m"] == {"early": 0.05, "late": 0.10}
        assert profile["ba_point_depth_weight"] == profile["joint_ba"]["point_depth_weight"] == 0.25


assert set(PROFILES) == set(CAMERAS)
for site in PROFILES:
    check_site(ROOT, site, 40)

# Change one setting in a disposable tree to catch per-site copies or constants.
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    shutil.copytree(ROOT / "config", root / "config")
    path = root / "config/default.yaml"
    defaults = yaml.safe_load(path.read_text())
    assert defaults["base"]["lvi_joint.wait_ms"] == 40
    defaults["base"]["lvi_joint.wait_ms"] = 17
    path.write_text(yaml.safe_dump(defaults, sort_keys=False))
    for site in PROFILES:
        check_site(root, site, 17)
print("PASS shared defaults, one-setting override and four sensor templates")


def rejects(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("Invalid sensor input was accepted")


# Old private directories often have a complete set of downstream ROS files.
# Import only the measured data, even when a late-loaded file overrides policy.
with TemporaryDirectory() as tmp:
    directory = Path(tmp)
    old = directory / "lab"
    old.mkdir()
    render(ROOT, "lab", old)
    for name in ("base-dense.yaml", "fast.yaml", "guide.yaml"):
        path = old / name
        data = yaml.safe_load(path.read_text())
        params = data["/**"]["ros__parameters"]
        params["lvi_joint.wait_ms"] = 8
        params["lvi_joint"] = {"prepare_early": False, "lidar_only_ns": [1]}
        params["mapping.match_point_stride"] = 9
        params["visual.elsed.gradient_threshold"] = 50
        if name == "base-dense.yaml":
            params["mapping"]["match_point_stride"] = 9
            params["mapping"]["acc_cov"] = 0.0123
        path.write_text(yaml.safe_dump(data))
    sensor = sensor_input(directory, "lab")
    expected = sensor_input(ROOT / "config/sensors", "lab")
    expected["imu"]["acc_cov"] = 0.0123
    assert sensor == expected
    (directory / "lab.json").write_text(json.dumps(sensor))
    rejects(sensor_input, directory, "lab")
    sensor["lidar"]["blind"] = 999
    rejects(check_sensor, sensor)
    del sensor["lidar"]["blind"]
    sensor["imu"]["acc_cov"] = float("nan")
    rejects(check_sensor, sensor)

with TemporaryDirectory() as tmp:
    tree = Path(tmp)
    shutil.copytree(ROOT / "config", tree / "config")
    (tree / "NOVEMBER_PRESET").touch()
    for site in ("lab", "oxford", "uzh"):
        dest = tree / site
        dest.mkdir()
        profile = render(tree, site, dest)
        _, _, guide = calibration(dest)
        base = launch_params(dest)
        assert base["lvi_joint.wait_ms"] == (23 if site == "uzh" else 8)
        assert profile["visual_point_weight"] == (384 if site == "uzh" else 96)
        assert profile["initial_depth_span_m"]["early"] == (0.1 if site == "oxford" else 0.05)
        assert profile["initial_depth_span_m"]["late"] == 0.05
        if site == "oxford":
            assert guide["visual.elsed.gradient_threshold"] == 50
            assert profile["initial_span_last_frame"] == 102
print("PASS calibration-only import, invalid sensor rejection and historical isolation")
