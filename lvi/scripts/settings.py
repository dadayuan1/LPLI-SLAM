"""Compile one set of localization parameters and measured sensor data for ROS."""
import json
import math

import numpy as np
import yaml

PROFILES = ("lab", "uzh", "oxford", "indoor02")
CAMERA = ("width", "height", "fps")
LIDAR = ("scan_line", "scan_rate", "timestamp_unit")
IMU = ("acc_cov", "gyr_cov", "b_acc_cov", "b_gyr_cov")
INTRINSICS = ("fx", "fy", "cx", "cy")
DISTORTION = ("k1", "k2", "p1", "p2", "k3")


def calibration(folder, *, legacy=False):
    cal = json.loads((folder/'calibration.json').read_text())
    def params(name):
        return yaml.safe_load((folder/name).read_text())['/**']['ros__parameters']
    guide, base, fast = [params(name) for name in ('guide.yaml', 'base-dense.yaml', 'fast.yaml')]
    bl, bc, cl = [np.asarray(cal[k], dtype=float) for k in ('T_BL', 'T_BC', 'T_CL')]
    def check(a, b):
        if not np.allclose(a, b, rtol=0., atol=1e-6):
            raise ValueError(f'Calibration mismatch in {folder.name}: {a} vs {b}')
    for T in (bl, bc, cl):
        if T.shape != (4,4) or not np.isfinite(T).all():
            raise ValueError('Expected finite 4x4 extrinsics')
        check(T[3], [0,0,0,1])
        check(T[:3,:3].T @ T[:3,:3], np.eye(3))
        check(np.linalg.det(T[:3,:3]), 1.)
    check(bc @ cl, bl)
    for T, cfg, rot, trans in (
        (bl,guide,'R_body_lidar','t_body_lidar'), (cl,guide,'R_camera_lidar','t_camera_lidar'),
        (bl,base['mapping'],'extrinsic_R','extrinsic_T'), (cl,fast,'lvi_m1c2.R_camera_lidar','lvi_m1c2.t_camera_lidar')):
        check(T[:3,:3].reshape(-1), cfg[rot])
        check(T[:3,3], cfg[trans])
    cam = yaml.safe_load((folder/'camera.yaml').read_text().split('\n',1)[1])
    info = yaml.safe_load((folder/'calib_3_cam0-1-camchain-imucam.yaml').read_text())['cam0']
    for cfg, prefix in [(fast,'lvi_m1c2.'), (cam,'Camera1.')]:
        check(cal['intrinsics'], [cfg[prefix+k] for k in ('fx','fy','cx','cy')])
    check(info['intrinsics'], cal['intrinsics'])
    check(info['resolution'], [cam['Camera.width'], cam['Camera.height']])
    if legacy:
        return cal, info, guide
    # The compiled preset and launch flags are fixed. Reject stale manifests.
    profile = json.loads((folder/'profile.json').read_text())
    indoor = profile['profile'] == 'indoor02'
    fixed = dict(imu_noise_mode='native_discrete' if indoor else 'density',
                 depth_method='guided',guided_scope='orb',mode='point-lines',
                 ba_covariance_policy='joint_marginal_23',line_frontend=True)
    for key,value in fixed.items():
        if profile[key]!=value:
            raise ValueError(f'{key} disagrees with the launch preset')
    if profile['joint_ba']['enabled'] is not False or profile['joint_ba']['point_depth_weight']!=profile['ba_point_depth_weight']:
        raise ValueError('Inconsistent BA profile')
    if base['semantic.enabled'] or base['pcd_save']['pcd_save_en']:
        raise ValueError('Only localization profiles are supported')
    return cal, info, guide


def sensor_input(folder, site):
    """Import either one sensor JSON or the calibration fields of an older assembly."""
    single, old = folder/(site + ".json"), folder/site
    if single.exists():
        if old.exists():
            raise ValueError(f"Ambiguous calibration input for {site}")
        return json.loads(single.read_text())
    if not old.is_dir():
        return None

    # Verify the old copies against each other before discarding duplicates.
    cal, _, _ = calibration(old, legacy=True)
    base = yaml.safe_load((old/"base-dense.yaml").read_text())["/**"]["ros__parameters"]
    cam = yaml.safe_load((old/"camera.yaml").read_text().split("\n", 1)[1])
    if (cam["Camera.type"] != "PinHole" or cam["Camera.RGB"] != 0 or
            any(cam.get("Camera1."+k, 0) != 0 for k in DISTORTION)):
        raise ValueError("Expected rectified monochrome pinhole images")
    return dict(calibration=cal, camera={k: cam["Camera."+k] for k in CAMERA},
                lidar={k: base["preprocess"][k] for k in LIDAR},
                imu={k: base["mapping"][k] for k in IMU})


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check_sensor(sensor):
    # Never merge a free-form sensor dictionary into a ROS parameter group.
    if set(sensor) != {"calibration", "camera", "lidar", "imu"}:
        raise ValueError("Unexpected sensor sections")
    for key, fields in (("camera", CAMERA), ("lidar", LIDAR), ("imu", IMU)):
        if set(sensor[key]) != set(fields):
            raise ValueError(f"Expected {key} fields {fields}")
    camera, lidar = sensor["camera"], sensor["lidar"]
    values = [*camera.values(), lidar["scan_line"], lidar["scan_rate"]]
    if (any(type(v) is not int or v <= 0 for v in values) or lidar["scan_line"] > 128 or
            type(lidar["timestamp_unit"]) is not int or lidar["timestamp_unit"] not in range(4)):
        raise ValueError("Invalid sensor dimensions, frequency or time unit")
    if not all(positive(x) for x in sensor["imu"].values()):
        raise ValueError("Expected positive, finite IMU noise")
    intrinsics = sensor["calibration"]["intrinsics"]
    if (len(intrinsics) != 4 or not all(positive(x) for x in intrinsics[:2]) or
            not all(math.isfinite(x) for x in intrinsics[2:])):
        raise ValueError("Invalid camera intrinsics")


def render(root, site, dest):
    """Generate private native input files, without changing shared defaults."""
    if site not in PROFILES:
        raise ValueError("Unknown input adapter")
    config = root/"config"
    sensor = json.loads((config/"sensors"/(site+".json")).read_text())
    check_sensor(sensor)
    cal, optics = sensor["calibration"], sensor["camera"]
    defaults = yaml.safe_load((config/"default.yaml").read_text())
    base, fast, guide, profile = [defaults[k] for k in ("base", "fast", "guide", "profile")]
    # Clock ownership and noise units follow the input stream.
    profile["profile"] = site
    profile["imu_noise_mode"] = "native_discrete" if site == "indoor02" else "density"
    external = site in ("uzh", "indoor02")
    profile["joint_ba"]["serial_input"] = not external
    if external:
        profile["joint_ba"]["external_sensor_clock"] = True
    if (root/"NOVEMBER_PRESET").exists():
        from november import apply_preset
        apply_preset(defaults, site)
    spans = profile["initial_depth_span_m"]
    if set(spans) != {"early", "late"} or not all(positive(v) for v in spans.values()):
        raise ValueError("Invalid initialization depth spans")
    profile["ba_point_depth_weight"] = profile["joint_ba"]["point_depth_weight"]
    if not positive(profile["ba_point_depth_weight"]) or profile["ba_point_depth_weight"] > 1:
        raise ValueError("Invalid BA depth weight")
    if not all(positive(profile[k]) for k in ("visual_point_weight", "visual_line_weight")):
        raise ValueError("Invalid visual information weights")

    def transform(name):
        rows = cal[name][:3]
        return [float(v) for row in rows for v in row[:3]], [float(row[3]) for row in rows]

    body_R, body_t = transform("T_BL")
    cam_R, cam_t = transform("T_CL")
    base["preprocess"].update(sensor["lidar"])
    base["mapping"].update({k: float(sensor["imu"][k]) for k in IMU},
                           extrinsic_R=body_R, extrinsic_T=body_t)
    guide.update(R_body_lidar=body_R, t_body_lidar=body_t, R_camera_lidar=cam_R, t_camera_lidar=cam_t)
    fast["lvi_m1c2.R_camera_lidar"], fast["lvi_m1c2.t_camera_lidar"] = cam_R, cam_t
    intrinsics = dict(zip(INTRINSICS, map(float, cal["intrinsics"])))
    fast.update({"lvi_m1c2."+k: v for k, v in intrinsics.items()})
    for name, params in (("base-dense", base), ("fast", fast), ("guide", guide)):
        doc = {"/**": {"ros__parameters": params}}
        (dest/(name+".yaml")).write_text(yaml.safe_dump(doc, sort_keys=False))

    # OpenCV FileStorage expects its own YAML header and distinguishes real
    # numbers, integers and quoted version strings.
    cam = {"File.version": "1.0", "Camera.type": "PinHole", "Camera.RGB": 0}
    cam.update({"Camera1."+k: v for k, v in intrinsics.items()})
    cam.update({"Camera1."+k: 0.0 for k in DISTORTION})
    cam.update({"Camera."+k: v for k, v in optics.items()})
    cam.update({"Camera1."+k: optics[k] for k in ("width", "height")})
    if not all(key.startswith(("ORBextractor.", "Viewer.")) for key in defaults["camera"]):
        raise ValueError("Camera geometry belongs in the sensor file")
    cam.update(defaults["camera"])
    (dest/"camera.yaml").write_text("%YAML:1.0\n" + "".join(
        f"{k}: {json.dumps(v, allow_nan=False)}\n" for k, v in cam.items()))
    info = dict(intrinsics=list(intrinsics.values()), resolution=[optics["width"], optics["height"]])
    (dest/"calib_3_cam0-1-camchain-imucam.yaml").write_text(yaml.safe_dump({"cam0": info}))
    for name, data in (("calibration", cal), ("profile", profile)):
        (dest/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return profile
