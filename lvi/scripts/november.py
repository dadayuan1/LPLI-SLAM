"""Apply the November exposure benchmark settings in a new private assembly only."""

VOXELS = {"lab": (0.10, 0.10), "uzh": (0.22, 0.18), "oxford": (0.10, 0.10)}


def configure(tree):
    # Keep the release default source unchanged. Fail closed if the residual
    # implementation no longer matches the reference used to design the preset.
    cpp = tree/"src/fast_lio/src/laserMapping.cpp"
    source = cpp.read_text()
    line = "precision[i] = 1. / (0.001 + point_var + scatter/points_near.size());"
    if source.count(line) != 1:
        raise ValueError("Re-audit LiDAR weighting before using the historical preset")
    cpp.write_text(source.replace(line, "precision[i] = 1.; // November 2026 comparison only"))
    (tree/"NOVEMBER_PRESET").write_text("exposure-20261130\n")


def apply_preset(settings, site):
    """Reproduce the historical exceptions only in November assemblies."""
    if site not in VOXELS:
        return
    base, profile = settings["base"], settings["profile"]
    base["filter_size_surf"], base["filter_size_map"] = VOXELS[site]
    base["lvi_joint.wait_ms"] = 23 if site == "uzh" else 8
    profile["benchmark_preset"] = "exposure-20261130"
    profile["initial_depth_span_m"] = {"early": 0.05, "late": 0.05}
    if site == "uzh":
        base["mapping"]["match_point_stride"] = 9
        profile["joint_ba"]["point_stride"] = 4
        profile.update(visual_point_weight=384.0, visual_line_weight=384.0)
    elif site == "oxford":
        settings["guide"]["visual.elsed.gradient_threshold"] = 50
        settings["guide"]["visual.line.keyframe_min_length_px"] = 17.5
        profile["initial_depth_span_m"]["early"] = 0.10
        profile["initial_span_last_frame"] = 102
