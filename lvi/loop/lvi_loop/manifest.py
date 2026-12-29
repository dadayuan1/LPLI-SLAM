"""Check the one-way loop interface without selecting an algorithm."""


def loop_settings(cfg, *, recording=False):
    """Return loop settings, or None when a localization run has no loop output."""
    archived = "loop_experiment" in cfg
    if archived:
        # Archived runs used a different section name. Never use a recorded
        # method label to choose code. Check the recorded interface instead.
        if not recording or "loop" in cfg:
            raise ValueError("Unexpected or mixed loop configuration")
        opts = cfg["loop_experiment"]
        if not isinstance(opts, dict) or not isinstance(opts.get("method"), str) or not opts["method"]:
            raise ValueError("Incomplete archived loop configuration")
        opts = {k: v for k, v in opts.items() if k != "method"}
    elif "loop" in cfg:
        opts = cfg["loop"]
    else:
        return None

    spatial = cfg.get("spatial_search")
    pnp = spatial.get("pnp") if isinstance(spatial, dict) else None
    if (not isinstance(opts, dict) or "method" in opts
            or opts.get("pose_source") not in ("native", "local_ba")
            or opts.get("history_mask") != 0
            or not all(opts.get(k) is True for k in ("frontend_bow", "batch_graph", "historical_map_view"))
            or not isinstance(opts.get("keyframe_cloud"), dict) or not opts["keyframe_cloud"]
            or not isinstance(pnp, dict) or pnp.get("retirements") != "kf_stage_v1"):
        raise ValueError("Invalid one-way loop settings, see examples/manifest.json")
    if archived and (pnp.get("rotation_prior") != "adaptive" or opts["keyframe_cloud"] != {
        "resolution": 0.5, "match_stride": 1, "export_stride": 1,
    }):
        raise ValueError("Incompatible archived loop interface")
    return opts
