"""Deterministic multi-color object tracking, physics evaluation, and signal diagnostics."""
import numpy as np
from scipy import ndimage

from . import physics_gt as P

COLOR_ORDER = ("red", "blue", "green", "yellow", "purple", "orange", "white", "dark_on_light")


def _color_mask(v, color):
    r, g, b = v[..., 0], v[..., 1], v[..., 2]
    if color == "red":
        return (r > 0.38) & (g < 0.35 * r) & (b < 0.35 * r)
    if color == "blue":
        return (b > 0.28) & (b > 1.35 * r) & (b > 1.15 * g)
    if color == "green":
        return (g > 0.28) & (g > 1.25 * r) & (g > 1.20 * b)
    if color == "yellow":
        return (r > 0.45) & (g > 0.45) & (b < 0.40 * np.minimum(r, g)) & (np.abs(r - g) < 0.25)
    if color == "purple":
        return (r > 0.28) & (b > 0.28) & (g < 0.65 * np.minimum(r, b)) & (b > 0.55 * r) & (r > 0.45 * b)
    if color == "orange":
        return (r > 0.50) & (g > 0.20) & (g < 0.65 * r) & (b < 0.30 * r)
    if color == "white":
        return (r > 0.78) & (g > 0.78) & (b > 0.78) & (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b) < 0.15)
    if color == "dark_on_light":
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return lum < 0.22
    raise ValueError(f"Unknown color '{color}'")


def _track_mask(mask, n, h, w, min_px, st):
    xy = np.full((n, 2), np.nan, dtype=np.float32)
    xy_px = np.full((n, 2), np.nan, dtype=np.float32)
    bbox = np.full((n, 4), np.nan, dtype=np.float32)
    area = np.zeros(n, dtype=np.float32)
    present = np.zeros(n, dtype=bool)
    for f in range(n):
        mf = ndimage.binary_opening(mask[f], structure=st)
        lab, num = ndimage.label(mf)
        if num == 0:
            continue
        sizes = ndimage.sum(mf, lab, range(1, num + 1))
        j = int(np.argmax(sizes))
        sz = float(sizes[j])
        if sz >= min_px:
            comp = lab == (j + 1)
            cy, cx = ndimage.center_of_mass(comp)
            ys, xs = np.where(comp)
            xy[f] = [cx / w, cy / h]
            xy_px[f] = [cx, cy]
            bbox[f] = [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]
            area[f] = sz
            present[f] = True
    return {
        "xy": xy,
        "xy_px": xy_px,
        "area": area,
        "bbox": bbox,
        "present": present,
        "detection_rate": float(present.mean()),
    }


def track_colors(frames, colors, min_px=120, ignore_static=False):
    """Track largest connected blob per color across frames.

    When `ignore_static=True`, pixels that remain matching the target color across
    >=90% of sampled frames (including near-start and near-end, e.g. static HUD
    badges or background props) are masked out before blob tracking, falling back
    to the raw color mask if fewer than 5 non-static detections remain.

    Returns dict color -> {
      'xy': [N, 2] normalized (x, y) in [0,1] (NaN if missing),
      'xy_px': [N, 2] pixel coordinates,
      'area': [N] area in pixels,
      'bbox': [N, 4] (x0, y0, x1, y1) normalized (NaN if missing),
      'present': [N] bool,
      'detection_rate': float,
    }
    """
    v = np.asarray(frames, dtype=np.float32)
    n, h, w, _ = v.shape
    st = np.ones((5, 5), dtype=bool)
    sample_idx = np.unique(np.linspace(0, n - 1, min(24, n), dtype=int)) if (ignore_static and n >= 8) else None
    results = {}
    for color in colors:
        mask = _color_mask(v, color)
        tracked = None
        if sample_idx is not None:
            sampled = mask[sample_idx]
            static_mask = (
                (sampled.mean(axis=0) >= 0.90)
                & sampled[:2].any(axis=0)
                & sampled[-2:].any(axis=0)
            )
            if static_mask.any():
                fg_res = _track_mask(mask & (~static_mask)[None, :, :], n, h, w, min_px, st)
                if int(fg_res["present"].sum()) >= 5:
                    tracked = fg_res
        if tracked is None:
            tracked = _track_mask(mask, n, h, w, min_px, st)
        results[color] = tracked
    return results


def eval_video_basic(frames):
    """Deterministic low-level visual signal diagnostics (no network/VLM bias)."""
    v = np.asarray(frames, dtype=np.float32)
    n = len(v)
    if n < 2:
        return {"temporal_flicker_l1": 0.0, "motion_smoothness": 1.0, "dynamic_pixel_fraction": 0.0}
    per_frame_l1 = np.empty(n - 1, dtype=np.float64)
    dyn_sum = 0.0
    for i in range(1, n):
        d = np.abs(v[i] - v[i - 1])
        per_frame_l1[i - 1] = float(d.mean())
        dyn_sum += float((d.mean(axis=-1) > 0.04).mean())
    temporal_flicker = float(per_frame_l1.mean())
    dyn_frac = float(dyn_sum / (n - 1))
    if len(per_frame_l1) >= 2:
        accel_var = float(np.std(np.diff(per_frame_l1)))
        smoothness = float(1.0 / (1.0 + 10.0 * accel_var))
    else:
        smoothness = 1.0
    return {
        "temporal_flicker_l1": round(temporal_flicker, 5),
        "motion_smoothness": round(smoothness, 4),
        "dynamic_pixel_fraction": round(dyn_frac, 4),
    }


def eval_incline(frames, params, color="red", fps=16.0):
    """Fit acceleration s = s0 + v0*t + 0.5*a*t^2 in normalized displacement along motion axis."""
    tr = track_colors(frames, [color], ignore_static=True)[color]
    valid = tr["present"]
    if valid.sum() < 5:
        return {"status": "no_object_detected", "detection_rate": tr["detection_rate"], "passed": False}
    pts = tr["xy"][valid]
    t = np.where(valid)[0] / float(fps)
    # Displacement along principal direction (start -> end)
    d = pts[-1] - pts[0]
    norm = float(np.linalg.norm(d))
    if norm < 1e-4:
        return {"status": "no_motion", "detection_rate": tr["detection_rate"], "passed": False}
    u = d / norm
    s_norm = (pts - pts[0]) @ u
    # Compare ratio of late-half distance to early-half distance (constant speed ~ 1.0, constant accel from rest ~ 3.0)
    a_norm = P.fit_acceleration(t - t[0], s_norm)
    # If scale known via total length_m == total travel distance (when object traverses ramp):
    # Scale-free check: quadratic fit R^2 vs linear fit R^2, plus normalized velocity ratio v_end / v_mid
    p_lin = np.polyval(np.polyfit(t - t[0], s_norm, 1), t - t[0])
    p_quad = np.polyval(np.polyfit(t - t[0], s_norm, 2), t - t[0])
    mse_lin = float(np.mean((s_norm - p_lin) ** 2))
    mse_quad = float(np.mean((s_norm - p_quad) ** 2))
    # Map total displacement norm to params["length_m"] to estimate physical acceleration when full ramp is visible
    scale_m_per_norm = params["length_m"] / max(norm, 1e-4)
    a_est = a_norm * scale_m_per_norm
    gt_a = P.incline(**params)["a"]
    rel_err = P.rel_error(a_est, gt_a)
    return {
        "status": "ok",
        "detection_rate": round(tr["detection_rate"], 4),
        "a_est_m_s2": round(float(a_est), 4),
        "a_gt_m_s2": round(float(gt_a), 4),
        "rel_error": round(float(rel_err), 4),
        "accelerating": bool(a_norm > 0.02 and mse_quad < 0.7 * max(mse_lin, 1e-9)),
        "passed": bool(tr["detection_rate"] >= 0.7 and rel_err <= 0.25),
    }


def eval_projectile(frames, params, color="red", fps=16.0):
    """Evaluate parabolic trajectory against projectile physics GT."""
    tr = track_colors(frames, [color], ignore_static=True)[color]
    valid = tr["present"]
    if valid.sum() < 6:
        return {"status": "no_object_detected", "detection_rate": tr["detection_rate"], "passed": False}
    pts = tr["xy"][valid]
    t = np.where(valid)[0] / float(fps)
    gt = P.projectile(**params)
    # Note image y points downward -> convert to upward y = 1 - y_img
    x_all, y_all = pts[:, 0], 1.0 - pts[:, 1]
    # Trim trailing resting frames on ground if ball stopped moving
    active = np.ones(len(x_all), dtype=bool)
    if len(x_all) >= 8:
        spd = np.hypot(np.diff(x_all, prepend=x_all[0]), np.diff(y_all, prepend=y_all[0]))
        moving = np.where(spd > 0.005)[0]
        if len(moving) >= 6:
            last = int(moving[-1]) + 1
            active[last:] = False
    x_img, y_img, t_act = x_all[active], y_all[active], t[active]
    if len(x_img) < 6:
        x_img, y_img, t_act = x_all, y_all, t

    coef_y = np.polyfit(t_act, y_img, 2)
    coef_x = np.polyfit(t_act, x_img, 1)
    pred_y_fit = np.polyval(coef_y, t_act)
    pred_x_fit = np.polyval(coef_x, t_act)
    traj_fit_rmse = float(np.sqrt(np.mean((x_img - pred_x_fit) ** 2 + (y_img - pred_y_fit) ** 2)))
    concave_down = bool(coef_y[0] < -0.01)

    # Spatial shape comparison invariant to rest padding: map horizontal progress x -> gt_y(x)
    span_x_gt = max(float(gt["x"].max() - gt["x"].min()), 1e-6)
    span_x_pred = max(float(x_img.max() - x_img.min()), 1e-6)
    s_x = span_x_pred / span_x_gt
    u = np.clip((x_img - x_img.min()) / span_x_pred, 0.0, 1.0)
    gt_u = (gt["x"] - gt["x"].min()) / span_x_gt
    gt_y_interp = np.interp(u, gt_u, gt["y"])
    aspect = frames.shape[2] / float(frames.shape[1])
    gt_y_norm = y_img[0] + (gt_y_interp - gt["y"][0]) * s_x * aspect
    shape_rmse = float(np.sqrt(np.mean((y_img - gt_y_norm) ** 2)))

    # Apex-to-range aspect ratio check (physical invariant independent of camera zoom)
    apex_meas = float(y_img.max() - min(y_img[0], y_img[-1]))
    range_meas_aspect = span_x_pred * aspect
    ratio_meas = apex_meas / max(range_meas_aspect, 1e-6)
    ratio_gt = gt["apex"] / max(gt["range"], 1e-6)
    ratio_rel_err = P.rel_error(ratio_meas, ratio_gt)
    return {
        "status": "ok",
        "detection_rate": round(tr["detection_rate"], 4),
        "concave_down": concave_down,
        "parabola_fit_rmse_norm": round(traj_fit_rmse, 4),
        "gt_shape_rmse_norm": round(shape_rmse, 4),
        "apex_range_ratio_meas": round(ratio_meas, 4),
        "apex_range_ratio_gt": round(ratio_gt, 4),
        "apex_range_ratio_rel_err": round(float(ratio_rel_err), 4),
        "passed": bool(tr["detection_rate"] >= 0.7 and concave_down and shape_rmse <= 0.08 and ratio_rel_err <= 0.30),
    }


def eval_pendulum(frames, params, color="blue", fps=16.0):
    """Evaluate pendulum oscillation period against RK4 nonlinear pendulum GT."""
    tr = track_colors(frames, [color], ignore_static=True)[color]
    valid = tr["present"]
    if valid.sum() < 12:
        return {"status": "no_object_detected", "detection_rate": tr["detection_rate"], "passed": False}
    t = np.where(valid)[0] / float(fps)
    x = tr["xy"][valid, 0]
    period_meas = P.estimate_period(t, x)
    gt_period = P.pendulum(**params)["period"]
    if np.isnan(period_meas):
        return {"status": "no_periodic_crossing", "detection_rate": tr["detection_rate"], "passed": False}
    rel_err = P.rel_error(period_meas, gt_period)
    return {
        "status": "ok",
        "detection_rate": round(tr["detection_rate"], 4),
        "period_meas_s": round(float(period_meas), 4),
        "period_gt_s": round(float(gt_period), 4),
        "rel_error": round(float(rel_err), 4),
        "passed": bool(tr["detection_rate"] >= 0.7 and rel_err <= 0.15),
    }


def eval_collision_1d(frames, params, colors=("red", "blue"), fps=16.0):
    """Evaluate 1D equal-mass elastic collision: blue starts still, contact occurs, red stops & blue moves."""
    c1, c2 = colors
    tr = track_colors(frames, [c1, c2], ignore_static=True)
    p1, p2 = tr[c1], tr[c2]
    both = p1["present"] & p2["present"]
    if both.sum() < 8:
        return {
            "status": "objects_missing",
            "det_c1": round(p1["detection_rate"], 4),
            "det_c2": round(p2["detection_rate"], 4),
            "passed": False,
        }
    x1 = p1["xy"][:, 0]
    x2 = p2["xy"][:, 0]
    # Find closest approach frame among valid frames
    dist = np.abs(x2 - x1)
    idx_valid = np.where(both)[0]
    ic_local = int(np.argmin(dist[idx_valid]))
    ic = int(idx_valid[ic_local])
    min_dist = float(dist[ic])
    # Velocities before and after collision (using linear slope in valid windows)
    def slope(arr, start, end):
        sl = np.arange(max(0, start), min(len(arr), end))
        ok = sl[~np.isnan(arr[sl])]
        if len(ok) < 3:
            return float("nan")
        return float(np.polyfit(ok / float(fps), arr[ok], 1)[0])

    v1_pre = slope(x1, 0, max(3, ic - 1))
    v2_pre = slope(x2, 0, max(3, ic - 1))
    v1_post = slope(x1, min(len(x1) - 3, ic + 2), len(x1))
    v2_post = slope(x2, min(len(x2) - 3, ic + 2), len(x2))
    # Momentum exchange ratio: |v1_post| << |v1_pre|, |v2_pre| << |v2_post|, v2_post / v1_pre ~ 1
    if any(np.isnan([v1_pre, v2_pre, v1_post, v2_post])) or abs(v1_pre) < 0.02:
        return {"status": "insufficient_motion", "min_dist_norm": round(min_dist, 4), "passed": False}
    pre_still_ok = abs(v2_pre) < 0.25 * abs(v1_pre)
    post_stop_ok = abs(v1_post) < 0.25 * abs(v1_pre)
    exchange_ratio = float(v2_post / v1_pre)
    exchange_ok = 0.65 <= exchange_ratio <= 1.35
    return {
        "status": "ok",
        "det_c1": round(p1["detection_rate"], 4),
        "det_c2": round(p2["detection_rate"], 4),
        "collision_frame": ic,
        "min_dist_norm": round(min_dist, 4),
        "v1_pre": round(v1_pre, 4),
        "v2_pre": round(v2_pre, 4),
        "v1_post": round(v1_post, 4),
        "v2_post": round(v2_post, 4),
        "exchange_ratio": round(exchange_ratio, 4),
        "passed": bool(pre_still_ok and post_stop_ok and exchange_ok and min_dist < 0.12),
    }


def eval_bounce(frames, params, color="green", fps=16.0):
    """Evaluate bouncing ball peaks and rebound height ratios."""
    tr = track_colors(frames, [color], ignore_static=True)[color]
    valid = tr["present"]
    if valid.sum() < 12:
        return {"status": "no_object_detected", "detection_rate": tr["detection_rate"], "passed": False}
    y = 1.0 - tr["xy"][valid, 1]
    t = np.where(valid)[0] / float(fps)
    floor_y = float(np.percentile(y, 5))
    h = np.maximum(0.0, y - floor_y)
    # Find local maxima (peaks) separated by >= 3 frames and above 10% of initial height
    peaks_idx, _ = ndimage.find_peaks(h) if hasattr(ndimage, "find_peaks") else (None, None)
    # Simple numpy local-max peak finder (scipy.signal may or may not be needed)
    peaks = []
    if len(h) >= 2 and h[0] > h[1] and h[0] > 0.12 * h.max():
        peaks.append(0)
    peaks.extend(
        i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] > h[i + 1] and h[i] > 0.12 * h.max()
    )
    # Deduplicate close peaks (< 0.22s)
    filtered = []
    for p in peaks:
        if not filtered or (t[p] - t[filtered[-1]]) >= 0.22:
            filtered.append(p)
        elif h[p] > h[filtered[-1]]:
            filtered[-1] = p
    peak_heights = [float(h[p]) for p in filtered]
    ratios = [peak_heights[i + 1] / max(peak_heights[i], 1e-6) for i in range(len(peak_heights) - 1)]
    gt_ratio = P.bounce(**params)["rebound_ratio"]
    mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
    rel_err = P.rel_error(mean_ratio, gt_ratio) if ratios else 1.0
    return {
        "status": "ok",
        "detection_rate": round(tr["detection_rate"], 4),
        "n_peaks": len(peak_heights),
        "mean_rebound_ratio": round(mean_ratio, 4) if ratios else None,
        "gt_rebound_ratio": round(gt_ratio, 4),
        "rel_error": round(float(rel_err), 4),
        "passed": bool(len(peak_heights) >= 3 and rel_err <= 0.30),
    }


def eval_count_order_timing(frames, colors, expected_onsets_s, fps=16.0, abs_tol_s=0.45):
    """Evaluate C4_01: exact count, appearance order, and onset timestamps per color."""
    tr = track_colors(frames, colors, min_px=80)
    detected = []
    onsets = {}
    for c in colors:
        pres = tr[c]["present"]
        # Require at least 2 consecutive frames to count as genuinely present
        onset_f = None
        for f in range(len(pres) - 1):
            if pres[f] and pres[f + 1]:
                onset_f = f
                break
        if onset_f is not None:
            detected.append(c)
            onsets[c] = round(onset_f / float(fps), 3)
        else:
            onsets[c] = None

    count_acc = len(detected) / float(len(colors))
    # Order accuracy: rank correlation / pairwise order accuracy among detected colors
    detected_sorted = sorted(detected, key=lambda c: onsets[c])
    expected_idx = {c: i for i, c in enumerate(colors)}
    pairs_ok, pairs_tot = 0, 0
    for i in range(len(detected_sorted)):
        for j in range(i + 1, len(detected_sorted)):
            pairs_tot += 1
            if expected_idx[detected_sorted[i]] < expected_idx[detected_sorted[j]]:
                pairs_ok += 1
    order_acc = (pairs_ok / pairs_tot) if pairs_tot > 0 else 0.0

    # Timing error against expected_onsets_s
    timing_errs = []
    for c, exp_t in zip(colors, expected_onsets_s):
        if onsets[c] is not None:
            timing_errs.append(abs(onsets[c] - exp_t))
    mean_timing_err = float(np.mean(timing_errs)) if timing_errs else float("nan")
    timing_ok = len(timing_errs) == len(colors) and all(e <= abs_tol_s for e in timing_errs)
    return {
        "status": "ok",
        "detected_count": len(detected),
        "expected_count": len(colors),
        "count_acc": round(count_acc, 4),
        "detected_order": detected_sorted,
        "order_acc": round(float(order_acc), 4),
        "onsets_s": onsets,
        "mean_timing_err_s": round(mean_timing_err, 4) if timing_errs else None,
        "passed": bool(count_acc == 1.0 and order_acc == 1.0 and timing_ok),
    }


def eval_waypoint_path(frames, spec, fps=16.0, rmse_tol_px=25.0):
    """Evaluate C4_02: straight line waypoint1->waypoint2 then clockwise circle."""
    color = spec["color"]
    tr = track_colors(frames, [color], ignore_static=True)[color]
    if tr["detection_rate"] < 0.7:
        return {"status": "object_missing", "detection_rate": tr["detection_rate"], "passed": False}
    n, h, w, _ = frames.shape
    pts = tr["xy_px"]
    # Scale reference coordinates if submission video size differs from 720x480
    sx, sy = w / 720.0, h / 480.0
    p0 = np.array([spec["waypoints_px"][0][0] * sx, spec["waypoints_px"][0][1] * sy])
    p1 = np.array([spec["waypoints_px"][1][0] * sx, spec["waypoints_px"][1][1] * sy])
    c_ctr = np.array([spec["circle"]["center"][0] * sx, spec["circle"]["center"][1] * sy])
    rad = spec["circle"]["radius"] * 0.5 * (sx + sy)
    t_split = 2.0
    t_end = 5.0
    errs = []
    for f in range(n):
        if not tr["present"][f]:
            continue
        t = f / float(fps)
        if t <= t_split:
            alpha = np.clip(t / t_split, 0.0, 1.0)
            gt_pt = (1 - alpha) * p0 + alpha * p1
        else:
            ang = 2.0 * np.pi * (t - t_split) / (t_end - t_split)  # clockwise in image coords (y down)
            gt_pt = c_ctr + np.array([rad * np.cos(ang), rad * np.sin(ang)])
        errs.append(float(np.linalg.norm(pts[f] - gt_pt)))
    rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else float("nan")
    return {
        "status": "ok",
        "detection_rate": round(tr["detection_rate"], 4),
        "rmse_px": round(rmse, 2),
        "passed": bool(tr["detection_rate"] >= 0.8 and rmse <= rmse_tol_px),
    }
