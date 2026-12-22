"""Pure-local precision diagnostics; observed tracks must come from final pixels.

No automatic acceptance thresholds. Callers must declare tolerances and compare
these measurements to the request. Model fits cannot establish appearance.
"""
from fractions import Fraction
import math
import numpy as np


def _rate(fps):
    f = Fraction(str(fps))
    if f <= 0:
        raise ValueError("fps must be positive")
    return f


def clock_report(frame_count, fps):
    if not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("frame_count must be a positive integer")
    rate = _rate(fps)
    return {"frames": frame_count, "fps": float(rate),
            "duration_s": float(frame_count / rate),
            "last_sample_s": float((frame_count - 1) / rate)}


def elapsed_label(index, fps):
    """Elapsed whole-second clock, including rational rates such as '30000/1001'."""
    if not isinstance(index, int) or index < 0:
        raise ValueError("index must be a nonnegative integer")
    seconds = math.floor(index / _rate(fps))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def box_overlaps(boxes, margin=0):
    """Return colliding label names for xyxy boxes; touching edges count.

    Expand each box by margin before testing. Pass actual rendered text bounds.
    """
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    pairs = list(boxes.items())
    for _, box in pairs:
        if len(box) != 4 or not all(math.isfinite(x) for x in box):
            raise ValueError("Expected finite xyxy boxes")
        if box[0] > box[2] or box[1] > box[3]:
            raise ValueError("Reversed box")
    return [(na, nb) for i, (na, a) in enumerate(pairs)
            for nb, b in pairs[i + 1:]
            if a[0] - margin <= b[2] + margin and b[0] - margin <= a[2] + margin
            and a[1] - margin <= b[3] + margin and b[1] - margin <= a[3] + margin]


def anchor_report(observed, expected):
    """Nx2 coordinates in the SAME final pixel space; NaNs mean missing detections."""
    a, b = np.asarray(observed, float), np.asarray(expected, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError("Expected matching nonempty Nx2 arrays")
    if not np.isfinite(b).all():
        raise ValueError("Expected anchors must be finite")
    valid = np.isfinite(a).all(axis=1)
    distances = np.linalg.norm(a[valid] - b[valid], axis=1)
    return {"samples": len(a), "detected": int(valid.sum()),
            "coverage": float(valid.mean()),
            "max_error_px": float(distances.max()) if len(distances) else None,
            "rms_error_px": float(np.sqrt(np.mean(distances**2))) if len(distances) else None}


def motion_report(times, positions, expected=None):
    """Fit scalar positions over ONE constant-acceleration phase.

    Times are physical seconds, positions are calibrated distances along the
    path. Include NaN at missing observations; do not omit their timestamps.
    expected may be the contract's predicted position at each timestamp.
    Reports finite differences as well as a fit to expose phase jumps. A low
    residual on a partial track is not a pass: inspect coverage and phase span.
    """
    t, x = np.asarray(times, float), np.asarray(positions, float)
    if t.ndim != 1 or x.shape != t.shape or len(t) < 3:
        raise ValueError("Expected matching one-dimensional arrays with >=3 samples")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Times must be finite and strictly increasing")
    valid = np.isfinite(x)
    result = {"samples": len(t), "detected": int(valid.sum()),
              "coverage": float(valid.mean()), "fit_valid": False}
    if expected is not None:
        target = np.asarray(expected, float)
        if target.shape != x.shape or not np.isfinite(target).all():
            raise ValueError("Expected track must match times and be finite")
        e = x[valid] - target[valid]
        result["max_prediction_error"] = float(np.abs(e).max()) if len(e) else None
    if valid.sum() < 3:
        return result
    tv, xv = t[valid], x[valid]
    u = tv - tv[0]
    matrix = np.column_stack((np.ones_like(u), u, 0.5 * u**2))
    coeff, _, rank, _ = np.linalg.lstsq(matrix, xv, rcond=None)
    if rank < 3:
        return result
    residual = xv - matrix @ coeff
    adjacent = valid[:-1] & valid[1:]
    velocities = np.diff(x)[adjacent] / np.diff(t)[adjacent]
    triple = valid[:-2] & valid[1:-1] & valid[2:]
    v = np.diff(x) / np.diff(t)
    acceleration = (np.diff(v) / ((t[2:] - t[:-2]) / 2))[triple]
    result.update(fit_valid=True, observed_start_s=float(tv[0]), observed_end_s=float(tv[-1]),
                  position_at_observed_start=float(coeff[0]),
                  velocity_at_observed_start=float(coeff[1]), acceleration=float(coeff[2]),
                  rms_residual=float(np.sqrt(np.mean(residual**2))),
                  max_residual=float(np.abs(residual).max()),
                  min_step_velocity=float(velocities.min()) if len(velocities) else None,
                  max_step_velocity=float(velocities.max()) if len(velocities) else None,
                  max_abs_step_acceleration=float(np.abs(acceleration).max()) if len(acceleration) else None)
    return result
