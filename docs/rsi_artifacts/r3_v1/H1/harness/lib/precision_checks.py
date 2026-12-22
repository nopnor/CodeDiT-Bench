"""Pure numerical checks for timing, typography layout, and tracked motion."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def frame_times(frame_count: int, fps: float) -> list[float]:
    if (not isinstance(frame_count, int) or isinstance(frame_count, bool)
            or frame_count <= 0 or not math.isfinite(fps) or fps <= 0):
        raise ValueError("frame_count must be a positive integer; fps finite and positive")
    return [i / float(fps) for i in range(frame_count)]


def frame_count_for_duration(duration: float, fps: float) -> int:
    """Reject durations that cannot be represented at the requested constant fps."""
    if not all(math.isfinite(v) and v > 0 for v in (duration, fps)):
        raise ValueError("duration and fps must be finite and positive")
    count = duration * fps
    if not math.isclose(count, round(count), rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("duration * fps must be integral; resolve timing explicitly")
    if round(count) < 1:
        raise ValueError("duration must contain at least one frame")
    return round(count)


def duration_report(frame_count: int, fps: float, requested: float | None = None) -> dict:
    frame_times(frame_count, fps)
    duration = frame_count / float(fps)
    report = {"frame_count": int(frame_count), "fps": float(fps),
              "duration_s": duration, "last_sample_s": (frame_count - 1) / float(fps)}
    if requested is not None:
        if not math.isfinite(requested) or requested <= 0:
            raise ValueError("requested duration must be finite and positive")
        report["requested_duration_s"] = float(requested)
        report["duration_error_s"] = duration - float(requested)
    return report


def box_collisions(boxes: Sequence[Sequence[float]], labels: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """Return overlapping axis-aligned boxes as label pairs."""
    names = list(labels) if labels is not None else [str(i) for i in range(len(boxes))]
    if len(names) != len(boxes):
        raise ValueError("labels and boxes must have equal length")
    for box in boxes:
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise ValueError("boxes must be four finite coordinates")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("boxes must have positive width and height")
    out: list[tuple[str, str]] = []
    for i, a in enumerate(boxes):
        ax0, ay0, ax1, ay1 = map(float, a)
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = map(float, boxes[j])
            if min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0):
                out.append((names[i], names[j]))
    return out


def motion_report(times: Iterable[float], positions: Iterable[float],
                  scale: float = 1.0) -> dict:
    """Fit x(t)=c+v*t+0.5*a*t² and report acceleration and monotonicity."""
    import numpy as np
    t = np.asarray(list(times), dtype=float)
    x = np.asarray(list(positions), dtype=float) * float(scale)
    if t.ndim != 1 or x.ndim != 1 or t.size != x.size or t.size < 3:
        raise ValueError("at least three aligned samples are required")
    if not np.isfinite(t).all() or not np.isfinite(x).all() or not math.isfinite(scale) or scale <= 0:
        raise ValueError("samples must be finite and scale positive; report missing detections separately")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must increase")
    t = t - t[0]
    coef = np.polyfit(t, x, 2)
    acceleration = 2.0 * coef[0]
    velocity = 2.0 * coef[0] * t + coef[1]
    residual = x - np.polyval(coef, t)
    return {"samples": int(t.size), "span_s": float(t[-1]), "a_est": float(acceleration),
            "v_initial_est": float(velocity[0]), "v_final_est": float(velocity[-1]),
            "rmse": float(math.sqrt(float(np.mean(residual * residual)))),
            "monotone_increasing": bool(np.all(np.diff(x) >= -1e-9)),
            "monotone_decreasing": bool(np.all(np.diff(x) <= 1e-9)),
            "range": float(np.max(x) - np.min(x))}


def constant_acceleration_position(t: float, s0: float, v0: float, a: float) -> float:
    return float(s0 + v0 * t + 0.5 * a * t * t)
