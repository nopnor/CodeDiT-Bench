"""Pure local diagnostics for sampled scene state; no renderer or service calls."""

import math


def _finite(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _nonnegative(value, name):
    result = _finite(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _vector(values, name):
    result = tuple(_finite(x, name) for x in values)
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def sample_indices(frame_count, fps, event_times=(), overview_count=5):
    """Zero-based indices at actual CFR timestamps, plus event neighbors.

    Events outside [0, frame_count / fps] are rejected. An event at clip
    duration contributes only valid preceding frames; no frame is invented.
    """
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError("frame_count must be a positive integer")
    if isinstance(overview_count, bool) or not isinstance(overview_count, int) or overview_count < 2:
        raise ValueError("overview_count must be an integer >= 2")
    fps = _finite(fps, "fps")
    if fps <= 0:
        raise ValueError("fps must be positive")
    count = min(frame_count, overview_count)
    chosen = {0, frame_count - 1}
    if count > 1:
        chosen.update(round(i * (frame_count - 1) / (count - 1)) for i in range(count))
    for value in event_times:
        t = _finite(value, "event time")
        if not 0 <= t <= frame_count / fps:
            raise ValueError("event time outside clip")
        low, high = math.floor(t * fps), math.ceil(t * fps)
        chosen.update(i for i in range(low - 1, high + 2) if 0 <= i < frame_count)
    return sorted(chosen)


def residual_report(observed, expected, *, tolerance):
    """Absolute scalar errors; tolerance is inclusive and in input units."""
    a = [_finite(x, "observed") for x in observed]
    b = [_finite(x, "expected") for x in expected]
    tolerance = _nonnegative(tolerance, "tolerance")
    if not a or len(a) != len(b):
        raise ValueError("nonempty sequences of equal length required")
    errors = [abs(x - y) for x, y in zip(a, b)]
    if not all(math.isfinite(x) for x in errors):
        raise ValueError("residual overflow")
    worst = max(range(len(errors)), key=errors.__getitem__)
    return {
        "passed": errors[worst] <= tolerance,
        "max_abs_error": errors[worst],
        "worst_index": worst,
        "failed_indices": [i for i, error in enumerate(errors) if error > tolerance],
    }


def periodic_residual(observed, expected, *, period):
    """Signed difference in [-period/2, period/2); not an angular velocity."""
    observed = _finite(observed, "observed")
    expected = _finite(expected, "expected")
    period = _finite(period, "period")
    if period <= 0:
        raise ValueError("period must be positive")
    delta = _finite(observed - expected, "difference")
    return (delta + period / 2) % period - period / 2


def support_gap(vertices, plane_point, normal):
    """Minimum signed vertex distance to an infinite support plane.

    Normal points into allowed space. Positive means separated, negative
    means penetrating. This does not check the support footprint or mesh faces.
    """
    point = _vector(plane_point, "plane point")
    normal = _vector(normal, "normal")
    if len(point) != len(normal):
        raise ValueError("point and normal dimensions differ")
    length = math.hypot(*normal)
    if not math.isfinite(length) or length == 0:
        raise ValueError("normal must have a finite nonzero length")
    unit = tuple(x / length for x in normal)
    distances = []
    for vertex in vertices:
        vertex = _vector(vertex, "vertex")
        if len(vertex) != len(point):
            raise ValueError("vertex dimensions differ")
        distances.append(_finite(sum((v - p) * n for v, p, n in zip(vertex, point, unit)), "gap"))
    if not distances:
        raise ValueError("at least one vertex required")
    return min(distances)


def motion_report(times, positions, *, stationary_speed, expected_moving=None):
    """Finite differences at nonuniform timestamps and unexpected still runs.

    expected_moving is one boolean per interval, with None meaning no motion
    expectation. Mark intended holds False. Speeds are interval averages;
    acceleration vectors compare velocities at interval midpoints. Subsampled
    oscillations and individual contact impulses need denser measurements.
    """
    times = [_finite(t, "time") for t in times]
    positions = [_vector(p, "position") for p in positions]
    threshold = _nonnegative(stationary_speed, "stationary_speed")
    if len(times) < 2 or len(times) != len(positions):
        raise ValueError("at least two matching timestamps and positions required")
    dimension = len(positions[0])
    if any(len(p) != dimension for p in positions):
        raise ValueError("position dimensions differ")
    dt = [b - a for a, b in zip(times, times[1:])]
    if any(not math.isfinite(d) or d <= 0 for d in dt):
        raise ValueError("times must strictly increase with finite intervals")
    if expected_moving is None:
        expected = [False] * len(dt)
    else:
        expected = list(expected_moving)
        if len(expected) != len(dt) or any(type(x) is not bool for x in expected):
            raise ValueError("expected_moving needs one boolean per interval")
    velocities = [
        tuple(_finite((b - a) / d, "velocity") for a, b in zip(p, q))
        for p, q, d in zip(positions, positions[1:], dt)
    ]
    speeds = [_finite(math.hypot(*v), "speed") for v in velocities]
    accelerations = [
        tuple(_finite((b - a) / (dt[i] / 2 + dt[i + 1] / 2), "acceleration") for a, b in zip(v, w))
        for i, (v, w) in enumerate(zip(velocities, velocities[1:]))
    ]
    stationary = [i for i, speed in enumerate(speeds) if speed <= threshold]
    unexpected = [i for i in stationary if expected[i]]
    runs = []
    for i in unexpected:
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return {
        "interval_speeds": speeds,
        "acceleration_vectors": accelerations,
        "stationary_interval_indices": stationary,
        "unexpected_stationary_ranges": [[times[a], times[b]] for a, b in runs],
        "unexpected_stationary_duration": sum(dt[i] for i in unexpected),
    }
