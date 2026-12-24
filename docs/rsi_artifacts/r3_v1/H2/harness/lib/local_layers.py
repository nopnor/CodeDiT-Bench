"""Local array operations. RGB uses uint8; masks/alpha use finite floats [0, 1].

No I/O or tool invocation. Arrays share pixel coordinates. Alpha is straight,
not premultiplied. Blend in linear light when appropriate before calling here;
this helper blends the supplied color space without silently converting it.
"""
import numpy as np


def _rgb(value):
    a = np.asarray(value)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("Expected HxWx3 uint8 RGB")
    return a


def _mask(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("Mask must be HxW, finite, in [0, 1]")
    return a


def masked_replace(base, replacement, alpha, allowed):
    """Blend replacement only within a predeclared binary support mask.

    Feather alpha inward, inside allowed support. Pixels outside support are
    copied directly from base, making pre-encode preservation exact.
    """
    b, r = _rgb(base), _rgb(replacement)
    if b.shape != r.shape:
        raise ValueError("Images must have identical shapes")
    a = _mask(alpha, b.shape[:2])
    support = _mask(allowed, b.shape[:2])
    if np.any((support != 0) & (support != 1)):
        raise ValueError("Allowed support must be binary; feather alpha instead")
    a = a * support
    out = b.copy()
    active = a > 0
    w = a[active, None]
    out[active] = np.rint(b[active] * (1 - w) + r[active] * w).astype(np.uint8)
    return out


def difference_report(before, after, region, tolerance=0):
    """Report drift in a supplied region, normally ~allowed or protected text.

    Tolerance is per-pixel maximum channel error, on the 0..255 scale.
    Empty regions return valid=False and cannot serve as preservation evidence.
    """
    b, a = _rgb(before), _rgb(after)
    if b.shape != a.shape:
        raise ValueError("Alignment and dimensions must match")
    mask = _mask(region, b.shape[:2]) > 0
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 255:
        raise ValueError("Tolerance must be in [0, 255]")
    if not mask.any():
        return {"valid": False, "pixels": 0, "reason": "empty comparison region"}
    delta = np.abs(a.astype(np.int16) - b.astype(np.int16))[mask]
    peak = delta.max(axis=1)
    return {"valid": True, "pixels": int(mask.sum()),
            "mae": float(delta.mean()), "max_error": int(peak.max()),
            "p99_pixel_error": float(np.percentile(peak, 99)),
            "changed_fraction": float(np.mean(peak > tolerance)),
            "tolerance": float(tolerance)}


def tint_rgba(layer, color):
    """Recolor a saved RGBA effect, preserving its alpha exactly.

    This simple tint preserves source luminance modulation; it does not create
    glow or synthesize missing motion. It is inappropriate for recoloring a
    flattened composite that contains the background.
    """
    a = np.asarray(layer)
    c = np.asarray(color, dtype=np.float64)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 4:
        raise ValueError("Expected HxWx4 uint8 RGBA")
    if c.shape != (3,) or not np.isfinite(c).all() or np.any((c < 0) | (c > 255)):
        raise ValueError("Color must contain three finite values in [0, 255]")
    luminance = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722]) / 255
    result = a.copy()
    result[..., :3] = np.rint(luminance[..., None] * c).astype(np.uint8)
    return result
