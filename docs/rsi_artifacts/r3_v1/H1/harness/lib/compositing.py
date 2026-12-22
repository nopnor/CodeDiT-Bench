"""Small local compositing helpers for deterministic video layers.

Inputs are uint8 numpy arrays in RGB order unless explicitly labeled RGBA.
No media I/O or network access is
performed here; callers own decoding and encoding.
"""

from __future__ import annotations

import numpy as np


def _rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or not arr.size:
        raise ValueError("expected nonempty uint8 HxWx3 RGB image")
    return arr


def _linear(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0, 1)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.rint(y * 255).clip(0, 255).astype(np.uint8)


def masked_blend(base: np.ndarray, candidate: np.ndarray, mask: np.ndarray,
                 feather: float = 0.0) -> np.ndarray:
    """Blend candidate into base using a scalar mask in [0, 1].

    Blend in linear light. ``feather`` is a box-filter radius in pixels, clipped
    to the original nonzero support. It never changes a pixel where mask=0.
    For a smooth boundary, provide a soft mask with enough authorized support.
    """
    base = _rgb(base)
    candidate = _rgb(candidate)
    a = _linear(base)
    b = _linear(candidate)
    if a.shape != b.shape:
        raise ValueError("base and candidate must have the same shape")
    m = np.asarray(mask, dtype=np.float64)
    if m.shape != a.shape[:2]:
        raise ValueError("mask must match image height and width")
    if not np.isfinite(m).all() or np.any((m < 0) | (m > 1)):
        raise ValueError("mask must be finite and within [0, 1]")
    if not np.isfinite(feather) or feather < 0:
        raise ValueError("feather must be finite and nonnegative")
    support = m > 0
    if feather > 0:
        radius = max(1, int(round(feather)))
        pad = radius
        padded = np.pad(m, ((pad, pad), (pad, pad)), mode="edge")
        integ = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        width = 2 * radius + 1
        m = (integ[width:, width:] - integ[:-width, width:]
             - integ[width:, :-width] + integ[:-width, :-width]) / (width * width)
        m = np.clip(m, 0, 1) * support
    out = a * (1.0 - m[..., None]) + b * m[..., None]
    result = _srgb(out)
    result[~support] = base[~support]
    return result


def protected_diff(before: np.ndarray, after: np.ndarray,
                   protected: np.ndarray, tolerance: float = 0.0) -> dict:
    """Report errors inside a protected boolean mask (8-bit channel units).

    Empty masks raise rather than reporting a misleading perfect comparison.
    ``tolerance`` changes the changed-pixel fraction only, not the error values.
    """
    a = _rgb(before).astype(np.int16)
    b = _rgb(after).astype(np.int16)
    if a.shape != b.shape:
        raise ValueError("images must have identical shapes")
    p = np.asarray(protected)
    if p.shape != a.shape[:2] or p.dtype != bool:
        raise ValueError("protected mask must be boolean and match image shape")
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 255:
        raise ValueError("tolerance must be finite and within [0, 255]")
    delta = np.abs(a - b).max(axis=2)
    vals = delta[p]
    if vals.size == 0:
        raise ValueError("protected mask is empty")
    worst = np.unravel_index(np.argmax(np.where(p, delta, -1)), delta.shape)
    return {"pixels": int(vals.size),
            "tolerance": float(tolerance),
            "changed_fraction": float(np.mean(vals > tolerance)),
            "mean_abs_max_channel": float(np.mean(vals)),
            "worst_abs_channel": int(np.max(vals)),
            "worst_xy": [int(worst[1]), int(worst[0])]}


def alpha_over(background: np.ndarray, foreground_rgba: np.ndarray) -> np.ndarray:
    """Straight-alpha uint8 RGBA over RGB in linear light; return uint8 RGB.

    Unpremultiply premultiplied assets before calling this function.
    """
    bg = _rgb(background)
    fg = np.asarray(foreground_rgba)
    if (fg.ndim != 3 or fg.shape[2] != 4 or fg.shape[:2] != bg.shape[:2]
            or fg.dtype != np.uint8):
        raise ValueError("foreground must be an aligned HxWx4 image")
    return masked_blend(bg, fg[..., :3], fg[..., 3].astype(np.float64) / 255.0)
