"""Track-1 deterministic Coupled Causality verifier (pure NumPy, $0 API spend).

Measures whether editing a structured low-entropy parameter (lighting direction,
object speed/position, camera angle, color/material) actually propagates a
physically consistent secondary response into the high-entropy region (shadows,
reflections, fluid splashes, ambient spill) while keeping unrelated regions
invariant — catching naive layer-stitching (zero propagation) AND uncoupled
full-frame DiT re-rolls (background hallucination).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _resize_like(src: np.ndarray, ref_shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize [N, H, W, 3] float32 frames in [0, 1] to ref_shape (H, W)."""
    hb, wb = ref_shape
    if src.shape[1] == hb and src.shape[2] == wb:
        return src
    from PIL import Image

    return np.stack(
        [
            np.asarray(
                Image.fromarray(np.clip(src[i] * 255.0 + 0.5, 0, 255).astype(np.uint8)).resize(
                    (wb, hb), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            )
            / 255.0
            for i in range(len(src))
        ],
        axis=0,
    )


def _box_mask(h: int, w: int, box: list[float] | tuple[float, ...]) -> np.ndarray:
    """Convert normalized [x0, y0, x1, y1] in [0, 1] to a boolean [H, W] mask."""
    x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in box]
    ix0, ix1 = int(round(x0 * w)), max(int(round(x1 * w)), int(round(x0 * w)) + 1)
    iy0, iy1 = int(round(y0 * h)), max(int(round(y1 * h)), int(round(y0 * h)) + 1)
    m = np.zeros((h, w), dtype=bool)
    m[min(iy0, h - 1):min(iy1, h), min(ix0, w - 1):min(ix1, w)] = True
    return m


def _luminance(frames: np.ndarray) -> np.ndarray:
    return 0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2]


def eval_coupled_response(
    prev_frames: np.ndarray,
    curr_frames: np.ndarray,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate deterministic causal propagation from Turn k-1 to Turn k.

    Supported `spec["expected_effect"]` modes:
      - `brightness_shift`: mean luminance change in `response_region` matches `expected_sign` (+1/-1)
      - `luminance_gradient_flip`: dark/bright centroid inside `response_region` shifts along `axis`
        (`x` or `y`) with `expected_sign` (+1 right/down, -1 left/up); `polarity="shadow"` tracks
        darkness `(1 - luma)`, `polarity="highlight"` tracks brightness `luma`
      - `motion_energy_increase`: frame-to-frame temporal energy inside `response_region` scales in
        `expected_sign` direction (`+1` increase >= `min_energy_ratio`, `-1` decrease <= `1/min_energy_ratio`)
      - `color_shift`: mean RGB channel (`target_channel`: `r`|`g`|`b`, default `r`) minus other channels
        shifts in `expected_sign` direction by >= `min_response_delta`
      - `regional_change`: generic non-trivial L1 response inside `response_region` >= `min_response_delta`
    """
    n = min(len(prev_frames), len(curr_frames))
    if n == 0:
        return {"status": "empty_video", "passed": False}

    b = np.asarray(curr_frames[:n], dtype=np.float32)
    a = _resize_like(np.asarray(prev_frames[:n], dtype=np.float32), (b.shape[1], b.shape[2]))
    h, w = b.shape[1], b.shape[2]

    resp_box = spec.get("response_region")
    if not resp_box or len(resp_box) != 4:
        return {"status": "invalid_spec_missing_response_region", "passed": False}
    resp_mask = _box_mask(h, w, resp_box)

    inv_box = spec.get("invariant_region")
    edit_box = spec.get("edit_region")
    if inv_box and len(inv_box) == 4:
        inv_mask = _box_mask(h, w, inv_box) & ~resp_mask
    else:
        inv_mask = ~resp_mask
        if edit_box and len(edit_box) == 4:
            inv_mask = inv_mask & ~_box_mask(h, w, edit_box)

    effect = str(spec.get("expected_effect", "regional_change"))
    expected_sign = int(spec.get("expected_sign", 1))
    min_delta = float(spec.get("min_response_delta", 0.04))
    max_inv_ucr = float(spec.get("max_invariant_ucr", 0.08))
    pixel_delta = float(spec.get("pixel_delta", 0.05))
    min_selectivity = float(spec.get("min_selectivity_ratio", 1.5))

    diff_rgb = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        diff_rgb[i] = np.abs(b[i] - a[i]).mean(axis=-1)
    resp_l1 = float(diff_rgb[:, resp_mask].mean()) if resp_mask.any() else 0.0
    inv_l1 = float(diff_rgb[:, inv_mask].mean()) if inv_mask.any() else 0.0
    inv_ucr = float((diff_rgb[:, inv_mask] > pixel_delta).mean()) if inv_mask.any() else 0.0

    luma_a = _luminance(a)
    luma_b = _luminance(b)
    direction_aligned = True
    response_activated = resp_l1 >= min_delta
    effect_metric: float = resp_l1

    if effect == "brightness_shift":
        d_luma = float(luma_b[:, resp_mask].mean() - luma_a[:, resp_mask].mean())
        effect_metric = d_luma
        response_activated = abs(d_luma) >= min_delta
        direction_aligned = (d_luma * expected_sign) >= min_delta
    elif effect == "luminance_gradient_flip":
        axis = str(spec.get("axis", "x")).lower()
        polarity = str(spec.get("polarity", "shadow")).lower()
        # Extract bounding slice of response_region for normalized centroid computation
        ys, xs = np.where(resp_mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub_a = luma_a[:, y0:y1, x0:x1]
        sub_b = luma_b[:, y0:y1, x0:x1]
        wa = (1.0 - sub_a) if polarity == "shadow" else sub_a
        wb = (1.0 - sub_b) if polarity == "shadow" else sub_b
        if axis == "y":
            coords = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32)[None, :, None]
        else:
            coords = np.linspace(0.0, 1.0, x1 - x0, dtype=np.float32)[None, None, :]
        ca = float((wa * coords).sum() / max(float(wa.sum()), 1e-6))
        cb = float((wb * coords).sum() / max(float(wb.sum()), 1e-6))
        shift = cb - ca
        effect_metric = shift
        response_activated = (abs(shift) >= min_delta) or (resp_l1 >= min_delta)
        direction_aligned = (shift * expected_sign) >= min_delta
    elif effect == "motion_energy_increase":
        min_ratio = float(spec.get("min_energy_ratio", 1.25))
        if n < 2:
            return {"status": "too_few_frames_for_motion_energy", "passed": False}
        ea = float(np.mean([np.abs(a[i] - a[i - 1]).mean(axis=-1)[resp_mask].mean() for i in range(1, n)]))
        eb = float(np.mean([np.abs(b[i] - b[i - 1]).mean(axis=-1)[resp_mask].mean() for i in range(1, n)]))
        ratio = eb / max(ea, 1e-4)
        effect_metric = ratio
        if expected_sign >= 0:
            response_activated = (eb - ea) >= min_delta * 0.25 or ratio >= min_ratio
            direction_aligned = ratio >= min_ratio and eb > ea + 1e-4
        else:
            response_activated = (ea - eb) >= min_delta * 0.25 or ratio <= (1.0 / min_ratio)
            direction_aligned = ratio <= (1.0 / min_ratio) and eb < ea - 1e-4
    elif effect == "color_shift":
        ch_map = {"r": 0, "g": 1, "b": 2}
        ch = ch_map.get(str(spec.get("target_channel", "r")).lower(), 0)
        others = [i for i in (0, 1, 2) if i != ch]
        dom_a = a[..., ch] - 0.5 * (a[..., others[0]] + a[..., others[1]])
        dom_b = b[..., ch] - 0.5 * (b[..., others[0]] + b[..., others[1]])
        d_col = float(dom_b[:, resp_mask].mean() - dom_a[:, resp_mask].mean())
        effect_metric = d_col
        response_activated = abs(d_col) >= min_delta
        direction_aligned = (d_col * expected_sign) >= min_delta
    else:
        # regional_change
        effect_metric = resp_l1
        response_activated = resp_l1 >= min_delta
        direction_aligned = response_activated

    selectivity = resp_l1 / max(inv_l1, 1e-4)
    locality_ok = (inv_ucr <= max_inv_ucr) and (selectivity >= min_selectivity)

    decoupled_static = not response_activated
    direction_mismatch = response_activated and not direction_aligned
    locality_drift = not locality_ok

    # Smooth continuous score in [0, 1] for RSI gradient feedback
    act_term = min(1.0, resp_l1 / max(min_delta, 1e-4)) if effect != "motion_energy_increase" else (1.0 if response_activated else 0.0)
    dir_term = 1.0 if direction_aligned else 0.0
    loc_term = max(0.0, min(1.0, 1.0 - max(0.0, inv_ucr - max_inv_ucr * 0.5) / max(max_inv_ucr * 2.0, 1e-4)))
    if selectivity < min_selectivity:
        loc_term *= max(0.0, min(1.0, selectivity / max(min_selectivity, 1e-4)))
    causality_score = round(float(act_term * (0.5 + 0.5 * dir_term) * loc_term), 4)
    if decoupled_static:
        causality_score = min(causality_score, 0.25)
    elif direction_mismatch:
        causality_score = min(causality_score, 0.40)

    passed = bool(response_activated and direction_aligned and locality_ok)
    return {
        "status": "ok",
        "driver": str(spec.get("driver", "param_change")),
        "expected_effect": effect,
        "response_l1": round(resp_l1, 4),
        "invariant_l1": round(inv_l1, 4),
        "invariant_ucr": round(inv_ucr, 4),
        "selectivity_ratio": round(selectivity, 3),
        "effect_metric": round(float(effect_metric), 4),
        "response_activated": bool(response_activated),
        "direction_aligned": bool(direction_aligned),
        "locality_ok": bool(locality_ok),
        "decoupled_static_response": bool(decoupled_static),
        "causal_direction_mismatch": bool(direction_mismatch),
        "causal_locality_drift": bool(locality_drift),
        "causality_track1_score": causality_score,
        "passed": passed,
    }
