"""Multi-turn & local-edit preservation metrics (pure NumPy + SciPy, no cv2/skimage required).

Implements:
- Mask-outside PSNR / SSIM / L1 (FiVE / VPBench protocol)
- Unintended Change Rate (UCR, Vector-Bench analogue): fraction of unmasked pixels with |diff| > delta
- Automatic changed-region bounding box inference when no explicit mask is supplied
"""
import math

import numpy as np
from scipy import ndimage


def psnr(a, b, mask=None):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    if a.ndim == 4:
        sq_sum = 0.0
        count = 0
        c = a.shape[-1]
        for i in range(len(a)):
            d = a[i] - b[i]
            if mask is not None:
                mi = mask[i] if mask.ndim == 3 else mask
                if mi.any():
                    vals = d[mi]
                    sq_sum += float(np.sum(vals * vals, dtype=np.float64))
                    count += int(vals.size)
            else:
                sq_sum += float(np.sum(d * d, dtype=np.float64))
                count += int(d.size)
        mse = (sq_sum / count) if count > 0 else 0.0
    else:
        diff2 = (a - b) ** 2
        if mask is not None:
            m = np.broadcast_to(mask[..., None], diff2.shape)
            vals = diff2[m]
            mse = float(vals.mean()) if vals.size else 0.0
        else:
            mse = float(diff2.mean())
    if mse <= 1e-12:
        return 60.0
    return float(10.0 * math.log10(1.0 / mse))


def ssim_frame(a, b, sigma=1.5):
    """Single-frame RGB SSIM using Gaussian window."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vals = []
    for ch in range(a.shape[-1]):
        x, y = a[..., ch], b[..., ch]
        ux = ndimage.gaussian_filter(x, sigma)
        uy = ndimage.gaussian_filter(y, sigma)
        uxx = ndimage.gaussian_filter(x * x, sigma) - ux * ux
        uyy = ndimage.gaussian_filter(y * y, sigma) - uy * uy
        uxy = ndimage.gaussian_filter(x * y, sigma) - ux * uy
        num = (2 * ux * uy + c1) * (2 * uxy + c2)
        den = (ux * ux + uy * uy + c1) * (uxx + uyy + c2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(vals))


def _framewise_rgb_l1(a, b):
    n, h, w = a.shape[:3]
    out = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        out[i] = np.abs(a[i] - b[i]).mean(axis=-1)
    return out


def infer_edit_mask(prev_frames, curr_frames, q=0.90, dilate_px=12, diff=None):
    """Infer approximate localized edit box/mask from top-(1-q) largest changes."""
    if diff is None:
        diff = _framewise_rgb_l1(curr_frames, prev_frames)  # [N, H, W]
    thr = max(0.06, float(np.quantile(diff, q)))
    raw = diff > thr
    st = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), dtype=bool)
    out = np.zeros_like(raw)
    for f in range(len(raw)):
        if raw[f].any():
            out[f] = ndimage.binary_dilation(raw[f], structure=st)
    return out


def eval_preservation(prev_frames, curr_frames, edit_mask=None, delta=0.05, psnr_min=28.0, ucr_max=0.08):
    """Evaluate preservation outside edited region across two turns.

    prev_frames, curr_frames: [N, H, W, 3] float32 in [0, 1].
    edit_mask: optional bool [N, H, W] where True = allowed to change.
               If None, uses a dilated high-difference mask
               AND also reports full-frame metrics for transparency.
    """
    n = min(len(prev_frames), len(curr_frames))
    a = np.asarray(prev_frames[:n], dtype=np.float32)
    b = np.asarray(curr_frames[:n], dtype=np.float32)
    resized_from = None
    if a.shape[1:] != b.shape[1:]:
        from PIL import Image

        hb, wb = b.shape[1], b.shape[2]
        resized_from = [int(a.shape[1]), int(a.shape[2])]
        a = np.stack(
            [
                np.asarray(
                    Image.fromarray(np.clip(a[i] * 255.0 + 0.5, 0, 255).astype(np.uint8)).resize(
                        (wb, hb), Image.Resampling.BILINEAR
                    ),
                    dtype=np.float32,
                )
                / 255.0
                for i in range(n)
            ],
            axis=0,
        )
    if a.shape != b.shape:
        return {"status": "shape_mismatch", "passed": False}

    full_psnr = psnr(a, b)
    full_ssim = float(np.mean([ssim_frame(a[f], b[f]) for f in range(0, n, max(1, n // 12))]))
    diff_rgb = _framewise_rgb_l1(a, b)
    full_ucr = float((diff_rgb > delta).mean())

    if edit_mask is None:
        edit_mask = infer_edit_mask(a, b, diff=diff_rgb)
        mask_source = "auto_inferred"
    else:
        edit_mask = np.asarray(edit_mask, dtype=bool)
        edit_mask = np.broadcast_to(edit_mask if edit_mask.ndim == 2 else edit_mask[:n], diff_rgb.shape)
        mask_source = "provided"

    keep_mask = ~edit_mask
    if keep_mask.sum() == 0:
        out_psnr, out_ucr = full_psnr, full_ucr
    else:
        out_psnr = psnr(a, b, mask=keep_mask)
        out_ucr = float((diff_rgb[keep_mask] > delta).mean())

    edited_frac = float(edit_mask.mean())
    counts = keep_mask.sum(axis=(1, 2))
    changed = (diff_rgb > delta)
    frame_ucr = np.divide((changed & keep_mask).sum(axis=(1, 2)), counts,
                          out=changed.mean(axis=(1, 2)), where=counts > 0)
    noop = full_ucr < 0.002 and full_psnr > 50.0
    out_dict = {
        "status": "ok",
        "mask_source": mask_source,
        "edited_pixel_fraction": round(edited_frac, 4),
        "full_frame_psnr": round(full_psnr, 2),
        "full_frame_ssim": round(full_ssim, 4),
        "full_frame_ucr": round(full_ucr, 4),
        "outside_mask_psnr": round(out_psnr, 2),
        "outside_mask_ucr": round(out_ucr, 4),
        "noop_suspected": noop,
        "worst_frame_ucr": float(frame_ucr.max()),
        "psnr_min": psnr_min,
        "ucr_max": ucr_max,
        "passed": bool(not noop and out_psnr >= psnr_min and out_ucr <= ucr_max and edited_frac <= 0.45),
    }
    if resized_from is not None:
        out_dict["resized_from"] = resized_from
    return out_dict


def eval_cumulative_drift(
    turn1_frames,
    prev_frames,
    curr_frames,
    edit_mask=None,
    delta=0.05,
    psnr_min=28.0,
    ucr_max=0.08,
):
    """Evaluate BOTH immediate (Turn k-1 -> k) locality AND (Turn 1 -> k) cumulative drift."""
    step_res = eval_preservation(
        prev_frames, curr_frames, edit_mask=edit_mask, delta=delta, psnr_min=psnr_min, ucr_max=ucr_max
    )
    if step_res.get("status") != "ok":
        return step_res
    cum_res = eval_preservation(
        turn1_frames, curr_frames, edit_mask=edit_mask, delta=delta, psnr_min=psnr_min, ucr_max=ucr_max
    )
    if cum_res.get("status") != "ok":
        return cum_res
    cumulative_drift = cum_res["outside_mask_psnr"] < psnr_min or cum_res["outside_mask_ucr"] > ucr_max
    return {
        **step_res,
        "cumulative_psnr": cum_res["outside_mask_psnr"],
        "cumulative_ucr": cum_res["outside_mask_ucr"],
        "cumulative_full_ssim": cum_res["full_frame_ssim"],
        "cumulative_drift": cumulative_drift,
        "passed": bool(step_res["passed"] and not cumulative_drift),
    }
