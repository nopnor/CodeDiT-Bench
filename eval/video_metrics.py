"""Standard video quality, identity & temporal metrics (OpenCV/NumPy always-on + optional CLIP & DINOv2).

Always-on (all modes, zero download):
  - Temporal anomaly flags (`is_blank_or_corrupt`, `is_frozen_static`, `has_abrupt_jump`)
  - Flicker L1, motion smoothness, dynamic pixel fraction, spatial autocorr, chroma richness
  - Dense Farneback optical-flow dynamic degree & smoothness
  - Laplacian sharpness

Pretrained semantic/identity metrics (optional, `mode="full"` or `"auto"` when deps are installed):
  - CLIP text-video alignment & adjacent-frame temporal consistency
  - DINOv2 subject consistency, first-frame consistency & multi-turn consistency
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

_CLIP_CACHE: dict[tuple, Any] = {}
_DINO_CACHE: dict[tuple, Any] = {}


def _to_u8(frames: np.ndarray) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _sample_indices(n_frames: int, k: int = 8) -> list[int]:
    if n_frames <= 0:
        return []
    if n_frames <= k:
        return list(range(n_frames))
    return [int(x) for x in np.unique(np.linspace(0, n_frames - 1, k).round().astype(int))]


def eval_temporal_anomalies(frames: np.ndarray, motion_required: bool = True) -> dict[str, Any]:
    """All-frame anti-reward-hacking temporal diagnostics (adapted from zihan's boundary_bench)."""
    n = len(frames)
    if n == 0:
        return {
            "blank_frame_ratio": 1.0,
            "blank_frames": [],
            "max_blank_run": 0,
            "frozen_frame_ratio": 1.0,
            "max_static_run": 0,
            "temporal_flicker_l1": 0.0,
            "motion_smoothness": 0.0,
            "max_jump_ratio": 0.0,
            "worst_transition": 0,
            "dynamic_pixel_fraction": 0.0,
            "spatial_autocorr": 0.0,
            "chroma_richness": 0.0,
            "is_blank_or_corrupt": True,
            "is_frozen_static": True,
            "has_abrupt_jump": False,
        }

    blank: list[int] = []
    diffs: list[float] = []
    changes: list[float] = []
    corr: list[float] = []
    colors: list[float] = []
    prev = None
    run = longest = 0

    for i in range(n):
        frame = _to_u8(frames[i])
        a = frame.astype(np.int16)
        gray = a[::3, ::3].mean(axis=2)
        if gray.std() < 1.5 and int(np.max(np.ptp(a.reshape(-1, 3), axis=0))) < 12:
            blank.append(i)
        colors.append(float(np.ptp(a[::4, ::4], axis=2).mean() / 255.0))
        denom = 2.0 * float(gray.var()) + 1.0
        corr.append(float(1.0 - float(np.mean(np.diff(gray, axis=1) ** 2)) / denom))
        if prev is not None:
            delta = np.abs(a - prev)
            diffs.append(float(delta.mean() / 255.0))
            chg = float(np.mean(np.max(delta, axis=2) > 10))
            changes.append(chg)
            run = run + 1 if chg < 0.0002 else 0
            longest = max(longest, run)
        prev = a

    d = np.array(diffs or [0.0], dtype=np.float64)
    frozen = float(np.mean(np.asarray(changes or [0.0]) < 0.0002))
    flicker = float(np.abs(np.diff(d)).mean()) if len(d) > 1 else 0.0
    jump = float(d.max() / (float(np.median(d)) + 0.001))
    smooth = float(1.0 / (1.0 + flicker / (0.001 + float(d.mean()))))
    max_len = max(1, len(d))

    # Tolerate 1-2 frame edge fade-in/fade-out black frames at start/end of a normal clip,
    # while still flagging sustained black runs (>=3 frames), >=5% blank frames, or any
    # interior blank/corrupt frame.
    max_blank_run = 0
    cur_blank_run = 0
    prev_b = -2
    for idx_b in blank:
        cur_blank_run = (cur_blank_run + 1) if idx_b == prev_b + 1 else 1
        max_blank_run = max(max_blank_run, cur_blank_run)
        prev_b = idx_b
    blank_ratio = len(blank) / n
    interior_blank = any(2 <= i <= n - 3 for i in blank) if n >= 6 else bool(blank)
    is_blank_or_corrupt = bool(blank_ratio >= 0.05 or max_blank_run >= 3 or interior_blank)

    return {
        "blank_frame_ratio": round(blank_ratio, 4),
        "blank_frames": blank[:20],
        "max_blank_run": int(max_blank_run),
        "frozen_frame_ratio": round(frozen, 4),
        "max_static_run": int(longest),
        "temporal_flicker_l1": round(flicker, 5),
        "motion_smoothness": round(smooth, 4),
        "max_jump_ratio": round(jump, 4),
        "worst_transition": int(d.argmax() + 1) if len(diffs) else 0,
        "dynamic_pixel_fraction": round(float(np.mean(changes or [0.0])), 4),
        "spatial_autocorr": round(float(np.mean(corr)), 4),
        "chroma_richness": round(float(np.mean(colors)), 4),
        "is_blank_or_corrupt": is_blank_or_corrupt,
        "is_frozen_static": bool(motion_required and (frozen >= 0.93 or longest >= 0.88 * max_len)),
        "has_abrupt_jump": bool(float(d.max()) > 0.13 and jump > 6.0),
    }


def eval_optical_flow_and_sharpness(frames: np.ndarray, max_pairs: int = 16) -> dict[str, Any]:
    """Compute OpenCV Farneback optical-flow dynamic degree/smoothness and Laplacian sharpness."""
    n, h, w, _ = frames.shape
    if cv2 is None:
        return {"status": "skipped_missing_cv2"}

    # Downscale to max 320px wide for fast deterministic optical flow
    scale = min(1.0, 320.0 / max(1, w))
    tw, th = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    diag = math.hypot(tw, th)

    idxs_sharp = _sample_indices(n, k=min(8, n))
    sharp_vals: list[float] = []
    for fi in idxs_sharp:
        gray_full = cv2.cvtColor(_to_u8(frames[fi]), cv2.COLOR_RGB2GRAY)
        sharp_vals.append(float(cv2.Laplacian(gray_full, cv2.CV_64F).var()))

    if n < 2:
        return {
            "status": "ok",
            "flow_dynamic_degree": 0.0,
            "flow_motion_smoothness": 1.0,
            "laplacian_sharpness": round(float(np.mean(sharp_vals)), 2),
        }

    step = max(1, (n - 1) // max(1, max_pairs))
    pair_starts = list(range(0, n - 1, step))[:max_pairs]
    mags: list[float] = []
    for i in pair_starts:
        g0 = cv2.resize(cv2.cvtColor(_to_u8(frames[i]), cv2.COLOR_RGB2GRAY), (tw, th), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.cvtColor(_to_u8(frames[i + 1]), cv2.COLOR_RGB2GRAY), (tw, th), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mags.append(float(mag.mean() / max(diag, 1e-6)))

    arr_m = np.asarray(mags, dtype=np.float64)
    mean_mag = float(arr_m.mean()) if arr_m.size else 0.0
    if arr_m.size >= 2:
        accel = float(np.abs(np.diff(arr_m)).mean())
        flow_smooth = float(1.0 / (1.0 + accel / (0.002 + mean_mag)))
    else:
        flow_smooth = 1.0

    return {
        "status": "ok",
        "flow_dynamic_degree": round(mean_mag, 5),
        "flow_motion_smoothness": round(flow_smooth, 4),
        "laplacian_sharpness": round(float(np.mean(sharp_vals)), 2),
    }


def _has_clip_deps() -> str | None:
    if importlib.util.find_spec("torch") is None:
        return None
    if importlib.util.find_spec("transformers") is not None:
        return "transformers"
    if importlib.util.find_spec("open_clip") is not None:
        return "open_clip"
    return None


def _has_dino_deps() -> str | None:
    if importlib.util.find_spec("torch") is None:
        return None
    if importlib.util.find_spec("transformers") is not None:
        return "transformers"
    if importlib.util.find_spec("timm") is not None:
        return "timm"
    return None


def _dense_indices(n, fps):
    return _sample_indices(n, min(n, max(16, min(32, round(n / max(fps, 1e-6) * 4)))))


def _prompt_windows(prompt):
    words = prompt.split()
    for start in range(0, len(words), 30):
        yield " ".join(words[start:start + 45])
        if start + 45 >= len(words):
            break


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite vision embedding")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _clip_tensor(output):
    # Transformers 5 returns BaseModelOutputWithPooling, earlier releases a tensor.
    return getattr(output, "pooler_output", output)


def _dino_tokens(hidden, config):
    start = 1 + getattr(config, "num_register_tokens", getattr(config, "num_reg_tokens", 0))
    patches = hidden[:, start:, :]
    side = math.isqrt(patches.shape[1])
    if not side or side ** 2 != patches.shape[1]:
        raise ValueError("DINO patch tokens must form a square grid")
    return hidden[:, 0], patches.reshape(len(hidden), side, side, -1)


class CLIPDINOEncoder:
    """Lazy adapters. Inputs are RGB uint8 batches or word windows. Returns NumPy features."""

    def __init__(self, clip_model=None, dino_model=None, device=None):
        self.clip_backend = _has_clip_deps()
        self.dino_backend = _has_dino_deps()
        self.clip_model = clip_model or os.getenv("BOUNDARY_CLIP_MODEL") or "openai/clip-vit-base-patch32"
        self.dino_model = dino_model or os.getenv("BOUNDARY_DINO_MODEL") or "facebook/dinov2-base"
        if self.clip_backend == "open_clip" and self.clip_model == "openai/clip-vit-base-patch32":
            self.clip_model = "ViT-B-32"
        if self.dino_backend == "timm":
            self.dino_model = {
                "facebook/dinov2-base": "vit_base_patch14_dinov2.lvd142m",
                "facebook/dinov2-small": "vit_small_patch14_dinov2.lvd142m",
            }.get(self.dino_model, self.dino_model)
        self.device = device or os.getenv("BOUNDARY_VISION_DEVICE") or "auto"

    def _device(self):
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _clip(self):
        dev = self._device()
        key = (self.clip_backend, self.clip_model, dev)
        if key not in _CLIP_CACHE:
            if self.clip_backend == "transformers":
                from transformers import CLIPModel, CLIPProcessor
                proc = CLIPProcessor.from_pretrained(self.clip_model)
                model = CLIPModel.from_pretrained(self.clip_model).to(dev)
                tok = proc.tokenizer
            else:
                import open_clip
                model, _, proc = open_clip.create_model_and_transforms(self.clip_model, pretrained="openai", device=dev)
                tok = open_clip.get_tokenizer(self.clip_model)
            _CLIP_CACHE[key] = proc, tok, model.eval()
        return _CLIP_CACHE[key]

    def clip_images(self, frames):
        import torch
        proc, _, model = self._clip()
        images = [Image.fromarray(f) for f in frames]
        with torch.inference_mode():
            if self.clip_backend == "transformers":
                batch = proc(images=images, return_tensors="pt").to(self.device)
                out = model.get_image_features(**batch)
            else:
                out = model.encode_image(torch.stack([proc(im) for im in images]).to(self.device))
            return _clip_tensor(out).float().cpu().numpy()

    def clip_text(self, windows):
        import torch
        _, tok, model = self._clip()
        with torch.inference_mode():
            if self.clip_backend == "transformers":
                limit = model.config.text_config.max_position_embeddings
                tokens = tok(windows, return_tensors="pt", padding=True, truncation=True,
                             max_length=limit, return_overflowing_tokens=True, stride=limit // 4)
                inputs = {k: v.to(self.device) for k, v in tokens.items() if k in ("input_ids", "attention_mask")}
                out = model.get_text_features(**inputs)
            else:
                out = model.encode_text(tok(windows).to(self.device))
            return _clip_tensor(out).float().cpu().numpy()

    def dino_images(self, frames):
        import torch
        dev = self._device()
        key = (self.dino_backend, self.dino_model, dev)
        if key not in _DINO_CACHE:
            if self.dino_backend == "transformers":
                from transformers import AutoImageProcessor, AutoModel
                proc = AutoImageProcessor.from_pretrained(self.dino_model)
                model = AutoModel.from_pretrained(self.dino_model)
            else:
                import timm
                model = timm.create_model(self.dino_model, pretrained=True, num_classes=0)
                cfg = timm.data.resolve_model_data_config(model)
                proc = timm.data.create_transform(**dict(cfg, crop_mode="squash", crop_pct=1.0), is_training=False)
            _DINO_CACHE[key] = proc, model.to(dev).eval()
        proc, model = _DINO_CACHE[key]
        batches = []
        with torch.inference_mode():
            for i in range(0, len(frames), 8):
                images = [Image.fromarray(f) for f in frames[i:i + 8]]
                if self.dino_backend == "transformers":
                    size = (getattr(proc, "crop_size", None) or {}).get("height", 224)
                    inputs = proc(images=images, do_center_crop=False, size={"height": size, "width": size},
                                  return_tensors="pt").to(dev)
                    tokens = model(**inputs).last_hidden_state
                    config = model.config
                else:
                    batch = torch.stack([proc(im) for im in images]).to(dev)
                    tokens = model.forward_features(batch)
                    config = model
                batches.append(tokens.float().cpu().numpy())
        return _dino_tokens(np.concatenate(batches), config)


def _consistency(unit):
    if len(unit) < 2:
        return 1., 1., 1.
    adjacent = np.clip((unit[1:] * unit[:-1]).sum(-1), 0., 1.)
    first = np.clip(unit[1:] @ unit[0], 0., 1.)
    return float(((adjacent + first) / 2).mean()), float(adjacent.mean()), float(adjacent.min())


def _clip_metrics(enc, frames, ids, prompt, prev_frames, prev_ids):
    feats = _unit(enc.clip_images(_to_u8(frames[ids])))
    consistency, adjacent, minimum = _consistency(feats)
    cosine = score = shift = None
    windows = list(_prompt_windows(prompt or ""))
    if windows:
        text = _unit(_unit(enc.clip_text(windows)).reshape(-1, feats.shape[-1]).mean(axis=0))
        cosine = float(np.clip(feats @ text, -1., 1.).mean())
        score = float(np.clip(2.5 * max(cosine, 0.), 0., 1.))
        if prev_ids:
            before = _unit(enc.clip_images(_to_u8(prev_frames[prev_ids])))
            shift = cosine - float(np.clip(before @ text, -1., 1.).mean())
    return dict(clip_text_video_sim=cosine, clip_text_cosine=cosine, clip_text_score=score,
                clip_frame_consistency=consistency, clip_temporal_consistency=consistency,
                clip_adjacent_consistency=adjacent, clip_min_adjacent=minimum, clip_edit_shift=shift)


def _localized_mask(before, after):
    """Exclude only localized RGB differences. Broad changes remain fully scored."""
    before, after = _to_u8(before), _to_u8(after)
    if before.shape != after.shape:
        before = np.asarray(Image.fromarray(before).resize((after.shape[1], after.shape[0]), Image.Resampling.BILINEAR))
    delta = np.abs(after.astype(np.float32) - before).mean(-1) / 255.
    mask = delta > 0.06
    return mask if mask.mean() <= 0.35 else np.zeros_like(mask)


def _protected_similarity(before, after, patches, old_patches, mask):
    if mask is None:
        mask = _localized_mask(before, after)
    keep = Image.fromarray((~np.asarray(mask, dtype=bool)).astype(np.float32))
    protected = np.asarray(keep.resize(patches.shape[:2][::-1], Image.Resampling.BOX)) >= 0.5
    scores = np.clip((patches * old_patches).sum(-1), -1., 1.)
    return float(scores[protected].mean() if protected.any() else scores.mean())


def _dino_metrics(enc, frames, ids, pairs, edit_mask, refs):
    images = _to_u8(frames[ids])
    cls, patches = enc.dino_images(images)
    cls = _unit(cls)
    consistency, adjacent, minimum = _consistency(cls)
    first = np.clip(cls @ cls[0], -1., 1.)
    result = dict(dino_subject_consistency=consistency, dino_adjacent_consistency=adjacent,
                  dino_min_adjacent=minimum, dino_drift_end=float(1. - first[-1]),
                  dino_first_frame_consistency=float(first.mean()), dino_turn_consistency=None,
                  dino_preservation_similarity=None, dino_preservation_min=None,
                  dino_initial_preservation_similarity=None)
    if pairs:
        patches = _unit(patches)
    for field, (sequence, old_ids, slots) in pairs.items():
        before = _to_u8(sequence[old_ids])
        old_patches = _unit(enc.dino_images(before)[1])
        scores = []
        for j, slot in enumerate(slots):
            mask = edit_mask
            if mask is not None and mask.ndim == 3:
                mask = mask[ids[slot]]
            scores.append(_protected_similarity(before[j], images[slot], patches[slot], old_patches[j], mask))
        result[field] = float(np.mean(scores))
        if field == "dino_preservation_similarity":
            result.update(dino_preservation_min=min(scores), dino_turn_consistency=result[field])

    fidelity = {}
    for aid, image in refs.items():
        ref = _unit(enc.dino_images(image[None])[0])[0]
        sims = np.clip(cls @ ref, -1., 1.)
        fidelity[aid] = float(sims[0] if "start" in aid.lower() else sims[-1] if "end" in aid.lower() else sims.max())
    result.update(asset_fidelity_by_id=fidelity,
                  dino_asset_fidelity=float(np.mean(list(fidelity.values()))) if fidelity else None)
    return result


_CLIP_KEYS = ("clip_text_video_sim", "clip_text_cosine", "clip_text_score", "clip_frame_consistency",
              "clip_temporal_consistency", "clip_adjacent_consistency", "clip_min_adjacent", "clip_edit_shift")
_DINO_KEYS = ("dino_subject_consistency", "dino_first_frame_consistency", "dino_adjacent_consistency",
              "dino_min_adjacent", "dino_drift_end", "dino_turn_consistency", "dino_preservation_similarity",
              "dino_preservation_min", "dino_initial_preservation_similarity", "dino_asset_fidelity")


def _run_metric(enc, kind, mode, compute):
    empty = dict.fromkeys(_CLIP_KEYS if kind == "clip" else _DINO_KEYS)
    if kind == "dino":
        empty["asset_fidelity_by_id"] = {}
    if mode == "fast":
        return dict(empty, status="skipped_fast_mode")
    backend = getattr(enc, kind + "_backend", "injected")
    model = getattr(enc, kind + "_model", type(enc).__name__)
    if backend is None:
        if mode == "full":
            raise RuntimeError(f"Missing {kind} backend. Install torch and transformers.")
        return dict(empty, status="skipped_missing_dependency", hint="pip install torch transformers")
    try:
        return dict(compute(), status="ok", backend=backend, model=model)
    except Exception as exc:
        if mode == "full":
            raise RuntimeError(f"{kind} evaluation failed for {model}: {exc}") from exc
        return dict(empty, status="skipped_load_error", error=str(exc)[:240])


def _pairs(ids, prev_frames, turn1_frames):
    pairs = {}
    for field, sequence in (("dino_preservation_similarity", prev_frames),
                            ("dino_initial_preservation_similarity", turn1_frames)):
        if sequence is not None and len(sequence):
            k = min(16, len(ids), len(sequence))
            slots = _sample_indices(len(ids), k)
            # Match relative timestamps even when a dense sample has more than 16 frames.
            old_ids = [round(ids[i] * (len(sequence) - 1) / max(1, ids[-1])) for i in slots]
            pairs[field] = sequence, old_ids, slots
    return pairs


def eval_clip_metrics(frames, prompt="", model_name=None, n_frames=None, device=None, *,
                      fps=16., encoder=None, prev_frames=None):
    """Standalone CLIP API, retaining the optional explicit frame count."""
    enc = encoder or CLIPDINOEncoder(clip_model=model_name, device=device)
    ids = _sample_indices(len(frames), n_frames) if n_frames else _dense_indices(len(frames), fps)
    prev_ids = _dense_indices(len(prev_frames), fps) if prev_frames is not None else []
    return _run_metric(enc, "clip", "auto", lambda: _clip_metrics(enc, frames, ids, prompt, prev_frames, prev_ids))


def eval_dino_metrics(frames, prev_frames=None, model_name=None, n_frames=None, device=None, *,
                      fps=16., encoder=None, edit_mask=None, turn1_frames=None, ref_images=None):
    """Standalone DINO API, retaining the optional explicit frame count."""
    enc = encoder or CLIPDINOEncoder(dino_model=model_name, device=device)
    ids = _sample_indices(len(frames), n_frames) if n_frames else _dense_indices(len(frames), fps)
    pairs = _pairs(ids, prev_frames, turn1_frames)
    refs = {key: _to_u8(value) for key, value in (ref_images or {}).items()}
    mask = np.asarray(edit_mask, dtype=bool) if edit_mask is not None else None
    return _run_metric(enc, "dino", "auto", lambda: _dino_metrics(enc, frames, ids, pairs, mask, refs))


def _digest(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    h.update(array)
    return h.hexdigest()


def _cache_path(root, video_sha256, enc, frames, ids, prompt, prev_frames, prev_ids, pairs, mask, refs):
    # Include the actual pixels too, so different decodes cannot share a result.
    models = [(getattr(enc, k + "_backend", "injected"), getattr(enc, k + "_model", type(enc).__name__))
              for k in ("clip", "dino")]
    signature = [models, video_sha256, _digest(frames), ids, hashlib.sha256(prompt.encode()).hexdigest(),
                 _digest(prev_frames) if prev_ids else None, prev_ids,
                 [(field, _digest(seq) if field == "dino_initial_preservation_similarity" else None, old_ids, slots)
                  for field, (seq, old_ids, slots) in pairs.items()],
                 _digest(mask) if mask is not None else None,
                 [(_digest(img), [0] if "start" in aid.lower() else [ids[-1]] if "end" in aid.lower() else ids)
                  for aid, img in refs.items()]]
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    return Path(root) / "vision_v1" / (key + ".json")


def _write_cache(path, clip, dino):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Store scores in input order, without names, paths, task IDs or judge data.
    payload = [clip, dict(dino, asset_fidelity_by_id=list(dino["asset_fidelity_by_id"].values()))]
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(payload, tmp, allow_nan=False)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _vision_metrics(frames, prompt, prev_frames, turn1_frames, fps, edit_mask, ref_images, enc,
                    mode, cache_dir, video_sha256):
    ids = _dense_indices(len(frames), fps)
    prev_ids = _dense_indices(len(prev_frames), fps) if prev_frames is not None else []
    pairs = _pairs(ids, prev_frames, turn1_frames)
    refs = {key: _to_u8(value) for key, value in (ref_images or {}).items()}
    mask = np.asarray(edit_mask, dtype=bool) if edit_mask is not None else None
    path = None
    if cache_dir is not None and video_sha256:
        path = _cache_path(cache_dir, video_sha256, enc, frames, ids, prompt, prev_frames, prev_ids, pairs, mask, refs)
        if path.is_file():
            try:
                clip, dino = json.loads(path.read_text(encoding="utf-8"))
                dino["asset_fidelity_by_id"] = dict(zip(refs, dino["asset_fidelity_by_id"], strict=True))
                return clip, dino, ids
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Rebuild unreadable entries.
    clip = _run_metric(enc, "clip", mode, lambda: _clip_metrics(enc, frames, ids, prompt, prev_frames, prev_ids))
    dino = _run_metric(enc, "dino", mode, lambda: _dino_metrics(enc, frames, ids, pairs, mask, refs))
    if path and clip["status"] == dino["status"] == "ok":
        _write_cache(path, clip, dino)
    return clip, dino, ids


def eval_video_metrics(
    frames: np.ndarray,
    prompt: str = "",
    prev_frames: np.ndarray | None = None,
    motion_required: bool = True,
    mode: str = "fast",
    device: str | None = None,
    *,
    fps: float = 16.,
    turn1_frames=None, edit_mask=None, ref_images=None,
    cache_dir=None, video_sha256=None, encoder=None, clip_model=None, dino_model=None,
) -> dict[str, Any]:
    """Run all-frame diagnostics and optional blind CLIP + DINOv2 metrics."""
    if mode not in ("auto", "fast", "full"):
        raise ValueError(f"Unknown video metric mode: {mode}")
    temporal = eval_temporal_anomalies(frames, motion_required=motion_required)
    flow_sharp = eval_optical_flow_and_sharpness(frames)
    if mode == "fast":
        clip = _run_metric(None, "clip", mode, None)
        dino = _run_metric(None, "dino", mode, None)
        ids = []
    else:
        enc = encoder or CLIPDINOEncoder(clip_model, dino_model, device)
        clip, dino, ids = _vision_metrics(frames, prompt or "", prev_frames, turn1_frames, fps, edit_mask,
                                          ref_images, enc, mode, cache_dir, video_sha256)
    vision = {k: block[k] for block, keys in ((clip, _CLIP_KEYS), (dino, _DINO_KEYS)) for k in keys}
    vision.update(asset_fidelity_by_id=dino["asset_fidelity_by_id"], sample_indices=ids, temporal_vision_score=None, vision_abrupt_subject_drop=False)
    if clip["status"] == dino["status"] == "ok":
        adjacent = (dino["dino_adjacent_consistency"] + clip["clip_adjacent_consistency"]) / 2
        anchored = (dino["dino_subject_consistency"] + clip["clip_frame_consistency"]) / 2
        vision["temporal_vision_score"] = 0.70 * adjacent + 0.30 * anchored
        vision["vision_abrupt_subject_drop"] = bool(dino["dino_min_adjacent"] < 0.65 and clip["clip_min_adjacent"] < 0.75)
    return dict(mode=mode, temporal=temporal, flow_sharpness=flow_sharp, clip=clip, dino=dino, vision=vision)
