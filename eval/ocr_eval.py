"""Target-conditioned OCR verification (TextVBench / VTR-Bench style).

Supports `rapidocr_onnxruntime` (fast, default when installed) or `easyocr`.
If no OCR backend is installed, reports `status='skipped_no_ocr_backend'` cleanly.
"""
import importlib.util
import re

import numpy as np

_BACKEND = None
_READER = None


_UNICODE_NORM_TABLE = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "₋": "-", "₊": "+", "−": "-", "–": "-", "—": "-",
    "×": "x", "÷": "/", "·": "*", "•": "*",
})
_GREEK_AND_UNIT_MAP = (
    ("°", " deg "),
    ("θ", "theta"),
    ("δ", "delta"),
    ("Δ", "delta"),
    ("α", "alpha"),
    ("β", "beta"),
    ("γ", "gamma"),
    ("λ", "lambda"),
    ("μ", "mu"),
    ("π", "pi"),
    ("σ", "sigma"),
    ("ω", "omega"),
    ("Ω", "omega"),
    ("φ", "phi"),
    ("ϕ", "phi"),
)


def _norm_text(s):
    txt = str(s).translate(_UNICODE_NORM_TABLE)
    for src, dst in _GREEK_AND_UNIT_MAP:
        if src in txt:
            txt = txt.replace(src, dst)
    txt = re.sub(r"\s+", " ", txt.strip().lower())
    # OCR engines routinely omit spaces around math/delimiter symbols and between value+unit
    txt = re.sub(r"\s*([=|:+\-*/(),])\s*", r"\1", txt)
    txt = re.sub(r"(\d)\s+([a-z]+)\b", r"\1\2", txt)
    return txt


def _match_cer(t_clean, c_norm):
    """Compare normalized target and OCR candidate, tolerating OCR space/underscore omission."""
    c_std = 0.0 if t_clean in c_norm else _cer(t_clean, c_norm)
    if c_std == 0.0:
        return 0.0
    t_ns = re.sub(r"[\s_]+", "", t_clean)
    c_ns = re.sub(r"[\s_]+", "", c_norm)
    if not t_ns or not c_ns:
        return c_std
    if t_ns == c_ns or (len(t_ns) >= 4 and t_ns in c_ns):
        return 0.0
    return min(c_std, _cer(t_ns, c_ns))


def _cer(ref, hyp):
    """Character Error Rate via Levenshtein edit distance."""
    a, b = list(ref), list(hyp)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / max(1, len(a))


def has_ocr_backend():
    return (
        importlib.util.find_spec("rapidocr_onnxruntime") is not None
        or importlib.util.find_spec("easyocr") is not None
    )


def _get_reader():
    global _BACKEND, _READER
    if _READER is None:
        if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _BACKEND = "rapidocr_onnxruntime"
            _READER = RapidOCR()
        elif importlib.util.find_spec("easyocr") is not None:
            import easyocr  # type: ignore

            _BACKEND = "easyocr"
            _READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        else:
            raise ImportError("No OCR backend installed (rapidocr_onnxruntime or easyocr)")
    return _BACKEND, _READER


def _extract_frame_texts(backend, reader, img_u8):
    if backend == "rapidocr_onnxruntime":
        res, _ = reader(img_u8)
        if not res:
            return []
        boxes = []
        for item in res:
            pts, txt = item[0], str(item[1]).strip()
            conf = float(item[2]) if len(item) > 2 else 1.0
            if conf >= 0.40 and txt:
                ys = [p[1] for p in pts]
                xs = [p[0] for p in pts]
                yc = sum(ys) / len(ys)
                xc = sum(xs) / len(xs)
                bh = max(ys) - min(ys)
                boxes.append((yc, xc, bh, txt))
        boxes.sort(key=lambda b: (b[0], b[1]))
        # Group tokens on the same horizontal line into full reading-order lines
        lines = []
        for yc, xc, bh, txt in boxes:
            if lines and abs(yc - lines[-1]["yc"]) <= max(14.0, 0.7 * max(bh, lines[-1]["bh"])):
                lines[-1]["items"].append((xc, txt))
            else:
                lines.append({"yc": yc, "bh": bh, "items": [(xc, txt)]})
        out = []
        for ln in lines:
            ordered = [t for _, t in sorted(ln["items"], key=lambda kv: kv[0])]
            joined_line = " ".join(ordered)
            out.append(joined_line)
            if len(ordered) > 1:
                out.extend(ordered)
        return out
    return [str(t).strip() for (_, t, conf) in reader.readtext(img_u8) if conf >= 0.25 and str(t).strip()]


def eval_text_targets(frames, target_strings, cer_max=0.05, n_sample_frames=8):
    """Check whether each required string appears cleanly in sampled frames."""
    if not has_ocr_backend():
        return {
            "status": "skipped_no_ocr_backend",
            "targets": list(target_strings),
            "passed": None,
        }
    backend, reader = _get_reader()
    n = len(frames)
    idxs = np.unique(np.linspace(0, n - 1, min(n_sample_frames, n), dtype=int))
    recognized_per_frame = []
    for fi in idxs:
        img = np.clip(frames[int(fi)] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        texts = _extract_frame_texts(backend, reader, img)
        recognized_per_frame.append((int(fi), " ".join(texts), texts))

    per_target = {}
    cers = []
    exact_hits = 0

    def _best_sub_match(sub_target):
        t_clean = _norm_text(sub_target)
        best_cer = 1.0
        best_match = ""
        best_frame = -1
        for fi, joined, items in recognized_per_frame:
            for cand in items + [joined]:
                c_norm = _norm_text(cand)
                if not c_norm:
                    continue
                c_val = _match_cer(t_clean, c_norm)
                if c_val < best_cer:
                    best_cer = c_val
                    best_match = cand
                    best_frame = fi
        return best_cer, best_match, best_frame

    for target in target_strings:
        best_cer, best_match, best_frame = _best_sub_match(target)
        if " | " in str(target) and best_cer > cer_max:
            parts = [p.strip() for p in str(target).split("|") if p.strip()]
            if len(parts) >= 2:
                sub_res = [_best_sub_match(p) for p in parts]
                worst_sub = max(r[0] for r in sub_res)
                if worst_sub < best_cer:
                    best_cer = worst_sub
                    best_match = " | ".join(r[1] for r in sub_res)
                    best_frame = sub_res[0][2]
        if best_cer <= cer_max:
            exact_hits += 1
        cers.append(best_cer)
        per_target[target] = {
            "best_cer": round(float(best_cer), 4),
            "best_match": best_match,
            "best_frame": best_frame,
        }

    mean_cer = float(np.mean(cers)) if cers else 0.0
    return {
        "status": "ok",
        "backend": backend,
        "mean_cer": round(mean_cer, 4),
        "target_hit_rate": round(exact_hits / max(1, len(target_strings)), 4),
        "per_target": per_target,
        "passed": bool(mean_cer <= cer_max and exact_hits == len(target_strings)),
    }


def eval_text_order(frames, events, cer_max=0.08, n_sample_frames=12):
    """Verify ordered text milestones (e.g. '00:00', '00:02', ...) appear monotonically in time."""
    if not has_ocr_backend():
        return {
            "status": "skipped_no_ocr_backend",
            "events": list(events),
            "passed": None,
        }
    backend, reader = _get_reader()
    n = len(frames)
    idxs = np.unique(np.linspace(0, n - 1, min(n_sample_frames, n), dtype=int))
    recognized_per_frame = []
    for fi in idxs:
        img = np.clip(frames[int(fi)] * 255.0 + 0.5, 0, 255).astype(np.uint8)
        texts = _extract_frame_texts(backend, reader, img)
        recognized_per_frame.append((int(fi), " ".join(texts), texts))

    per_event = {}
    found_frames = []
    for ev in events:
        ev_clean = _norm_text(ev)
        best_cer = 1.0
        best_match = ""
        first_frame = None
        best_frame = -1
        for fi, joined, items in recognized_per_frame:
            best_in_frame = 1.0
            match_in_frame = ""
            for cand in items + [joined]:
                c_norm = _norm_text(cand)
                if not c_norm:
                    continue
                c_val = _match_cer(ev_clean, c_norm)
                if c_val < best_in_frame:
                    best_in_frame = c_val
                    match_in_frame = cand
            if best_in_frame < best_cer:
                best_cer = best_in_frame
                best_match = match_in_frame
                best_frame = fi
            if first_frame is None and best_in_frame <= cer_max:
                first_frame = fi
        per_event[ev] = {
            "best_cer": round(float(best_cer), 4),
            "best_match": best_match,
            "best_frame": best_frame,
            "first_frame": first_frame,
        }
        if first_frame is not None:
            found_frames.append(first_frame)

    found_rate = len(found_frames) / max(1, len(events))
    if len(found_frames) >= 2:
        mono_pairs = sum(1 for i in range(len(found_frames) - 1) if found_frames[i] <= found_frames[i + 1])
        order_acc = mono_pairs / (len(found_frames) - 1)
    elif len(found_frames) == 1 and len(events) == 1:
        order_acc = 1.0
    else:
        order_acc = 0.0

    passed = bool(found_rate >= 0.8 and order_acc == 1.0)
    return {
        "status": "ok",
        "backend": backend,
        "found_rate": round(float(found_rate), 4),
        "order_acc": round(float(order_acc), 4),
        "per_event": per_event,
        "passed": passed,
    }
