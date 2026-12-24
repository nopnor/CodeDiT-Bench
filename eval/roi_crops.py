"""ROI detection, 1:1 native-resolution zoom panels, and blind side-by-side comparison plates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROI_COLORS = [
    (56, 189, 248),   # cyan
    (245, 158, 11),   # amber
    (16, 185, 129),   # emerald
]


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_pill_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int] = (15, 20, 28),
    pad_x: int = 5,
    pad_y: int = 2,
) -> None:
    bbox = draw.textbbox(xy, text, font=font)
    rect = [bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y]
    draw.rectangle(rect, fill=bg)
    draw.text(xy, text, fill=fg, font=font)


def _clamp_box(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[int, int, int, int]:
    bw, bh = max(32, min(x1 - x0, w)), max(32, min(y1 - y0, h))
    x0 = max(0, min(w - bw, x0))
    y0 = max(0, min(h - bh, y0))
    return (x0, y0, x0 + bw, y0 + bh)


def _norm_to_px_boxes(
    roi_boxes: dict[str, list[float]] | list[list[float]], w: int, h: int
) -> list[tuple[str, tuple[int, int, int, int]]]:
    items = list(roi_boxes.items()) if isinstance(roi_boxes, dict) else [(f"ROI {i+1}", b) for i, b in enumerate(roi_boxes)]
    out: list[tuple[str, tuple[int, int, int, int]]] = []
    for label, b in items:
        if max(b) <= 1.05:
            box = _clamp_box(int(round(b[0] * w)), int(round(b[1] * h)), int(round(b[2] * w)), int(round(b[3] * h)), w, h)
        else:
            box = _clamp_box(int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])), w, h)
        out.append((str(label), box))
    return out


def detect_roi_boxes(
    frames: np.ndarray,
    n_boxes: int = 2,
    crop_size: int | None = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Detect complementary 1:1 ROI boxes: peak motion energy & peak spatial detail."""
    n, h, w, _ = frames.shape
    side = crop_size or max(144, min(260, int(round(min(h, w) * 0.56))))
    hw = side // 2

    if n >= 2:
        motion = np.zeros((h, w), dtype=np.float32)
        for i in range(1, n):
            motion += np.abs(frames[i] - frames[i - 1]).mean(axis=2)
        motion /= float(n - 1)
    else:
        motion = np.zeros((h, w), dtype=np.float32)

    mid_fr = frames[n // 2]
    mid_lum = 0.299 * mid_fr[..., 0] + 0.587 * mid_fr[..., 1] + 0.114 * mid_fr[..., 2]
    gx = np.abs(np.diff(mid_lum, axis=1, prepend=mid_lum[:, :1]))
    gy = np.abs(np.diff(mid_lum, axis=0, prepend=mid_lum[:1, :]))
    detail = gx + gy

    k = max(15, (side // 2) | 1)
    m_smooth = ndimage.uniform_filter(motion.astype(np.float32), size=k)
    d_smooth = ndimage.uniform_filter(detail.astype(np.float32), size=k)

    margin_y = min(hw, max(8, h // 6))
    margin_x = min(hw, max(8, w // 6))
    valid_m = m_smooth[margin_y : h - margin_y, margin_x : w - margin_x]
    if valid_m.size and float(valid_m.max()) > 1e-4:
        my, mx = np.unravel_index(int(np.argmax(valid_m)), valid_m.shape)
        cy1, cx1 = my + margin_y, mx + margin_x
    else:
        cy1, cx1 = h // 2, w // 2
    box1 = _clamp_box(cx1 - hw, cy1 - hw, cx1 + hw, cy1 + hw, w, h)
    boxes = [("ROI-Motion", box1)]

    if n_boxes >= 2:
        d_masked = d_smooth.copy()
        y0, x0 = max(0, box1[1] - side // 4), max(0, box1[0] - side // 4)
        y1, x1 = min(h, box1[3] + side // 4), min(w, box1[2] + side // 4)
        d_masked[y0:y1, x0:x1] *= 0.15
        valid_d = d_masked[margin_y : h - margin_y, margin_x : w - margin_x]
        if valid_d.size:
            dy, dx = np.unravel_index(int(np.argmax(valid_d)), valid_d.shape)
            cy2, cx2 = dy + margin_y, dx + margin_x
        else:
            cy2, cx2 = h // 2, (3 * w) // 4 if cx1 < w // 2 else w // 4
        box2 = _clamp_box(cx2 - hw, cy2 - hw, cx2 + hw, cy2 + hw, w, h)
        boxes.append(("ROI-Detail", box2))

    return boxes[:n_boxes]


def _u8_pil(frame_f32: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(frame_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8))


def _fit_box_img(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    scale = min(max_w / img.width, max_h / img.height)
    nw, nh = max(2, int(round(img.width * scale))), max(2, int(round(img.height * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def save_roi_zoom_panel(
    frames: np.ndarray,
    out_path: str | Path,
    roi_boxes: dict[str, list[float]] | list[list[float]] | None = None,
    title: str | None = None,
    sample_fracs: tuple[float, ...] = (0.15, 0.50, 0.85),
) -> str:
    """Save crisp 3-keyframe overview + 1:1 native-resolution ROI zoom crops for VLM & human inspection."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n, h, w, _ = frames.shape
    boxes = _norm_to_px_boxes(roi_boxes, w, h) if roi_boxes is not None else detect_roi_boxes(frames, n_boxes=2)

    f_title = _load_font(15)
    f_sub = _load_font(12)
    idxs = [int(round(max(0.0, min(1.0, fr)) * max(0, n - 1))) for fr in sample_fracs]

    pad = 12
    header_h = 38 if title else 12
    ov_w = 344
    ov_h = max(60, int(round(ov_w * h / w)))
    row1_w = len(idxs) * ov_w + (len(idxs) + 1) * pad

    n_rois = len(boxes)
    crop_cols = n_rois * 2
    tile_w = max(220, (row1_w - (crop_cols + 1) * pad) // crop_cols)
    tile_h = 224
    label_strip = 24

    total_w = max(row1_w, crop_cols * tile_w + (crop_cols + 1) * pad)
    total_h = header_h + ov_h + 28 + label_strip + tile_h + 2 * pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 9), title, fill=(241, 245, 249), font=f_title)

    # Row 1: overview keyframes with pill-backed ROI labels
    for k, fi in enumerate(idxs):
        im = _u8_pil(frames[fi]).resize((ov_w, ov_h), Image.Resampling.LANCZOS)
        od = ImageDraw.Draw(im)
        if k == 1:
            sx, sy = ov_w / w, ov_h / h
            for r_i, (rname, (x0, y0, x1, y1)) in enumerate(boxes):
                col = ROI_COLORS[r_i % len(ROI_COLORS)]
                od.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=col, width=2)
                _draw_pill_label(od, (x0 * sx + 4, max(2.0, y0 * sy + 3)), rname, f_sub, col)
        _draw_pill_label(od, (6, 5), f"f={fi}/{n-1} ({fi/max(1,n-1):.0%})", f_sub, (250, 204, 21))
        x = pad + k * (ov_w + pad)
        y = header_h
        canvas.paste(im, (x, y))
        draw.rectangle([x, y, x + ov_w, y + ov_h], outline=(55, 65, 81), width=1)

    # Row 2: dedicated label bar above each 1:1 crop (never overlaps image content)
    sec_y = header_h + ov_h + 10
    draw.text((pad, sec_y), "1:1 Native ROI Crops (Motion & Detail Inspection)", fill=(148, 163, 184), font=f_sub)
    lbl_y = sec_y + 20
    crop_y = lbl_y + label_strip
    crop_frames = [idxs[1], idxs[-1]]

    slot = 0
    for r_i, (rname, (x0, y0, x1, y1)) in enumerate(boxes):
        col = ROI_COLORS[r_i % len(ROI_COLORS)]
        for fi in crop_frames:
            raw_crop = _u8_pil(frames[fi]).crop((x0, y0, x1, y1))
            shown = _fit_box_img(raw_crop, tile_w, tile_h) if (raw_crop.width > tile_w or raw_crop.height > tile_h) else raw_crop
            tx = pad + slot * (tile_w + pad)
            px = tx + (tile_w - shown.width) // 2
            py = crop_y + (tile_h - shown.height) // 2
            draw.rectangle([tx, lbl_y, tx + tile_w, crop_y], fill=(24, 29, 38), outline=col, width=1)
            draw.text((tx + 8, lbl_y + 4), f"{rname} @ f={fi}", fill=col, font=f_sub)
            draw.rectangle([tx, crop_y, tx + tile_w, crop_y + tile_h], fill=(22, 26, 34), outline=col, width=2)
            canvas.paste(shown, (px, py))
            slot += 1

    canvas.save(str(p))
    return str(p)


def save_pairwise_plate(
    frames_a: np.ndarray,
    frames_b: np.ndarray,
    out_path: str | Path,
    label_a: str = "Video A",
    label_b: str = "Video B",
    roi_boxes: dict[str, list[float]] | list[list[float]] | None = None,
    title: str | None = None,
    evidence_lines: list[str] | None = None,
) -> str:
    """Save clean side-by-side comparison plate (A vs B keyframes + 1:1 ROI crops + Track-1 evidence)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(frames_a), len(frames_b))
    ha, wa = frames_a.shape[1], frames_a.shape[2]
    hb, wb = frames_b.shape[1], frames_b.shape[2]

    if roi_boxes is not None:
        boxes_a = _norm_to_px_boxes(roi_boxes, wa, ha)
        boxes_b = _norm_to_px_boxes(roi_boxes, wb, hb)
    else:
        boxes_a = detect_roi_boxes(frames_a[:n], n_boxes=2)
        norm_boxes = {
            name: [x0 / wa, y0 / ha, x1 / wa, y1 / ha]
            for name, (x0, y0, x1, y1) in boxes_a
        }
        boxes_b = _norm_to_px_boxes(norm_boxes, wb, hb)

    f_title = _load_font(16)
    f_head = _load_font(14)
    f_sm = _load_font(12)

    pad = 12
    col_w = 560
    ov_w = (col_w - pad) // 2
    ov_h = max(60, int(round(ov_w * ha / wa)))
    crop_w = (col_w - pad) // 2
    crop_h = 224
    lbl_bar_h = 22

    header_h = 40
    side_hdr_h = 26
    roi_hdr_h = 20
    ev_lines = evidence_lines or []
    ev_h = (len(ev_lines) * 19 + 22) if ev_lines else 0

    total_w = 2 * col_w + 3 * pad
    total_h = header_h + side_hdr_h + ov_h + roi_hdr_h + lbl_bar_h + crop_h + ev_h + 3 * pad

    canvas = Image.new("RGB", (total_w, total_h), (16, 19, 25))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 10), title, fill=(241, 245, 249), font=f_title)

    idxs = [int(round(0.25 * max(0, n - 1))), int(round(0.80 * max(0, n - 1)))]
    sides = [
        (label_a, frames_a, boxes_a, pad, (56, 189, 248)),
        (label_b, frames_b, boxes_b, 2 * pad + col_w, (245, 158, 11)),
    ]

    for slabel, frs, sboxes, x_base, accent in sides:
        draw.text((x_base, header_h), slabel, fill=accent, font=f_head)
        y_ov = header_h + side_hdr_h
        for j, fi in enumerate(idxs):
            fi_clamped = min(fi, len(frs) - 1)
            im = _u8_pil(frs[fi_clamped]).resize((ov_w, ov_h), Image.Resampling.LANCZOS)
            od = ImageDraw.Draw(im)
            if j == 1:
                fh, fw = frs.shape[1], frs.shape[2]
                sx, sy = ov_w / fw, ov_h / fh
                for ri, (_, (x0, y0, x1, y1)) in enumerate(sboxes):
                    rc = ROI_COLORS[ri % len(ROI_COLORS)]
                    od.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=rc, width=2)
            _draw_pill_label(od, (5, 4), f"f={fi_clamped}", f_sm, (250, 204, 21))
            x_im = x_base + j * (ov_w + pad)
            canvas.paste(im, (x_im, y_ov))
            draw.rectangle([x_im, y_ov, x_im + ov_w, y_ov + ov_h], outline=(51, 65, 85), width=1)

        y_rh = y_ov + ov_h + 8
        draw.text((x_base, y_rh), f"1:1 ROI Crops @ f={min(idxs[1], len(frs) - 1)}", fill=(148, 163, 184), font=f_sm)
        y_lb = y_rh + roi_hdr_h
        y_cr = y_lb + lbl_bar_h
        fi_crop = min(idxs[1], len(frs) - 1)
        for ri, (rname, (x0, y0, x1, y1)) in enumerate(sboxes[:2]):
            rc = ROI_COLORS[ri % len(ROI_COLORS)]
            raw_c = _u8_pil(frs[fi_crop]).crop((x0, y0, x1, y1))
            shown = _fit_box_img(raw_c, crop_w, crop_h) if (raw_c.width > crop_w or raw_c.height > crop_h) else raw_c
            cx = x_base + ri * (crop_w + pad)
            draw.rectangle([cx, y_lb, cx + crop_w, y_cr], fill=(24, 29, 38), outline=rc, width=1)
            draw.text((cx + 7, y_lb + 3), rname, fill=rc, font=f_sm)
            draw.rectangle([cx, y_cr, cx + crop_w, y_cr + crop_h], fill=(22, 26, 34), outline=rc, width=2)
            canvas.paste(shown, (cx + (crop_w - shown.width) // 2, y_cr + (crop_h - shown.height) // 2))

    if ev_lines:
        y_ev = header_h + side_hdr_h + ov_h + roi_hdr_h + lbl_bar_h + crop_h + 20
        draw.line([pad, y_ev - 6, total_w - pad, y_ev - 6], fill=(51, 65, 85), width=1)
        for li, line in enumerate(ev_lines):
            draw.text((pad, y_ev + li * 19), line, fill=(203, 213, 225), font=f_sm)

    canvas.save(str(p))
    return str(p)
