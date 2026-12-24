"""Video I/O and contact-sheet helpers using imageio (with OpenCV fallback) + Pillow + NumPy."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import imageio.v2 as imageio
except ImportError:  # pragma: no cover - local fallback when imageio/ffmpeg absent
    imageio = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def load_video(path):
    """Load a video into float32 [N, H, W, 3] in [0, 1] and return (frames, meta).

    Decodes into compact uint8 first and converts in-place into a single pre-allocated
    float32 array to avoid doubling peak RAM via `np.stack` on long 720p videos.
    """
    p = Path(path)
    frames_u8 = []
    if imageio is not None:
        reader = imageio.get_reader(str(p), format="ffmpeg")
        meta_raw = reader.get_meta_data()
        fps = float(meta_raw.get("fps") or 16.0)
        for fr in reader:
            frames_u8.append(np.ascontiguousarray(np.asarray(fr, dtype=np.uint8)[..., :3]))
        reader.close()
    elif cv2 is not None:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video with OpenCV: {p}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
        if fps <= 0:
            fps = 16.0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_u8.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
    else:
        raise ImportError("Neither imageio nor cv2 is available for video loading")

    if not frames_u8:
        raise ValueError(f"Empty video: {p}")
    n = len(frames_u8)
    h, w, _ = frames_u8[0].shape
    arr = np.empty((n, h, w, 3), dtype=np.float32)
    scale = np.float32(1.0 / 255.0)
    for i in range(n):
        np.multiply(frames_u8[i], scale, out=arr[i], casting="unsafe")
        frames_u8[i] = None
    frames_u8.clear()
    meta = {
        "fps": fps,
        "width": int(w),
        "height": int(h),
        "frames": int(n),
        "duration_s": float(n / fps),
    }
    return arr, meta


def save_video(frames, path, fps=16):
    """Save float32 [N, H, W, 3] in [0, 1] (or uint8) to MP4."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    _, h, w, _ = arr.shape
    if h % 2 != 0 or w % 2 != 0:
        arr = arr[:, : h - (h % 2), : w - (w % 2), :]
    _, h, w, _ = arr.shape

    if imageio is not None:
        writer = imageio.get_writer(
            str(p),
            fps=float(fps),
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        for fr in arr:
            writer.append_data(fr)
        writer.close()
    elif cv2 is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(p), fourcc, float(fps), (int(w), int(h)))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV VideoWriter failed to open {p}")
        try:
            for fr in arr:
                writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
    else:
        raise ImportError("Neither imageio nor cv2 is available for video saving")


def save_contact_sheet(frames, path, n_cols=6, thumb_width=320, title=None):
    """Export evenly sampled keyframes as a contact-sheet PNG for visual/VLM inspection."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n, h, w, _ = frames.shape
    idx = np.linspace(0, n - 1, min(n_cols, n), dtype=int)
    thumb_h = max(2, int(round(thumb_width * h / w)))
    pad = 8
    header = 28 if title else 0
    canvas = Image.new("RGB", (len(idx) * (thumb_width + pad) + pad, thumb_h + 2 * pad + header), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 6), title, fill=(235, 235, 240))
    for k, fi in enumerate(idx):
        img = Image.fromarray(np.clip(frames[fi] * 255.0 + 0.5, 0, 255).astype(np.uint8))
        img = img.resize((thumb_width, thumb_h), Image.Resampling.BILINEAR)
        x0 = pad + k * (thumb_width + pad)
        y0 = pad + header
        canvas.paste(img, (x0, y0))
        draw.text((x0 + 4, y0 + 4), f"f={int(fi)}", fill=(255, 230, 90))
    canvas.save(str(p))
    return str(p)
