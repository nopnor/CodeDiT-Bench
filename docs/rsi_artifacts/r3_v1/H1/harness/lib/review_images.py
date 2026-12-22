"""Local image-review primitives; callers can save or display returned arrays."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop an image using x0,y0,x1,y1, clipping to image bounds."""
    arr = np.asarray(image)
    if arr.ndim < 2:
        raise ValueError("expected an image array")
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = map(int, box)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("empty crop")
    return arr[y0:y1, x0:x1].copy()


def normalize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m = np.asarray(mask)
    if m.shape != shape:
        raise ValueError(f"mask shape {m.shape} != expected {shape}")
    if m.dtype == bool:
        return m
    return np.asarray(m > 0.5, dtype=bool)


def region_stats(image: np.ndarray, mask: np.ndarray) -> dict:
    arr = np.asarray(image)
    m = normalize_mask(mask, arr.shape[:2])
    values = arr[..., :3][m].astype(np.float32)
    if values.size == 0:
        return {"pixels": 0}
    return {"pixels": int(values.shape[0]),
            "mean_rgb": [float(v) for v in values.mean(axis=0)],
            "min_rgb": [int(v) for v in values.min(axis=0)],
            "max_rgb": [int(v) for v in values.max(axis=0)],
            "mean_luma": float(np.mean(values @ np.array([0.2126, 0.7152, 0.0722])))}


def sample_indices(frame_count: int, fractions=(0.15, 0.50, 0.85)) -> list[int]:
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count <= 0:
        raise ValueError("frame_count must be a positive integer")
    fractions = tuple(fractions)
    if any(not np.isfinite(f) or not 0 <= f <= 1 for f in fractions):
        raise ValueError("fractions must be finite and within [0, 1]")
    return sorted({int(round(f * (frame_count - 1)))
                   for f in fractions})


def native_plate(images, labels, boxes=None, columns=2, gap=8) -> Image.Image:
    """Build labeled RGB crops without resizing, for 1:1 boundary/text review.

    One box per image or None for full images. Returns a Pillow image, which
    callers may save in their workspace. Padding does not scale image pixels.
    """
    images, labels = list(images), list(labels)
    if not images or len(images) != len(labels):
        raise ValueError("need images and one label per image")
    if not isinstance(columns, int) or columns < 1 or not isinstance(gap, int) or gap < 0:
        raise ValueError("columns must be positive and gap nonnegative integers")
    boxes = [None] * len(images) if boxes is None else list(boxes)
    if len(boxes) != len(images):
        raise ValueError("need one box per image")
    tiles = []
    for img, box in zip(images, boxes):
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError("expected uint8 RGB images")
        tiles.append(Image.fromarray(crop(arr, box) if box is not None else arr))
    width = max(t.width for t in tiles)
    height = max(t.height for t in tiles)
    label_height = 24
    columns = min(columns, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    plate = Image.new("RGB", (columns * (width + gap) + gap,
                              rows * (height + label_height + gap) + gap), (16, 20, 24))
    draw = ImageDraw.Draw(plate)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x = gap + (i % columns) * (width + gap)
        y = gap + (i // columns) * (height + label_height + gap)
        draw.text((x, y + 4), str(label), fill=(225, 232, 239))
        plate.paste(tile, (x, y + label_height))
    return plate
