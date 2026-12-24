"""Stream a LOCAL video, check format, and export review evidence.

Usage: python lib/media_review.py --video candidate.mp4 --spec review.json --out review

Example specification (replace values with the request, never relax after review):
{
  "size": [640, 360], "fps": "30000/1001", "frames": 90,
  "events": [20, 65],
  "detail_rois": {"label": [10, 10, 180, 70]},
  "motion_rois": {
    "subject": {"box": [200, 80, 480, 330], "active_frames": [0, 89],
                "noise_floor": 2.0}
  }
}

Boxes use final-video xyxy integer coordinates, upper bounds exclusive. Exported
crops preserve native pixels. Motion differences are measured after a small
blur to reduce codec noise. They identify suspicious holds, NOT meaningful
motion: camera movement, opacity flicker and noise can also change pixels.
View crops and check semantic motion/trajectory separately. An intentional hold
belongs outside active_frames. No temporal pass threshold is supplied here.

Requires OpenCV, NumPy and Pillow. No network, subprocesses or tool wrappers.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw


def _box(box, width, height):
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("ROI must contain four integers")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("ROI must be nonempty and inside the frame")
    return x0, y0, x1, y1


def _name(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("ROI names must contain only letters, digits, '_' or '-'")
    return name


def review_video(video, output_dir, spec):
    """Write report.json, overview.png, selected frames and native ROI crops.

    Returns a report. It never declares aesthetic/semantic success. A decode
    failure or frame-count mismatch fails format_ok. Whole-video review reads
    until decode ends and compares the actual count with both spec and header.
    """
    width, height = spec["size"]
    expected_count = spec["frames"]
    rate = float(Fraction(str(spec["fps"])))
    if any(type(v) is not int or v <= 0 for v in (width, height, expected_count)):
        raise ValueError("size and frames must be positive integers")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("fps must be positive")
    details = spec.get("detail_rois", {})
    motion = spec.get("motion_rois", {})
    if set(details) & set(motion):
        raise ValueError("Detail and motion ROI names must be distinct")
    all_boxes = {name: _box(box, width, height) for name, box in details.items()}
    for name, config in motion.items():
        all_boxes[name] = _box(config["box"], width, height)
        active = config.get("active_frames", [0, expected_count - 1])
        if len(active) != 2 or any(type(i) is not int for i in active):
            raise ValueError("active_frames must be two integer frame indices")
        if not 0 <= active[0] <= active[1] < expected_count:
            raise ValueError("active_frames must be inside the expected clip")
        floor = config.get("noise_floor", 2.0)
        if not np.isfinite(floor) or not 0 <= floor <= 255:
            raise ValueError("noise_floor must be in [0, 255]")
    for name in all_boxes:
        _name(name)
    selected = {round(f * (expected_count - 1)) for f in (0, .15, .25, .5, .75, .85, 1)}
    for event in spec.get("events", []):
        if type(event) is not int or not 0 <= event < expected_count:
            raise ValueError("Events must be valid integer frame indices")
        selected.update(i for i in (event - 1, event, event + 1) if 0 <= i < expected_count)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Cannot open local video")
    actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
    header_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    previous, last, count = {}, None, 0
    saved = {}
    stats = {name: {"pairs": [], "fractions": [], "run": 0, "longest": 0}
             for name in motion}
    dimensions_ok = True

    def save_frame(index, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        full = Image.fromarray(rgb)
        full.save(output / f"frame_{index:06d}.png")
        for name, box in all_boxes.items():
            full.crop(box).save(output / f"{name}_{index:06d}_native.png")
        thumb = full.copy()
        thumb.thumbnail((384, 216))
        saved[index] = thumb

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                dimensions_ok = False
            else:
                for name, config in motion.items():
                    x0, y0, x1, y1 = all_boxes[name]
                    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    gray = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
                    lo, hi = config.get("active_frames", [0, expected_count - 1])
                    if name in previous and lo < count <= hi:
                        delta = np.abs(gray - previous[name])
                        floor = config.get("noise_floor", 2.0)
                        mean = float(delta.mean())
                        state = stats[name]
                        state["pairs"].append(mean)
                        state["fractions"].append(float(np.mean(delta > floor)))
                        state["run"] = state["run"] + 1 if mean <= floor else 0
                        state["longest"] = max(state["longest"], state["run"])
                    previous[name] = gray
                if count in selected:
                    save_frame(count, frame)
            last = frame
            count += 1
    finally:
        capture.release()
    if last is not None and last.shape[:2] == (height, width) and count - 1 not in saved:
        save_frame(count - 1, last)
    if saved:
        items = sorted(saved.items())
        columns = min(3, len(items))
        sheet = Image.new("RGB", (columns * 400, ((len(items) + columns - 1) // columns) * 244), "#11151a")
        draw = ImageDraw.Draw(sheet)
        for k, (index, thumb) in enumerate(items):
            x, y = (k % columns) * 400, (k // columns) * 244
            draw.text((x + 8, y + 4), f"frame {index}", fill="white")
            sheet.paste(thumb, (x + 8, y + 24))
        sheet.save(output / "overview.png")
    measured = {}
    for name, state in stats.items():
        pairs = state["pairs"]
        measured[name] = {
            "observed_pairs": len(pairs),
            "mean_difference": float(np.mean(pairs)) if pairs else None,
            "max_difference": float(max(pairs)) if pairs else None,
            "mean_changed_fraction": float(np.mean(state["fractions"])) if pairs else None,
            "longest_low_motion_pairs": state["longest"],
            "longest_low_motion_s": state["longest"] / rate,
            "noise_floor": motion[name].get("noise_floor", 2.0),
            "per_pair_mean_difference": pairs,
        }
    fps_ok = np.isfinite(actual_fps) and abs(actual_fps - rate) <= max(1e-3, rate * 1e-5)
    report = {
        "format_ok": bool(count == expected_count and count > 0 and dimensions_ok and fps_ok
                          and (header_count <= 0 or count == header_count)),
        "decoded_frames": count, "expected_frames": expected_count, "header_frames": header_count,
        "dimensions_ok": dimensions_ok, "actual_fps": actual_fps if np.isfinite(actual_fps) else None,
        "expected_fps": rate, "decoded_duration_s": count / actual_fps if actual_fps > 0 else None,
        "saved_frames": sorted(saved), "motion": measured,
        "semantic_review_required": True,
        "note": "View native crops and neighboring event frames; motion differences alone are not semantic proof."
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    report = review_video(args.video, args.out, spec)
    print(json.dumps({"format_ok": report["format_ok"], "report": str(Path(args.out) / "report.json")}))
    raise SystemExit(0 if report["format_ok"] else 1)


if __name__ == "__main__":
    main()
