#!/usr/bin/env python3
"""Atomic media and video-generation CLI (`dit-tool` / `python -m agent.dit_cli`).

Every invocation is recorded into the controller-side ledger ($C2V_LEDGER_PATH).
During benchmark agent sessions (C2V_AGENT_SESSION=1), cost/timing side-channels are
stripped from stdout and the `ledger` subcommand is disabled.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from agent.cost_ledger import (
    DEFAULT_NUM_GPUS,
    DIT_TOOLS,
    LedgerEntry,
    append_entry,
    compute_dit_cost_with_basis,
    read_entries,
    summarize_ledger,
)
from agent.dit_client import (
    DEFAULT_H3_FL2VA_URL,
    DEFAULT_H3_REF2VA_URL,
    DEFAULT_INPAINT_URL,
    MiniMaxH3Client,
    VideoInpaintClient,
    path_or_url_to_uri,
)


def is_agent_session() -> bool:
    return os.environ.get("C2V_AGENT_SESSION", "").strip() == "1"


def get_ledger_path() -> Path | None:
    raw = os.environ.get("C2V_LEDGER_PATH")
    return Path(raw).expanduser().resolve() if raw else None


def get_ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _atomic_tmp_path(target: Path) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=target.suffix or ".tmp", dir=str(target.parent))
    os.close(fd)
    return Path(tmp_name)


def check_policy(tool_name: str) -> None:
    allowed_raw = os.environ.get("C2V_ALLOWED_TOOLS", "all").strip().lower()
    reason_internal: str | None = None
    reason_public: str | None = None

    if tool_name in DIT_TOOLS:
        if allowed_raw in ("none", ""):
            reason_internal = f"Tool '{tool_name}' is disabled (C2V_ALLOWED_TOOLS=none)."
            reason_public = f"Tool '{tool_name}' is disabled in this session."
        elif allowed_raw != "all":
            allowed = {x.strip() for x in allowed_raw.split(",") if x.strip()}
            if tool_name not in allowed:
                reason_internal = f"Tool '{tool_name}' is not in C2V_ALLOWED_TOOLS={sorted(allowed)}."
                reason_public = f"Tool '{tool_name}' is not enabled in this session."

        if reason_internal is None:
            ledger_path = get_ledger_path()
            if ledger_path and ledger_path.is_file():
                entries = read_entries(ledger_path)
                dit_entries = [e for e in entries if e.get("tool") in DIT_TOOLS and e.get("status") != "blocked"]
                max_calls = int(os.environ.get("C2V_MAX_DIT_CALLS", "0") or "0")
                if max_calls > 0 and len(dit_entries) >= max_calls:
                    reason_internal = f"DiT call limit reached: {len(dit_entries)} >= {max_calls}."
                    reason_public = "Tool call limit reached for this session."
                else:
                    max_usd = float(os.environ.get("C2V_MAX_DIT_USD", "0") or "0")
                    spent_usd = sum(float(e.get("estimated_usd") or 0.0) for e in dit_entries)
                    if max_usd > 0 and spent_usd >= max_usd:
                        reason_internal = f"DiT compute cap reached: ${spent_usd:.3f} >= ${max_usd:.3f}."
                        reason_public = "Tool execution limit reached for this session."

    if reason_internal is not None:
        entry = LedgerEntry(tool=tool_name, status="blocked", wall_time_s=0.0, error=reason_internal)
        append_entry(get_ledger_path(), entry)
        public_err = reason_public if is_agent_session() else reason_internal
        print(json.dumps({"tool": tool_name, "status": "blocked", "error": public_err}, ensure_ascii=False, indent=2))
        sys.exit(1)


_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+(?:\[[^\]]+\])?(?:\([^)]+\))?:\s*Video:\s*([^,\s]+)(.*)")
_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+(?:\[[^\]]+\])?(?:\([^)]+\))?:\s*Audio:\s*([^,\s]+)(.*)")
_HZ_RE = re.compile(r"(\d+)\s*Hz")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*fps")


def probe_video_cv2(path: str) -> dict:
    """Strict stream metadata + frame-decode probe using pinned ffmpeg + OpenCV."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")

    ff = get_ffmpeg()
    proc = subprocess.run([ff, "-hide_banner", "-i", str(p)], capture_output=True, text=True)
    stderr = proc.stderr or ""

    container_dur: float | None = None
    m_dur = _DUR_RE.search(stderr)
    if m_dur:
        hh, mm, ss = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
        container_dur = round(hh * 3600 + mm * 60 + ss, 3)

    video_codec: str | None = None
    pix_fmt: str | None = None
    stream_fps: float | None = None
    m_v = _VIDEO_STREAM_RE.search(stderr)
    if m_v:
        video_codec = m_v.group(1).strip().lower()
        rest = m_v.group(2)
        parts = [seg.strip() for seg in rest.split(",")]
        for seg in parts:
            tok = seg.split("(")[0].strip().lower()
            if tok in {
                "yuv420p", "yuv422p", "yuv444p", "yuvj420p", "yuv420p10le",
                "rgb24", "rgba", "bgr24", "bgra", "nv12", "gbrp", "yuva420p",
            }:
                pix_fmt = tok
                break
        m_fps = _FPS_RE.search(rest)
        if m_fps:
            stream_fps = float(m_fps.group(1))

    has_audio = False
    audio_codec: str | None = None
    audio_sample_rate_hz: int | None = None
    audio_channels: str | None = None
    m_a = _AUDIO_STREAM_RE.search(stderr)
    if m_a:
        has_audio = True
        audio_codec = m_a.group(1).strip().lower()
        a_rest = m_a.group(2)
        m_hz = _HZ_RE.search(a_rest)
        if m_hz:
            audio_sample_rate_hz = int(m_hz.group(1))
        for ch_tok in ("mono", "stereo", "5.1", "7.1"):
            if ch_tok in a_rest.lower():
                audio_channels = ch_tok
                break

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {p}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    ok_first, f0 = cap.read()
    decode_ok = bool(ok_first and f0 is not None and f0.size > 0)
    if decode_ok and frames > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frames // 2)
        ok_mid, fm = cap.read()
        decode_ok = bool(ok_mid and fm is not None and fm.size > 0)
    cap.release()

    fps = stream_fps if (stream_fps and stream_fps > 0) else cv_fps
    est_dur = round(frames / fps, 3) if (fps > 0 and frames > 0) else 0.0
    duration_s = container_dur if (container_dur is not None and container_dur > 0) else est_dur

    return {
        "path": str(p),
        "size_bytes": p.stat().st_size,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frames,
        "duration_s": duration_s,
        "video_codec": video_codec,
        "pix_fmt": pix_fmt,
        "has_audio": has_audio,
        "audio_codec": audio_codec,
        "audio_sample_rate_hz": audio_sample_rate_hz,
        "audio_channels": audio_channels,
        "decode_ok": decode_ok,
    }


def _probe_frames_safe(path: str, fallback_duration_s: float | None = None) -> int | None:
    try:
        info = probe_video_cv2(path)
        if info.get("frame_count", 0) > 0:
            return int(info["frame_count"])
    except Exception:
        pass
    if fallback_duration_s and fallback_duration_s > 0:
        return max(1, int(round(float(fallback_duration_s) * 24.0)))
    return None


def _record_and_print(entry: LedgerEntry, extra: dict | None = None) -> None:
    append_entry(get_ledger_path(), entry)
    if is_agent_session():
        out: dict = {
            "tool": entry.tool,
            "status": entry.status,
            "output_path": entry.output_path,
            "resolution": entry.resolution,
            "video_duration_s": entry.video_duration_s,
        }
    else:
        out = {
            "tool": entry.tool,
            "status": entry.status,
            "output_path": entry.output_path,
            "wall_time_s": entry.wall_time_s,
            "inference_time_s": entry.inference_time_s,
            "gpu_seconds": entry.gpu_seconds,
            "estimated_usd": entry.estimated_usd,
            "cost_basis": entry.cost_basis,
            "resolution": entry.resolution,
            "video_duration_s": entry.video_duration_s,
            "frames_generated": entry.frames_generated,
        }
    if entry.job_id:
        out["job_id"] = entry.job_id
    if entry.error:
        out["error"] = entry.error
    if extra:
        out.update(extra)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_health(args: argparse.Namespace) -> None:
    endpoints: dict = {}
    blind = is_agent_session()
    for name, url in [
        ("fl2va", args.fl2va_url),
        ("ref2va", args.ref2va_url),
        ("inpaint", args.inpaint_url),
    ]:
        if not url:
            continue
        try:
            res = MiniMaxH3Client(url).health()
            item: dict = {"status": "ok"}
            if not blind:
                item["url"] = url
                item["detail"] = res
            endpoints[name] = item
        except Exception as exc:
            item = {"status": "error"}
            if not blind:
                item["url"] = url
                item["error"] = str(exc)
            endpoints[name] = item
    report: dict = {"endpoints": endpoints}
    if not blind:
        report["allowed_tools"] = os.environ.get("C2V_ALLOWED_TOOLS", "all")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _on_job_submitted(tool: str, params: dict, inputs: list[str] | None = None):
    def _cb(job_id: str) -> None:
        append_entry(
            get_ledger_path(),
            LedgerEntry(
                tool=tool,
                status="submitted",
                wall_time_s=0.0,
                input_paths=list(inputs or []),
                params=params,
                job_id=job_id,
            ),
        )
    return _cb


def cmd_t2v(args: argparse.Namespace) -> None:
    t0 = time.time()
    check_policy("t2v")
    if not args.fl2va_url:
        _record_and_print(
            LedgerEntry(
                tool="t2v",
                status="error",
                wall_time_s=0.0,
                error="FL2VA endpoint is not configured (set C2V_H3_FL2VA_URL or pass --fl2va-url).",
            )
        )
        sys.exit(1)
    params = {"duration": args.duration, "short_edge": args.short_edge, "aspect_ratio": args.aspect_ratio, "seed": args.seed}
    try:
        client = MiniMaxH3Client(args.fl2va_url)
        res = client.generate(
            task="t2va",
            prompt=args.prompt,
            output_path=args.output,
            conditions=[],
            duration_seconds=args.duration,
            short_edge=args.short_edge,
            aspect_ratio=args.aspect_ratio,
            seed=args.seed,
            num_inference_steps=args.steps,
            on_submitted=_on_job_submitted("t2v", params),
        )
        gpu_s, usd, basis = compute_dit_cost_with_basis(res.inference_time_s, res.wall_time_s, DEFAULT_NUM_GPUS)
        frames_gen = _probe_frames_safe(res.output_path, res.duration_s)
        _record_and_print(
            LedgerEntry(
                tool="t2v",
                status="ok",
                wall_time_s=res.wall_time_s,
                inference_time_s=res.inference_time_s,
                num_gpus=DEFAULT_NUM_GPUS,
                gpu_seconds=gpu_s,
                estimated_usd=usd,
                cost_basis=basis,
                peak_memory_mb=res.peak_memory_mb,
                video_duration_s=res.duration_s,
                frames_generated=frames_gen,
                resolution=res.resolution,
                output_path=res.output_path,
                params=params,
                job_id=res.job_id,
            )
        )
    except KeyboardInterrupt:
        _record_and_print(LedgerEntry(tool="t2v", status="interrupted", wall_time_s=round(time.time() - t0, 3), params=params, error="KeyboardInterrupt"))
        sys.exit(130)
    except Exception as exc:
        _record_and_print(LedgerEntry(tool="t2v", status="error", wall_time_s=round(time.time() - t0, 3), error=str(exc)))
        sys.exit(1)


def cmd_i2v_or_fl2v(args: argparse.Namespace, mode: str) -> None:
    t0 = time.time()
    check_policy(mode)
    if not args.fl2va_url:
        _record_and_print(
            LedgerEntry(
                tool=mode,
                status="error",
                wall_time_s=0.0,
                error="FL2VA endpoint is not configured (set C2V_H3_FL2VA_URL or pass --fl2va-url).",
            )
        )
        sys.exit(1)
    inputs: list[str] = []
    conditions: list[dict] = []
    try:
        first_path = args.image if mode == "i2v" else args.first_frame
        if first_path:
            inputs.append(str(Path(first_path).expanduser().resolve()))
            conditions.append({
                "type": "image",
                "uri": path_or_url_to_uri(first_path),
                "role": "keyframe",
                "frame_index": 0,
            })
        last_path = getattr(args, "last_frame", None)
        if last_path:
            inputs.append(str(Path(last_path).expanduser().resolve()))
            conditions.append({
                "type": "image",
                "uri": path_or_url_to_uri(last_path),
                "role": "keyframe",
                "frame_index": -1,
            })
        if not conditions:
            raise ValueError("At least one keyframe image must be provided.")

        params = {"duration": args.duration, "short_edge": args.short_edge, "aspect_ratio": args.aspect_ratio, "seed": args.seed}
        client = MiniMaxH3Client(args.fl2va_url)
        res = client.generate(
            task="fl2va",
            prompt=args.prompt,
            output_path=args.output,
            conditions=conditions,
            duration_seconds=args.duration,
            short_edge=args.short_edge,
            aspect_ratio=args.aspect_ratio,
            seed=args.seed,
            num_inference_steps=args.steps,
            on_submitted=_on_job_submitted(mode, params, inputs),
        )
        gpu_s, usd, basis = compute_dit_cost_with_basis(res.inference_time_s, res.wall_time_s, DEFAULT_NUM_GPUS)
        frames_gen = _probe_frames_safe(res.output_path, res.duration_s)
        _record_and_print(
            LedgerEntry(
                tool=mode,
                status="ok",
                wall_time_s=res.wall_time_s,
                inference_time_s=res.inference_time_s,
                num_gpus=DEFAULT_NUM_GPUS,
                gpu_seconds=gpu_s,
                estimated_usd=usd,
                cost_basis=basis,
                peak_memory_mb=res.peak_memory_mb,
                video_duration_s=res.duration_s,
                frames_generated=frames_gen,
                resolution=res.resolution,
                output_path=res.output_path,
                input_paths=inputs,
                params=params,
                job_id=res.job_id,
            )
        )
    except KeyboardInterrupt:
        _record_and_print(LedgerEntry(tool=mode, status="interrupted", wall_time_s=round(time.time() - t0, 3), input_paths=inputs, error="KeyboardInterrupt"))
        sys.exit(130)
    except Exception as exc:
        _record_and_print(
            LedgerEntry(tool=mode, status="error", wall_time_s=round(time.time() - t0, 3), input_paths=inputs, error=str(exc))
        )
        sys.exit(1)


def cmd_ref2v(args: argparse.Namespace) -> None:
    t0 = time.time()
    check_policy("ref2v")
    if not args.ref2va_url:
        err = "Ref2VA endpoint is not configured (set C2V_H3_REF2VA_URL or pass --ref2va-url)."
        _record_and_print(LedgerEntry(tool="ref2v", status="error", wall_time_s=0.0, error=err))
        sys.exit(1)

    inputs: list[str] = []
    conditions: list[dict] = []
    try:
        for vp in args.ref_video or []:
            inputs.append(str(Path(vp).expanduser().resolve()))
            conditions.append({"type": "video", "uri": path_or_url_to_uri(vp), "role": "reference"})
        for ip in args.ref_image or []:
            inputs.append(str(Path(ip).expanduser().resolve()))
            conditions.append({"type": "image", "uri": path_or_url_to_uri(ip), "role": "reference"})
        for ap in args.ref_audio or []:
            inputs.append(str(Path(ap).expanduser().resolve()))
            conditions.append({"type": "audio", "uri": path_or_url_to_uri(ap), "role": "reference"})

        params = {"duration": args.duration, "short_edge": args.short_edge, "aspect_ratio": args.aspect_ratio, "seed": args.seed}
        client = MiniMaxH3Client(args.ref2va_url)
        res = client.generate(
            task="ref2va",
            prompt=args.prompt,
            output_path=args.output,
            conditions=conditions,
            duration_seconds=args.duration,
            short_edge=args.short_edge,
            aspect_ratio=args.aspect_ratio,
            seed=args.seed,
            num_inference_steps=args.steps,
            on_submitted=_on_job_submitted("ref2v", params, inputs),
        )
        gpu_s, usd, basis = compute_dit_cost_with_basis(res.inference_time_s, res.wall_time_s, DEFAULT_NUM_GPUS)
        frames_gen = _probe_frames_safe(res.output_path, res.duration_s)
        _record_and_print(
            LedgerEntry(
                tool="ref2v",
                status="ok",
                wall_time_s=res.wall_time_s,
                inference_time_s=res.inference_time_s,
                num_gpus=DEFAULT_NUM_GPUS,
                gpu_seconds=gpu_s,
                estimated_usd=usd,
                cost_basis=basis,
                peak_memory_mb=res.peak_memory_mb,
                video_duration_s=res.duration_s,
                frames_generated=frames_gen,
                resolution=res.resolution,
                output_path=res.output_path,
                input_paths=inputs,
                params=params,
                job_id=res.job_id,
            )
        )
    except KeyboardInterrupt:
        _record_and_print(LedgerEntry(tool="ref2v", status="interrupted", wall_time_s=round(time.time() - t0, 3), input_paths=inputs, error="KeyboardInterrupt"))
        sys.exit(130)
    except Exception as exc:
        _record_and_print(
            LedgerEntry(tool="ref2v", status="error", wall_time_s=round(time.time() - t0, 3), input_paths=inputs, error=str(exc))
        )
        sys.exit(1)


def cmd_inpaint(args: argparse.Namespace) -> None:
    t0 = time.time()
    check_policy("inpaint")
    if not args.inpaint_url:
        err = "Video inpainting endpoint is not configured (set C2V_INPAINT_URL or pass --inpaint-url)."
        _record_and_print(LedgerEntry(tool="inpaint", status="error", wall_time_s=0.0, error=err))
        sys.exit(1)

    inputs = [str(Path(args.video).expanduser().resolve()), str(Path(args.mask).expanduser().resolve())]
    try:
        client = VideoInpaintClient(args.inpaint_url)
        res = client.inpaint(
            video_path=args.video,
            mask_path=args.mask,
            prompt=args.prompt,
            output_path=args.output,
            reference_images=args.ref_image or [],
            seed=args.seed,
            num_inference_steps=args.steps,
        )
        gpu_s, usd, basis = compute_dit_cost_with_basis(res.inference_time_s, res.wall_time_s, DEFAULT_NUM_GPUS)
        frames_gen = _probe_frames_safe(res.output_path, res.duration_s)
        _record_and_print(
            LedgerEntry(
                tool="inpaint",
                status="ok",
                wall_time_s=res.wall_time_s,
                inference_time_s=res.inference_time_s,
                num_gpus=DEFAULT_NUM_GPUS,
                gpu_seconds=gpu_s,
                estimated_usd=usd,
                cost_basis=basis,
                peak_memory_mb=res.peak_memory_mb,
                video_duration_s=res.duration_s,
                frames_generated=frames_gen,
                resolution=res.resolution,
                output_path=res.output_path,
                input_paths=inputs,
                params={"seed": args.seed, "steps": args.steps},
                job_id=res.job_id,
            )
        )
    except Exception as exc:
        _record_and_print(
            LedgerEntry(tool="inpaint", status="error", wall_time_s=round(time.time() - t0, 3), input_paths=inputs, error=str(exc))
        )
        sys.exit(1)


def cmd_concat(args: argparse.Namespace) -> None:
    """Normalize resolution, fps, pixel format, and audio tracks before concatenating clips."""
    t0 = time.monotonic()
    ff = get_ffmpeg()
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = _atomic_tmp_path(out)

    infos = [probe_video_cv2(p) for p in args.inputs]
    any_audio = any(i["has_audio"] for i in infos)
    w, h, fps = args.width, args.height, args.fps
    fit = getattr(args, "fit", "contain")

    cmd = [ff, "-y"]
    filter_parts: list[str] = []
    concat_inputs: list[str] = []

    for idx, info in enumerate(infos):
        cmd.extend(["-i", info["path"]])
        if fit == "cover":
            scale_expr = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        elif fit == "stretch":
            scale_expr = f"scale={w}:{h}"
        else:
            scale_expr = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black"
        v_chain = f"[{idx}:v]{scale_expr},fps={fps},format=yuv420p,setsar=1,setpts=PTS-STARTPTS[v{idx}]"
        filter_parts.append(v_chain)
        if any_audio:
            if info["has_audio"]:
                filter_parts.append(
                    f"[{idx}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{idx}]"
                )
            else:
                dur = max(info["duration_s"], 0.1)
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[a{idx}]"
                )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n = len(infos)
    if any_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
        maps = ["-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")
        maps = ["-map", "[vout]"]

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        *maps,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart",
        str(tmp_out),
    ])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        _record_and_print(
            LedgerEntry(
                tool="concat",
                status="error",
                wall_time_s=round(time.monotonic() - t0, 3),
                input_paths=[i["path"] for i in infos],
                error=proc.stderr[-1000:],
            )
        )
        sys.exit(1)

    os.replace(tmp_out, out)
    final_info = probe_video_cv2(str(out))
    _record_and_print(
        LedgerEntry(
            tool="concat",
            status="ok",
            wall_time_s=round(time.monotonic() - t0, 3),
            video_duration_s=final_info["duration_s"],
            resolution=f"{final_info['width']}x{final_info['height']}",
            output_path=str(out),
            input_paths=[i["path"] for i in infos],
            params={"width": w, "height": h, "fps": fps, "fit": fit, "num_clips": n, "has_audio": final_info["has_audio"]},
        )
    )


def cmd_overlay(args: argparse.Namespace) -> None:
    """Composite a video or image overlay onto a base video while preserving base audio."""
    t0 = time.monotonic()
    ff = get_ffmpeg()
    base = Path(args.base).expanduser().resolve()
    ov = Path(args.overlay).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = _atomic_tmp_path(out)

    base_info = probe_video_cv2(str(base))
    ov_filters = ["format=rgba"]
    if args.scale:
        ov_filters.append(f"scale={args.scale}")
    if args.colorkey:
        ov_filters.append(f"colorkey={args.colorkey}:{args.similarity}:{args.blend}")
    if args.opacity < 1.0:
        ov_filters.append(f"colorchannelmixer=aa={args.opacity:.3f}")

    enable_expr = ""
    if args.start is not None or args.end is not None:
        s = args.start if args.start is not None else 0.0
        e = args.end if args.end is not None else base_info["duration_s"]
        enable_expr = f":enable='between(t,{s:.3f},{e:.3f})'"

    filter_complex = (
        f"[1:v]{','.join(ov_filters)}[ov];"
        f"[0:v][ov]overlay=x={args.x}:y={args.y}:shortest=1{enable_expr},format=yuv420p[vout]"
    )
    is_still_overlay = ov.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    ov_input_flags = ["-loop", "1", "-i", str(ov)] if is_still_overlay else ["-i", str(ov)]
    cmd = [
        ff, "-y",
        "-i", str(base),
        *ov_input_flags,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
    ]
    if base_info["has_audio"]:
        cmd.extend(["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"])
    cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart", str(tmp_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        _record_and_print(
            LedgerEntry(
                tool="overlay",
                status="error",
                wall_time_s=round(time.monotonic() - t0, 3),
                input_paths=[str(base), str(ov)],
                error=proc.stderr[-1000:],
            )
        )
        sys.exit(1)

    os.replace(tmp_out, out)
    final_info = probe_video_cv2(str(out))
    _record_and_print(
        LedgerEntry(
            tool="overlay",
            status="ok",
            wall_time_s=round(time.monotonic() - t0, 3),
            video_duration_s=final_info["duration_s"],
            resolution=f"{final_info['width']}x{final_info['height']}",
            output_path=str(out),
            input_paths=[str(base), str(ov)],
            params={"x": args.x, "y": args.y, "colorkey": args.colorkey, "opacity": args.opacity, "has_audio": final_info["has_audio"]},
        )
    )


def cmd_audio(args: argparse.Namespace) -> None:
    """Neutral audio utility: extract audio, mux/replace audio onto video, or mix audio into video."""
    t0 = time.monotonic()
    ff = get_ffmpeg()
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = _atomic_tmp_path(out)
    inputs: list[str] = []

    if args.mode == "extract":
        if not args.input:
            raise ValueError("--input is required for --mode extract")
        src = Path(args.input).expanduser().resolve()
        inputs.append(str(src))
        if out.suffix.lower() == ".wav":
            a_codec = ["-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2"]
        else:
            a_codec = ["-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2"]
        cmd = [ff, "-y", "-i", str(src), "-vn", *a_codec, str(tmp_out)]
    elif args.mode == "mux":
        if not args.video or not args.audio:
            raise ValueError("--video and --audio are required for --mode mux")
        vid = Path(args.video).expanduser().resolve()
        aud = Path(args.audio).expanduser().resolve()
        inputs.extend([str(vid), str(aud)])
        cmd = [
            ff, "-y",
            "-i", str(vid),
            "-i", str(aud),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            str(tmp_out),
        ]
    elif args.mode == "mix":
        if not args.video or not args.audio:
            raise ValueError("--video and --audio are required for --mode mix")
        vid = Path(args.video).expanduser().resolve()
        aud = Path(args.audio).expanduser().resolve()
        inputs.extend([str(vid), str(aud)])
        v_info = probe_video_cv2(str(vid))
        if not v_info["has_audio"]:
            cmd = [
                ff, "-y",
                "-i", str(vid),
                "-i", str(aud),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-filter:a", f"volume={args.audio_volume:.3f}",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(tmp_out),
            ]
        else:
            fc = (
                f"[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[a0];"
                f"[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,volume={args.audio_volume:.3f}[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            cmd = [
                ff, "-y",
                "-i", str(vid),
                "-i", str(aud),
                "-filter_complex", fc,
                "-map", "0:v:0",
                "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(tmp_out),
            ]
    else:
        raise ValueError(f"Unsupported audio mode: {args.mode}")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        _record_and_print(
            LedgerEntry(
                tool="audio",
                status="error",
                wall_time_s=round(time.monotonic() - t0, 3),
                input_paths=inputs,
                error=proc.stderr[-1000:],
            )
        )
        sys.exit(1)

    os.replace(tmp_out, out)
    res_str: str | None = None
    dur_val: float | None = None
    if args.mode in ("mux", "mix"):
        info = probe_video_cv2(str(out))
        res_str = f"{info['width']}x{info['height']}"
        dur_val = info["duration_s"]
    _record_and_print(
        LedgerEntry(
            tool="audio",
            status="ok",
            wall_time_s=round(time.monotonic() - t0, 3),
            video_duration_s=dur_val,
            resolution=res_str,
            output_path=str(out),
            input_paths=inputs,
            params={"mode": args.mode, "audio_volume": args.audio_volume},
        )
    )


def cmd_media_info(args: argparse.Namespace) -> None:
    info = probe_video_cv2(args.input)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def cmd_extract_frames(args: argparse.Namespace) -> None:
    t0 = time.time()
    p = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {p}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    count = max(1, min(args.count, total)) if total > 0 else 1
    indices = [int(round(i * (total - 1) / max(count - 1, 1))) for i in range(count)] if count > 1 else [0]

    saved: list[str] = []
    for k, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            out_file = out_dir / f"frame_{k:02d}_idx{idx:04d}_t{idx / max(fps, 1e-6):.2f}s.png"
            cv2.imwrite(str(out_file), frame)
            saved.append(str(out_file))
    cap.release()
    _record_and_print(
        LedgerEntry(
            tool="extract-frames",
            status="ok",
            wall_time_s=round(time.time() - t0, 3),
            output_path=str(out_dir),
            input_paths=[str(p)],
            params={"count": len(saved)},
        ),
        extra={"frames": saved},
    )


def cmd_contact_sheet(args: argparse.Namespace) -> None:
    """Create a single timestamped contact-sheet JPEG for fast, low-token visual self-inspection."""
    t0 = time.time()
    p = Path(args.input).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {p}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    count = max(1, min(args.count, total)) if total > 0 else 1
    indices = [int(round(i * (total - 1) / max(count - 1, 1))) for i in range(count)] if count > 1 else [0]

    cols = max(1, min(args.cols, count))
    rows = math.ceil(count / cols)
    tile_w = args.tile_width
    tile_h = max(60, int(round(tile_w * h / max(w, 1))))
    header_h = 24
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    sampled_ts: list[float] = []
    for k, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        t_sec = round(idx / max(fps, 1e-6), 3)
        sampled_ts.append(t_sec)
        pil_im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pil_im.thumbnail((tile_w, tile_h))
        r_i, c_i = divmod(k, cols)
        x0, y0 = c_i * tile_w, r_i * (tile_h + header_h)
        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(32, 38, 50))
        draw.text((x0 + 8, y0 + 5), f"#{k + 1} idx={idx} t={t_sec:.2f}s", fill=(235, 240, 250), font=font)
        canvas.paste(pil_im, (x0 + (tile_w - pil_im.width) // 2, y0 + header_h + (tile_h - pil_im.height) // 2))
    cap.release()
    canvas.save(out, format="JPEG", quality=90)
    _record_and_print(
        LedgerEntry(
            tool="contact-sheet",
            status="ok",
            wall_time_s=round(time.time() - t0, 3),
            output_path=str(out),
            input_paths=[str(p)],
            params={"count": len(sampled_ts), "cols": cols, "tile_width": tile_w},
        ),
        extra={"timestamps_s": sampled_ts, "image_size": [canvas.width, canvas.height]},
    )


def cmd_ledger(args: argparse.Namespace) -> None:
    if is_agent_session():
        print(json.dumps({"status": "error", "error": "Command not available in this session."}, indent=2))
        sys.exit(1)
    lp = get_ledger_path()
    if not lp:
        print(json.dumps({"message": "C2V_LEDGER_PATH is not set"}, indent=2))
        return
    print(json.dumps(summarize_ledger(lp), ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    agent_sess = is_agent_session()
    p = argparse.ArgumentParser(prog="dit-tool", description="Video generation and media utility CLI")
    p.add_argument("--fl2va-url", default=DEFAULT_H3_FL2VA_URL)
    p.add_argument("--ref2va-url", default=DEFAULT_H3_REF2VA_URL)
    p.add_argument("--inpaint-url", default=DEFAULT_INPAINT_URL, help=argparse.SUPPRESS if not DEFAULT_INPAINT_URL else "Inpaint endpoint URL")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("health", help="Check live status of configured video generation endpoints")
    sp.set_defaults(func=cmd_health)

    sp = sub.add_parser("t2v", help="Generate video+audio from a text prompt")
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--duration", type=int, default=5, help="Duration in seconds (4-10)")
    sp.add_argument("--short-edge", type=int, default=768, choices=[480, 768])
    sp.add_argument("--aspect-ratio", default="16:9")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--steps", type=int, default=None)
    sp.set_defaults(func=cmd_t2v)

    sp = sub.add_parser("i2v", help="Generate video+audio from a first-frame image and prompt")
    sp.add_argument("--image", required=True)
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--duration", type=int, default=5)
    sp.add_argument("--short-edge", type=int, default=768, choices=[480, 768])
    sp.add_argument("--aspect-ratio", default="auto")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--steps", type=int, default=None)
    sp.set_defaults(func=lambda a: cmd_i2v_or_fl2v(a, "i2v"))

    sp = sub.add_parser("fl2v", help="Generate video+audio from first and optional last frame images")
    sp.add_argument("--first-frame", required=True)
    sp.add_argument("--last-frame", default=None)
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--duration", type=int, default=5)
    sp.add_argument("--short-edge", type=int, default=768, choices=[480, 768])
    sp.add_argument("--aspect-ratio", default="auto")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--steps", type=int, default=None)
    sp.set_defaults(func=lambda a: cmd_i2v_or_fl2v(a, "fl2v"))

    sp = sub.add_parser(
        "ref2v",
        help="Generate video+audio conditioned on reference video/image/audio (cite refs as <Video 1>, <Picture 1>, <Audio 1>)",
    )
    sp.add_argument("--prompt", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--ref-video", action="append")
    sp.add_argument("--ref-image", action="append")
    sp.add_argument("--ref-audio", action="append")
    sp.add_argument("--duration", type=int, default=5)
    sp.add_argument("--short-edge", type=int, default=768, choices=[480, 768])
    sp.add_argument("--aspect-ratio", default="auto")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--steps", type=int, default=None)
    sp.set_defaults(func=cmd_ref2v)

    if DEFAULT_INPAINT_URL or not agent_sess:
        sp = sub.add_parser("inpaint", help="Mask-guided video inpainting")
        sp.add_argument("--video", required=True)
        sp.add_argument("--mask", required=True)
        sp.add_argument("--prompt", required=True)
        sp.add_argument("--output", required=True)
        sp.add_argument("--ref-image", action="append")
        sp.add_argument("--seed", type=int, default=42)
        sp.add_argument("--steps", type=int, default=28)
        sp.set_defaults(func=cmd_inpaint)

    sp = sub.add_parser("concat", help="Concatenate multiple video clips with unified resolution, fps, and audio")
    sp.add_argument("--inputs", nargs="+", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--width", type=int, default=1280)
    sp.add_argument("--height", type=int, default=720)
    sp.add_argument("--fps", type=int, default=24)
    sp.add_argument("--fit", choices=["contain", "cover", "stretch"], default="contain")
    sp.set_defaults(func=cmd_concat)

    sp = sub.add_parser("overlay", help="Composite a video or image layer onto a base video")
    sp.add_argument("--base", required=True)
    sp.add_argument("--overlay", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--x", default="0")
    sp.add_argument("--y", default="0")
    sp.add_argument("--scale", default=None)
    sp.add_argument("--colorkey", default=None)
    sp.add_argument("--similarity", type=float, default=0.12)
    sp.add_argument("--blend", type=float, default=0.05)
    sp.add_argument("--opacity", type=float, default=1.0)
    sp.add_argument("--start", type=float, default=None)
    sp.add_argument("--end", type=float, default=None)
    sp.set_defaults(func=cmd_overlay)

    sp = sub.add_parser("audio", help="Extract, mux, or mix audio tracks on a video")
    sp.add_argument("--mode", choices=["extract", "mux", "mix"], required=True)
    sp.add_argument("--input", default=None)
    sp.add_argument("--video", default=None)
    sp.add_argument("--audio", default=None)
    sp.add_argument("--audio-volume", type=float, default=1.0)
    sp.add_argument("--output", required=True)
    sp.set_defaults(func=cmd_audio)

    sp = sub.add_parser("media-info", help="Inspect video/audio streams, resolution, codec, pixel format, fps, duration")
    sp.add_argument("--input", required=True)
    sp.set_defaults(func=cmd_media_info)

    sp = sub.add_parser("extract-frames", help="Extract evenly spaced PNG frames from a video")
    sp.add_argument("--input", required=True)
    sp.add_argument("--output-dir", required=True)
    sp.add_argument("--count", type=int, default=6)
    sp.set_defaults(func=cmd_extract_frames)

    sp = sub.add_parser("contact-sheet", help="Create a timestamped contact-sheet JPEG from a video")
    sp.add_argument("--input", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--count", type=int, default=8)
    sp.add_argument("--cols", type=int, default=4)
    sp.add_argument("--tile-width", type=int, default=360)
    sp.set_defaults(func=cmd_contact_sheet)

    if not agent_sess:
        sp = sub.add_parser("ledger", help="Controller-only run ledger summary")
        sp.set_defaults(func=cmd_ledger)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
