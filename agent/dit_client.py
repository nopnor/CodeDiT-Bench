"""Unified HTTP client for MiniMax-H3 SGLang (FL2VA / Ref2VA) and pluggable Video Inpainting backends.

All endpoints are configured strictly via environment variables or CLI flags (no hardcoded private IPs):
  - C2V_H3_FL2VA_URL  : SGLang /v1/videos endpoint supporting t2va / fl2va
  - C2V_H3_REF2VA_URL : SGLang /v1/videos endpoint supporting ref2va
  - C2V_INPAINT_URL   : Optional masked video inpainting gateway (/v1/inpaint)
"""

from __future__ import annotations

import base64
import mimetypes
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

DEFAULT_H3_FL2VA_URL = os.environ.get("C2V_H3_FL2VA_URL", "")
DEFAULT_H3_REF2VA_URL = os.environ.get("C2V_H3_REF2VA_URL", "")
DEFAULT_INPAINT_URL = os.environ.get("C2V_INPAINT_URL", "")


def path_or_url_to_uri(value: str) -> str:
    """Convert a local image/video/audio file to a base64 data URI, or keep http(s)/data URIs as-is."""
    if value.startswith(("http://", "https://", "data:")):
        return value
    p = Path(value).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Condition file not found: {p}")
    mime, _ = mimetypes.guess_type(str(p))
    if not mime:
        suffix = p.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
        }.get(suffix, "application/octet-stream")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class GenerationResult:
    job_id: str
    output_path: str
    wall_time_s: float
    inference_time_s: float | None
    peak_memory_mb: float | None
    resolution: str | None
    duration_s: float | None
    raw_status: dict[str, Any]


class MiniMaxH3Client:
    """Client for official MiniMax-H3 SGLang /v1/videos async API."""

    def __init__(self, base_url: str, timeout_s: float = 1200.0, poll_interval_s: float = 4.0) -> None:
        if not base_url:
            raise ValueError("MiniMaxH3Client requires a non-empty base_url")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    def generate(
        self,
        *,
        task: str,
        prompt: str,
        output_path: str | Path,
        conditions: list[dict[str, Any]] | None = None,
        duration_seconds: int = 5,
        short_edge: int = 768,
        aspect_ratio: str = "16:9",
        seed: int | None = 42,
        num_inference_steps: int | None = None,
        on_submitted: Callable[[str], None] | None = None,
    ) -> GenerationResult:
        t0 = time.time()
        payload: dict[str, Any] = {
            "task": task,
            "prompt": prompt,
            "conditions": conditions or [],
            "target": {
                "short_edge": short_edge,
                "aspect_ratio": aspect_ratio,
                "duration_seconds": duration_seconds,
            },
        }
        if seed is not None:
            payload["seed"] = seed
        if num_inference_steps is not None:
            payload["num_inference_steps"] = num_inference_steps

        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        with httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
            resp = client.post(f"{self.base_url}/v1/videos", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"POST /v1/videos failed ({resp.status_code}): {resp.text}")
            created = resp.json()
            job_id = created["id"]
            if on_submitted is not None:
                on_submitted(job_id)

            status_obj = created
            last_hb = t0
            while True:
                elapsed = time.time() - t0
                if elapsed > self.timeout_s:
                    raise TimeoutError(f"H3 job {job_id} timed out after {elapsed:.1f}s")
                poll = client.get(f"{self.base_url}/v1/videos/{job_id}")
                poll.raise_for_status()
                status_obj = poll.json()
                st = status_obj.get("status")
                if st == "completed":
                    break
                if st in ("failed", "error", "cancelled"):
                    raise RuntimeError(f"H3 job {job_id} failed: {status_obj.get('error') or status_obj}")
                now = time.time()
                if now - last_hb >= 20.0:
                    print(f"[dit-tool] generating ({task}, status={st}, elapsed={int(elapsed)}s)...", file=sys.stderr, flush=True)
                    last_hb = now
                time.sleep(self.poll_interval_s)

            with client.stream("GET", f"{self.base_url}/v1/videos/{job_id}/content") as dl:
                dl.raise_for_status()
                with out.open("wb") as fh:
                    for chunk in dl.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)

        wall_s = round(time.time() - t0, 3)
        sec_raw = status_obj.get("seconds")
        duration_val = float(sec_raw) if sec_raw not in (None, "") else float(duration_seconds)
        return GenerationResult(
            job_id=job_id,
            output_path=str(out),
            wall_time_s=wall_s,
            inference_time_s=status_obj.get("inference_time_s"),
            peak_memory_mb=status_obj.get("peak_memory_mb"),
            resolution=status_obj.get("size"),
            duration_s=duration_val,
            raw_status=status_obj,
        )


class VideoInpaintClient:
    """Pluggable client for mask-guided video inpainting (H3-Phase2 / Wan-VACE gateway)."""

    def __init__(self, base_url: str, timeout_s: float = 1200.0, poll_interval_s: float = 4.0) -> None:
        if not base_url:
            raise ValueError("VideoInpaintClient requires a non-empty base_url")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    def inpaint(
        self,
        *,
        video_path: str,
        mask_path: str,
        prompt: str,
        output_path: str | Path,
        reference_images: list[str] | None = None,
        seed: int | None = 42,
        num_inference_steps: int = 28,
    ) -> GenerationResult:
        t0 = time.time()
        payload: dict[str, Any] = {
            "prompt": prompt,
            "source_video_uri": path_or_url_to_uri(video_path),
            "mask_video_uri": path_or_url_to_uri(mask_path),
            "reference_image_uris": [path_or_url_to_uri(r) for r in (reference_images or [])],
            "seed": seed,
            "num_inference_steps": num_inference_steps,
        }
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        with httpx.Client(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
            resp = client.post(f"{self.base_url}/v1/inpaint", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"POST /v1/inpaint failed ({resp.status_code}): {resp.text}")
            created = resp.json()
            job_id = created["id"]

            status_obj = created
            while True:
                elapsed = time.time() - t0
                if elapsed > self.timeout_s:
                    raise TimeoutError(f"Inpaint job {job_id} timed out after {elapsed:.1f}s")
                poll = client.get(f"{self.base_url}/v1/inpaint/{job_id}")
                poll.raise_for_status()
                status_obj = poll.json()
                st = status_obj.get("status")
                if st == "completed":
                    break
                if st in ("failed", "error", "cancelled"):
                    raise RuntimeError(f"Inpaint job {job_id} failed: {status_obj.get('error') or status_obj}")
                time.sleep(self.poll_interval_s)

            with client.stream("GET", f"{self.base_url}/v1/inpaint/{job_id}/content") as dl:
                dl.raise_for_status()
                with out.open("wb") as fh:
                    for chunk in dl.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)

        wall_s = round(time.time() - t0, 3)
        return GenerationResult(
            job_id=job_id,
            output_path=str(out),
            wall_time_s=wall_s,
            inference_time_s=status_obj.get("inference_time_s"),
            peak_memory_mb=status_obj.get("peak_memory_mb"),
            resolution=status_obj.get("size"),
            duration_s=status_obj.get("duration_s"),
            raw_status=status_obj,
        )
