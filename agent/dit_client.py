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

_UNIFIED_FALLBACK = os.environ.get("C2V_H3_UNIFIED_URL", "")
if not _UNIFIED_FALLBACK and os.environ.get("C2V_H3_URL_FILE", "").strip():
    _uf = Path(os.environ["C2V_H3_URL_FILE"].strip()).expanduser()
    if _uf.is_file():
        _UNIFIED_FALLBACK = _uf.read_text(encoding="utf-8").strip()
DEFAULT_H3_FL2VA_URL = os.environ.get("C2V_H3_FL2VA_URL", "") or _UNIFIED_FALLBACK
DEFAULT_H3_REF2VA_URL = os.environ.get("C2V_H3_REF2VA_URL", "") or _UNIFIED_FALLBACK
DEFAULT_INPAINT_URL = os.environ.get("C2V_INPAINT_URL", "") or _UNIFIED_FALLBACK


def _resolve_dynamic_url(fallback_url: str) -> str:
    url_file = os.environ.get("C2V_H3_URL_FILE", "").strip()
    if url_file:
        p = Path(url_file).expanduser()
        if p.is_file():
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                return txt.rstrip("/")
    return fallback_url.rstrip("/")


def _httpx_client(base_url: str, timeout: Any) -> httpx.Client:
    """Create httpx.Client bypassing local proxy env vars for loopback / NetBird endpoints."""
    low = base_url.lower()
    bypass = any(h in low for h in ("127.0.0.1", "localhost", "://100.", "://10.", "://192.168."))
    headers: dict[str, str] = {}
    auth_token = os.environ.get("C2V_DIT_AUTH_TOKEN", "").strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    if not bypass:
        headers["Connection"] = "close"
    return httpx.Client(timeout=timeout, trust_env=not bypass, headers=headers)


def _uri_to_raw_b64(value: str) -> str:
    """Convert local file path or data: URI into raw base64 bytes string (for server39 unified gateway)."""
    if value.startswith("data:") and "," in value:
        return value.split(",", 1)[1]
    p = Path(value).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Condition file not found: {p}")
    return base64.b64encode(p.read_bytes()).decode("ascii")


def _duration_to_h3_frames(duration_seconds: int, *, phase2: bool = False) -> int:
    """Map target duration to MiniMax-H3's 17k+5 frame grid (5, 22, 39, 56, 73, 90, 124)."""
    if phase2:
        return 39 if duration_seconds <= 4 else 56
    if duration_seconds <= 2:
        return 39
    if duration_seconds <= 4:
        return 56
    if duration_seconds <= 6:
        return 73
    return 90


def _target_dims_unified(short_edge: int, aspect_ratio: str, *, phase2: bool = False) -> tuple[int, int]:
    """Compute safe 16-aligned dimensions for server39 24GB GPU unified gateway."""
    if phase2:
        if aspect_ratio == "9:16":
            return 384, 640
        if aspect_ratio == "1:1":
            return 512, 512
        return 640, 384
    if aspect_ratio == "9:16":
        return 480, 864
    if aspect_ratio == "1:1":
        return 640, 640
    # Cap at 864x480 for 24GB GPU VRAM safety on server39
    return 864, 480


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
    """Client for MiniMax-H3 SGLang (/v1/videos) AND server39 unified gateway (/v1/video/*)."""

    def __init__(self, base_url: str, timeout_s: float = 1200.0, poll_interval_s: float = 4.0) -> None:
        if not base_url:
            raise ValueError("MiniMaxH3Client requires a non-empty base_url")
        self._base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self._unified_flag: bool | None = None

    @property
    def base_url(self) -> str:
        return _resolve_dynamic_url(self._base_url)

    def health(self) -> dict[str, Any]:
        with _httpx_client(self.base_url, timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            data = resp.json()
            eps = data.get("endpoints")
            if isinstance(eps, list) and "/v1/video/t2v" in eps:
                self._unified_flag = True
            return data

    def _is_unified_gateway(self) -> bool:
        if self._unified_flag is not None:
            return self._unified_flag
        try:
            h = self.health()
            eps = h.get("endpoints")
            self._unified_flag = isinstance(eps, list) and "/v1/video/t2v" in eps
        except Exception:
            self._unified_flag = False
        return self._unified_flag

    def _generate_unified(
        self,
        *,
        task: str,
        prompt: str,
        output_path: Path,
        conditions: list[dict[str, Any]],
        duration_seconds: int,
        short_edge: int,
        aspect_ratio: str,
        seed: int | None,
        num_inference_steps: int | None,
        on_submitted: Callable[[str], None] | None,
    ) -> GenerationResult:
        t0 = time.time()
        w, h = _target_dims_unified(short_edge, aspect_ratio, phase2=False)
        frames = _duration_to_h3_frames(duration_seconds, phase2=False)
        steps = num_inference_steps or 20
        payload: dict[str, Any] = {
            "task_id": "R2_01",
            "turn_id": 1,
            "prompt": prompt,
            "width": w,
            "height": h,
            "frames": frames,
            "steps": steps,
            "seed": 42 if seed is None else int(seed),
            "with_audio": True,
            "contact_sheet": False,
        }

        img_conds = [c for c in conditions if c.get("type") == "image"]
        vid_conds = [c for c in conditions if c.get("type") == "video"]
        aud_conds = [c for c in conditions if c.get("type") == "audio"]

        if task == "ref2va" or vid_conds or aud_conds:
            endpoint = "/v1/video/ref2va"
            if img_conds:
                payload["ref_images_b64"] = [_uri_to_raw_b64(str(c.get("uri") or c.get("content") or "")) for c in img_conds]
            if vid_conds:
                payload["ref_video_b64"] = _uri_to_raw_b64(str(vid_conds[0].get("uri") or vid_conds[0].get("content") or ""))
            if aud_conds:
                payload["ref_audio_b64"] = _uri_to_raw_b64(str(aud_conds[0].get("uri") or aud_conds[0].get("content") or ""))
        elif task == "fl2va" and len(img_conds) >= 2:
            endpoint = "/v1/video/fl2v"
            payload["init_img_b64"] = _uri_to_raw_b64(str(img_conds[0].get("uri") or img_conds[0].get("content") or ""))
            payload["end_img_b64"] = _uri_to_raw_b64(str(img_conds[-1].get("uri") or img_conds[-1].get("content") or ""))
        elif task == "fl2va" and len(img_conds) == 1:
            endpoint = "/v1/video/i2v"
            payload["init_img_b64"] = _uri_to_raw_b64(str(img_conds[0].get("uri") or img_conds[0].get("content") or ""))
        else:
            endpoint = "/v1/video/t2v"

        out = output_path.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        if on_submitted is not None:
            on_submitted(f"unified_{int(t0)}")

        with _httpx_client(self.base_url, timeout=httpx.Timeout(self.timeout_s, connect=15.0)) as client:
            resp = client.post(f"{self.base_url}{endpoint}", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"POST {endpoint} failed ({resp.status_code}): {resp.text}")
            res = resp.json()
            if res.get("status") not in ("ok", "completed"):
                raise RuntimeError(f"Unified H3 {endpoint} failed: {res}")
            artifacts = res.get("artifact_urls") or {}
            mp4_rel = artifacts.get("mp4") or res.get("output_path_or_url")
            if not mp4_rel:
                raise RuntimeError(f"Unified H3 {endpoint} returned no mp4 artifact URL: {res}")
            dl_url = mp4_rel if str(mp4_rel).startswith(("http://", "https://")) else f"{self.base_url}/{str(mp4_rel).lstrip('/')}"
            with client.stream("GET", dl_url) as dl:
                dl.raise_for_status()
                with out.open("wb") as fh:
                    for chunk in dl.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)

        wall_s = round(time.time() - t0, 3)
        rw, rh = res.get("width") or w, res.get("height") or h
        rf = res.get("frames") or frames
        return GenerationResult(
            job_id=str(res.get("run_id") or f"unified_{int(t0)}"),
            output_path=str(out),
            wall_time_s=wall_s,
            inference_time_s=res.get("gpu_seconds"),
            peak_memory_mb=None,
            resolution=f"{rw}x{rh}",
            duration_s=round(float(rf) / 16.0, 3),
            raw_status=res,
        )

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
        if self._is_unified_gateway():
            return self._generate_unified(
                task=task,
                prompt=prompt,
                output_path=Path(output_path),
                conditions=conditions or [],
                duration_seconds=duration_seconds,
                short_edge=short_edge,
                aspect_ratio=aspect_ratio,
                seed=seed,
                num_inference_steps=num_inference_steps,
                on_submitted=on_submitted,
            )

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

        with _httpx_client(self.base_url, timeout=httpx.Timeout(120.0, connect=15.0)) as client:
            resp = client.post(f"{self.base_url}/v1/videos", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"POST /v1/videos failed ({resp.status_code}): {resp.text}")
            created = resp.json()
            job_id = created["id"]
            if on_submitted is not None:
                on_submitted(job_id)

        status_obj = created
        last_hb = t0
        consecutive_net_errs = 0
        while True:
            elapsed = time.time() - t0
            if elapsed > self.timeout_s:
                raise TimeoutError(f"H3 job {job_id} timed out after {elapsed:.1f}s")
            try:
                with _httpx_client(self.base_url, timeout=httpx.Timeout(60.0, connect=15.0)) as poll_client:
                    poll = poll_client.get(f"{self.base_url}/v1/videos/{job_id}")
                    poll.raise_for_status()
                    status_obj = poll.json()
                consecutive_net_errs = 0
            except Exception as poll_exc:
                consecutive_net_errs += 1
                if consecutive_net_errs >= 6:
                    raise RuntimeError(f"H3 job {job_id} poll failed 6x: {poll_exc}") from poll_exc
                time.sleep(min(self.poll_interval_s * consecutive_net_errs, 15.0))
                continue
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

        dl_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                with _httpx_client(self.base_url, timeout=httpx.Timeout(180.0, connect=15.0)) as dl_client:
                    with dl_client.stream("GET", f"{self.base_url}/v1/videos/{job_id}/content") as dl:
                        dl.raise_for_status()
                        with out.open("wb") as fh:
                            for chunk in dl.iter_bytes(chunk_size=1024 * 64):
                                fh.write(chunk)
                dl_err = None
                break
            except Exception as exc:
                dl_err = exc
                if attempt < 5:
                    time.sleep(2.0 * attempt)
        if dl_err is not None:
            raise RuntimeError(f"H3 job {job_id} download failed after 5 attempts: {dl_err}") from dl_err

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
        self._base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s

    @property
    def base_url(self) -> str:
        return _resolve_dynamic_url(self._base_url)

    def health(self) -> dict[str, Any]:
        with _httpx_client(self.base_url, timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()

    def _is_unified_gateway(self) -> bool:
        try:
            h = self.health()
            eps = h.get("endpoints")
            return isinstance(eps, list) and "/v1/video/inpaint" in eps
        except Exception:
            return False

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
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)

        if self._is_unified_gateway():
            w, h = _target_dims_unified(384, "16:9", phase2=True)
            mp = Path(mask_path).expanduser().resolve()
            is_img_mask = mp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            payload: dict[str, Any] = {
                "task_id": "R3c_01",
                "turn_id": 2,
                "prompt": prompt,
                "width": w,
                "height": h,
                "frames": 39,
                "steps": min(int(num_inference_steps), 20),
                "seed": 42 if seed is None else int(seed),
                "strength": 1.0,
                "contact_sheet": False,
                "source_video_b64": _uri_to_raw_b64(video_path),
            }
            if is_img_mask:
                payload["mask_image_b64"] = _uri_to_raw_b64(mask_path)
            else:
                payload["mask_video_b64"] = _uri_to_raw_b64(mask_path)
            with _httpx_client(self.base_url, timeout=httpx.Timeout(self.timeout_s, connect=15.0)) as client:
                resp = client.post(f"{self.base_url}/v1/video/inpaint", json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"POST /v1/video/inpaint failed ({resp.status_code}): {resp.text}")
                res = resp.json()
                if res.get("status") not in ("ok", "completed"):
                    raise RuntimeError(f"Unified H3 inpaint failed: {res}")
                artifacts = res.get("artifact_urls") or {}
                mp4_rel = artifacts.get("mp4") or res.get("output_path_or_url")
                if not mp4_rel:
                    raise RuntimeError(f"Unified H3 inpaint returned no mp4 artifact URL: {res}")
                dl_url = mp4_rel if str(mp4_rel).startswith(("http://", "https://")) else f"{self.base_url}/{str(mp4_rel).lstrip('/')}"
                with client.stream("GET", dl_url) as dl:
                    dl.raise_for_status()
                    with out.open("wb") as fh:
                        for chunk in dl.iter_bytes(chunk_size=1024 * 256):
                            fh.write(chunk)
            wall_s = round(time.time() - t0, 3)
            rw, rh = res.get("width") or w, res.get("height") or h
            rf = res.get("frames") or 39
            return GenerationResult(
                job_id=str(res.get("run_id") or f"unified_inp_{int(t0)}"),
                output_path=str(out),
                wall_time_s=wall_s,
                inference_time_s=res.get("gpu_seconds"),
                peak_memory_mb=None,
                resolution=f"{rw}x{rh}",
                duration_s=round(float(rf) / 16.0, 3),
                raw_status=res,
            )

        payload = {
            "prompt": prompt,
            "source_video_uri": path_or_url_to_uri(video_path),
            "mask_video_uri": path_or_url_to_uri(mask_path),
            "reference_image_uris": [path_or_url_to_uri(r) for r in (reference_images or [])],
            "seed": seed,
            "num_inference_steps": num_inference_steps,
        }

        with _httpx_client(self.base_url, timeout=httpx.Timeout(180.0, connect=15.0)) as client:
            resp = client.post(f"{self.base_url}/v1/inpaint", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"POST /v1/inpaint failed ({resp.status_code}): {resp.text}")
            created = resp.json()
            job_id = created["id"]

        status_obj = created
        consecutive_net_errs = 0
        while True:
            elapsed = time.time() - t0
            if elapsed > self.timeout_s:
                raise TimeoutError(f"Inpaint job {job_id} timed out after {elapsed:.1f}s")
            try:
                with _httpx_client(self.base_url, timeout=httpx.Timeout(60.0, connect=15.0)) as poll_client:
                    poll = poll_client.get(f"{self.base_url}/v1/inpaint/{job_id}")
                    poll.raise_for_status()
                    status_obj = poll.json()
                consecutive_net_errs = 0
            except Exception as poll_exc:
                consecutive_net_errs += 1
                if consecutive_net_errs >= 6:
                    raise RuntimeError(f"Inpaint job {job_id} poll failed 6x: {poll_exc}") from poll_exc
                time.sleep(min(self.poll_interval_s * consecutive_net_errs, 15.0))
                continue
            st = status_obj.get("status")
            if st == "completed":
                break
            if st in ("failed", "error", "cancelled"):
                raise RuntimeError(f"Inpaint job {job_id} failed: {status_obj.get('error') or status_obj}")
            time.sleep(self.poll_interval_s)

        dl_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                with _httpx_client(self.base_url, timeout=httpx.Timeout(180.0, connect=15.0)) as dl_client:
                    with dl_client.stream("GET", f"{self.base_url}/v1/inpaint/{job_id}/content") as dl:
                        dl.raise_for_status()
                        with out.open("wb") as fh:
                            for chunk in dl.iter_bytes(chunk_size=1024 * 64):
                                fh.write(chunk)
                dl_err = None
                break
            except Exception as exc:
                dl_err = exc
                if attempt < 5:
                    time.sleep(2.0 * attempt)
        if dl_err is not None:
            raise RuntimeError(f"Inpaint job {job_id} download failed after 5 attempts: {dl_err}") from dl_err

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
