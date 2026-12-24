#!/usr/bin/env python3
"""Lightweight async-polling HTTP bridge in front of server39's synchronous H3 gateway.

Why:
  - server39's unified H3 gateway (/v1/video/{t2v,i2v,fl2v,ref2va,inpaint}) blocks for
    60-360s per generation request.
  - Public HTTPS tunnels (e.g., Cloudflare Quick Tunnel) enforce a ~100s per-request
    HTTP timeout (HTTP 524).
  - This bridge exposes CodeDiT-Bench's native async polling endpoints (/v1/videos and
    /v1/inpaint) so every tunnel HTTP request returns in <2s, while the local loopback
    call to server39 (127.0.0.1:18090) runs cleanly in a background worker thread.
  - Enforces optional Bearer token auth (--auth-token or --auth-token-file) so tunneled
    endpoints are never left open to unauthorized callers.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _strip_data_uri(value: str) -> str:
    if value.startswith("data:") and "," in value:
        return value.split(",", 1)[1]
    return value


def _duration_to_h3_frames(duration_seconds: int, *, phase2: bool = False) -> int:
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
    return 864, 480


class _UpstreamNoProxyOpener:
    """Direct urllib opener that ignores HTTP_PROXY / HTTPS_PROXY for local upstream."""

    def __init__(self) -> None:
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get_json(self, url: str, timeout: float = 15.0) -> dict[str, Any]:
        req = urllib.request.Request(url, method="GET")
        with self._opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post_json(self, url: str, payload: dict[str, Any], timeout: float = 1200.0) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def open_stream(self, url: str, timeout: float = 120.0):
        req = urllib.request.Request(url, method="GET")
        return self._opener.open(req, timeout=timeout)


class BridgeState:
    def __init__(self, upstream_url: str, auth_token: str) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.auth_token = auth_token
        self.opener = _UpstreamNoProxyOpener()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self.relay_dir = Path("/tmp/codedit_relay")
        self.relay_dir.mkdir(parents=True, exist_ok=True)

    def create_video_job(self, body: dict[str, Any]) -> dict[str, Any]:
        job_id = f"vid_{int(time.time())}_{secrets.token_hex(4)}"
        task = str(body.get("task") or "t2va")
        prompt = str(body.get("prompt") or "")
        conditions = body.get("conditions") or []
        target = body.get("target") or {}
        short_edge = int(target.get("short_edge") or 480)
        aspect_ratio = str(target.get("aspect_ratio") or "16:9")
        duration_seconds = int(target.get("duration_seconds") or 4)
        seed = 42 if body.get("seed") is None else int(body["seed"])
        steps = int(body.get("num_inference_steps") or 20)

        w, h = _target_dims_unified(short_edge, aspect_ratio, phase2=False)
        frames = _duration_to_h3_frames(duration_seconds, phase2=False)
        payload: dict[str, Any] = {
            "task_id": "R2_01",
            "turn_id": 1,
            "prompt": prompt,
            "width": w,
            "height": h,
            "frames": frames,
            "steps": steps,
            "seed": seed,
            "with_audio": True,
            "contact_sheet": False,
        }

        img_conds = [c for c in conditions if c.get("type") == "image"]
        vid_conds = [c for c in conditions if c.get("type") == "video"]
        aud_conds = [c for c in conditions if c.get("type") == "audio"]

        if task == "ref2va" or vid_conds or aud_conds:
            endpoint = "/v1/video/ref2va"
            if img_conds:
                payload["ref_images_b64"] = [_strip_data_uri(str(c.get("uri") or c.get("content") or "")) for c in img_conds]
            if vid_conds:
                payload["ref_video_b64"] = _strip_data_uri(str(vid_conds[0].get("uri") or vid_conds[0].get("content") or ""))
            if aud_conds:
                payload["ref_audio_b64"] = _strip_data_uri(str(aud_conds[0].get("uri") or aud_conds[0].get("content") or ""))
        elif task == "fl2va" and len(img_conds) >= 2:
            endpoint = "/v1/video/fl2v"
            payload["init_img_b64"] = _strip_data_uri(str(img_conds[0].get("uri") or img_conds[0].get("content") or ""))
            payload["end_img_b64"] = _strip_data_uri(str(img_conds[-1].get("uri") or img_conds[-1].get("content") or ""))
        elif task == "fl2va" and len(img_conds) == 1:
            endpoint = "/v1/video/i2v"
            payload["init_img_b64"] = _strip_data_uri(str(img_conds[0].get("uri") or img_conds[0].get("content") or ""))
        else:
            endpoint = "/v1/video/t2v"

        record: dict[str, Any] = {
            "id": job_id,
            "kind": "video",
            "status": "queued",
            "endpoint": endpoint,
            "size": f"{w}x{h}",
            "seconds": round(float(frames) / 24.0, 3),
            "created_at": time.time(),
            "mp4_url": None,
            "inference_time_s": None,
            "error": None,
        }
        with self.lock:
            self.jobs[job_id] = record

        t = threading.Thread(target=self._run_upstream, args=(job_id, endpoint, payload, w, h, frames), daemon=True)
        t.start()
        return self.public_job(job_id)

    def create_inpaint_job(self, body: dict[str, Any]) -> dict[str, Any]:
        job_id = f"inp_{int(time.time())}_{secrets.token_hex(4)}"
        w, h = _target_dims_unified(384, "16:9", phase2=True)
        frames = 39
        steps = min(int(body.get("num_inference_steps") or 16), 20)
        seed = 42 if body.get("seed") is None else int(body["seed"])
        mask_uri = str(body.get("mask_video_uri") or "")
        is_img_mask = mask_uri.startswith("data:image/")
        payload: dict[str, Any] = {
            "task_id": "R3c_01",
            "turn_id": 2,
            "prompt": str(body.get("prompt") or ""),
            "width": w,
            "height": h,
            "frames": frames,
            "steps": steps,
            "seed": seed,
            "strength": 1.0,
            "contact_sheet": False,
            "source_video_b64": _strip_data_uri(str(body.get("source_video_uri") or "")),
        }
        if is_img_mask:
            payload["mask_image_b64"] = _strip_data_uri(mask_uri)
        else:
            payload["mask_video_b64"] = _strip_data_uri(mask_uri)

        record: dict[str, Any] = {
            "id": job_id,
            "kind": "inpaint",
            "status": "queued",
            "endpoint": "/v1/video/inpaint",
            "size": f"{w}x{h}",
            "duration_s": round(float(frames) / 24.0, 3),
            "created_at": time.time(),
            "mp4_url": None,
            "inference_time_s": None,
            "error": None,
        }
        with self.lock:
            self.jobs[job_id] = record

        t = threading.Thread(
            target=self._run_upstream,
            args=(job_id, "/v1/video/inpaint", payload, w, h, frames),
            daemon=True,
        )
        t.start()
        return self.public_job(job_id)

    def _run_upstream(
        self,
        job_id: str,
        endpoint: str,
        payload: dict[str, Any],
        w: int,
        h: int,
        frames: int,
    ) -> None:
        with self.gpu_lock:
            with self.lock:
                self.jobs[job_id]["status"] = "in_progress"
            try:
                res = self.opener.post_json(f"{self.upstream_url}{endpoint}", payload, timeout=1200.0)
                if res.get("status") not in ("ok", "completed"):
                    raise RuntimeError(f"Upstream {endpoint} failed: {res}")
                artifacts = res.get("artifact_urls") or {}
                mp4_rel = artifacts.get("mp4") or res.get("output_path_or_url")
                if not mp4_rel:
                    raise RuntimeError(f"Upstream {endpoint} returned no mp4 artifact URL")
                mp4_url = (
                    str(mp4_rel)
                    if str(mp4_rel).startswith(("http://", "https://"))
                    else f"{self.upstream_url}/{str(mp4_rel).lstrip('/')}"
                )
                rw = res.get("width") or w
                rh = res.get("height") or h
                rf = res.get("frames") or frames
                dur = round(float(rf) / 24.0, 3)
                with self.lock:
                    j = self.jobs[job_id]
                    j["status"] = "completed"
                    j["mp4_url"] = mp4_url
                    j["size"] = f"{rw}x{rh}"
                    j["seconds"] = dur
                    j["duration_s"] = dur
                    j["inference_time_s"] = res.get("gpu_seconds")
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                with self.lock:
                    self.jobs[job_id]["status"] = "failed"
                    self.jobs[job_id]["error"] = f"HTTP {exc.code}: {err_body}"
            except Exception as exc:
                with self.lock:
                    self.jobs[job_id]["status"] = "failed"
                    self.jobs[job_id]["error"] = str(exc)

    def public_job(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            j = self.jobs.get(job_id)
            if j is None:
                return None
            return {k: v for k, v in j.items() if k != "mp4_url"}


def make_handler(state: BridgeState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[h3-bridge] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not state.auth_token:
                return True
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {state.auth_token}"
            if not hmac.compare_digest(auth, expected):
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0].rstrip("/") or "/"

            if path == "/health":
                try:
                    up = state.opener.get_json(f"{state.upstream_url}/health", timeout=8.0)
                    out = {
                        "status": up.get("status", "ok"),
                        "async_bridge": True,
                        "gpu_id": up.get("gpu_id"),
                        "busy": up.get("busy"),
                        "phase2_ready": up.get("phase2_ready"),
                        "endpoints": ["/health", "/v1/videos", "/v1/inpaint"],
                    }
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(502, {"status": "error", "error": str(exc)})
                return

            parts = [p for p in path.split("/") if p]
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "relay" and parts[2] == "download":
                fname = parts[3]
                if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", fname) or ".." in fname:
                    self._send_json(400, {"error": "invalid filename"})
                    return
                fpath = state.relay_dir / fname
                if not fpath.is_file():
                    self._send_json(404, {"error": "file not found"})
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                self.wfile.write(data)
                return

            if len(parts) == 3 and parts[0] == "v1" and parts[1] in ("videos", "inpaint"):
                job = state.public_job(parts[2])
                if job is None:
                    self._send_json(404, {"error": "job not found"})
                else:
                    self._send_json(200, job)
                return

            if len(parts) == 4 and parts[0] == "v1" and parts[1] in ("videos", "inpaint") and parts[3] == "content":
                with state.lock:
                    rec = state.jobs.get(parts[2])
                    mp4_url = rec.get("mp4_url") if rec else None
                    st = rec.get("status") if rec else None
                if rec is None:
                    self._send_json(404, {"error": "job not found"})
                    return
                if st != "completed" or not mp4_url:
                    self._send_json(409, {"error": f"job not ready (status={st})"})
                    return
                try:
                    with state.opener.open_stream(mp4_url, timeout=120.0) as up_resp:
                        data = up_resp.read()
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.end_headers()
                    for i in range(0, len(data), 65536):
                        self.wfile.write(data[i : i + 65536])
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self._send_json(404, {"error": f"unknown path: {path}"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            parts = [p for p in path.split("/") if p]
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "relay" and parts[2] == "upload":
                fname = parts[3]
                if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", fname) or ".." in fname:
                    self._send_json(400, {"error": "invalid filename"})
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 50 * 1024 * 1024:
                    self._send_json(413, {"error": f"invalid upload size: {length}"})
                    return
                raw = self.rfile.read(length)
                dst = state.relay_dir / fname
                dst.write_bytes(raw)
                self._send_json(200, {"status": "ok", "filename": fname, "bytes": len(raw)})
                return

            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            if path == "/v1/videos":
                self._send_json(200, state.create_video_job(body))
                return
            if path == "/v1/inpaint":
                self._send_json(200, state.create_inpaint_job(body))
                return
            self._send_json(404, {"error": f"unknown path: {path}"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Async-polling H3 bridge for tunneled remote runners.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--upstream", default="http://127.0.0.1:18090")
    parser.add_argument("--auth-token", default="")
    parser.add_argument("--auth-token-file", default="")
    args = parser.parse_args()

    token = args.auth_token.strip()
    if not token and args.auth_token_file:
        token = Path(args.auth_token_file).expanduser().read_text(encoding="utf-8").strip()
    if not token:
        token = os.environ.get("C2V_DIT_AUTH_TOKEN", "").strip()

    state = BridgeState(upstream_url=args.upstream, auth_token=token)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[h3-bridge] listening on http://{args.host}:{args.port} -> {state.upstream_url} "
        f"(auth={'enabled' if token else 'disabled'})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
