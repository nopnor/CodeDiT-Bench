#!/usr/bin/env python3
"""Isolated Codex CLI Video Creation Agent Runner for CodeDiT-Bench.

Supports:
  - Strict zero-leakage input via `tasks/{seed,v1,v1_full}/manifest_public.jsonl`
  - Automatic multimodal asset injection (`.svg`, `.png`, `.obj`) into `./assets/`
  - Multi-turn sequential editing (`Turn 1 -> 2 -> 3` for `R3c`) preserving workspace & `./prev_turn.mp4`
  - Three profiles: `h0` (zero-prior baseline), `ablation` (`pure_code`/`pure_dit`/`fixed_*`), `custom` (RSI Harness `H_k`)
  - Self-contained `dit-tool` shim on PATH + optional local Blender MCP bridge
  - Direct schema-validated export to `submissions/<system_id>/<task_id>_t<turn_id>.{mp4,json}`

Usage:
  python -m agent.runner --manifest tasks/seed/manifest_public.jsonl --system codex_H0 --profile h0
  python -m agent.runner --manifest tasks/seed/manifest_public.jsonl --only R1_01,R3c_01 --profile custom --harness-dir rsi_archive/H1/harness
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from agent.cost_ledger import compute_llm_cost, summarize_ledger
from agent.dit_cli import probe_video_cv2
from agent.dit_client import (
    DEFAULT_H3_FL2VA_URL,
    DEFAULT_H3_REF2VA_URL,
    DEFAULT_INPAINT_URL,
)
from agent.openai_agent import run_openai_tool_agent
from agent.submission_adapter import export_turn_submission

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_MCP_BRIDGE = REPO_ROOT / "agent" / "blender_mcp_bridge.py"
DEFAULT_BLENDER_MCP_PYTHON = REPO_ROOT / ".venv-blender-mcp" / "bin" / "python"

LEAK_KEYS = (
    "regime",
    "subtask",
    "axes",
    "metrics",
    "constraints",
    "rubrics",
    "physics_ref",
    "frontier_failure_analysis",
    "hypothesis",
)

FORBIDDEN_AUDIT_MARKERS = (
    "tasks/v1/",
    "tasks/v1_full/",
    "tasks/seed/",
    "manifest.jsonl",
    "contrast_pairs.json",
    "eval/run_eval",
    "eval/scoring",
    "eval/vlm_judge",
    "eval/physics_gt",
    "schema/task.schema",
    "rsi_archive",
    "controller_task.json",
    "dit_ledger.jsonl",
)

MODE_INSTRUCTIONS = {
    "auto": "",
    "pure_code": (
        "Workflow Mode: PURE_CODE (Baseline).\n"
        "DiT tools are disabled (`C2V_ALLOWED_TOOLS=none`). Produce the entire video purely using code "
        "(Python, Pillow, Matplotlib, OpenCV, NumPy, Blender, ffmpeg)."
    ),
    "pure_dit": (
        "Workflow Mode: PURE_DIT (Baseline).\n"
        "Do NOT render custom graphics/animations/HUD overlays via code. Rely on `dit-tool t2v` "
        "(and `dit-tool i2v`/`fl2v`/`concat` if needed) to produce the final video."
    ),
    "fixed_splice": (
        "Workflow Mode: FIXED_SPLICE (Ablation).\n"
        "Use a hybrid splicing/overlay workflow: generate photorealistic visual segment(s) with `dit-tool t2v`, "
        "render structured graphic/text/data segments or HUD overlays via Python code, and combine them with "
        "`dit-tool concat` / `dit-tool overlay`."
    ),
    "fixed_keyframe": (
        "Workflow Mode: FIXED_KEYFRAME_TO_DIT (Ablation).\n"
        "Use a keyframe-anchored workflow: programmatically render exact start keyframe (and optionally end keyframe) "
        "PNG(s) via code, then invoke `dit-tool fl2v --first-frame ... [--last-frame ...]` to synthesize the video."
    ),
    "fixed_proxy": (
        "Workflow Mode: FIXED_CODE_PROXY_TO_DIT (Ablation).\n"
        "Use a code-proxy workflow: render a deterministic motion/geometry proxy video via code/Blender, "
        "then pass it to `dit-tool ref2v --ref-video ...` for photorealistic rendering."
    ),
    "fixed_inpaint": (
        "Workflow Mode: FIXED_INPAINT (Ablation).\n"
        "Use a localized inpainting workflow: prepare a base video and a frame-aligned binary mask video (`mask.mp4`), "
        "then run `dit-tool inpaint --video ... --mask ...`."
    ),
}


def load_public_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load `manifest_public.jsonl` and enforce zero-leakage contract before exposing any task."""
    rows: list[dict[str, Any]] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        leaks = [k for k in LEAK_KEYS if k in obj]
        for tr in obj.get("turns", []):
            leaks.extend(f"turns.{k}" for k in LEAK_KEYS if k in tr)
        if leaks:
            raise ValueError(
                f"Refusing to run on non-blind manifest {manifest_path}: "
                f"task {obj.get('task_id')} leaks {leaks}. Use manifest_public.jsonl."
            )
        rows.append(obj)
    return rows


def load_asset_registry(repo_root: Path = REPO_ROOT) -> dict[str, dict[str, Any]]:
    reg_path = repo_root / "assets" / "registry.json"
    if not reg_path.is_file():
        return {}
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    return {a["asset_id"]: a for a in data.get("assets", [])}


def inject_task_assets(
    task: dict[str, Any],
    work_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, str]]:
    """Copy task-declared assets into `work_dir/assets/` and return blind relative descriptors."""
    injected: list[dict[str, str]] = []
    asset_specs: list[dict[str, Any]] = list(task.get("assets") or [])
    if not asset_specs and task.get("asset_ids"):
        registry = load_asset_registry(repo_root)
        for aid in task["asset_ids"]:
            if aid in registry:
                asset_specs.append(registry[aid])

    if not asset_specs:
        return injected

    dst_assets = work_dir / "assets"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for item in asset_specs:
        rel_src = item.get("path")
        if not rel_src:
            continue
        src_path = (repo_root / rel_src).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Declared task asset not found: {src_path}")
        dst_file = dst_assets / src_path.name
        shutil.copy2(src_path, dst_file)
        injected.append({
            "asset_id": str(item.get("asset_id") or src_path.stem),
            "type": str(item.get("type") or src_path.suffix.lstrip(".")),
            "path": f"./assets/{src_path.name}",
            "description": str(item.get("description") or ""),
        })
    return injected


def build_agents_md(
    *,
    mode: str,
    fl2va_url: str,
    ref2va_url: str,
    inpaint_url: str,
    blender_mcp_enabled: bool = False,
    has_harness_lib: bool = False,
    has_preflight_hook: bool = False,
) -> str:
    dit_lines: list[str] = []
    if mode == "pure_code":
        dit_lines.append("- Generative video endpoints are disabled in `pure_code` mode.")
    else:
        if fl2va_url:
            dit_lines.extend([
                '- `dit-tool t2v --prompt "..." --duration 5 --short-edge 480|768 --aspect-ratio 16:9 --output shot.mp4` (text -> video+audio)',
                '- `dit-tool i2v --image start.png --prompt "..." --duration 5 --short-edge 480|768 --output shot.mp4` (image -> video+audio)',
                '- `dit-tool fl2v --first-frame start.png [--last-frame end.png] --prompt "..." --duration 5 --short-edge 480|768 --output shot.mp4` (first/last frame -> video+audio)',
            ])
        if ref2va_url:
            dit_lines.append(
                '- `dit-tool ref2v --ref-video ref.mp4 [--ref-image ref.png] --prompt "... <Video 1> ..." --duration 5 --short-edge 480|768 --output shot.mp4` (reference video/image/audio -> video+audio)'
            )
        if inpaint_url:
            dit_lines.append(
                '- `dit-tool inpaint --video raw.mp4 --mask mask.mp4 --prompt "..." --output fixed.mp4` (mask-guided video inpainting)'
            )
        if not dit_lines:
            dit_lines.append("- No external generative video endpoints are configured in this session.")
        else:
            dit_lines.append("- `dit-tool health` (check live endpoint status)")

    mode_section = f"\n## Mode Policy\n{MODE_INSTRUCTIONS[mode]}\n" if MODE_INSTRUCTIONS[mode] else ""
    mac_blender = "/Applications/Blender.app/Contents/MacOS/Blender"
    blender_bin = shutil.which("blender") or (mac_blender if Path(mac_blender).is_file() else "/opt/homebrew/bin/blender")
    blender_mcp_note = (
        " A live `blender` MCP server is also configured (`get_scene_info`, `execute_blender_code`, `look`)."
        if blender_mcp_enabled
        else ""
    )
    lib_note = (
        "\n- `./lib/`: reusable Python helper modules provided in this workspace (importable via `import lib...`)."
        if has_harness_lib
        else ""
    )
    preflight_note = (
        "\n- `./hooks/preflight.py`: local deterministic verification hook. Run `python3 ./hooks/preflight.py ./final.mp4` before finishing and resolve any reported issues."
        if has_preflight_hook
        else ""
    )

    svg_tools = []
    for mod in ("cairosvg", "resvg_py", "svgwrite"):
        try:
            __import__(mod)
            svg_tools.append(mod)
        except Exception:
            pass
    svg_note = f", {', '.join(f'`{m}`' for m in svg_tools)}" if svg_tools else ""

    return f"""# Workspace Tool Reference

Produce the requested video and save it at `./final.mp4` (H.264 / yuv420p MP4). Operate strictly inside the current workspace directory (`./`).
{mode_section}
## Local Tools
- `python3`: pre-installed `PIL`, `matplotlib`, `cv2`, `numpy`, `scipy`, `imageio`, `imageio_ffmpeg`{svg_note}{lib_note}{preflight_note}
- `blender`: headless CLI (`{blender_bin} --background --factory-startup --python-exit-code 1 --python script.py`).{blender_mcp_note}
- `node` / `npx` and `ffmpeg` (on `PATH`; use `dit-tool media-info` instead of `ffprobe`)

## Video Generation Tools (`dit-tool`)
{chr(10).join(dit_lines)}

## Media Utilities (`dit-tool`)
- `dit-tool concat --inputs clip1.mp4 clip2.mp4 --output final.mp4 --width 1280 --height 720 --fps 24 [--fit contain|cover|stretch]`
- `dit-tool overlay --base bg.mp4 --overlay fg.mov --output comp.mp4` (supports RGBA or `--colorkey 0x00FF00`)
- `dit-tool audio --mode extract|mux|mix --output out.mp4` (extract audio, mux audio onto video, or mix audio tracks)
- `dit-tool media-info --input final.mp4`
- `dit-tool contact-sheet --input final.mp4 --output sheet.jpg --count 8`
- `dit-tool extract-frames --input final.mp4 --output-dir frames --count 6`
"""


def parse_codex_jsonl(events_path: Path) -> dict[str, Any]:
    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    turns = 0
    thread_id = None
    last_message = None
    engines_used: set[str] = set()
    commands_run: list[str] = []
    mcp_calls_by_tool: dict[str, int] = {}

    if not events_path.is_file():
        return {
            "thread_id": None,
            "turns": 0,
            "input_tokens": None,
            "cached_input_tokens": None,
            "output_tokens": None,
            "llm_estimated_usd": None,
            "telemetry_complete": False,
            "engines_used": [],
            "num_shell_commands": 0,
            "num_mcp_calls": 0,
            "mcp_calls_by_tool": {},
            "sandbox_audit_clean": None,
            "boundary_violations": [],
            "last_message": None,
        }

    raw_lines = [ln.strip() for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    parsed_any = False
    for line in raw_lines:
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        parsed_any = True
        etype = ev.get("type")
        if etype == "thread.started":
            thread_id = ev.get("thread_id")
        elif etype == "turn.completed":
            turns += 1
            usage = ev.get("usage") or {}
            input_tokens += int(usage.get("input_tokens") or 0)
            cached_input_tokens += int(usage.get("cached_input_tokens") or 0)
            output_tokens += int(usage.get("output_tokens") or 0)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "agent_message" and item.get("text"):
                last_message = item["text"]
            elif itype == "mcp_tool_call":
                srv = str(item.get("server") or "mcp")
                tname = str(item.get("tool") or "unknown")
                key = f"{srv}.{tname}"
                mcp_calls_by_tool[key] = mcp_calls_by_tool.get(key, 0) + 1
                if "blender" in srv.lower() or "blender" in tname.lower():
                    engines_used.add("blender")
                    engines_used.add("blender_mcp")
            elif itype == "command_execution":
                cmd_str = str(item.get("command") or "")
                commands_run.append(cmd_str)
                low = cmd_str.lower()
                if "blender" in low:
                    engines_used.add("blender")
                if "python3" in low or "python " in low:
                    engines_used.add("python")
                if "ffmpeg" in low:
                    engines_used.add("ffmpeg")
                if "node " in low or "npx " in low:
                    engines_used.add("node")

    boundary_violations: list[str] = []
    for cmd_str in commands_run:
        if any(m in cmd_str for m in FORBIDDEN_AUDIT_MARKERS):
            boundary_violations.append(cmd_str[:240])

    telemetry_complete = turns > 0
    return {
        "thread_id": thread_id,
        "turns": turns,
        "input_tokens": input_tokens if telemetry_complete else None,
        "cached_input_tokens": cached_input_tokens if telemetry_complete else None,
        "output_tokens": output_tokens if telemetry_complete else None,
        "llm_estimated_usd": compute_llm_cost(input_tokens, cached_input_tokens, output_tokens) if telemetry_complete else None,
        "telemetry_complete": telemetry_complete,
        "engines_used": sorted(engines_used),
        "num_shell_commands": len(commands_run),
        "num_mcp_calls": sum(mcp_calls_by_tool.values()),
        "mcp_calls_by_tool": mcp_calls_by_tool,
        "sandbox_audit_clean": (len(boundary_violations) == 0) if parsed_any else None,
        "boundary_violations": boundary_violations,
        "last_message": last_message,
    }


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(v)}")


def _resolve_blender_mcp_python() -> Path | None:
    env_p = os.environ.get("C2V_BLENDER_MCP_PYTHON")
    if env_p and Path(env_p).exists():
        return Path(env_p).absolute()
    if DEFAULT_BLENDER_MCP_PYTHON.exists():
        return DEFAULT_BLENDER_MCP_PYTHON.absolute()
    return None


def prepare_isolated_codex_home(
    *,
    enable_blender_mcp: bool = False,
    blender_mcp_log: Path | None = None,
) -> Path:
    """Create a sterile temporary CODEX_HOME inheriting ONLY model/provider auth from CODEX_HOME or ~/.codex."""
    env_home = os.environ.get("CODEX_HOME")
    src_dir = Path(env_home).expanduser() if (env_home and Path(env_home).expanduser().is_dir()) else (Path.home() / ".codex")
    tmp_dir = Path(tempfile.mkdtemp(prefix="codedit_codex_home_"))
    cfg_path = src_dir / "config.toml"
    lines: list[str] = []
    if cfg_path.is_file():
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        for k in (
            "cli_auth_credentials_store",
            "model_provider",
            "model",
            "model_reasoning_effort",
            "service_tier",
            "model_catalog_json",
        ):
            if k in cfg:
                lines.append(f"{k} = {_toml_val(cfg[k])}")

        cat_file = cfg.get("model_catalog_json")
        if isinstance(cat_file, str):
            src_cat = (src_dir / cat_file) if not Path(cat_file).is_absolute() else Path(cat_file)
            if src_cat.is_file():
                shutil.copy2(src_cat, tmp_dir / src_cat.name)

        prov_name = cfg.get("model_provider")
        provs = cfg.get("model_providers") or {}
        if prov_name and isinstance(provs.get(prov_name), dict):
            lines.append("")
            lines.append(f"[model_providers.{prov_name}]")
            for pk, pv in provs[prov_name].items():
                lines.append(f"{pk} = {_toml_val(pv)}")

        if isinstance(cfg.get("sandbox_workspace_write"), dict):
            lines.append("")
            lines.append("[sandbox_workspace_write]")
            for sk, sv in cfg["sandbox_workspace_write"].items():
                lines.append(f"{sk} = {_toml_val(sv)}")

    lines.insert(0, 'approval_policy = "never"')

    mcp_python = _resolve_blender_mcp_python()
    if enable_blender_mcp and mcp_python is not None and BLENDER_MCP_BRIDGE.is_file():
        lines.extend([
            "",
            "[mcp_servers.blender]",
            f"command = {_toml_val(str(mcp_python))}",
            f"args = {_toml_val([str(BLENDER_MCP_BRIDGE.resolve())])}",
            "startup_timeout_sec = 90",
            "tool_timeout_sec = 300",
            "",
            "[mcp_servers.blender.env]",
            f"C2V_BLENDER_MCP_PYTHON = {_toml_val(str(mcp_python))}",
            'BLENDER_MCP_DISABLE_TELEMETRY = "1"',
            'BLENDERMCP_NO_UPDATE_CHECK = "1"',
        ])
        if blender_mcp_log is not None:
            lines.append(f"C2V_BLENDER_MCP_LOG = {_toml_val(str(blender_mcp_log))}")

    if lines:
        (tmp_dir / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    auth_path = src_dir / "auth.json"
    if auth_path.is_file():
        shutil.copy2(auth_path, tmp_dir / "auth.json")
    elif os.environ.get("OPENAI_API_KEY"):
        (tmp_dir / "auth.json").write_text(
            json.dumps({"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]}) + "\n",
            encoding="utf-8",
        )
    return tmp_dir


def _create_dit_tool_shim(repo_root: Path = REPO_ROOT) -> Path:
    """Create a temporary bin directory with a self-contained `dit-tool` executable shim."""
    shim_dir = Path(tempfile.mkdtemp(prefix="codedit_shim_bin_"))
    py_exe = sys.executable
    shim = shim_dir / "dit-tool"
    shim.write_text(
        "#!/bin/sh\n"
        f"PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} exec {shlex.quote(py_exe)} -m agent.dit_cli \"$@\"\n",
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim_dir


def _build_agent_env(
    *,
    shim_bin_dir: Path,
    work_dir: Path,
    ledger_path: Path,
    fl2va_url: str,
    ref2va_url: str,
    inpaint_url: str,
    allowed_tools: str,
    max_dit_calls: int,
    max_dit_usd: float,
    isolated_codex_home: Path | None,
) -> dict[str, str]:
    whitelist = (
        "HOME",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "SHELL",
        "TERM",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    )
    env: dict[str, str] = {}
    for k in whitelist:
        v = os.environ.get(k)
        if v is not None:
            env[k] = v

    py_bin = str(Path(sys.executable).resolve().parent)
    base_path = os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
    extra_bins = [str(shim_bin_dir), py_bin]
    if Path("/Applications/Blender.app/Contents/MacOS/Blender").is_file():
        extra_bins.append("/Applications/Blender.app/Contents/MacOS")
    extra_bins.extend(["/opt/homebrew/bin", base_path])
    env["PATH"] = ":".join(extra_bins)
    env["PYTHONPATH"] = str(work_dir)
    env["C2V_AGENT_SESSION"] = "1"
    env["C2V_LEDGER_PATH"] = str(ledger_path)
    env["C2V_H3_FL2VA_URL"] = fl2va_url
    env["C2V_H3_REF2VA_URL"] = ref2va_url
    env["C2V_INPAINT_URL"] = inpaint_url
    if os.environ.get("C2V_DIT_AUTH_TOKEN"):
        env["C2V_DIT_AUTH_TOKEN"] = os.environ["C2V_DIT_AUTH_TOKEN"]
    if os.environ.get("C2V_H3_URL_FILE"):
        env["C2V_H3_URL_FILE"] = os.environ["C2V_H3_URL_FILE"]
    env["C2V_ALLOWED_TOOLS"] = allowed_tools
    if max_dit_calls > 0:
        env["C2V_MAX_DIT_CALLS"] = str(max_dit_calls)
    if max_dit_usd > 0:
        env["C2V_MAX_DIT_USD"] = str(max_dit_usd)
    if isolated_codex_home is not None:
        env["CODEX_HOME"] = str(isolated_codex_home)
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def _terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 5.0) -> None:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def build_turn_prompt(
    *,
    task: dict[str, Any],
    turn: dict[str, Any],
    injected_assets: list[dict[str, str]],
    budget_hint: str | None = None,
    timeout_s: int | None = None,
) -> str:
    """Build a blind per-turn natural-language prompt (zero task_id / regime / rubric leakage)."""
    turn_id = int(turn["turn_id"])
    vid = task.get("video") or {}
    res = vid.get("resolution") or [1280, 720]
    dur = vid.get("duration_s")
    fps = vid.get("fps")

    parts = ["Target Deliverable: ./final.mp4 (H.264 / yuv420p MP4)"]
    spec_bits: list[str] = []
    if dur:
        spec_bits.append(f"duration ~{dur}s")
    if fps:
        spec_bits.append(f"{fps} fps")
    if isinstance(res, list) and len(res) == 2:
        spec_bits.append(f"{res[0]}x{res[1]}")
    if spec_bits:
        parts.append(f"Target Video Spec: {', '.join(spec_bits)}")
    if timeout_s and timeout_s > 0:
        soft_s = max(60, int(timeout_s * 0.65))
        parts.append(
            f"Time Limit: {timeout_s}s hard timeout per turn. Produce and save a valid, decoded ./final.mp4 "
            f"well before ~{soft_s}s, then refine into a temporary file and atomically replace ./final.mp4 "
            f"only after verifying the replacement so a working deliverable is always preserved."
        )
    if budget_hint:
        parts.append(f"Budget Guidance: {budget_hint}")

    if injected_assets:
        parts.append("\nProvided Input Assets (in ./assets/):")
        for a in injected_assets:
            desc = f" — {a['description']}" if a.get("description") else ""
            parts.append(f"- `{a['path']}` ({a['type']}){desc}")

    if turn_id == 1:
        parts.append(f"\nTask Instruction:\n{turn['instruction']}")
    else:
        parts.append(
            f"\nThis is Edit Turn {turn_id}. The previous turn's output video is available at `./prev_turn.mp4` "
            f"(and `./turn_{turn_id - 1}.mp4`), along with all scripts and intermediate assets from earlier turn(s) in `./`."
        )
        parts.append(f"\nEdit Instruction:\n{turn['instruction']}")
        preserve_items = turn.get("preserve") or []
        if preserve_items:
            parts.append("\nMust Preserve Unchanged:")
            for item in preserve_items:
                parts.append(f"- {item}")

    parts.append("\nSee AGENTS.md for available tools in this workspace. Save the final video at ./final.mp4.")
    return "\n".join(parts)


def _default_codex_executor(
    *,
    work_dir: Path,
    prompt: str,
    env: dict[str, str],
    events_path: Path,
    last_msg_path: Path,
    model: str | None,
    sandbox: str,
    timeout_s: int,
) -> tuple[int, bool, str]:
    cmd = [
        "codex", "exec",
        "--json",
        "-C", str(work_dir),
        "--skip-git-repo-check",
        "-s", sandbox,
        "-o", str(last_msg_path),
    ]
    if model:
        cmd.extend(["-m", model])
    cmd.append(prompt)

    timed_out = False
    exit_code = -1
    stderr_text = ""
    with events_path.open("w", encoding="utf-8") as ev_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdout=ev_fh,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, stderr_data = proc.communicate(timeout=timeout_s)
            exit_code = proc.returncode
            stderr_text = stderr_data or ""
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            _terminate_process_group(proc)
            try:
                _, stderr_data = proc.communicate(timeout=2.0)
            except Exception:
                stderr_data = ""
            stderr_text = (stderr_data or "") + f"\n[agent.runner] Timed out after {timeout_s}s; process group terminated.\n"
    return exit_code, timed_out, stderr_text


ExecutorFn = Callable[..., tuple[int, bool, str]]


def run_single_task(
    *,
    task: dict[str, Any],
    system_id: str,
    runs_root: Path,
    submissions_dir: Path,
    profile: str = "h0",
    mode: str = "auto",
    executor: str = "codex",
    model: str | None = None,
    sandbox: str = "danger-full-access",
    fl2va_url: str = DEFAULT_H3_FL2VA_URL,
    ref2va_url: str = DEFAULT_H3_REF2VA_URL,
    inpaint_url: str = DEFAULT_INPAINT_URL,
    allowed_tools: str = "all",
    max_dit_calls: int = 4,
    max_dit_usd: float = 3.0,
    budget_hint: str | None = None,
    timeout_s: int = 1200,
    harness_dir: Path | None = None,
    blender_mcp: bool = True,
    isolate_codex_home: bool = True,
    seed: int = 42,
    max_turns: int | None = None,
    repo_root: Path = REPO_ROOT,
    executor_fn: ExecutorFn | None = None,
) -> dict[str, Any]:
    """Execute all turns of a blind CodeDiT-Bench task and export schema-valid submissions."""
    if profile == "h0":
        if harness_dir is not None:
            raise ValueError("profile='h0' forbids harness_dir; use --profile custom for evolved harnesses.")
        if budget_hint:
            raise ValueError("profile='h0' forbids budget_hint; use --profile ablation for budget studies.")
        if mode != "auto":
            raise ValueError(f"profile='h0' requires mode='auto' (got '{mode}'); use --profile ablation.")

    task_id = str(task["task_id"])
    attempt_id = uuid.uuid4().hex[:12]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (runs_root / f"{task_id}_{system_id}_{ts}_{attempt_id[:6]}").resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    controller_task = {
        "task_id": task_id,
        "system_id": system_id,
        "attempt_id": attempt_id,
        "profile": profile,
        "mode": mode,
        "harness_dir": str(harness_dir) if harness_dir else None,
        "n_turns": len(task.get("turns") or []),
    }
    (run_dir / "controller_task.json").write_text(
        json.dumps(controller_task, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Completely anonymous workspace (zero task_id / regime / subtask in path).
    work_dir = Path(tempfile.mkdtemp(prefix=f"codedit_work_{attempt_id}_"))
    shim_bin_dir = _create_dit_tool_shim(repo_root)
    isolated_codex_home: Path | None = None

    turn_summaries: list[dict[str, Any]] = []
    exported_submissions: list[dict[str, Any]] = []

    try:
        injected_assets = inject_task_assets(task, work_dir, repo_root=repo_root)
        has_harness_lib = False
        has_preflight_hook = False
        mcp_python = _resolve_blender_mcp_python()
        blender_mcp_enabled = bool(blender_mcp) and (mcp_python is not None) and BLENDER_MCP_BRIDGE.is_file()

        extra_agents_text = ""
        if harness_dir is not None:
            h_dir = Path(harness_dir).expanduser().resolve()
            extra_agents = h_dir / "AGENTS_APPEND.md"
            if extra_agents.is_file():
                extra_agents_text = extra_agents.read_text(encoding="utf-8")
            skills_src = h_dir / "skills"
            if skills_src.is_dir():
                shutil.copytree(skills_src, work_dir / "skills", dirs_exist_ok=True)
            lib_src = h_dir / "lib"
            if lib_src.is_dir():
                shutil.copytree(lib_src, work_dir / "lib", dirs_exist_ok=True)
                has_harness_lib = True
            hooks_src = h_dir / "hooks"
            if hooks_src.is_dir():
                shutil.copytree(hooks_src, work_dir / "hooks", dirs_exist_ok=True)
                has_preflight_hook = (work_dir / "hooks" / "preflight.py").is_file()

        agents_md = build_agents_md(
            mode=mode,
            fl2va_url=fl2va_url,
            ref2va_url=ref2va_url,
            inpaint_url=inpaint_url,
            blender_mcp_enabled=blender_mcp_enabled,
            has_harness_lib=has_harness_lib,
            has_preflight_hook=has_preflight_hook,
        )
        if extra_agents_text:
            agents_md = agents_md.rstrip() + "\n\n" + extra_agents_text
        (work_dir / "AGENTS.md").write_text(agents_md, encoding="utf-8")
        agents_md_sha256 = hashlib.sha256(agents_md.encode("utf-8")).hexdigest()

        # Freeze pre-existing workspace files (harness + input assets) so they are never counted as agent code.
        initial_workspace_files = {
            str(p.relative_to(work_dir))
            for p in work_dir.rglob("*")
            if p.is_file()
        }

        if isolate_codex_home and executor_fn is None and executor == "codex":
            isolated_codex_home = prepare_isolated_codex_home(
                enable_blender_mcp=blender_mcp_enabled,
                blender_mcp_log=run_dir / "blender_mcp.log",
            )

        turns_list = list(task.get("turns") or [])
        if max_turns is not None:
            turns_list = turns_list[:max_turns]

        effective_allowed_tools = "none" if mode == "pure_code" else allowed_tools
        if executor_fn is not None:
            exec_cb = executor_fn
        elif executor == "openai_agent":
            exec_cb = run_openai_tool_agent
        else:
            exec_cb = _default_codex_executor

        prev_turn_video_collected: Path | None = None
        for turn in turns_list:
            turn_id = int(turn["turn_id"])
            turn_dir = run_dir / f"turn_{turn_id}"
            turn_dir.mkdir(parents=True, exist_ok=True)

            ledger_path = turn_dir / "dit_ledger.jsonl"
            events_path = turn_dir / "codex_events.jsonl"
            last_msg_path = turn_dir / "codex_last_message.txt"

            # Refresh blind task.json for the current turn (strictly no task_id / rubrics / constraints).
            blind_task_payload: dict[str, Any] = {
                "turn_id": turn_id,
                "video": task.get("video") or {},
                "instruction": turn["instruction"],
            }
            if turn.get("preserve"):
                blind_task_payload["preserve"] = list(turn["preserve"])
            if injected_assets:
                blind_task_payload["assets"] = injected_assets
            (work_dir / "task.json").write_text(
                json.dumps(blind_task_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            initial_workspace_files.add("task.json")

            # For edit turns (turn_id >= 2), expose previous turn video cleanly and clear stale final.mp4.
            ws_final = work_dir / "final.mp4"
            if turn_id >= 2:
                if prev_turn_video_collected is not None and prev_turn_video_collected.is_file():
                    shutil.copy2(prev_turn_video_collected, work_dir / "prev_turn.mp4")
                    shutil.copy2(prev_turn_video_collected, work_dir / f"turn_{turn_id - 1}.mp4")
                    initial_workspace_files.add("prev_turn.mp4")
                    initial_workspace_files.add(f"turn_{turn_id - 1}.mp4")
                if ws_final.exists():
                    ws_final.unlink()

            env = _build_agent_env(
                shim_bin_dir=shim_bin_dir,
                work_dir=work_dir,
                ledger_path=ledger_path,
                fl2va_url=fl2va_url,
                ref2va_url=ref2va_url,
                inpaint_url=inpaint_url,
                allowed_tools=effective_allowed_tools,
                max_dit_calls=max_dit_calls,
                max_dit_usd=max_dit_usd,
                isolated_codex_home=isolated_codex_home,
            )

            full_prompt = build_turn_prompt(
                task=task,
                turn=turn,
                injected_assets=injected_assets,
                budget_hint=budget_hint,
                timeout_s=timeout_s,
            )

            t0 = time.monotonic()
            exit_code, timed_out, stderr_text = exec_cb(
                work_dir=work_dir,
                prompt=full_prompt,
                env=env,
                events_path=events_path,
                last_msg_path=last_msg_path,
                model=model,
                sandbox=sandbox,
                timeout_s=timeout_s,
            )
            total_wall_s = round(time.monotonic() - t0, 3)

            if stderr_text:
                (turn_dir / "codex_stderr.log").write_text(stderr_text, encoding="utf-8")

            code_files = sorted(
                str(p.relative_to(work_dir))
                for p in work_dir.rglob("*")
                if p.is_file()
                and str(p.relative_to(work_dir)) not in initial_workspace_files
                and p.suffix.lower() in {".py", ".js", ".ts", ".html", ".svg", ".sh", ".blend"}
            )

            # Archive code & non-huge artifacts per turn for Meta-Harness RSI inspection.
            ws_snapshot = turn_dir / "workspace_snapshot"
            ws_snapshot.mkdir(parents=True, exist_ok=True)
            for rel in code_files:
                src_f = work_dir / rel
                dst_f = ws_snapshot / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)

            collected_final = turn_dir / "final.mp4"
            final_video_info: dict[str, Any] | None = None
            final_video_sha256: str | None = None
            artifact_valid = False
            if ws_final.is_file() and not ws_final.is_symlink():
                shutil.copy2(ws_final, collected_final)
                final_video_sha256 = _sha256_file(collected_final)
                try:
                    final_video_info = probe_video_cv2(str(collected_final))
                    artifact_valid = bool(final_video_info.get("decode_ok")) and float(final_video_info.get("duration_s") or 0.0) > 0.0
                except Exception as exc:
                    final_video_info = {"error": str(exc), "decode_ok": False}

            preflight_result: dict[str, Any] | None = None
            if has_preflight_hook and artifact_valid:
                pf_script = work_dir / "hooks" / "preflight.py"
                try:
                    pf_proc = subprocess.run(
                        [sys.executable, str(pf_script), str(ws_final)],
                        cwd=str(work_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    preflight_result = {
                        "passed": pf_proc.returncode == 0,
                        "exit_code": pf_proc.returncode,
                        "stdout": (pf_proc.stdout or "")[-1200:],
                        "stderr": (pf_proc.stderr or "")[-800:],
                    }
                except Exception as exc:
                    preflight_result = {"passed": False, "exit_code": -1, "stderr": str(exc)}

            codex_stats = parse_codex_jsonl(events_path)
            substantial_code = bool(code_files) or any(e in codex_stats["engines_used"] for e in ("blender", "node"))
            default_fps = float((task.get("video") or {}).get("fps") or 24.0)
            dit_stats = summarize_ledger(
                ledger_path,
                code_files_created=code_files or (codex_stats["engines_used"] if substantial_code else []),
                default_fps=default_fps,
            )

            telemetry_complete = bool(codex_stats.get("telemetry_complete")) and (not timed_out)
            llm_usd = codex_stats.get("llm_estimated_usd")
            dit_usd = float(dit_stats.get("dit_estimated_usd") or 0.0)
            total_usd = round(float(llm_usd) + dit_usd, 6) if (llm_usd is not None and telemetry_complete) else None

            infra_status = "timeout" if timed_out else ("agent_error" if exit_code != 0 else "ok")
            t_summary: dict[str, Any] = {
                "attempt_id": attempt_id,
                "task_id": task_id,
                "turn_id": turn_id,
                "system_id": system_id,
                "profile": profile,
                "mode": mode,
                "model": model or "(codex default)",
                "agents_md_sha256": agents_md_sha256,
                "turn_dir": str(turn_dir),
                "codex_exit_code": exit_code,
                "timed_out": timed_out,
                "infra_status": infra_status,
                "artifact_valid": artifact_valid,
                "final_video_sha256": final_video_sha256,
                "telemetry_complete": telemetry_complete,
                "total_wall_time_s": total_wall_s,
                "total_estimated_usd": total_usd,
                "inferred_workflow": dit_stats["inferred_workflow"],
                "code_files_created": code_files,
                "injected_assets": injected_assets,
                "codex": codex_stats,
                "dit": dit_stats,
                "final_video": final_video_info,
                "preflight": preflight_result,
            }
            (turn_dir / "turn_summary.json").write_text(
                json.dumps(t_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            turn_summaries.append(t_summary)

            if artifact_valid:
                prev_turn_video_collected = collected_final
                _, sub_json_path, sub_rec = export_turn_submission(
                    submissions_dir=submissions_dir,
                    task_id=task_id,
                    turn_id=turn_id,
                    system_id=system_id,
                    video_src=collected_final,
                    turn_summary=t_summary,
                    ledger_path=ledger_path,
                    workspace_dir=ws_snapshot,
                    seed=seed,
                )
                t_summary["submission_json"] = str(sub_json_path)
                exported_submissions.append(sub_rec)

        archived_ws = run_dir / "workspace_final"
        shutil.copytree(work_dir, archived_ws, symlinks=False)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(shim_bin_dir, ignore_errors=True)
        if isolated_codex_home and isolated_codex_home.is_dir():
            shutil.rmtree(isolated_codex_home, ignore_errors=True)

    run_summary = {
        "attempt_id": attempt_id,
        "task_id": task_id,
        "system_id": system_id,
        "profile": profile,
        "mode": mode,
        "run_dir": str(run_dir),
        "submissions_dir": str(submissions_dir),
        "n_turns_attempted": len(turn_summaries),
        "n_turns_exported": len(exported_submissions),
        "turns": turn_summaries,
        "submissions": exported_submissions,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return run_summary


def run_suite(
    *,
    manifest_path: Path,
    system_id: str,
    runs_root: Path,
    submissions_dir: Path,
    only_task_ids: list[str] | None = None,
    resume: bool = True,
    workers: int = 1,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run the isolated agent over a public manifest split (seed/v1/v1_full) with resume & concurrency support."""
    tasks = load_public_manifest(manifest_path)
    if only_task_ids:
        want = set(only_task_ids)
        tasks = [t for t in tasks if t["task_id"] in want]
        missing = sorted(want - {t["task_id"] for t in tasks})
        if missing:
            raise KeyError(f"Requested task_id(s) not found in {manifest_path}: {missing}")

    todo: list[dict[str, Any]] = []
    for task in tasks:
        tid = task["task_id"]
        turn_ids = [int(tr["turn_id"]) for tr in task.get("turns", [])]
        if resume and turn_ids and all(
            (submissions_dir / f"{tid}_t{k}.json").is_file()
            and (submissions_dir / f"{tid}_t{k}.mp4").is_file()
            for k in turn_ids
        ):
            print(f"[agent.runner] SKIP {tid} (all {len(turn_ids)} turns already exported in {submissions_dir})", flush=True)
            continue
        todo.append(task)

    max_workers = max(1, int(workers))
    if max_workers == 1 or len(todo) <= 1:
        results: list[dict[str, Any]] = []
        for task in todo:
            tid = task["task_id"]
            n_turns = len(task.get("turns", []))
            print(f"[agent.runner] RUN  {tid} ({n_turns} turn(s)) -> system={system_id}", flush=True)
            results.append(
                run_single_task(
                    task=task,
                    system_id=system_id,
                    runs_root=runs_root,
                    submissions_dir=submissions_dir,
                    **kwargs,
                )
            )
        return results

    print(f"[agent.runner] Running {len(todo)} task(s) concurrently with workers={max_workers} -> system={system_id}", flush=True)
    ordered: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for idx, task in enumerate(todo):
            tid = task["task_id"]
            n_turns = len(task.get("turns", []))
            print(f"[agent.runner] QUEUE {tid} ({n_turns} turn(s)) -> system={system_id}", flush=True)
            fut = pool.submit(
                run_single_task,
                task=task,
                system_id=system_id,
                runs_root=runs_root,
                submissions_dir=submissions_dir,
                **kwargs,
            )
            futs[fut] = (idx, tid)
        for fut in as_completed(futs):
            idx, tid = futs[fut]
            ordered[idx] = fut.result()
            print(f"[agent.runner] DONE  {tid} -> system={system_id}", flush=True)
    return [ordered[i] for i in range(len(todo))]


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="python -m agent.runner",
        description="Run isolated Code+DiT Video Creation Agent on CodeDiT-Bench public manifests.",
    )
    ap.add_argument("--manifest", type=Path, default=REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl")
    ap.add_argument("--only", default=None, help="Comma-separated task IDs (e.g. R1_01,R3c_01)")
    ap.add_argument("--task-id", default=None, help="Single task ID shorthand")
    ap.add_argument("--system", required=True, help="System/submission ID (writes to submissions/<system>)")
    ap.add_argument("--profile", choices=["h0", "custom", "ablation"], default="h0")
    ap.add_argument("--mode", choices=list(MODE_INSTRUCTIONS.keys()), default="auto")
    ap.add_argument("--executor", choices=["codex", "openai_agent"], default="codex", help="Agent execution backend")
    ap.add_argument("--model", default=None, help="Model override (Codex -m or openai_agent model ID)")
    ap.add_argument("--sandbox", default="danger-full-access", choices=["read-only", "workspace-write", "danger-full-access"])
    ap.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs" / "agent")
    ap.add_argument("--submissions-dir", type=Path, default=None, help="Override submissions output dir (default: submissions/<system>)")
    ap.add_argument("--fl2va-url", default=DEFAULT_H3_FL2VA_URL)
    ap.add_argument("--ref2va-url", default=DEFAULT_H3_REF2VA_URL)
    ap.add_argument("--inpaint-url", default=DEFAULT_INPAINT_URL)
    ap.add_argument("--allowed-tools", default="all")
    ap.add_argument("--max-dit-calls", type=int, default=4)
    ap.add_argument("--max-dit-usd", type=float, default=3.0)
    ap.add_argument("--budget-hint", default=None)
    ap.add_argument("--timeout-s", type=int, default=1200)
    ap.add_argument("--harness-dir", type=Path, default=None, help="Evolved RSI harness dir (AGENTS_APPEND.md, skills/, lib/)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="Parallel task workers (ThreadPoolExecutor)")
    ap.add_argument("--no-resume", dest="resume", action="store_false", default=True)
    ap.add_argument("--no-blender-mcp", dest="blender_mcp", action="store_false", default=True)
    ap.add_argument("--no-isolate-codex-home", dest="isolate_codex_home", action="store_false", default=True)
    args = ap.parse_args()

    only_ids: list[str] | None = None
    if args.only:
        only_ids = [x.strip() for x in args.only.split(",") if x.strip()]
    elif args.task_id:
        only_ids = [args.task_id.strip()]

    submissions_dir = args.submissions_dir or (REPO_ROOT / "submissions" / args.system)
    results = run_suite(
        manifest_path=args.manifest,
        system_id=args.system,
        runs_root=args.runs_root,
        submissions_dir=submissions_dir,
        only_task_ids=only_ids,
        resume=args.resume,
        workers=args.workers,
        profile=args.profile,
        mode=args.mode,
        executor=args.executor,
        model=args.model,
        sandbox=args.sandbox,
        fl2va_url=args.fl2va_url,
        ref2va_url=args.ref2va_url,
        inpaint_url=args.inpaint_url,
        allowed_tools=args.allowed_tools,
        max_dit_calls=args.max_dit_calls,
        max_dit_usd=args.max_dit_usd,
        budget_hint=args.budget_hint,
        timeout_s=args.timeout_s,
        harness_dir=args.harness_dir,
        blender_mcp=args.blender_mcp,
        isolate_codex_home=args.isolate_codex_home,
        seed=args.seed,
        max_turns=args.max_turns,
    )
    print(json.dumps({"completed_tasks": len(results), "submissions_dir": str(submissions_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
