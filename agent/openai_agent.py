"""Lightweight OpenAI-compatible tool-calling agent executor & RSI proposer.

Works with any Chat Completions API supporting function calling (e.g., Sankuai AIGC gateway
DeepSeek / Kimi, OpenAI, vLLM, etc.) without exposing API keys inside child shell environments.
Emits Codex-compatible `codex_events.jsonl` telemetry so `agent.runner.parse_codex_jsonl()`
tracks tokens, turns, shell commands, and sandbox boundary audits identically to Codex CLI.

Configuration via environment variables (read in controller process ONLY, never forwarded to agent shell):
  - C2V_OPENAI_BASE_URL       : Base URL ending before `/chat/completions`
                                (e.g. `https://aigc.sankuai.com/v1/openai/native`)
  - C2V_OPENAI_API_KEY        : Bearer API key / App ID
  - C2V_OPENAI_API_KEY_FILE   : Alternative path to plain-text or JSON key file
  - C2V_OPENAI_MODEL          : Default model ID (overridden by `--model`)
  - C2V_OPENAI_EXTRA_HEADERS  : Optional JSON dict of extra HTTP headers
  - C2V_OPENAI_MAX_STEPS      : Max tool-calling turns per invocation (default: 28)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a shell command inside the workspace directory. Use this for python3, blender, ffmpeg, dit-tool, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute via /bin/bash -lc"},
                    "timeout_s": {"type": "integer", "description": "Timeout in seconds (default 300, max 900)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the workspace"},
                    "content": {"type": "string", "description": "Full text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a UTF-8 text file inside the workspace (or allowed read-only directory).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside workspace (or absolute path under read-only archive)"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "max_lines": {"type": "integer", "description": "Max lines to read (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a directory inside the workspace (or allowed read-only directory).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')"},
                },
            },
        },
    },
]


def _resolve_api_key() -> str:
    direct = os.environ.get("C2V_OPENAI_API_KEY", "").strip()
    if direct:
        return direct
    kfile = os.environ.get("C2V_OPENAI_API_KEY_FILE", "").strip()
    if kfile:
        p = Path(kfile).expanduser()
        if p.is_file():
            raw = p.read_text(encoding="utf-8").strip()
            if raw.startswith("{"):
                obj = json.loads(raw)
                for k in ("api_key", "OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
                    if obj.get(k):
                        return str(obj[k]).strip()
                env_blk = obj.get("env") or {}
                if env_blk.get("ANTHROPIC_AUTH_TOKEN"):
                    return str(env_blk["ANTHROPIC_AUTH_TOKEN"]).strip()
            return raw
    raise RuntimeError("Missing C2V_OPENAI_API_KEY (or C2V_OPENAI_API_KEY_FILE) for openai_agent executor.")


def _resolve_headers(base_url: str, api_key: str, session_id: str) -> dict[str, str]:
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    extra_raw = os.environ.get("C2V_OPENAI_EXTRA_HEADERS", "").strip()
    if extra_raw:
        headers.update({str(k): str(v) for k, v in json.loads(extra_raw).items()})
    if "aigc.sankuai.com" in base_url.lower():
        headers.setdefault("x-context-provider", "tokrouter")
        headers.setdefault("M-TransferContext-INF-CELL", "gray-release-friday-offline")
        headers["M-TraceId"] = uuid.uuid4().hex
        headers["Mt-Session-Id"] = session_id
    return headers


def _safe_resolve(raw_path: str, work_dir: Path, *, readonly_roots: list[Path] | None = None, write: bool = False) -> Path:
    wd = work_dir.resolve()
    p = Path(raw_path)
    target = p.resolve() if p.is_absolute() else (wd / p).resolve()
    if target.is_relative_to(wd):
        return target
    if not write and readonly_roots:
        for rr in readonly_roots:
            if target.is_relative_to(rr.resolve()):
                return target
    raise PermissionError(f"Path outside allowed workspace: {raw_path}")


def _chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    session_id: str,
    max_tokens: int = 8192,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }
    if "kimi" in model.lower():
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens

    last_err: Exception | None = None
    for attempt in range(1, 5):
        headers = _resolve_headers(base_url, api_key, session_id)
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=20.0), trust_env=False) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(min(15.0, 2.0 * attempt))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Chat completion HTTP {resp.status_code}: {resp.text[:500]}")
            return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < 4:
                time.sleep(min(10.0, 1.5 * attempt))
                continue
            raise
    raise RuntimeError(f"Chat completion failed: {last_err}")


def run_openai_tool_agent(
    *,
    work_dir: Path,
    prompt: str,
    env: dict[str, str],
    events_path: Path,
    last_msg_path: Path,
    model: str | None = None,
    sandbox: str = "workspace-write",
    timeout_s: int = 1200,
    readonly_roots: list[Path] | None = None,
    allow_shell: bool = True,
    max_steps: int | None = None,
) -> tuple[int, bool, str]:
    """Run an OpenAI-compatible tool-calling agent inside `work_dir`, writing Codex-compatible JSONL logs."""
    work_dir = Path(work_dir).resolve()
    rr_resolved = [Path(r).resolve() for r in (readonly_roots or [])]
    base_url = os.environ.get("C2V_OPENAI_BASE_URL", "https://aigc.sankuai.com/v1/openai/native").strip()
    api_key = _resolve_api_key()
    resolved_model = (model or os.environ.get("C2V_OPENAI_MODEL", "")).strip()
    if not resolved_model:
        raise RuntimeError("Missing model name for openai_agent (pass --model or set C2V_OPENAI_MODEL).")

    steps_limit = max_steps or int(os.environ.get("C2V_OPENAI_MAX_STEPS", "28"))
    session_id = uuid.uuid4().hex[:16]
    t_start = time.monotonic()
    timed_out = False
    stderr_lines: list[str] = []

    agents_md_path = work_dir / "AGENTS.md"
    sys_parts = [
        "You are an autonomous software & video-creation engineer operating strictly inside the current workspace directory (`./`).",
        "Use the provided tools (`write_file`, `read_file`, `list_files`, `run_shell`) to inspect assets, write scripts, invoke tools, verify decoded outputs, and complete the assignment.",
        "Never fabricate tool outputs; always run commands and inspect results before concluding.",
    ]
    if agents_md_path.is_file():
        sys_parts.append("\n" + agents_md_path.read_text(encoding="utf-8"))
    system_prompt = "\n".join(sys_parts)

    active_tools = TOOLS_SCHEMA if allow_shell else [t for t in TOOLS_SCHEMA if t["function"]["name"] != "run_shell"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    last_text = ""
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("w", encoding="utf-8") as ev_fh:
        def _emit(obj: dict[str, Any]) -> None:
            ev_fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            ev_fh.flush()

        _emit({"type": "thread.started", "thread_id": f"openai_{session_id}", "model": resolved_model})

        try:
            for step in range(1, steps_limit + 1):
                elapsed = time.monotonic() - t_start
                remaining = timeout_s - elapsed
                if remaining <= 10.0:
                    timed_out = True
                    stderr_lines.append(f"[openai_agent] Timed out after {elapsed:.1f}s (limit={timeout_s}s).")
                    break

                data = _chat_completion(
                    base_url=base_url,
                    api_key=api_key,
                    model=resolved_model,
                    messages=messages,
                    tools=active_tools,
                    session_id=session_id,
                    timeout_s=min(240.0, max(30.0, remaining)),
                )
                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                cached_tok = int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    or usage.get("cached_input_tokens")
                    or 0
                )
                out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                _emit({
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": in_tok,
                        "cached_input_tokens": cached_tok,
                        "output_tokens": out_tok,
                    },
                })

                choices = data.get("choices") or []
                if not choices:
                    stderr_lines.append(f"[openai_agent] Empty choices on step {step}: {str(data)[:400]}")
                    return 1, False, "\n".join(stderr_lines)

                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls") or []

                assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_entry["tool_calls"] = tool_calls
                messages.append(assistant_entry)

                if content:
                    last_text = str(content)
                    _emit({"type": "item.completed", "item": {"type": "agent_message", "text": last_text}})

                if not tool_calls:
                    break

                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{step}")
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError as exc:
                        tool_out = f"ERROR: invalid JSON arguments: {exc}"
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})
                        continue

                    try:
                        if fname == "write_file":
                            target = _safe_resolve(str(args["path"]), work_dir, write=True)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(str(args["content"]), encoding="utf-8")
                            tool_out = f"Wrote {len(str(args['content']))} chars to {target.relative_to(work_dir)}"
                        elif fname == "read_file":
                            target = _safe_resolve(str(args["path"]), work_dir, readonly_roots=rr_resolved, write=False)
                            if not target.is_file():
                                tool_out = f"ERROR: file not found: {args['path']}"
                            else:
                                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                                s_line = max(1, int(args.get("start_line") or 1))
                                m_lines = max(1, min(400, int(args.get("max_lines") or 200)))
                                chunk = lines[s_line - 1 : s_line - 1 + m_lines]
                                numbered = "\n".join(f"{s_line + i}: {ln}" for i, ln in enumerate(chunk))
                                tool_out = f"Lines {s_line}-{s_line + len(chunk) - 1} of {len(lines)}:\n{numbered}"[:10000]
                        elif fname == "list_files":
                            target = _safe_resolve(str(args.get("path") or "."), work_dir, readonly_roots=rr_resolved, write=False)
                            if not target.is_dir():
                                tool_out = f"ERROR: not a directory: {args.get('path')}"
                            else:
                                entries = sorted(
                                    str(p.relative_to(target))
                                    for p in target.rglob("*")
                                    if p.is_file() and "__pycache__" not in p.parts
                                )[:200]
                                tool_out = "\n".join(entries) if entries else "(empty directory)"
                        elif fname == "run_shell" and allow_shell:
                            cmd_str = str(args["command"])
                            rem_now = max(5.0, timeout_s - (time.monotonic() - t_start))
                            cmd_to = min(float(args.get("timeout_s") or 300), 900.0, rem_now)
                            _emit({"type": "item.completed", "item": {"type": "command_execution", "command": cmd_str}})
                            try:
                                proc = subprocess.run(
                                    ["/bin/bash", "-lc", cmd_str],
                                    cwd=str(work_dir),
                                    env=env,
                                    capture_output=True,
                                    text=True,
                                    timeout=cmd_to,
                                )
                                out_txt = (proc.stdout or "")[-6000:]
                                err_txt = (proc.stderr or "")[-3000:]
                                tool_out = f"exit_code={proc.returncode}\nSTDOUT:\n{out_txt}\nSTDERR:\n{err_txt}"
                            except subprocess.TimeoutExpired as exc:
                                tool_out = f"ERROR: shell command timed out after {cmd_to:.1f}s"
                                if time.monotonic() - t_start >= timeout_s - 5.0:
                                    timed_out = True
                        else:
                            tool_out = f"ERROR: unsupported tool '{fname}'"
                    except Exception as exc:
                        tool_out = f"ERROR: {type(exc).__name__}: {exc}"

                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out[:10000]})
                    if timed_out:
                        break
                if timed_out:
                    break
        except Exception as exc:
            stderr_lines.append(f"[openai_agent] Fatal error: {type(exc).__name__}: {exc}")
            last_msg_path.write_text(last_text, encoding="utf-8")
            return 1, timed_out, "\n".join(stderr_lines)

    last_msg_path.write_text(last_text, encoding="utf-8")
    exit_code = 124 if timed_out else 0
    return exit_code, timed_out, "\n".join(stderr_lines)


def run_openai_proposer(
    *,
    prompt: str,
    archive_root: Path,
    output_harness_dir: Path,
    candidate_id: str = "candidate",
    model: str | None = None,
    timeout_s: int = 600,
    visual_attachments: list[Path] | None = None,
) -> dict[str, Any]:
    """Run the OpenAI-compatible tool agent as an outer-loop Meta-Harness RSI Proposer."""
    output_harness_dir.mkdir(parents=True, exist_ok=True)
    log_dir = archive_root / "_proposer_logs" / candidate_id
    log_dir.mkdir(parents=True, exist_ok=True)
    events_path = log_dir / "proposer_events.jsonl"
    last_msg_path = log_dir / "proposer_last_message.txt"

    safe_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "TMPDIR", "LANG", "LC_ALL")}
    exit_code, timed_out, stderr_text = run_openai_tool_agent(
        work_dir=output_harness_dir,
        prompt=prompt,
        env=safe_env,
        events_path=events_path,
        last_msg_path=last_msg_path,
        model=model,
        timeout_s=timeout_s,
        readonly_roots=[archive_root],
        allow_shell=False,
        max_steps=20,
    )
    if stderr_text:
        (log_dir / "proposer_stderr.log").write_text(stderr_text, encoding="utf-8")
    if exit_code != 0:
        raise RuntimeError(f"OpenAI Proposer exited with code {exit_code} (timed_out={timed_out}): {stderr_text[-400:]}")

    prop_path = output_harness_dir / "proposal.json"
    if prop_path.is_file():
        return json.loads(prop_path.read_text(encoding="utf-8"))
    return {
        "hypothesis": "(proposal.json omitted by proposer)",
        "target_bottleneck_axis": "precision",
        "changes_summary": "See harness diff",
    }
