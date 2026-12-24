"""Multimodal Meta-Harness Proposer for CodeDiT-Bench RSI.

Reads ONLY the Dev `rsi_archive/` filesystem (prior harness source code, raw execution traces,
structured `rsi_feedback`, and multimodal visual failure plates `contact_sheet` / `1:1 ROI` /
`BEFORE-AFTER`), diagnoses the primary bottleneck axis, and proposes a clean generalizable
candidate harness `H_{k+1}` (`AGENTS_APPEND.md`, `skills/`, `lib/`, `proposal.json`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from agent.runner import prepare_isolated_codex_home
from rsi.archive import RSIArchive


def build_proposer_prompt(
    *,
    archive: RSIArchive,
    parent_id: str,
    candidate_id: str,
    output_harness_dir: Path,
    prior_gate_violations: list[str] | None = None,
    max_visual_refs: int = 8,
) -> str:
    """Build the Meta-Harness Proposer prompt with filesystem pointers to dev archive & visual failures."""
    candidates = archive.list_candidates()
    parent = next((c for c in candidates if c.get("candidate_id") == parent_id), None)

    history_lines: list[str] = []
    for c in candidates[-6:]:
        m = c.get("metrics") or {}
        history_lines.append(
            f"- `{c['candidate_id']}` (parent=`{c.get('parent_id')}`, status=`{c['status']}`): "
            f"joint_pass={m.get('joint_pass_rate')}, zero_viol={m.get('zero_violation_rate')}, "
            f"min_axis={m.get('mean_bottleneck_score')}, score={m.get('mean_joint_or_track1')}, "
            f"dit_frac={m.get('mean_dit_pixel_fraction')}, bottlenecks={c.get('bottleneck_counts')}"
        )

    visual_paths: list[str] = []
    if parent:
        for rel_img in (parent.get("visual_failures") or [])[:max_visual_refs]:
            abs_img = archive.root / rel_img
            if abs_img.is_file():
                visual_paths.append(str(abs_img))

    gate_retry_block = ""
    if prior_gate_violations:
        gate_retry_block = (
            "\n## CRITICAL: Previous Draft Was Rejected by Gatekeeper Critic\n"
            "Fix ALL of the following violations before saving your revised harness:\n"
            + "\n".join(f"- {v}" for v in prior_gate_violations)
            + "\n"
        )

    visual_block = (
        "\n".join(f"- `{p}`" for p in visual_paths)
        if visual_paths
        else "- (No visual failure plates recorded yet)"
    )

    return f"""# Meta-Harness RSI Proposer Assignment

You are the outer-loop **Harness Engineer** proposing candidate **`{candidate_id}`** evolved from parent **`{parent_id}`**.

## Read-Only Dev Archive (Inspect Freely)
- Archive root: `{archive.root}`
- Leaderboard: `{archive.root / 'leaderboard.md'}`
- Parent directory: `{archive.root / parent_id}`
  - Parent harness source: `{archive.root / parent_id / 'harness'}`
  - Parent evaluation summary & structured `rsi_feedback`: `{archive.root / parent_id / 'eval_dev' / 'rsi_summary.json'}`
  - Parent raw execution traces (agent scripts, `dit_ledger.jsonl`, `codex_events.jsonl`): `{archive.root / parent_id / 'traces'}`
  - Parent multimodal failure plates (contact sheets, 1:1 ROI crops, BEFORE/AFTER edit plates):
{visual_block}

## Recent Lineage
{chr(10).join(history_lines) or '- (No prior candidates)'}
{gate_retry_block}
## Target Output Directory (Write ONLY Here)
Write the complete candidate harness `{candidate_id}` into: `{output_harness_dir}`

Allowed deliverables inside `{output_harness_dir}`:
1. `proposal.json` (REQUIRED): JSON with keys:
   - `"candidate_id"`: `"{candidate_id}"`
   - `"parent_id"`: `"{parent_id}"`
   - `"target_bottleneck_axis"`: one of `"precision" | "presentation" | "temporal" | "seam" | "preservation" | "causality"`
   - `"hypothesis"`: concrete falsifiable hypothesis explaining what root cause you saw in traces/images and why this harness change fixes it
   - `"changes_summary"`: concise bullet summary of what changed from `{parent_id}`
   - `"expected_impact"`: expected shift in metrics/axes
2. `AGENTS_APPEND.md` (optional, <= 12,000 chars): concise, high-leverage **task-pattern routing table** (mapping request characteristics to the right workflow & matching skill file), plus global verification/edit discipline appended to the executor's `AGENTS.md`.
3. `skills/` (optional, STRONGLY ENCOURAGED): modular **task-pattern-specific** skill markdown files targeting distinct capability families observed in the failures (e.g., `skills/photoreal_physics_proxy.md` for quantitative physics in photoreal scenes via code/3D proxy -> `dit-tool ref2v`, `skills/photoreal_hud_compositing.md` for real footage + crisp HUD overlays, `skills/keyframe_locked_morph.md` for start/end locked transitions via `dit-tool fl2v`, `skills/local_edit_preservation.md` for multi-turn zero-drift edits, `skills/cad_typography_precision.md` for pure deterministic graphics/kinematics/OCR).
4. `lib/` (optional): general-purpose, syntax-clean, pure-local Python utility modules (e.g., `lib/compositing.py`, `lib/precision_checks.py`, `lib/review_images.py`) that the executor can import.

## Strict Anti-Overfitting, Anti-Leakage & Immutable-Tools Rules (Enforced by Gatekeeper Critic)
- Distinguish **single-task overfitting (FORBIDDEN)** from **task-pattern/paradigm-specific skills (ENCOURAGED)**:
  - NEVER mention specific benchmark task IDs (like `R1_01`, `R3c_01`) or copy verbatim task prompts into `AGENTS_APPEND.md`, `skills/`, or `lib/`.
  - DO design reusable, generalizable skills per task pattern / failure mode (e.g., photoreal physical simulation, HUD overlay compositing, multi-turn local preservation, precision kinematics/OCR) and route to them via `AGENTS_APPEND.md`.
- NEVER reference benchmark internals (`tasks/`, `eval/`, `schema/`, `rsi_archive/`, `physics_ref`).
- NEVER modify, reinstall, wrap, or bypass the underlying benchmark tools (Blender, `dit-tool`, H3 endpoints `/v1/videos` or `/v1/inpaint`, or external cloud APIs). All generative calls MUST go through the fixed `dit-tool` CLI; `lib/*.py` must be pure local utilities (no network/HTTP imports).
- NEVER modify or inspect controller environment variables (`C2V_LEDGER_PATH`, `CODEX_HOME`, `C2V_ALLOWED_TOOLS`, `C2V_H3_*`).
- Every improvement MUST be a generalizable engineering capability (task-pattern routing & specialized skills, reusable local helper library, self-verification checklist, or anti-drift edit discipline).

Inspect the parent's `rsi_summary.json`, inspect the raw traces and failure images across ALL weak tasks, identify the highest-leverage bottleneck(s) (including workflow routing mismatches such as pure CG on photoreal tasks or missing local preservation on edit turns), and write `{candidate_id}` cleanly into `{output_harness_dir}`.
"""


ProposerFn = Callable[..., dict[str, Any]]


def _default_codex_proposer(
    *,
    prompt: str,
    archive_root: Path,
    output_harness_dir: Path,
    candidate_id: str = "candidate",
    model: str | None = None,
    timeout_s: int = 600,
    visual_attachments: list[Path] | None = None,
) -> dict[str, Any]:
    """Run an isolated Codex CLI proposer session with read-only access to dev archive."""
    output_harness_dir.mkdir(parents=True, exist_ok=True)
    isolated_home = prepare_isolated_codex_home(enable_blender_mcp=False)
    log_dir = archive_root / "_proposer_logs" / candidate_id
    log_dir.mkdir(parents=True, exist_ok=True)
    events_path = log_dir / "proposer_events.jsonl"
    last_msg_path = log_dir / "proposer_last_message.txt"

    cmd = [
        "codex", "exec",
        "--json",
        "-C", str(output_harness_dir),
        "--skip-git-repo-check",
        "-s", "workspace-write",
        "-o", str(last_msg_path),
    ]
    if model:
        cmd.extend(["-m", model])
    for img in (visual_attachments or [])[:4]:
        if img.is_file():
            cmd.extend(["-i", str(img)])
    # Pass prompt via stdin ('-') so clap's `-i <IMAGE>...` never swallows the prompt string.
    cmd.append("-")

    base_path = os.environ.get("PATH", "/usr/bin:/bin")
    env = {"PATH": f"/opt/homebrew/bin:/usr/local/bin:{base_path}", "CODEX_HOME": str(isolated_home)}
    for k in (
        "HOME",
        "USER",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
    ):
        if k in os.environ:
            env[k] = os.environ[k]

    try:
        with events_path.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(
                cmd,
                cwd=str(output_harness_dir),
                env=env,
                input=prompt,
                stdout=fh,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
        if proc.stderr:
            (log_dir / "proposer_stderr.log").write_text(proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            err_tail = (proc.stderr or "")[-600:]
            raise RuntimeError(f"Proposer Codex CLI exited with code {proc.returncode}: {err_tail}")
    finally:
        shutil.rmtree(isolated_home, ignore_errors=True)

    prop_path = output_harness_dir / "proposal.json"
    if prop_path.is_file():
        return json.loads(prop_path.read_text(encoding="utf-8"))
    return {
        "hypothesis": "(proposal.json omitted by proposer)",
        "target_bottleneck_axis": "precision",
        "changes_summary": "See harness diff",
    }


def propose_candidate(
    *,
    archive: RSIArchive,
    parent_id: str,
    candidate_id: str,
    output_harness_dir: Path,
    prior_gate_violations: list[str] | None = None,
    model: str | None = None,
    timeout_s: int = 600,
    proposer_fn: ProposerFn | None = None,
) -> dict[str, Any]:
    """Generate a candidate harness `H_{k+1}` by copying parent harness as base and invoking Proposer."""
    output_harness_dir = Path(output_harness_dir).expanduser().resolve()
    if output_harness_dir.exists():
        shutil.rmtree(output_harness_dir)
    output_harness_dir.mkdir(parents=True, exist_ok=True)

    # Seed output_harness_dir with parent's harness files so Proposer iterates cleanly instead of rewriting from scratch.
    parent_harness = archive.root / parent_id / "harness"
    if parent_harness.is_dir():
        for item in parent_harness.iterdir():
            if item.name == "proposal.json":
                continue
            dst = output_harness_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dst)

    prompt = build_proposer_prompt(
        archive=archive,
        parent_id=parent_id,
        candidate_id=candidate_id,
        output_harness_dir=output_harness_dir,
        prior_gate_violations=prior_gate_violations,
    )

    parent_entry = next((c for c in archive.list_candidates() if c.get("candidate_id") == parent_id), None)
    visual_attachments: list[Path] = []
    if parent_entry:
        for rel_img in (parent_entry.get("visual_failures") or [])[:4]:
            p = archive.root / rel_img
            if p.is_file():
                visual_attachments.append(p)

    fn = proposer_fn or _default_codex_proposer
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "archive_root": archive.root,
        "output_harness_dir": output_harness_dir,
        "model": model,
        "timeout_s": timeout_s,
        "visual_attachments": visual_attachments,
    }
    if fn is _default_codex_proposer:
        kwargs["candidate_id"] = candidate_id
    proposal = fn(**kwargs)
    return proposal
