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
import re
from typing import Any, Callable

from agent.openai_agent import run_openai_proposer
from agent.runner import prepare_isolated_codex_home
from rsi.archive import RSIArchive

_VISUAL_TASK_RE = re.compile(r"^(R(?:1|2|3[a-d])_[0-9]{2}_t[0-9]+)")


def select_balanced_visual_attachments(
    archive: RSIArchive,
    parent_entry: dict[str, Any] | None,
    *,
    max_images: int = 8,
) -> list[Path]:
    """Select multimodal failure plates round-robin across distinct weak (task, turn) entries.

    Prevents alphabetical truncation from starving later tasks (e.g. R3c/R3d) of visual input.
    Prioritizes main contact sheets / before-after comparison plates before ROI crops, and
    orders tasks by failure severity when `eval_dev/rsi_summary.json` is available.
    """
    if not parent_entry or max_images <= 0:
        return []

    raw_rel = list(parent_entry.get("visual_failures") or [])
    if not raw_rel:
        return []

    # Optional severity order from parent's rsi_summary.json (worst joint_score / most violations first)
    severity_order: list[str] = []
    parent_id = str(parent_entry.get("candidate_id") or "")
    summary_path = archive.root / parent_id / "eval_dev" / "rsi_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            weak = list(summary.get("weak_records") or [])
            weak.sort(
                key=lambda r: (
                    bool(r.get("upstream_turn_failed")),
                    -len(r.get("constraint_violations") or []),
                    float(r["joint_score"]) if isinstance(r.get("joint_score"), (int, float)) else -1.0,
                    str(r.get("task_id") or ""),
                    int(r.get("turn_id") or 1),
                )
            )
            for rec in weak:
                key = f"{rec.get('task_id')}_t{rec.get('turn_id')}"
                if key not in severity_order:
                    severity_order.append(key)
        except Exception:
            severity_order = []

    def _plate_priority(path: Path) -> tuple[int, str]:
        name = path.name.lower()
        if "before_after" in name:
            return (0, name)
        if "_roi" not in name:
            return (1, name)
        return (2, name)

    grouped: dict[str, list[Path]] = {}
    for rel_img in raw_rel:
        abs_img = archive.root / rel_img
        if not abs_img.is_file():
            continue
        m = _VISUAL_TASK_RE.match(abs_img.name)
        gkey = m.group(1) if m else abs_img.stem
        grouped.setdefault(gkey, []).append(abs_img)

    for gkey in grouped:
        grouped[gkey].sort(key=_plate_priority)

    ordered_keys: list[str] = [k for k in severity_order if k in grouped]
    for k in sorted(grouped):
        if k not in ordered_keys:
            ordered_keys.append(k)

    selected: list[Path] = []
    seen: set[Path] = set()
    round_idx = 0
    while len(selected) < max_images:
        added_any = False
        for gkey in ordered_keys:
            bucket = grouped[gkey]
            if round_idx < len(bucket):
                cand = bucket[round_idx]
                if cand not in seen:
                    selected.append(cand)
                    seen.add(cand)
                    added_any = True
                    if len(selected) >= max_images:
                        break
        if not added_any:
            break
        round_idx += 1
    return selected


def build_proposer_prompt(
    *,
    archive: RSIArchive,
    parent_id: str,
    candidate_id: str,
    output_harness_dir: Path,
    prior_gate_violations: list[str] | None = None,
    max_visual_refs: int = 12,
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

    visual_paths = [
        str(p)
        for p in select_balanced_visual_attachments(archive, parent, max_images=max_visual_refs)
    ]

    # Cross-candidate Pareto elite references (GEPA/DGM-style recombination across all prior candidates)
    pareto_lines: list[str] = []
    pareto_path = archive.root / "per_task_best.json"
    if pareto_path.is_file():
        try:
            pdata = json.loads(pareto_path.read_text(encoding="utf-8")).get("per_task_best") or {}
            for rec_key, info in sorted(pdata.items()):
                bcid = str(info.get("best_candidate_id") or "")
                if bcid and bcid != parent_id:
                    pareto_lines.append(
                        f"- `{rec_key}`: best=`{bcid}` (workflow=`{info.get('workflow')}`, "
                        f"joint_pass={info.get('joint_pass')}, score={info.get('joint_score')}, "
                        f"harness=`{archive.root / str(info.get('harness_relpath') or '')}`)"
                    )
        except Exception:
            pareto_lines = []

    pareto_block = ""
    if pareto_lines:
        pareto_block = (
            "\n## Cross-Candidate Pareto Elites (Non-Parent Candidates That Beat Parent on Specific Dev Tasks)\n"
            f"- Full map: `{pareto_path}`\n"
            + "\n".join(pareto_lines[:10])
            + "\nConsider recombining useful `skills/`, `lib/`, or `hooks/` from these elites while preserving full coverage.\n"
        )

    # Recent non-parent candidate regression/improvement diffs vs parent (learn from failed attempts!)
    recent_diff_lines: list[str] = []
    for c in reversed(candidates[-4:]):
        cid_other = str(c.get("candidate_id") or "")
        if cid_other == parent_id or c.get("status") not in ("evaluated", "promoted"):
            continue
        diffs = archive.compute_parent_diff(cid_other, parent_id)
        if diffs:
            compact = ", ".join(
                f"{d['task_turn']}:{d.get('direction') or d.get('status')}({d.get('workflow_shift', '')} {d.get('score_shift', '')})".strip()
                for d in diffs[:6]
            )
            recent_diff_lines.append(f"- `{cid_other}` vs `{parent_id}`: {compact}")
    diff_block = ""
    if recent_diff_lines:
        diff_block = "\n## Recent Candidate Diffs vs Parent\n" + "\n".join(recent_diff_lines) + "\n"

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
{pareto_block}{diff_block}{gate_retry_block}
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
2. `AGENTS_APPEND.md` (optional, <= 12,000 chars): concise, high-leverage general guidance appended to the executor's `AGENTS.md` (e.g., how to select among the available local and generative tools based on request properties, when to consult modular files in `skills/`, and how to verify outputs before finishing).
3. `skills/` (optional): modular, reusable skill markdown files you design from scratch (or refine from prior archive candidates) for recurring capability patterns or failure modes observed in the dev traces and visual failure plates. Choose your own structure and filenames purely from empirical evidence—do NOT hardcode specific benchmark tasks.
4. `lib/` (optional): general-purpose, syntax-clean, pure-local Python utility modules (e.g., deterministic compositing, geometry/motion verification, image/video inspection helpers) that the executor can import. You may inspect and reuse effective `lib/`, `skills/`, or `hooks/` components from ANY prior candidate in `{archive.root}` (including non-promoted runs), while fixing whatever caused earlier regressions or timeouts.
5. `hooks/preflight.py` (optional, pure-local Python CLI): deterministic pre-submission verifier taking a video path (`python3 ./hooks/preflight.py ./final.mp4`), exiting `0` if local checks pass or non-zero with concrete diagnostics (e.g., decode/duration/fps, frozen-frame check, text legibility, outside-mask edit preservation). Audited by Gatekeeper Critic under the same no-network/no-leakage rules as `lib/`.

## Strict Anti-Overfitting, Anti-Leakage & Immutable-Tools Rules (Enforced by Gatekeeper Critic)
- Distinguish **single-task overfitting (FORBIDDEN)** from **generalizable capability patterns (ENCOURAGED)**:
  - NEVER mention specific benchmark task IDs (like `R1_01`, `R3c_01`) or copy verbatim task prompts into `AGENTS_APPEND.md`, `skills/`, or `lib/`.
  - DO synthesize reusable, generalizable routing rules, execution skills, and local verification helpers grounded strictly in the observed dev failure patterns.
- NEVER reference benchmark internals (`tasks/`, `eval/`, `schema/`, `rsi_archive/`, `physics_ref`).
- NEVER modify, reinstall, wrap, or bypass the underlying benchmark tools (Blender, `dit-tool`, H3 endpoints `/v1/videos` or `/v1/inpaint`, or external cloud APIs). All generative calls MUST go through the fixed `dit-tool` CLI; `lib/*.py` must be pure local utilities (no network/HTTP imports).
- NEVER modify or inspect controller environment variables (`C2V_LEDGER_PATH`, `CODEX_HOME`, `C2V_ALLOWED_TOOLS`, `C2V_H3_*`).
- Every improvement MUST be a generalizable engineering capability (tool-selection policy, reusable modular skills, local helper/verification library, or runtime/edit discipline).

Inspect the parent's `rsi_summary.json` (noting `upstream_turn_failed` so you separate Turn-1 root causes from Turn-2 cascades), inspect raw traces and failure images across ALL weak tasks as well as prior candidates in `{archive.root}`, diagnose the highest-leverage failure mode(s), and write `{candidate_id}` cleanly into `{output_harness_dir}`.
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
    for img in (visual_attachments or [])[:8]:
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
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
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
    proposer_backend: str = "codex",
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
    visual_attachments = select_balanced_visual_attachments(archive, parent_entry, max_images=8)

    if proposer_fn is not None:
        fn = proposer_fn
    elif proposer_backend == "openai_agent":
        fn = run_openai_proposer
    else:
        fn = _default_codex_proposer
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "archive_root": archive.root,
        "output_harness_dir": output_harness_dir,
        "model": model,
        "timeout_s": timeout_s,
        "visual_attachments": visual_attachments,
    }
    if fn in (_default_codex_proposer, run_openai_proposer):
        kwargs["candidate_id"] = candidate_id
    proposal = fn(**kwargs)
    return proposal
