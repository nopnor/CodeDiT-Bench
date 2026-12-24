"""Adapter converting isolated agent turn outputs into CodeDiT-Bench schema-valid submissions.

Emits `<task_id>_t<turn_id>.mp4` and `<task_id>_t<turn_id>.json` strictly validated against
`schema/submission.schema.json`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import jsonschema

from agent.cost_ledger import (
    estimate_dit_pixel_fraction,
    map_workflow_to_schema_code,
    read_entries,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_SCHEMA_PATH = REPO_ROOT / "schema" / "submission.schema.json"


def load_submission_schema() -> dict[str, Any]:
    return json.loads(SUBMISSION_SCHEMA_PATH.read_text(encoding="utf-8"))


def count_code_lines(workspace_dir: Path, code_files: list[str]) -> int:
    total = 0
    for rel in code_files:
        p = workspace_dir / rel
        if not p.is_file() or p.suffix.lower() not in {".py", ".js", ".ts", ".html", ".sh", ".svg"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        total += sum(1 for ln in text.splitlines() if ln.strip())
    return total


def build_submission_record(
    *,
    task_id: str,
    turn_id: int,
    system_id: str,
    video_filename: str,
    turn_summary: dict[str, Any],
    ledger_path: Path | None = None,
    workspace_dir: Path | None = None,
    seed: int = 42,
    workflow_override: str | None = None,
    frames_reused_from_prev_turn: float | None = None,
) -> dict[str, Any]:
    """Build a schema-valid CodeDiT-Bench submission record from an agent turn summary."""
    dit_stats = turn_summary.get("dit") or {}
    codex_stats = turn_summary.get("codex") or {}
    video_info = turn_summary.get("final_video") or {}
    mode = str(turn_summary.get("mode") or "auto")
    inferred_wf = str(turn_summary.get("inferred_workflow") or dit_stats.get("inferred_workflow") or "pure_code")

    workflow = workflow_override or map_workflow_to_schema_code(inferred_wf, mode=mode)
    entries = read_entries(ledger_path) if (ledger_path and ledger_path.is_file()) else []

    final_frames = int(video_info.get("frame_count") or 0)
    dit_calls = int(dit_stats.get("dit_calls_ok") or 0)
    dit_frames_generated = int(dit_stats.get("dit_frames_generated") or 0)
    dit_pixel_fraction = estimate_dit_pixel_fraction(
        entries,
        inferred_wf,
        final_frames=final_frames,
        dit_frames_generated=dit_frames_generated,
    )

    code_files = list(turn_summary.get("code_files_created") or [])
    code_lines = (
        count_code_lines(workspace_dir, code_files)
        if (workspace_dir and workspace_dir.is_dir())
        else int(turn_summary.get("code_lines") or 0)
    )

    compute_proxy: dict[str, Any] = {
        "dit_calls": max(0, dit_calls),
        "dit_frames_generated": max(0, dit_frames_generated),
        "dit_pixel_fraction": round(max(0.0, min(1.0, float(dit_pixel_fraction))), 4),
        "code_iterations": max(0, int(codex_stats.get("turns") or codex_stats.get("num_shell_commands") or 0)),
        "code_lines": max(0, int(code_lines)),
        "llm_tokens_in": max(0, int(codex_stats.get("input_tokens") or 0)),
        "llm_tokens_out": max(0, int(codex_stats.get("output_tokens") or 0)),
    }
    if turn_id >= 2:
        if frames_reused_from_prev_turn is None:
            reused = 1.0 if dit_calls == 0 else max(0.0, 1.0 - float(dit_pixel_fraction))
        else:
            reused = float(frames_reused_from_prev_turn)
        compute_proxy["frames_reused_from_prev_turn"] = round(max(0.0, min(1.0, reused)), 4)

    record: dict[str, Any] = {
        "task_id": task_id,
        "workflow": workflow,
        "system": system_id,
        "seed": int(seed),
        "turn_id": int(turn_id),
        "video_path": video_filename,
        "compute_proxy": compute_proxy,
    }

    if workspace_dir and workspace_dir.is_dir():
        record["source_project"] = str(workspace_dir)

    width = int(video_info.get("width") or 0)
    height = int(video_info.get("height") or 0)
    fps = float(video_info.get("fps") or 0.0)
    if width >= 1 and height >= 1 and final_frames >= 1 and fps >= 1.0:
        record["video_meta"] = {
            "width": width,
            "height": height,
            "frames": final_frames,
            "fps": round(fps, 3),
        }

    record["infra_meta"] = {
        "model": str(turn_summary.get("model") or "codex"),
        "gpu_seconds": round(max(0.0, float(dit_stats.get("dit_gpu_seconds") or 0.0)), 3),
        "wall_seconds": round(max(0.0, float(turn_summary.get("total_wall_time_s") or 0.0)), 3),
    }

    validate_submission_record(record)
    return record


def validate_submission_record(record: dict[str, Any]) -> None:
    schema = load_submission_schema()
    jsonschema.validate(instance=record, schema=schema)


def export_turn_submission(
    *,
    submissions_dir: Path,
    task_id: str,
    turn_id: int,
    system_id: str,
    video_src: Path,
    turn_summary: dict[str, Any],
    ledger_path: Path | None = None,
    workspace_dir: Path | None = None,
    seed: int = 42,
    workflow_override: str | None = None,
    frames_reused_from_prev_turn: float | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Copy turn MP4 and write schema-validated JSON into `submissions_dir`."""
    submissions_dir.mkdir(parents=True, exist_ok=True)
    video_name = f"{task_id}_t{turn_id}.mp4"
    json_name = f"{task_id}_t{turn_id}.json"
    video_dst = submissions_dir / video_name
    json_dst = submissions_dir / json_name

    if not video_src.is_file():
        raise FileNotFoundError(f"Cannot export submission; video not found: {video_src}")
    if video_src.resolve() != video_dst.resolve():
        shutil.copy2(video_src, video_dst)

    record = build_submission_record(
        task_id=task_id,
        turn_id=turn_id,
        system_id=system_id,
        video_filename=video_name,
        turn_summary=turn_summary,
        ledger_path=ledger_path,
        workspace_dir=workspace_dir,
        seed=seed,
        workflow_override=workflow_override,
        frames_reused_from_prev_turn=frames_reused_from_prev_turn,
    )
    json_dst.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return video_dst, json_dst, record
