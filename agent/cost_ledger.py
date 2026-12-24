"""Unified cost, latency, frame-count, and workflow telemetry ledger for CodeDiT-Bench agent runs."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Reference compute rates (informational; excluded from primary capability ranking in CodeDiT-Bench).
DEFAULT_GPU_USD_PER_HOUR = float(os.environ.get("C2V_GPU_USD_PER_HOUR", "1.80"))
DEFAULT_NUM_GPUS = int(os.environ.get("C2V_H3_NUM_GPUS", "4"))

DEFAULT_LLM_PRICING_PER_1M = {
    "input": float(os.environ.get("C2V_LLM_INPUT_USD_PER_1M", "2.50")),
    "cached_input": float(os.environ.get("C2V_LLM_CACHED_USD_PER_1M", "0.25")),
    "output": float(os.environ.get("C2V_LLM_OUTPUT_USD_PER_1M", "10.00")),
}

DIT_TOOLS = {"t2v", "i2v", "fl2v", "ref2v", "inpaint"}
COMPOSE_TOOLS = {"concat", "overlay", "audio"}


@dataclass
class LedgerEntry:
    tool: str
    status: str  # "ok" | "error" | "blocked"
    wall_time_s: float
    timestamp: float = field(default_factory=time.time)
    inference_time_s: float | None = None
    num_gpus: int = 0
    gpu_seconds: float = 0.0
    estimated_usd: float = 0.0
    cost_basis: str = "none"  # "measured_inference_s" | "fallback_wall_s" | "none"
    peak_memory_mb: float | None = None
    video_duration_s: float | None = None
    frames_generated: int | None = None
    resolution: str | None = None
    output_path: str | None = None
    input_paths: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    job_id: str | None = None
    error: str | None = None


def compute_dit_cost_with_basis(
    inference_time_s: float | None,
    wall_time_s: float,
    num_gpus: int = DEFAULT_NUM_GPUS,
    gpu_usd_per_hour: float = DEFAULT_GPU_USD_PER_HOUR,
) -> tuple[float, float, str]:
    """Return (gpu_seconds, estimated_usd, cost_basis) for a DiT call."""
    if inference_time_s is not None and inference_time_s > 0:
        active_s = inference_time_s
        basis = "measured_inference_s"
    else:
        active_s = max(wall_time_s, 0.0)
        basis = "fallback_wall_s"
    gpu_seconds = active_s * max(num_gpus, 1)
    usd = gpu_seconds * (gpu_usd_per_hour / 3600.0)
    return round(gpu_seconds, 3), round(usd, 6), basis


def compute_dit_cost(
    inference_time_s: float | None,
    wall_time_s: float,
    num_gpus: int = DEFAULT_NUM_GPUS,
    gpu_usd_per_hour: float = DEFAULT_GPU_USD_PER_HOUR,
) -> tuple[float, float]:
    gpu_seconds, usd, _ = compute_dit_cost_with_basis(
        inference_time_s, wall_time_s, num_gpus=num_gpus, gpu_usd_per_hour=gpu_usd_per_hour
    )
    return gpu_seconds, usd


def compute_llm_cost(
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
) -> float:
    non_cached_input = max(0, input_tokens - cached_input_tokens)
    usd = (
        non_cached_input * DEFAULT_LLM_PRICING_PER_1M["input"]
        + cached_input_tokens * DEFAULT_LLM_PRICING_PER_1M["cached_input"]
        + output_tokens * DEFAULT_LLM_PRICING_PER_1M["output"]
    ) / 1_000_000.0
    return round(usd, 6)


def append_entry(ledger_path: Path | None, entry: LedgerEntry) -> None:
    if ledger_path is None:
        return
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def read_entries(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def classify_workflow(entries: list[dict[str, Any]], code_files_created: list[str] | None = None) -> str:
    """Diagnostic-only workflow label inferred from executed tool calls and newly authored code files."""
    ok_tools = [e["tool"] for e in entries if e.get("status") == "ok"]
    dit_used = [t for t in ok_tools if t in DIT_TOOLS]
    has_code = bool(code_files_created)

    if not dit_used:
        return "pure_code"

    if not has_code:
        if "overlay" not in ok_tools:
            return "pure_dit"

    modes: list[str] = []
    if "inpaint" in dit_used:
        modes.append("inpaint")
    if "ref2v" in dit_used:
        modes.append("ref2v")
    if "fl2v" in dit_used or "i2v" in dit_used:
        modes.append("keyframe_to_dit")
    if ("overlay" in ok_tools) or (has_code and ("concat" in ok_tools or "t2v" in dit_used)):
        modes.append("splice_or_overlay")

    if not modes:
        return "pure_dit"
    if len(modes) == 1:
        return f"hybrid_{modes[0]}"
    return "hybrid_multi_stage(" + "+".join(modes) + ")"


def map_workflow_to_schema_code(inferred_workflow: str, mode: str = "auto") -> str:
    """Map descriptive workflow label to CodeDiT-Bench submission.schema.json enum: C|D|H1..H6."""
    if mode == "pure_code" or inferred_workflow == "pure_code":
        return "C"
    if mode == "pure_dit" or inferred_workflow == "pure_dit":
        return "D"
    if inferred_workflow == "hybrid_splice_or_overlay":
        return "H1"
    if inferred_workflow == "hybrid_keyframe_to_dit":
        return "H2"
    if inferred_workflow == "hybrid_inpaint":
        return "H3"
    if inferred_workflow == "hybrid_ref2v":
        return "H5"
    if inferred_workflow.startswith("hybrid_multi_stage("):
        if "inpaint" in inferred_workflow:
            return "H3"
        if "ref2v" in inferred_workflow:
            return "H5"
        if "keyframe_to_dit" in inferred_workflow and "splice_or_overlay" in inferred_workflow:
            return "H4"
        return "H6"
    return "H6"


def estimate_dit_pixel_fraction(
    entries: list[dict[str, Any]],
    inferred_workflow: str,
    final_frames: int = 0,
    dit_frames_generated: int = 0,
) -> float:
    """Estimate fraction of output pixels synthesized by DiT in [0.0, 1.0]."""
    dit_ok = [e for e in entries if e.get("tool") in DIT_TOOLS and e.get("status") == "ok"]
    if not dit_ok or inferred_workflow == "pure_code":
        return 0.0
    if inferred_workflow == "pure_dit":
        return 1.0
    tools = {e.get("tool") for e in dit_ok}
    # Full-frame neural rendering (fl2v/i2v/ref2v) regenerates nearly all pixels unless heavily overlaid.
    if tools & {"ref2v", "fl2v", "i2v"} and "inpaint" not in tools:
        return 0.85 if "overlay" in {e.get("tool") for e in entries if e.get("status") == "ok"} else 1.0
    if tools == {"inpaint"}:
        # Masked local edit only touches the masked region (conservative default 0.30 unless measured).
        return 0.30
    if final_frames > 0 and dit_frames_generated > 0:
        ratio = min(1.0, float(dit_frames_generated) / float(final_frames))
        return round(max(0.05, ratio), 4)
    return 0.50


def summarize_ledger(
    ledger_path: Path,
    code_files_created: list[str] | None = None,
    default_fps: float = 24.0,
) -> dict[str, Any]:
    entries = read_entries(ledger_path)
    # Deduplicate "submitted" marker entries when a terminal ("ok"/"error"/"interrupted") record exists for the same job_id.
    terminal_job_ids = {
        e.get("job_id")
        for e in entries
        if e.get("job_id") and e.get("status") in ("ok", "error", "interrupted")
    }
    effective_entries = [
        e
        for e in entries
        if not (e.get("status") == "submitted" and e.get("job_id") in terminal_job_ids)
    ]
    dit_entries = [e for e in effective_entries if e.get("tool") in DIT_TOOLS]
    dit_ok = [e for e in dit_entries if e.get("status") == "ok"]
    dit_blocked = [e for e in dit_entries if e.get("status") == "blocked"]
    dit_failed = [e for e in dit_entries if e.get("status") in ("error", "interrupted")]

    by_tool: dict[str, int] = {}
    cost_basis_counts: dict[str, int] = {}
    dit_frames_total = 0
    for e in effective_entries:
        t = e.get("tool", "unknown")
        by_tool[t] = by_tool.get(t, 0) + 1
    for e in dit_ok:
        b = e.get("cost_basis") or ("measured_inference_s" if e.get("inference_time_s") else "fallback_wall_s")
        cost_basis_counts[b] = cost_basis_counts.get(b, 0) + 1
        fg = e.get("frames_generated")
        if isinstance(fg, int) and fg > 0:
            dit_frames_total += fg
        elif e.get("video_duration_s"):
            dit_frames_total += max(1, int(round(float(e["video_duration_s"]) * default_fps)))

    total_dit_wall_s = round(sum(float(e.get("wall_time_s") or 0.0) for e in dit_entries), 3)
    total_dit_gpu_s = round(sum(float(e.get("gpu_seconds") or 0.0) for e in dit_entries), 3)
    total_dit_usd = round(sum(float(e.get("estimated_usd") or 0.0) for e in dit_entries), 6)

    return {
        "total_tool_calls": len(effective_entries),
        "calls_by_tool": by_tool,
        "dit_calls_total": len(dit_entries),
        "dit_calls_ok": len(dit_ok),
        "dit_calls_failed": len(dit_failed),
        "dit_calls_blocked": len(dit_blocked),
        "dit_frames_generated": dit_frames_total,
        "dit_wall_time_s": total_dit_wall_s,
        "dit_gpu_seconds": total_dit_gpu_s,
        "dit_estimated_usd": total_dit_usd,
        "dit_cost_basis_counts": cost_basis_counts,
        "inferred_workflow": classify_workflow(effective_entries, code_files_created=code_files_created),
        "dit_outputs": [e.get("output_path") for e in dit_ok if e.get("output_path")],
    }
