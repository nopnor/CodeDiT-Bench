#!/usr/bin/env python3
"""Generate zero-leakage `manifest_public.jsonl` and aligned 8-task `tasks/seed/` split.

Strictly strips all evaluation/internal fields (`regime`, `subtask`, `axes`, `metrics`,
`constraints`, `rubrics`, `physics_ref`, `frontier_failure_analysis`, `hypothesis`) so
generators and RSI agents choose their own pipeline purely from natural-language prompts
and verified asset descriptions.

Aligned seed task IDs match `bigstyeeeek/Code_DiT_benchmark` (`699dd5b`):
  R1_01, R1_05, R2_01, R2_05, R3a_01, R3b_01, R3c_01, R3d_01
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SEED_IDS = ["R1_01", "R1_05", "R2_01", "R2_05", "R3a_01", "R3b_01", "R3c_01", "R3d_01"]
# Strictly disjoint from `v1` (60-task Core Held-out Test): drawn from `v1_full - v1`,
# covering all 11 subtasks (4 R1 + 3 R2 + 2x each of R3a/R3b/R3c/R3d = 15 tasks).
DEV_RSI_IDS = [
    "R1_15",
    "R1_16",
    "R1_19",
    "R1_24",
    "R2_13",
    "R2_17",
    "R2_21",
    "R3a_10",
    "R3a_13",
    "R3b_09",
    "R3b_10",
    "R3c_11",
    "R3c_12",
    "R3d_10",
    "R3d_11",
]
LEAK_FIELDS = (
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


def _load_asset_registry(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    reg_path = root / "assets" / "registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for item in reg.get("assets", []):
        out[item["asset_id"]] = item
    return out


def project_public_task(task: dict[str, Any], registry: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Project a full task JSON onto its zero-leakage generator-facing contract."""
    row: dict[str, Any] = {
        "task_id": task["task_id"],
        "title": task["title"],
        "video": task["video"],
    }
    if task.get("asset_ids"):
        row["asset_ids"] = list(task["asset_ids"])
        row["assets"] = [
            {k: registry[aid][k] for k in ("asset_id", "type", "path", "description") if k in registry[aid]}
            for aid in row["asset_ids"]
            if aid in registry
        ]
    row["turns"] = [
        {k: tr[k] for k in ("turn_id", "instruction", "preserve") if k in tr}
        for tr in task["turns"]
    ]
    return row


def build_public_manifests(root: Path = ROOT) -> dict[str, int]:
    registry = _load_asset_registry(root)
    counts: dict[str, int] = {}

    for split in ("v1", "v1_full"):
        split_dir = root / "tasks" / split
        rows = []
        for path in sorted(split_dir.glob("R*.json")):
            task = json.loads(path.read_text(encoding="utf-8"))
            rows.append(project_public_task(task, registry))
        out_path = split_dir / "manifest_public.jsonl"
        out_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        counts[split] = len(rows)

    seed_dir = root / "tasks" / "seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed_index = {"source_split": "v1", "count": len(SEED_IDS), "task_ids": list(SEED_IDS)}
    (seed_dir / "seed_index.json").write_text(
        json.dumps(seed_index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    seed_rows = []
    for tid in SEED_IDS:
        task_path = root / "tasks" / "v1" / f"{tid}.json"
        task = json.loads(task_path.read_text(encoding="utf-8"))
        seed_rows.append(project_public_task(task, registry))
    (seed_dir / "manifest_public.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in seed_rows),
        encoding="utf-8",
    )
    counts["seed"] = len(seed_rows)

    v1_ids = {p.stem for p in (root / "tasks" / "v1").glob("R*.json")}
    overlap = sorted(set(DEV_RSI_IDS) & v1_ids)
    if overlap:
        raise ValueError(f"DEV_RSI_IDS must be disjoint from v1 held-out split; overlap={overlap}")

    dev_dir = root / "tasks" / "dev_rsi"
    dev_dir.mkdir(parents=True, exist_ok=True)
    dev_index = {
        "source_split": "v1_full",
        "heldout_split": "v1",
        "count": len(DEV_RSI_IDS),
        "task_ids": list(DEV_RSI_IDS),
    }
    (dev_dir / "seed_index.json").write_text(
        json.dumps(dev_index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    dev_rows = []
    for tid in DEV_RSI_IDS:
        task_path = root / "tasks" / "v1_full" / f"{tid}.json"
        task = json.loads(task_path.read_text(encoding="utf-8"))
        dev_rows.append(project_public_task(task, registry))
    (dev_dir / "manifest_public.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows),
        encoding="utf-8",
    )
    counts["dev_rsi"] = len(dev_rows)
    return counts


def main() -> int:
    counts = build_public_manifests(ROOT)
    print(f"Wrote zero-leakage public manifests: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
