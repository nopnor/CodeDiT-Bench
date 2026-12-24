#!/usr/bin/env python3
"""Meta-Harness style outer-loop RSI orchestrator for CodeDiT-Bench.

Loop per iteration:
  1. Select parent (current champion in `rsi_archive/index.json`, starting from `H0_baseline`)
  2. Propose `H_{k}` via multimodal `rsi.proposer` (reading ONLY dev archive + visual failure plates)
  3. Run 5-second `rsi.critic_gate` (anti-overfitting / anti-leakage / syntax & sandbox check; retry on rejection)
  4. Execute `agent.runner.run_suite` on Dev/Seed split -> export schema-valid submissions
  5. Evaluate via `eval.run_eval.evaluate_submissions` (same blind rubric & `rsi_feedback`)
  6. Rank against champion via `rsi.archive.aggregate_rank_key` (aligned with `eval.scoring.lexicographic_rank_key`)
  7. Optional Stage-2 promotion verification split before updating champion

Usage:
  python -m rsi.loop --archive-dir rsi_archive --dev-tasks tasks/seed --max-iters 3 --vlm-backend codex_cli
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agent.dit_client import (
    DEFAULT_H3_FL2VA_URL,
    DEFAULT_H3_REF2VA_URL,
    DEFAULT_INPAINT_URL,
)
from agent.runner import ExecutorFn, REPO_ROOT, load_public_manifest, run_suite
from eval.run_eval import evaluate_submissions
from rsi.archive import RSIArchive, aggregate_rank_key
from rsi.critic_gate import audit_candidate_harness
from rsi.proposer import ProposerFn, propose_candidate


def _count_expected_turns(manifest_path: Path, only_task_ids: list[str] | None = None) -> int:
    rows = load_public_manifest(manifest_path)
    if only_task_ids:
        want = set(only_task_ids)
        rows = [r for r in rows if r["task_id"] in want]
    return sum(len(r.get("turns") or []) for r in rows)


def _load_manifest_task_ids(manifest_path: Path) -> set[str]:
    return {str(r["task_id"]) for r in load_public_manifest(manifest_path)}


def _infer_heldout_task_ids(dev_tasks_dir: Path, dev_manifest: Path) -> set[str]:
    """Infer held-out firewall task IDs from `seed_index.json` (`heldout_split`), if declared."""
    idx_path = dev_tasks_dir / "seed_index.json"
    if not idx_path.is_file():
        return set()
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    heldout_split = idx.get("heldout_split")
    if not heldout_split:
        return set()
    heldout_manifest = dev_tasks_dir.parent / str(heldout_split) / "manifest_public.jsonl"
    if not heldout_manifest.is_file():
        return set()
    dev_ids = _load_manifest_task_ids(dev_manifest)
    heldout_ids = _load_manifest_task_ids(heldout_manifest)
    overlap = sorted(dev_ids & heldout_ids)
    if overlap:
        raise ValueError(
            f"Dev split {dev_manifest} overlaps declared heldout_split '{heldout_split}': {overlap}"
        )
    return heldout_ids


def _eval_or_load_stage2_rank(
    *,
    archive_root: Path,
    candidate_id: str,
    harness_dir: Path | None,
    profile: str,
    promote_tasks_dir: Path,
    promote_manifest: Path,
    expected_promote_records: int,
    system_prefix: str,
    runs_root: Path,
    submissions_root: Path,
    reports_root: Path,
    agent_mode: str,
    agent_model: str | None,
    executor: str,
    workers: int,
    vlm_backend: str,
    judge_model: str | None,
    video_metrics_mode: str,
    usd_budget: float | None,
    fl2va_url: str,
    ref2va_url: str,
    inpaint_url: str,
    executor_fn: ExecutorFn | None,
    repo_root: Path,
) -> tuple[Any, ...]:
    """Evaluate (or load cached) Stage-2 verification rank_key for a candidate or champion."""
    cache_dir = archive_root / "_stage2_evals"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{candidate_id}.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("promote_manifest") == str(promote_manifest) and isinstance(cached.get("rank_key"), list):
            return tuple(cached["rank_key"])

    p_sys_id = f"{system_prefix}_{candidate_id}_stage2"
    run_suite(
        manifest_path=promote_manifest,
        system_id=p_sys_id,
        runs_root=runs_root / f"{candidate_id}_stage2",
        submissions_dir=submissions_root / p_sys_id,
        profile=profile,
        mode=agent_mode,
        executor=executor,
        model=agent_model,
        workers=workers,
        harness_dir=harness_dir if profile == "custom" else None,
        fl2va_url=fl2va_url,
        ref2va_url=ref2va_url,
        inpaint_url=inpaint_url,
        executor_fn=executor_fn,
        repo_root=repo_root,
    )
    p_report = evaluate_submissions(
        tasks_dir=promote_tasks_dir,
        submissions_dir=submissions_root / p_sys_id,
        out_dir=reports_root / p_sys_id,
        vlm_backend=vlm_backend,
        system_id=p_sys_id,
        video_metrics_mode=video_metrics_mode,
        judge_model=judge_model,
        usd_budget=usd_budget,
    )
    rank = aggregate_rank_key(p_report, expected_records=expected_promote_records)
    cache_file.write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "promote_manifest": str(promote_manifest),
                "expected_records": expected_promote_records,
                "n_evaluated": p_report.get("n_evaluated", 0),
                "rank_key": list(rank),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return rank


def run_rsi_loop(
    *,
    archive_dir: Path,
    dev_tasks_dir: Path,
    dev_manifest_path: Path | None = None,
    only_task_ids: list[str] | None = None,
    heldout_task_ids: set[str] | None = None,
    max_iters: int = 2,
    max_gate_retries: int = 2,
    system_prefix: str = "rsi",
    agent_model: str | None = None,
    proposer_model: str | None = None,
    vlm_backend: str = "none",
    judge_model: str | None = None,
    video_metrics_mode: str = "fast",
    usd_budget: float | None = None,
    runs_root: Path | None = None,
    submissions_root: Path | None = None,
    reports_root: Path | None = None,
    promote_tasks_dir: Path | None = None,
    promote_manifest_path: Path | None = None,
    fl2va_url: str = "",
    ref2va_url: str = "",
    inpaint_url: str = "",
    agent_mode: str = "auto",
    executor: str = "codex",
    proposer_backend: str | None = None,
    workers: int = 1,
    executor_fn: ExecutorFn | None = None,
    proposer_fn: ProposerFn | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute the Meta-Harness RSI outer loop."""
    dev_tasks_dir = Path(dev_tasks_dir).resolve()
    dev_manifest = (
        Path(dev_manifest_path).resolve()
        if dev_manifest_path
        else (dev_tasks_dir / "manifest_public.jsonl")
    )
    if not dev_manifest.is_file():
        raise FileNotFoundError(f"Missing public manifest: {dev_manifest}")

    runs_root = Path(runs_root or (repo_root / "runs" / "rsi")).resolve()
    submissions_root = Path(submissions_root or (repo_root / "submissions")).resolve()
    reports_root = Path(reports_root or (repo_root / "reports")).resolve()

    if heldout_task_ids is None:
        heldout_task_ids = _infer_heldout_task_ids(dev_tasks_dir, dev_manifest)

    archive = RSIArchive(archive_dir, forbidden_task_ids=heldout_task_ids)
    expected_dev_records = _count_expected_turns(dev_manifest, only_task_ids=only_task_ids)

    all_manifests_for_gate = [dev_manifest]
    if promote_manifest_path and Path(promote_manifest_path).is_file():
        all_manifests_for_gate.append(Path(promote_manifest_path))

    history: list[dict[str, Any]] = []

    # Step 0: Bootstrap H0_baseline if archive has no champion yet.
    if archive.get_champion() is None:
        h0_id = "H0_baseline"
        sys_id = f"{system_prefix}_{h0_id}"
        h0_runs = runs_root / h0_id
        h0_subs = submissions_root / sys_id
        h0_rep_dir = reports_root / sys_id

        print(f"[rsi.loop] Bootstrapping {h0_id} on {dev_manifest.name} ({expected_dev_records} turns)...", flush=True)
        h0_profile = "h0" if agent_mode == "auto" else "ablation"
        run_suite(
            manifest_path=dev_manifest,
            system_id=sys_id,
            runs_root=h0_runs,
            submissions_dir=h0_subs,
            only_task_ids=only_task_ids,
            workers=workers,
            profile=h0_profile,
            mode=agent_mode,
            executor=executor,
            model=agent_model,
            fl2va_url=fl2va_url,
            ref2va_url=ref2va_url,
            inpaint_url=inpaint_url,
            executor_fn=executor_fn,
            repo_root=repo_root,
        )
        h0_report = evaluate_submissions(
            tasks_dir=dev_tasks_dir,
            submissions_dir=h0_subs,
            out_dir=h0_rep_dir,
            vlm_backend=vlm_backend,
            system_id=sys_id,
            video_metrics_mode=video_metrics_mode,
            judge_model=judge_model,
            usd_budget=usd_budget,
        )
        h0_entry = archive.record_candidate(
            candidate_id=h0_id,
            parent_id=None,
            harness_dir=repo_root / "agent" / "harnesses" / "H0_baseline",
            proposal={"hypothesis": "Zero-prior H0 neutral baseline"},
            gate_report={"passed": True, "violations": [], "warnings": []},
            eval_report=h0_report,
            agent_runs_dir=h0_runs,
            expected_records=expected_dev_records,
            status="evaluated",
            promote_if_better=True,
        )
        history.append(h0_entry)

    # Step 1..max_iters: Outer Meta-Harness evolution iterations
    for it in range(1, max_iters + 1):
        champ = archive.get_champion()
        assert champ is not None
        parent_id = str(champ["candidate_id"])
        cand_id = archive.next_candidate_id()
        print(f"[rsi.loop] Iteration {it}/{max_iters}: proposing {cand_id} from parent={parent_id}", flush=True)

        staging_root = Path(tempfile.mkdtemp(prefix=f"rsi_stage_{cand_id}_"))
        cand_harness_dir = staging_root / "harness"
        try:
            prior_violations: list[str] | None = None
            proposal: dict[str, Any] = {}
            gate_rep = None

            for attempt in range(max_gate_retries + 1):
                try:
                    proposal = propose_candidate(
                        archive=archive,
                        parent_id=parent_id,
                        candidate_id=cand_id,
                        output_harness_dir=cand_harness_dir,
                        prior_gate_violations=prior_violations,
                        model=proposer_model or agent_model,
                        proposer_backend=proposer_backend or executor,
                        proposer_fn=proposer_fn,
                    )
                except Exception as exc:
                    print(
                        f"[rsi.loop] Proposer failed for {cand_id} (attempt {attempt + 1}/{max_gate_retries + 1}): {exc}",
                        flush=True,
                    )
                    prior_violations = [f"proposer_runtime_error: {exc}"]
                    continue
                gate_rep = audit_candidate_harness(
                    cand_harness_dir,
                    manifest_paths=all_manifests_for_gate,
                    require_proposal_json=True,
                )
                if gate_rep.passed:
                    break
                print(
                    f"[rsi.loop] Gatekeeper Critic REJECTED {cand_id} (attempt {attempt + 1}/{max_gate_retries + 1}): "
                    f"{gate_rep.violations}",
                    flush=True,
                )
                prior_violations = list(gate_rep.violations)

            if gate_rep is None or not gate_rep.passed:
                gate_dict = (
                    gate_rep.to_dict()
                    if gate_rep is not None
                    else {"passed": False, "violations": prior_violations or ["proposer_failed"], "warnings": []}
                )
                rej_entry = archive.record_candidate(
                    candidate_id=cand_id,
                    parent_id=parent_id,
                    harness_dir=cand_harness_dir,
                    proposal=proposal,
                    gate_report=gate_dict,
                    eval_report=None,
                    expected_records=expected_dev_records,
                    status="rejected_by_critic_gate" if gate_rep is not None else "proposer_failed",
                    promote_if_better=False,
                )
                history.append(rej_entry)
                continue

            # Stage 1: Execute & evaluate candidate on Dev/Seed split
            sys_id = f"{system_prefix}_{cand_id}"
            c_runs = runs_root / cand_id
            c_subs = submissions_root / sys_id
            c_rep_dir = reports_root / sys_id

            run_suite(
                manifest_path=dev_manifest,
                system_id=sys_id,
                runs_root=c_runs,
                submissions_dir=c_subs,
                only_task_ids=only_task_ids,
                workers=workers,
                profile="custom",
                mode=agent_mode,
                executor=executor,
                model=agent_model,
                harness_dir=cand_harness_dir,
                fl2va_url=fl2va_url,
                ref2va_url=ref2va_url,
                inpaint_url=inpaint_url,
                executor_fn=executor_fn,
                repo_root=repo_root,
            )
            c_report = evaluate_submissions(
                tasks_dir=dev_tasks_dir,
                submissions_dir=c_subs,
                out_dir=c_rep_dir,
                vlm_backend=vlm_backend,
                system_id=sys_id,
                video_metrics_mode=video_metrics_mode,
                judge_model=judge_model,
                usd_budget=usd_budget,
            )

            # Optional Stage 2 promotion verification split (only triggered if Stage 1 strictly beats champion)
            cand_rank = aggregate_rank_key(c_report, expected_records=expected_dev_records)
            champ_rank = tuple(champ["rank_key"]) if champ.get("rank_key") else None
            allow_promote = True
            if promote_tasks_dir is not None and (champ_rank is None or cand_rank > champ_rank):
                p_tasks_dir = Path(promote_tasks_dir).resolve()
                p_manifest = Path(promote_manifest_path or (p_tasks_dir / "manifest_public.jsonl")).resolve()
                p_expected = _count_expected_turns(p_manifest)
                champ_is_h0 = parent_id == "H0_baseline"
                champ_profile = ("h0" if agent_mode == "auto" else "ablation") if champ_is_h0 else "custom"
                champ_harness = None if champ_is_h0 else (archive.root / parent_id / "harness")
                champ_s2_rank = _eval_or_load_stage2_rank(
                    archive_root=archive.root,
                    candidate_id=parent_id,
                    harness_dir=champ_harness,
                    profile=champ_profile,
                    promote_tasks_dir=p_tasks_dir,
                    promote_manifest=p_manifest,
                    expected_promote_records=p_expected,
                    system_prefix=system_prefix,
                    runs_root=runs_root,
                    submissions_root=submissions_root,
                    reports_root=reports_root,
                    agent_mode=agent_mode,
                    agent_model=agent_model,
                    executor=executor,
                    workers=workers,
                    vlm_backend=vlm_backend,
                    judge_model=judge_model,
                    video_metrics_mode=video_metrics_mode,
                    usd_budget=usd_budget,
                    fl2va_url=fl2va_url,
                    ref2va_url=ref2va_url,
                    inpaint_url=inpaint_url,
                    executor_fn=executor_fn,
                    repo_root=repo_root,
                )
                cand_s2_rank = _eval_or_load_stage2_rank(
                    archive_root=archive.root,
                    candidate_id=cand_id,
                    harness_dir=cand_harness_dir,
                    profile="custom",
                    promote_tasks_dir=p_tasks_dir,
                    promote_manifest=p_manifest,
                    expected_promote_records=p_expected,
                    system_prefix=system_prefix,
                    runs_root=runs_root,
                    submissions_root=submissions_root,
                    reports_root=reports_root,
                    agent_mode=agent_mode,
                    agent_model=agent_model,
                    executor=executor,
                    workers=workers,
                    vlm_backend=vlm_backend,
                    judge_model=judge_model,
                    video_metrics_mode=video_metrics_mode,
                    usd_budget=usd_budget,
                    fl2va_url=fl2va_url,
                    ref2va_url=ref2va_url,
                    inpaint_url=inpaint_url,
                    executor_fn=executor_fn,
                    repo_root=repo_root,
                )
                # Require full Stage-2 coverage and non-regression against champion on Stage-2.
                allow_promote = bool(cand_s2_rank[0]) and (cand_s2_rank >= champ_s2_rank)
                print(
                    f"[rsi.loop] Stage-2 gate for {cand_id}: cand={cand_s2_rank} vs champ({parent_id})={champ_s2_rank} -> allow_promote={allow_promote}",
                    flush=True,
                )

            entry = archive.record_candidate(
                candidate_id=cand_id,
                parent_id=parent_id,
                harness_dir=cand_harness_dir,
                proposal=proposal,
                gate_report=gate_rep.to_dict(),
                eval_report=c_report,
                agent_runs_dir=c_runs,
                expected_records=expected_dev_records,
                status="evaluated",
                promote_if_better=allow_promote,
            )
            history.append(entry)
            print(
                f"[rsi.loop] Finished {cand_id}: status={entry['status']} rank_key={entry['rank_key']}",
                flush=True,
            )
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    final_champ = archive.get_champion()
    return {
        "archive_dir": str(archive.root),
        "champion_id": final_champ["candidate_id"] if final_champ else None,
        "leaderboard_md": str(archive.root / "leaderboard.md"),
        "iterations": history,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="python -m rsi.loop",
        description="Meta-Harness style outer-loop RSI orchestrator for CodeDiT-Bench.",
    )
    ap.add_argument("--archive-dir", type=Path, default=REPO_ROOT / "rsi_archive")
    ap.add_argument("--dev-tasks", type=Path, default=REPO_ROOT / "tasks" / "dev_rsi")
    ap.add_argument("--dev-manifest", type=Path, default=None)
    ap.add_argument("--heldout-tasks", type=Path, default=None, help="Optional held-out tasks dir whose task IDs are strictly forbidden in RSIArchive")
    ap.add_argument("--promote-tasks", type=Path, default=None, help="Optional Stage-2 promotion verification tasks dir")
    ap.add_argument("--promote-manifest", type=Path, default=None)
    ap.add_argument("--only", default=None, help="Comma-separated dev task IDs")
    ap.add_argument("--max-iters", type=int, default=2)
    ap.add_argument("--max-gate-retries", type=int, default=2)
    ap.add_argument("--system-prefix", default="rsi")
    ap.add_argument("--agent-model", default=None)
    ap.add_argument("--proposer-model", default=None)
    ap.add_argument("--agent-mode", default="auto")
    ap.add_argument("--executor", choices=["codex", "openai_agent"], default="codex", help="Executor backend")
    ap.add_argument("--proposer-backend", choices=["codex", "openai_agent"], default=None, help="Proposer backend (defaults to --executor)")
    ap.add_argument("--workers", type=int, default=1, help="Parallel task workers per RSI candidate evaluation")
    ap.add_argument("--vlm-backend", default="none", choices=["none", "openai_compat", "codex_cli", "fal", "gemini", "anthropic", "file_import"])
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--video-metrics", default="fast", choices=["fast", "auto", "full"])
    ap.add_argument("--usd-budget", type=float, default=None)
    ap.add_argument("--fl2va-url", default=DEFAULT_H3_FL2VA_URL)
    ap.add_argument("--ref2va-url", default=DEFAULT_H3_REF2VA_URL)
    ap.add_argument("--inpaint-url", default=DEFAULT_INPAINT_URL)
    args = ap.parse_args()

    only_ids = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    heldout_ids: set[str] | None = None
    if args.heldout_tasks is not None:
        hm = args.heldout_tasks / "manifest_public.jsonl"
        if hm.is_file():
            heldout_ids = _load_manifest_task_ids(hm)
    summary = run_rsi_loop(
        archive_dir=args.archive_dir,
        dev_tasks_dir=args.dev_tasks,
        dev_manifest_path=args.dev_manifest,
        only_task_ids=only_ids,
        heldout_task_ids=heldout_ids,
        promote_tasks_dir=args.promote_tasks,
        promote_manifest_path=args.promote_manifest,
        max_iters=args.max_iters,
        max_gate_retries=args.max_gate_retries,
        system_prefix=args.system_prefix,
        agent_model=args.agent_model,
        proposer_model=args.proposer_model,
        agent_mode=args.agent_mode,
        executor=args.executor,
        proposer_backend=args.proposer_backend,
        workers=args.workers,
        vlm_backend=args.vlm_backend,
        judge_model=args.judge_model,
        video_metrics_mode=args.video_metrics,
        usd_budget=args.usd_budget,
        fl2va_url=args.fl2va_url,
        ref2va_url=args.ref2va_url,
        inpaint_url=args.inpaint_url,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
