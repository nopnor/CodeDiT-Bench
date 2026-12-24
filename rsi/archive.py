"""Meta-Harness filesystem archive for candidate harnesses, raw execution traces, visual failures, and RSI feedback.

Enforces strict Dev / Held-out split separation: the Proposer only ever sees the Dev archive
directory and never has access to held-out test task traces or ground-truth files.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from eval.scoring import lexicographic_rank_key


def aggregate_rank_key(
    report: dict[str, Any],
    *,
    expected_records: int | None = None,
) -> tuple[Any, ...]:
    """Suite-level lexicographic ranking tuple (higher is better) aligned with eval.scoring.lexicographic_rank_key.

    Anti-reward-hacking ordering:
      0. Complete coverage (`n_evaluated >= expected_records`, prevents skipping hard tasks)
      1. Joint pass rate (or 0.0 when VLM is pending, falling through deterministically)
      2. Zero-hard-violation rate
      3. Negative mean hard violation count
      4. Mean worst-axis score (`m_val = 1 - max(axis_gaps)`)
      5. Mean joint_score (fallback: track1_pass_rate)
      6. Negative mean `dit_pixel_fraction`
      7. Negative mean `dit_calls`
    """
    results = report.get("results") or []
    n = len(results)
    if n == 0:
        return (False, 0, 0.0, 0.0, -999.0, 0.0, 0.0, -1.0, -999.0)

    coverage_ok = True if expected_records is None else (n >= expected_records)
    per_item = [lexicographic_rank_key(item) for item in results]
    joint_pass_rate = round(sum(1.0 for k in per_item if k[0]) / n, 6)
    zero_viol_rate = round(sum(1.0 for k in per_item if k[1]) / n, 6)
    neg_mean_viols = round(sum(float(k[2]) for k in per_item) / n, 6)
    mean_m_val = round(sum(float(k[3]) for k in per_item) / n, 6)
    mean_j_score = round(sum(float(k[4]) for k in per_item) / n, 6)
    neg_mean_dit_frac = round(sum(float(k[5]) for k in per_item) / n, 6)
    neg_mean_dit_calls = round(sum(float(k[6]) for k in per_item) / n, 6)

    return (
        coverage_ok,
        n,
        joint_pass_rate,
        zero_viol_rate,
        neg_mean_viols,
        mean_m_val,
        mean_j_score,
        neg_mean_dit_frac,
        neg_mean_dit_calls,
    )


def summarize_report_for_rsi(
    report: dict[str, Any],
    *,
    expected_records: int | None = None,
) -> dict[str, Any]:
    """Extract compact, high-signal aggregate diagnostics and bottleneck histogram from an eval report."""
    results = report.get("results") or []
    rank_key = aggregate_rank_key(report, expected_records=expected_records)

    bottleneck_counts: dict[str, int] = {}
    violation_counts: dict[str, int] = {}
    failed_records: list[dict[str, Any]] = []

    for r in results:
        fb = r.get("rsi_feedback") or {}
        bneck = fb.get("bottleneck_axis") or "unknown"
        bottleneck_counts[bneck] = bottleneck_counts.get(bneck, 0) + 1
        viols = r.get("constraint_violations") or []
        for v in viols:
            violation_counts[v] = violation_counts.get(v, 0) + 1

        jp = r.get("joint_pass")
        t1 = r.get("track1_pass_rate")
        is_weak = (jp is False) or bool(viols) or (t1 is not None and t1 < 1.0) or (jp is None)
        if is_weak:
            vlm = r.get("vlm_judge") or {}
            failed_records.append({
                "task_id": r["task_id"],
                "turn_id": r["turn_id"],
                "workflow": r["workflow"],
                "track1_pass_rate": t1,
                "joint_pass": jp,
                "joint_score": (r.get("axis_scores") or {}).get("joint_score"),
                "bottleneck_axis": bneck,
                "axis_gaps": fb.get("axis_gaps") or {},
                "constraint_violations": viols,
                "upstream_turn_failed": "invalid_baseline" in viols,
                "failed_track1_checks": fb.get("failed_track1_checks") or [],
                "failed_rubrics": fb.get("failed_rubrics") or [],
                "actionable_diagnosis": fb.get("actionable_diagnosis") or "",
                "contact_sheet": r.get("contact_sheet"),
                "roi_panel": vlm.get("roi_panel"),
                "before_after_panel": vlm.get("before_after_panel"),
            })

    return {
        "n_evaluated": len(results),
        "rank_key": list(rank_key),
        "metrics": {
            "coverage_ok": rank_key[0],
            "joint_pass_rate": rank_key[2],
            "zero_violation_rate": rank_key[3],
            "mean_violations": round(-rank_key[4], 4) + 0.0,
            "mean_bottleneck_score": rank_key[5],
            "mean_joint_or_track1": rank_key[6],
            "mean_dit_pixel_fraction": round(-rank_key[7], 4) + 0.0,
            "mean_dit_calls": round(-rank_key[8], 4) + 0.0,
        },
        "bottleneck_counts": dict(sorted(bottleneck_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "violation_counts": dict(sorted(violation_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "weak_records": failed_records,
    }


class RSIArchive:
    """Filesystem-backed Meta-Harness archive (strictly for Dev split exploration)."""

    def __init__(self, archive_root: Path, *, forbidden_task_ids: set[str] | None = None) -> None:
        self.root = Path(archive_root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.forbidden_task_ids = set(forbidden_task_ids or set())
        if not self.index_path.is_file():
            self._write_index({
                "schema_version": "1.0",
                "champion_id": None,
                "candidates": [],
            })

    def _read_index(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write_index(self, data: dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def list_candidates(self) -> list[dict[str, Any]]:
        return list(self._read_index().get("candidates") or [])

    def get_champion(self) -> dict[str, Any] | None:
        idx = self._read_index()
        cid = idx.get("champion_id")
        if not cid:
            return None
        for item in idx.get("candidates") or []:
            if item.get("candidate_id") == cid:
                return item
        return None

    def next_candidate_id(self) -> str:
        cands = self.list_candidates()
        max_n = -1
        for c in cands:
            cid = str(c.get("candidate_id") or "")
            if cid.startswith("H") and cid[1:].split("_")[0].isdigit():
                max_n = max(max_n, int(cid[1:].split("_")[0]))
        return f"H{max_n + 1}"

    def record_candidate(
        self,
        *,
        candidate_id: str,
        parent_id: str | None,
        harness_dir: Path | None,
        proposal: dict[str, Any] | None,
        gate_report: dict[str, Any] | None,
        eval_report: dict[str, Any] | None,
        agent_runs_dir: Path | None = None,
        expected_records: int | None = None,
        status: str = "evaluated",
        promote_if_better: bool = True,
    ) -> dict[str, Any]:
        """Snapshot harness source, raw dev traces, visual failure plates, and structured RSI feedback."""
        if eval_report and self.forbidden_task_ids:
            leaked = sorted(
                {r["task_id"] for r in eval_report.get("results", []) if r.get("task_id") in self.forbidden_task_ids}
            )
            if leaked:
                raise ValueError(f"Refusing to archive held-out/forbidden tasks in dev RSIArchive: {leaked}")

        cdir = self.root / candidate_id
        cdir.mkdir(parents=True, exist_ok=True)

        # 1. Snapshot candidate harness source (AGENTS_APPEND.md, skills/, lib/, manifest/proposal)
        h_dst = cdir / "harness"
        if h_dst.exists():
            shutil.rmtree(h_dst)
        h_dst.mkdir(parents=True, exist_ok=True)
        if harness_dir is not None and Path(harness_dir).is_dir():
            for name in ("AGENTS_APPEND.md", "manifest.json", "proposal.json", "README.md"):
                src_f = Path(harness_dir) / name
                if src_f.is_file():
                    shutil.copy2(src_f, h_dst / name)
            for sub in ("skills", "lib", "hooks"):
                src_d = Path(harness_dir) / sub
                if src_d.is_dir():
                    shutil.copytree(src_d, h_dst / sub, dirs_exist_ok=True)

        # 2. Archive evaluation report & multimodal visual failure plates
        rsi_summary: dict[str, Any] | None = None
        visual_dir = cdir / "visual_failures"
        visual_dir.mkdir(parents=True, exist_ok=True)
        archived_visuals: list[str] = []

        if eval_report is not None:
            eval_dst = cdir / "eval_dev"
            eval_dst.mkdir(parents=True, exist_ok=True)
            (eval_dst / "results.json").write_text(
                json.dumps(eval_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            rsi_summary = summarize_report_for_rsi(eval_report, expected_records=expected_records)
            (eval_dst / "rsi_summary.json").write_text(
                json.dumps(rsi_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            for rec in rsi_summary.get("weak_records", []):
                for key in ("contact_sheet", "roi_panel", "before_after_panel"):
                    p_str = rec.get(key)
                    if not p_str:
                        continue
                    src_img = Path(p_str)
                    if src_img.is_file():
                        dst_img = visual_dir / src_img.name
                        shutil.copy2(src_img, dst_img)
                        archived_visuals.append(str(dst_img.relative_to(self.root)))

        # 3. Archive compact raw execution traces (codex_events.jsonl, dit_ledger.jsonl, agent scripts; skip large MP4s)
        traces_dst = cdir / "traces"
        traces_dst.mkdir(parents=True, exist_ok=True)
        if agent_runs_dir is not None and Path(agent_runs_dir).is_dir():
            for run_sub in sorted(Path(agent_runs_dir).iterdir()):
                if not run_sub.is_dir():
                    continue
                if any(run_sub.name.startswith(f"{ft}_") for ft in self.forbidden_task_ids):
                    continue
                t_out = traces_dst / run_sub.name
                t_out.mkdir(parents=True, exist_ok=True)
                for fname in ("run_summary.json", "controller_task.json"):
                    sf = run_sub / fname
                    if sf.is_file():
                        shutil.copy2(sf, t_out / fname)
                for turn_d in sorted(run_sub.glob("turn_*")):
                    if not turn_d.is_dir():
                        continue
                    td_out = t_out / turn_d.name
                    td_out.mkdir(parents=True, exist_ok=True)
                    for fname in ("turn_summary.json", "dit_ledger.jsonl", "codex_events.jsonl", "codex_last_message.txt", "codex_stderr.log"):
                        sf = turn_d / fname
                        if sf.is_file():
                            shutil.copy2(sf, td_out / fname)
                    ws_snap = turn_d / "workspace_snapshot"
                    if ws_snap.is_dir():
                        shutil.copytree(ws_snap, td_out / "workspace_snapshot", dirs_exist_ok=True)

        # 4. Update archive index & champion tracking
        idx = self._read_index()
        prev_champ = self.get_champion()
        promoted = False
        rank_key = rsi_summary["rank_key"] if rsi_summary else None

        if status == "evaluated" and rank_key is not None and promote_if_better:
            if prev_champ is None or prev_champ.get("rank_key") is None:
                promoted = True
            elif tuple(rank_key) > tuple(prev_champ["rank_key"]):
                promoted = True

        entry: dict[str, Any] = {
            "candidate_id": candidate_id,
            "parent_id": parent_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "promoted" if promoted else status,
            "promoted": promoted,
            "proposal": proposal or {},
            "gate_report": gate_report or {},
            "rank_key": rank_key,
            "metrics": rsi_summary["metrics"] if rsi_summary else None,
            "bottleneck_counts": rsi_summary["bottleneck_counts"] if rsi_summary else {},
            "violation_counts": rsi_summary["violation_counts"] if rsi_summary else {},
            "visual_failures": sorted(set(archived_visuals)),
            "harness_relpath": str(h_dst.relative_to(self.root)),
        }
        (cdir / "manifest.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        cands = [c for c in idx.get("candidates") or [] if c.get("candidate_id") != candidate_id]
        cands.append(entry)
        idx["candidates"] = cands
        if promoted:
            idx["champion_id"] = candidate_id
        self._write_index(idx)
        self.write_leaderboard_md()
        self.write_pareto_frontier()
        return entry

    def write_pareto_frontier(self) -> Path:
        """Build per-(task, turn) Pareto elite map across ALL archived candidates (including non-promoted runs)."""
        idx = self._read_index()
        best_by_key: dict[str, dict[str, Any]] = {}
        for c in idx.get("candidates") or []:
            cid = str(c.get("candidate_id") or "")
            res_path = self.root / cid / "eval_dev" / "results.json"
            if not res_path.is_file():
                continue
            try:
                rep = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for item in rep.get("results") or []:
                tid = str(item.get("task_id") or "")
                turn_id = int(item.get("turn_id") or 1)
                if not tid:
                    continue
                rec_key = f"{tid}_t{turn_id}"
                rk = lexicographic_rank_key(item)
                prev = best_by_key.get(rec_key)
                if prev is None or rk > tuple(prev["_rank"]):
                    fb = item.get("rsi_feedback") or {}
                    best_by_key[rec_key] = {
                        "_rank": list(rk),
                        "task_id": tid,
                        "turn_id": turn_id,
                        "best_candidate_id": cid,
                        "workflow": item.get("workflow"),
                        "joint_pass": item.get("joint_pass"),
                        "joint_score": (item.get("axis_scores") or {}).get("joint_score"),
                        "track1_pass_rate": item.get("track1_pass_rate"),
                        "bottleneck_axis": fb.get("bottleneck_axis"),
                        "violations": list(item.get("constraint_violations") or []),
                        "harness_relpath": c.get("harness_relpath"),
                        "traces_relpath": f"{cid}/traces",
                    }

        clean_records = {
            k: {fk: fv for fk, fv in v.items() if fk != "_rank"}
            for k, v in sorted(best_by_key.items())
        }
        out_path = self.root / "per_task_best.json"
        out_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "champion_id": idx.get("champion_id"),
                    "per_task_best": clean_records,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return out_path

    def compute_parent_diff(self, candidate_id: str, parent_id: str | None) -> list[dict[str, Any]]:
        """Compare per-(task, turn) outcomes of candidate_id vs parent_id for actionable regression diagnostics."""
        if not parent_id:
            return []
        c_path = self.root / candidate_id / "eval_dev" / "results.json"
        p_path = self.root / parent_id / "eval_dev" / "results.json"
        if not (c_path.is_file() and p_path.is_file()):
            return []
        try:
            c_rows = {(r["task_id"], int(r["turn_id"])): r for r in json.loads(c_path.read_text(encoding="utf-8")).get("results") or []}
            p_rows = {(r["task_id"], int(r["turn_id"])): r for r in json.loads(p_path.read_text(encoding="utf-8")).get("results") or []}
        except Exception:
            return []
        diffs: list[dict[str, Any]] = []
        for k in sorted(set(c_rows) | set(p_rows)):
            cr, pr = c_rows.get(k), p_rows.get(k)
            if cr is None:
                diffs.append({"task_turn": f"{k[0]}_t{k[1]}", "status": "missing_in_candidate"})
                continue
            if pr is None:
                diffs.append({"task_turn": f"{k[0]}_t{k[1]}", "status": "new_in_candidate", "workflow": cr.get("workflow")})
                continue
            c_rk, p_rk = lexicographic_rank_key(cr), lexicographic_rank_key(pr)
            if c_rk == p_rk:
                continue
            c_js = (cr.get("axis_scores") or {}).get("joint_score")
            p_js = (pr.get("axis_scores") or {}).get("joint_score")
            diffs.append({
                "task_turn": f"{k[0]}_t{k[1]}",
                "direction": "improved" if c_rk > p_rk else "regressed",
                "workflow_shift": f"{pr.get('workflow')}->{cr.get('workflow')}",
                "score_shift": f"{p_js}->{c_js}",
                "violations_shift": f"{pr.get('constraint_violations') or []}->{cr.get('constraint_violations') or []}",
            })
        return diffs

    def write_leaderboard_md(self) -> Path:
        idx = self._read_index()
        champ = idx.get("champion_id")
        lines = [
            "# Meta-Harness RSI Leaderboard (Dev Split)",
            "",
            f"Current champion: **`{champ or 'none'}`**",
            "",
            "| Candidate | Parent | Status | Joint Pass | Zero-Viol | Mean Min-Axis | Mean Score | Mean DiT Frac | Top Bottleneck |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for c in idx.get("candidates") or []:
            m = c.get("metrics") or {}
            bcounts = c.get("bottleneck_counts") or {}
            top_b = next(iter(bcounts.keys()), "—")
            star = " ★" if c.get("candidate_id") == champ else ""
            jp = f"{m['joint_pass_rate']:.1%}" if "joint_pass_rate" in m else "—"
            zv = f"{m['zero_violation_rate']:.1%}" if "zero_violation_rate" in m else "—"
            mm = f"{m['mean_bottleneck_score']:.3f}" if "mean_bottleneck_score" in m else "—"
            ms = f"{m['mean_joint_or_track1']:.3f}" if "mean_joint_or_track1" in m else "—"
            df = f"{m['mean_dit_pixel_fraction']:.2f}" if "mean_dit_pixel_fraction" in m else "—"
            lines.append(
                f"| `{c['candidate_id']}`{star} | `{c.get('parent_id') or '—'}` | {c['status']} | {jp} | {zv} | {mm} | {ms} | {df} | `{top_b}` |"
            )
        out_path = self.root / "leaderboard.md"
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path
