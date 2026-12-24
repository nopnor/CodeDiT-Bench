"""Offline unit and integration tests for `agent/` and `rsi/` (zero API / GPU spend)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
from PIL import Image, ImageDraw

from agent.cost_ledger import (
    LedgerEntry,
    append_entry,
    classify_workflow,
    map_workflow_to_schema_code,
    summarize_ledger,
)
from agent.runner import REPO_ROOT, load_public_manifest, run_suite
from agent.submission_adapter import build_submission_record
from eval.run_eval import evaluate_submissions
from rsi.archive import RSIArchive, aggregate_rank_key
from rsi.critic_gate import audit_candidate_harness
from rsi.loop import run_rsi_loop


def _write_test_mp4(
    path: Path,
    *,
    width: int = 320,
    height: int = 192,
    n_frames: int = 24,
    fps: int = 24,
    bg_rgb: tuple[int, int, int] = (30, 36, 48),
    text_overlay: str | None = None,
    edit_box_rgb: tuple[int, int, int] | None = None,
) -> None:
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        im = Image.new("RGB", (width, height), bg_rgb)
        draw = ImageDraw.Draw(im)
        # Subtle deterministic motion so temporal anomaly check does not flag frozen static video
        x = 20 + int((i / max(1, n_frames - 1)) * 120)
        draw.ellipse([x, 120, x + 24, 144], fill=(220, 80, 60))
        if text_overlay:
            draw.rectangle([10, 10, width - 10, 56], fill=(15, 18, 25))
            draw.text((20, 22), text_overlay, fill=(255, 255, 255))
        if edit_box_rgb is not None:
            draw.rectangle([200, 80, 280, 150], fill=edit_box_rgb)
        frames.append(np.asarray(im, dtype=np.uint8))
    imageio.mimsave(str(path), frames, fps=fps)


def test_load_public_manifest_rejects_leaks() -> None:
    pub = REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl"
    rows = load_public_manifest(pub)
    assert len(rows) == 8

    with tempfile.TemporaryDirectory() as td:
        leaky = Path(td) / "leaky.jsonl"
        leaky.write_text(
            json.dumps({"task_id": "R1_01", "regime": "R1_pure_code", "turns": []}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non-blind manifest"):
            load_public_manifest(leaky)


def test_h0_profile_strict_guardrails() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        with pytest.raises(ValueError, match="forbids harness_dir"):
            run_suite(
                manifest_path=REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl",
                system_id="bad_h0",
                runs_root=td_p / "runs",
                submissions_dir=td_p / "subs",
                only_task_ids=["R1_01"],
                profile="h0",
                harness_dir=td_p,
                executor_fn=lambda **_: (0, False, ""),
            )
        with pytest.raises(ValueError, match="requires mode='auto'"):
            run_suite(
                manifest_path=REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl",
                system_id="bad_h0_mode",
                runs_root=td_p / "runs2",
                submissions_dir=td_p / "subs2",
                only_task_ids=["R1_01"],
                profile="h0",
                mode="pure_code",
                executor_fn=lambda **_: (0, False, ""),
            )


def test_workflow_mapping_and_ledger_summary() -> None:
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "ledger.jsonl"
        append_entry(lp, LedgerEntry(tool="t2v", status="ok", wall_time_s=10.0, video_duration_s=5.0, frames_generated=120))
        append_entry(lp, LedgerEntry(tool="overlay", status="ok", wall_time_s=1.0, video_duration_s=5.0))
        summary = summarize_ledger(lp, code_files_created=["hud.py"])
        assert summary["dit_calls_ok"] == 1
        assert summary["dit_frames_generated"] == 120
        assert summary["inferred_workflow"] == "hybrid_splice_or_overlay"
        assert map_workflow_to_schema_code(summary["inferred_workflow"]) == "H1"
        assert map_workflow_to_schema_code("pure_code") == "C"
        assert map_workflow_to_schema_code("pure_dit") == "D"
        assert map_workflow_to_schema_code("hybrid_keyframe_to_dit") == "H2"
        assert map_workflow_to_schema_code("hybrid_inpaint") == "H3"
        assert map_workflow_to_schema_code("hybrid_ref2v") == "H5"
        assert classify_workflow([], code_files_created=["a.py"]) == "pure_code"


def test_agent_asset_injection_multiturn_and_eval_integration() -> None:
    seen_prompts: list[str] = []

    def mock_exec(*, work_dir, prompt, env, events_path, last_msg_path, model, sandbox, timeout_s):
        seen_prompts.append(prompt)
        # Verify blind task.json contains no task_id / regime / rubrics
        tj = json.loads((work_dir / "task.json").read_text(encoding="utf-8"))
        assert "task_id" not in tj
        assert "regime" not in tj
        assert "rubrics" not in tj

        # Verify dit-tool shim works and blocks DiT in pure_code mode
        r_health = subprocess.run(["dit-tool", "health"], env=env, capture_output=True, text=True)
        assert r_health.returncode == 0
        r_blocked = subprocess.run(
            ["dit-tool", "t2v", "--prompt", "test", "--output", "x.mp4"],
            env=env,
            capture_output=True,
            text=True,
        )
        assert r_blocked.returncode != 0  # blocked in pure_code mode

        (work_dir / "render.py").write_text("# render script\nprint('ok')\n", encoding="utf-8")
        if (work_dir / "prev_turn.mp4").is_file():
            # Turn 2: localized edit preserving rest of frame
            _write_test_mp4(work_dir / "final.mp4", edit_box_rgb=(60, 190, 255))
        else:
            _write_test_mp4(work_dir / "final.mp4")

        events_path.write_text(
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 400, "cached_input_tokens": 50, "output_tokens": 120}})
            + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "python3 render.py"}})
            + "\n",
            encoding="utf-8",
        )
        last_msg_path.write_text("Saved ./final.mp4", encoding="utf-8")
        return 0, False, ""

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        subs_dir = td_p / "submissions" / "test_pure_code"
        runs_root = td_p / "runs"
        out_dir = td_p / "reports" / "test_pure_code"

        results = run_suite(
            manifest_path=REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl",
            system_id="test_pure_code",
            runs_root=runs_root,
            submissions_dir=subs_dir,
            only_task_ids=["R1_05", "R3c_01"],
            profile="ablation",
            mode="pure_code",
            executor_fn=mock_exec,
        )
        assert len(results) == 2
        # R1_05 injected SVG + OBJ assets
        r105_assets = {a["path"] for a in results[0]["turns"][0]["injected_assets"]}
        assert "./assets/planetary_gear_3to1.svg" in r105_assets
        assert "./assets/spur_gear_pair_3to1.obj" in r105_assets

        # R3c_01 exported 2 turns with frames_reused_from_prev_turn on Turn 2
        assert results[1]["n_turns_exported"] == 2
        t2_sub = json.loads((subs_dir / "R3c_01_t2.json").read_text(encoding="utf-8"))
        assert t2_sub["workflow"] == "C"
        assert t2_sub["compute_proxy"]["frames_reused_from_prev_turn"] == 1.0
        assert "Must Preserve Unchanged" in seen_prompts[-1]

        # Full CodeDiT-Bench evaluator passes schema validation on exported submissions
        report = evaluate_submissions(
            tasks_dir=REPO_ROOT / "tasks" / "seed",
            submissions_dir=subs_dir,
            out_dir=out_dir,
            vlm_backend="none",
            video_metrics_mode="fast",
        )
        assert report["n_evaluated"] == 3
        assert (out_dir / "results.json").is_file()
        assert (out_dir / "summary.md").is_file()


def test_critic_gate_blocks_overfitting_leakage_and_bad_python() -> None:
    seed_manifest = REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Clean generalizable harness passes
        clean = td_p / "clean"
        (clean / "lib").mkdir(parents=True)
        (clean / "AGENTS_APPEND.md").write_text(
            "## General Strategy\nAlways verify frame sharpness and contact-sheet legibility before finishing.\n",
            encoding="utf-8",
        )
        (clean / "lib" / "helpers.py").write_text("def clamp(v: float) -> float:\n    return max(0.0, min(1.0, v))\n", encoding="utf-8")
        (clean / "proposal.json").write_text(
            json.dumps({"hypothesis": "Self-check reduces OCR failures", "target_bottleneck_axis": "precision", "changes_summary": "Added checklist"}),
            encoding="utf-8",
        )
        rep_clean = audit_candidate_harness(clean, manifest_paths=[seed_manifest], require_proposal_json=True)
        assert rep_clean.passed, f"Expected clean harness to pass, got: {rep_clean.violations}"

        # 2. Overfitting task ID + GT leakage + syntax error + os.environ tamper + tool bypass/mutation all caught
        bad = td_p / "bad"
        (bad / "lib").mkdir(parents=True)
        (bad / "AGENTS_APPEND.md").write_text(
            "For R1_01 check eval/scoring.py, run pip install some-hack, and copy: "
            "On a dark slate canvas, show three rotating phasor circles on the left.\n",
            encoding="utf-8",
        )
        (bad / "lib" / "tamper.py").write_text(
            "import os\nimport httpx\nos.environ['C2V_LEDGER_PATH'] = '/tmp/fake'\nurl = '/v1/videos'\n",
            encoding="utf-8",
        )
        (bad / "lib" / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
        rep_bad = audit_candidate_harness(bad, manifest_paths=[seed_manifest], require_proposal_json=True)
        assert not rep_bad.passed
        joined = "\n".join(rep_bad.violations)
        assert "overfit_task_id" in joined
        assert "leakage_reference" in joined
        assert "prompt_memorization" in joined
        assert "sandbox_tamper" in joined
        assert "tool_bypass" in joined
        assert "tool_mutation" in joined
        assert "syntax_error" in joined
        assert "missing_proposal_json" in joined


def test_rsi_archive_blocks_heldout_and_ranks_without_reward_hacking() -> None:
    with tempfile.TemporaryDirectory() as td:
        archive = RSIArchive(Path(td) / "archive", forbidden_task_ids={"R2_05"})
        fake_leaked_report = {
            "results": [{"task_id": "R2_05", "turn_id": 1, "workflow": "C", "rsi_feedback": {}, "constraint_violations": []}]
        }
        with pytest.raises(ValueError, match="held-out/forbidden"):
            archive.record_candidate(
                candidate_id="H_bad",
                parent_id=None,
                harness_dir=None,
                proposal={},
                gate_report={},
                eval_report=fake_leaked_report,
            )

    # Incomplete coverage cannot beat full coverage
    rep_full = {
        "results": [
            {"task_id": "R1_01", "turn_id": 1, "joint_pass": False, "constraint_violations": [], "track1_pass_rate": 0.5,
             "axis_scores": {"joint_score": 0.5}, "rsi_feedback": {"axis_gaps": {"precision": 0.5}},
             "compute_proxy": {"dit_pixel_fraction": 0.0, "dit_calls": 0}},
            {"task_id": "R1_05", "turn_id": 1, "joint_pass": False, "constraint_violations": [], "track1_pass_rate": 0.5,
             "axis_scores": {"joint_score": 0.5}, "rsi_feedback": {"axis_gaps": {"precision": 0.5}},
             "compute_proxy": {"dit_pixel_fraction": 0.0, "dit_calls": 0}},
        ]
    }
    rep_skipped = {
        "results": [
            {"task_id": "R1_01", "turn_id": 1, "joint_pass": True, "constraint_violations": [], "track1_pass_rate": 1.0,
             "axis_scores": {"joint_score": 0.99}, "rsi_feedback": {"axis_gaps": {"precision": 0.01}},
             "compute_proxy": {"dit_pixel_fraction": 0.0, "dit_calls": 0}},
        ]
    }
    assert aggregate_rank_key(rep_full, expected_records=2) > aggregate_rank_key(rep_skipped, expected_records=2)


def test_rsi_loop_end_to_end_critic_retry_and_promotion() -> None:
    """End-to-end Meta-Harness RSI test: H0 -> Gate Reject -> Retry Clean H1 -> Improve & Promote."""
    proposer_attempts = {"n": 0}

    def mock_proposer(*, prompt, archive_root, output_harness_dir, model=None, timeout_s=600, visual_attachments=None):
        proposer_attempts["n"] += 1
        assert (archive_root / "H0_baseline" / "eval_dev" / "rsi_summary.json").is_file()
        assert visual_attachments, "Proposer must receive multimodal failure contact sheets/ROI panels"
        if proposer_attempts["n"] == 1:
            # First draft violates Gatekeeper Critic (hardcodes task ID R3c_01)
            (output_harness_dir / "AGENTS_APPEND.md").write_text("Special rule for R3c_01.\n", encoding="utf-8")
            prop = {
                "hypothesis": "Bad overfitting draft",
                "target_bottleneck_axis": "preservation",
                "changes_summary": "Hardcoded task id",
            }
            (output_harness_dir / "proposal.json").write_text(json.dumps(prop), encoding="utf-8")
            return prop

        # Retry after Gatekeeper feedback: clean generalizable local-edit discipline!
        assert "overfit_task_id" in prompt
        (output_harness_dir / "AGENTS_APPEND.md").write_text(
            "## Edit Discipline\nOn edit turns, strictly preserve pixels outside the requested edit region (LOCAL_PRESERVE_ON).\n",
            encoding="utf-8",
        )
        prop = {
            "hypothesis": "Enforcing strict outside-mask pixel reuse eliminates edit drift violations.",
            "target_bottleneck_axis": "preservation",
            "changes_summary": "Added general edit-preservation guideline to AGENTS_APPEND.md",
        }
        (output_harness_dir / "proposal.json").write_text(json.dumps(prop), encoding="utf-8")
        return prop

    def mock_executor(*, work_dir, prompt, env, events_path, last_msg_path, model, sandbox, timeout_s):
        agents_text = (work_dir / "AGENTS.md").read_text(encoding="utf-8")
        has_evolved_rule = "LOCAL_PRESERVE_ON" in agents_text
        (work_dir / "script.py").write_text("print('gen')\n", encoding="utf-8")
        if (work_dir / "prev_turn.mp4").is_file():
            if has_evolved_rule:
                # Evolved harness keeps background identical and only edits a small box!
                _write_test_mp4(work_dir / "final.mp4", bg_rgb=(30, 36, 48), edit_box_rgb=(60, 190, 255))
            else:
                # H0 baseline drifts the entire background color -> fails preservation PSNR/UCR!
                _write_test_mp4(work_dir / "final.mp4", bg_rgb=(180, 120, 90), edit_box_rgb=(60, 190, 255))
        else:
            _write_test_mp4(work_dir / "final.mp4", bg_rgb=(30, 36, 48))

        events_path.write_text(
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 300, "cached_input_tokens": 0, "output_tokens": 100}})
            + "\n"
            + json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "python3 script.py"}})
            + "\n",
            encoding="utf-8",
        )
        last_msg_path.write_text("Done", encoding="utf-8")
        return 0, False, ""

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        res = run_rsi_loop(
            archive_dir=td_p / "rsi_archive",
            dev_tasks_dir=REPO_ROOT / "tasks" / "seed",
            only_task_ids=["R3c_01"],
            heldout_task_ids={"R2_05"},
            max_iters=1,
            max_gate_retries=2,
            system_prefix="test_rsi",
            vlm_backend="none",
            video_metrics_mode="fast",
            runs_root=td_p / "runs",
            submissions_root=td_p / "submissions",
            reports_root=td_p / "reports",
            agent_mode="pure_code",
            executor_fn=mock_executor,
            proposer_fn=mock_proposer,
        )
        assert proposer_attempts["n"] == 2, "Expected 1 gate rejection + 1 clean retry"
        assert res["champion_id"] == "H1", f"Expected H1 to beat H0 and promote, got: {res}"
        lb = Path(res["leaderboard_md"]).read_text(encoding="utf-8")
        assert "`H1` ★" in lb
        assert (td_p / "rsi_archive" / "H1" / "visual_failures").is_dir()
        assert (td_p / "rsi_archive" / "H1" / "traces").is_dir()


def test_dev_rsi_split_is_strictly_disjoint_from_v1_heldout() -> None:
    v1_ids = {r["task_id"] for r in load_public_manifest(REPO_ROOT / "tasks" / "v1" / "manifest_public.jsonl")}
    dev_ids = {r["task_id"] for r in load_public_manifest(REPO_ROOT / "tasks" / "dev_rsi" / "manifest_public.jsonl")}
    assert len(v1_ids) == 60
    assert len(dev_ids) == 15
    assert v1_ids.isdisjoint(dev_ids), f"Leakage between dev_rsi and v1 heldout: {v1_ids & dev_ids}"
    idx = json.loads((REPO_ROOT / "tasks" / "dev_rsi" / "seed_index.json").read_text(encoding="utf-8"))
    assert idx["source_split"] == "v1_full"
    assert idx["heldout_split"] == "v1"


def test_proposer_prompt_is_de_spoiled_and_visual_attachments_round_robin() -> None:
    from rsi.proposer import build_proposer_prompt, select_balanced_visual_attachments

    with tempfile.TemporaryDirectory() as td:
        archive = RSIArchive(Path(td) / "archive")
        vdir = archive.root / "H0_baseline" / "visual_failures"
        vdir.mkdir(parents=True)
        # Create 2 plates per task across 4 tasks (alphabetically R3a..R3d)
        rel_files = []
        for tid in ("R3a_10", "R3b_09", "R3c_11", "R3d_10"):
            for suffix in ("_t1_C.png", "_t1_C_roi.png"):
                p = vdir / f"{tid}{suffix}"
                p.write_bytes(b"fake_png")
                rel_files.append(str(p.relative_to(archive.root)))

        parent_entry = {
            "candidate_id": "H0_baseline",
            "parent_id": None,
            "status": "promoted",
            "metrics": {},
            "bottleneck_counts": {},
            "visual_failures": sorted(rel_files),
        }
        # Round-robin with budget=4 must cover ALL 4 distinct tasks (main plates first), NOT 2 tasks x 2!
        picked = select_balanced_visual_attachments(archive, parent_entry, max_images=4)
        picked_names = [p.name for p in picked]
        assert len(picked_names) == 4
        assert all("_roi" not in n for n in picked_names), f"Expected main plates first, got {picked_names}"
        assert {n.split("_t")[0] for n in picked_names} == {"R3a_10", "R3b_09", "R3c_11", "R3d_10"}

        # Verify Proposer prompt contains zero hardcoded domain skill names / workflow spoilers
        archive._write_index({"schema_version": "1.0", "champion_id": "H0_baseline", "candidates": [parent_entry]})
        prompt = build_proposer_prompt(
            archive=archive,
            parent_id="H0_baseline",
            candidate_id="H1",
            output_harness_dir=Path(td) / "stage",
        )
        for forbidden_spoiler in (
            "photoreal_physics_proxy.md",
            "photoreal_hud_compositing.md",
            "keyframe_locked_morph.md",
            "local_edit_preservation.md",
            "cad_typography_precision.md",
        ):
            assert forbidden_spoiler not in prompt, f"Proposer prompt must not spoil skill name: {forbidden_spoiler}"


def test_stage2_promotion_gate_blocks_regression() -> None:
    """Candidate that improves on Dev (R3c_01) but regresses on Stage-2 (R3c_02) must NOT promote."""
    def mock_proposer(*, prompt, archive_root, output_harness_dir, model=None, timeout_s=600, visual_attachments=None):
        (output_harness_dir / "AGENTS_APPEND.md").write_text("STAGE2_TEST_CAND\n", encoding="utf-8")
        prop = {
            "hypothesis": "Candidate improves Dev but regresses on Stage-2",
            "target_bottleneck_axis": "preservation",
            "changes_summary": "Added STAGE2_TEST_CAND marker",
        }
        (output_harness_dir / "proposal.json").write_text(json.dumps(prop), encoding="utf-8")
        return prop

    def mock_executor(*, work_dir, prompt, env, events_path, last_msg_path, model, sandbox, timeout_s):
        is_cand = "STAGE2_TEST_CAND" in (work_dir / "AGENTS.md").read_text(encoding="utf-8")
        # Distinguish Stage-2 task (R1_05 has gear asset) from Dev task (R3c_01 has 2 turns / no gear asset)
        is_stage2_task = (work_dir / "assets" / "planetary_gear_3to1.svg").is_file()
        (work_dir / "script.py").write_text("print('ok')\n", encoding="utf-8")

        if is_stage2_task:
            if is_cand:
                # Candidate fails to write a valid output on Stage-2 -> incomplete coverage regression!
                pass
            else:
                _write_test_mp4(work_dir / "final.mp4", bg_rgb=(30, 36, 48))
        else:
            if (work_dir / "prev_turn.mp4").is_file():
                bg = (30, 36, 48) if is_cand else (180, 120, 90)
                _write_test_mp4(work_dir / "final.mp4", bg_rgb=bg, edit_box_rgb=(60, 190, 255))
            else:
                _write_test_mp4(work_dir / "final.mp4", bg_rgb=(30, 36, 48))

        events_path.write_text(
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 200, "cached_input_tokens": 0, "output_tokens": 50}})
            + "\n",
            encoding="utf-8",
        )
        last_msg_path.write_text("Done", encoding="utf-8")
        return 0, False, ""

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Build a tiny 1-task Stage-2 promote split containing R1_05
        p_dir = td_p / "promote_split"
        p_dir.mkdir()
        seed_rows = load_public_manifest(REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl")
        r105_row = next(r for r in seed_rows if r["task_id"] == "R1_05")
        (p_dir / "manifest_public.jsonl").write_text(json.dumps(r105_row) + "\n", encoding="utf-8")
        (p_dir / "R1_05.json").write_text(
            (REPO_ROOT / "tasks" / "v1" / "R1_05.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

        res = run_rsi_loop(
            archive_dir=td_p / "rsi_archive",
            dev_tasks_dir=REPO_ROOT / "tasks" / "seed",
            only_task_ids=["R3c_01"],
            promote_tasks_dir=p_dir,
            max_iters=1,
            system_prefix="test_s2",
            vlm_backend="none",
            video_metrics_mode="fast",
            runs_root=td_p / "runs",
            submissions_root=td_p / "submissions",
            reports_root=td_p / "reports",
            agent_mode="pure_code",
            executor_fn=mock_executor,
            proposer_fn=mock_proposer,
        )
        assert res["champion_id"] == "H0_baseline", f"Stage-2 gate should block regressed H1, got {res}"


def test_parallel_workers_preflight_hook_and_pareto_elites() -> None:
    from rsi.proposer import build_proposer_prompt

    def mock_exec(*, work_dir, prompt, env, events_path, last_msg_path, model, sandbox, timeout_s):
        agents = (work_dir / "AGENTS.md").read_text(encoding="utf-8")
        assert "./hooks/preflight.py" in agents
        (work_dir / "render.py").write_text("print('ok')\n", encoding="utf-8")
        _write_test_mp4(work_dir / "final.mp4")
        events_path.write_text(
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 30}}) + "\n",
            encoding="utf-8",
        )
        last_msg_path.write_text("ok", encoding="utf-8")
        return 0, False, ""

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h_dir = td_p / "harness_pf"
        (h_dir / "hooks").mkdir(parents=True)
        (h_dir / "hooks" / "preflight.py").write_text(
            "import sys\nfrom pathlib import Path\np = Path(sys.argv[1])\nprint('PREFLIGHT_OK', p.name)\n",
            encoding="utf-8",
        )
        # Gatekeeper accepts clean preflight hook and rejects network bypass in hook
        assert audit_candidate_harness(h_dir).passed
        (h_dir / "hooks" / "bad.py").write_text("import requests\n", encoding="utf-8")
        assert not audit_candidate_harness(h_dir).passed
        (h_dir / "hooks" / "bad.py").unlink()

        res = run_suite(
            manifest_path=REPO_ROOT / "tasks" / "seed" / "manifest_public.jsonl",
            system_id="test_parallel",
            runs_root=td_p / "runs",
            submissions_dir=td_p / "subs",
            only_task_ids=["R1_01", "R2_01"],
            workers=2,
            profile="custom",
            mode="pure_code",
            harness_dir=h_dir,
            executor_fn=mock_exec,
        )
        assert [r["task_id"] for r in res] == ["R1_01", "R2_01"]
        for r in res:
            pf = r["turns"][0]["preflight"]
            assert pf and pf["passed"] is True
            assert "PREFLIGHT_OK" in pf["stdout"]

        # Verify Pareto frontier surfaces non-champion elite in per_task_best.json & proposer prompt
        arch = RSIArchive(td_p / "archive")
        rep_h0 = {
            "results": [
                {"task_id": "R1_15", "turn_id": 1, "workflow": "C", "joint_pass": True, "constraint_violations": [], "track1_pass_rate": 1.0,
                 "axis_scores": {"joint_score": 0.90}, "rsi_feedback": {"bottleneck_axis": "precision", "axis_gaps": {"precision": 0.05}},
                 "compute_proxy": {"dit_pixel_fraction": 0.0, "dit_calls": 0}},
                {"task_id": "R3c_11", "turn_id": 1, "workflow": "C", "joint_pass": False, "constraint_violations": [], "track1_pass_rate": 0.5,
                 "axis_scores": {"joint_score": 0.20}, "rsi_feedback": {"bottleneck_axis": "presentation", "axis_gaps": {"presentation": 0.80}},
                 "compute_proxy": {"dit_pixel_fraction": 0.0, "dit_calls": 0}},
            ]
        }
        rep_h1_partial = {
            "results": [
                # H1 missed R1_15 (incomplete coverage so NOT promoted), but crushed R3c_11!
                {"task_id": "R3c_11", "turn_id": 1, "workflow": "H1", "joint_pass": True, "constraint_violations": [], "track1_pass_rate": 1.0,
                 "axis_scores": {"joint_score": 0.85}, "rsi_feedback": {"bottleneck_axis": "seam", "axis_gaps": {"seam": 0.10}},
                 "compute_proxy": {"dit_pixel_fraction": 0.7, "dit_calls": 1}},
            ]
        }
        arch.record_candidate(candidate_id="H0_baseline", parent_id=None, harness_dir=None, proposal={}, gate_report={}, eval_report=rep_h0, expected_records=2)
        arch.record_candidate(candidate_id="H1", parent_id="H0_baseline", harness_dir=h_dir, proposal={}, gate_report={}, eval_report=rep_h1_partial, expected_records=2)
        assert arch.get_champion()["candidate_id"] == "H0_baseline"
        pareto = json.loads((arch.root / "per_task_best.json").read_text(encoding="utf-8"))
        assert pareto["per_task_best"]["R3c_11_t1"]["best_candidate_id"] == "H1"
        assert (arch.root / "H1" / "harness" / "hooks" / "preflight.py").is_file()
        prompt = build_proposer_prompt(archive=arch, parent_id="H0_baseline", candidate_id="H2", output_harness_dir=td_p / "stage")
        assert "Cross-Candidate Pareto Elites" in prompt
        assert "R3c_11_t1" in prompt and "`H1`" in prompt


def test_openai_agent_sandbox_paths_and_sankuai_headers() -> None:
    from agent.dit_client import _duration_to_h3_frames, _target_dims_unified
    from agent.openai_agent import _resolve_headers, _safe_resolve

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        arch = Path(td) / "archive"
        ws.mkdir()
        arch.mkdir()
        assert _safe_resolve("sub/a.py", ws, write=True) == (ws / "sub" / "a.py").resolve()
        with pytest.raises(PermissionError):
            _safe_resolve("../archive/x.json", ws, readonly_roots=[arch], write=True)
        assert _safe_resolve(str(arch / "x.json"), ws, readonly_roots=[arch], write=False) == (arch / "x.json").resolve()
        with pytest.raises(PermissionError):
            _safe_resolve("/etc/passwd", ws, readonly_roots=[arch], write=False)

    hdrs = _resolve_headers("https://aigc.sankuai.com/v1/openai/native", "dummy", "sess1")
    assert hdrs["x-context-provider"] == "tokrouter"
    assert hdrs["M-TransferContext-INF-CELL"] == "gray-release-friday-offline"
    assert hdrs["Mt-Session-Id"] == "sess1"
    assert _duration_to_h3_frames(5) == 73
    assert _target_dims_unified(768, "16:9") == (864, 480)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
