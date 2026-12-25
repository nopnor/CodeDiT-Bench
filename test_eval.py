"""End-to-end unit tests for CodeDiT-Bench eval suite (no toy baseline claims).

Tests:
1-5. physics_gt analytic & RK4 checks
6-8. trackers & preservation unit tests
9.   vlm_judge accuracy-aware penalty
10+. Synthetic reports, schema, blind judge, v3.2 neural adapters and scoring gates.
All model calls use fixtures. The optional Transformers output type is imported locally.

Usage: python test_eval.py
"""
from contextlib import contextmanager
import importlib.util
import shutil
import uuid
import json
import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from eval import physics_gt as P  # noqa: E402
from eval import ocr_eval, preservation, trackers, vlm_judge  # noqa: E402

rng = np.random.default_rng(0)


@contextmanager
def _fixture_dir():
    # On Windows, Python 3.13+ mkdtemp sets a private ACL that can exclude a
    # restricted test process. Inherit the temp parent's ACL for synthetic data.
    if sys.platform != "win32":
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp
        return
    path = pathlib.Path(tempfile.gettempdir()) / ("coded_it_test_" + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        if path.exists():
            shutil.rmtree(path)


def _draw_disc(frame, cx_px, cy_px, radius_px, rgb):
    h, w, _ = frame.shape
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx - cx_px) ** 2 + (yy - cy_px) ** 2) <= radius_px ** 2
    frame[m] = rgb


def test_incline_acceleration_recovery():
    r = P.incline(30, 0.0, 9.81, 2.0)
    s = r["s"] + rng.normal(0, 0.005, len(r["s"]))
    assert P.rel_error(P.fit_acceleration(r["t"], s), 4.905) < 0.05


def test_pendulum_period_recovery():
    r = P.pendulum(1.0, 10, 9.81)
    sub = slice(None, None, 8)
    th = r["theta"][sub] + rng.normal(0, 0.002, len(r["theta"][sub]))
    assert P.rel_error(P.estimate_period(r["t"][sub], th), 2.010) < 0.02


def test_spring_period_recovery():
    r = P.spring_mass(0.5, 20.0, 0.1)
    assert P.rel_error(P.estimate_period(r["t"], r["x"]), 0.9935) < 0.01


def test_trajectory_rmse_detects_wrong_physics():
    ref = P.projectile(6.0, 45, 9.81)
    good = np.stack([ref["x"], ref["y"]], 1) + rng.normal(0, 0.01, (len(ref["x"]), 2))
    bad = P.projectile(6.0, 45, 1.62)
    assert P.trajectory_rmse(good, np.stack([ref["x"], ref["y"]], 1)) < 0.05
    assert P.trajectory_rmse(np.stack([bad["x"], bad["y"]], 1), np.stack([ref["x"], ref["y"]], 1)) > 0.5


def test_collision_exchanges_velocity():
    r = P.elastic_collision_1d(0.17, 0.17, 2.0, 0.0, 0.2, 1.4, 0.03)
    assert abs(r["v1_after"]) < 1e-9 and abs(r["v2_after"] - 2.0) < 1e-9


def test_tracker_projectile_video():
    gt = P.projectile(6.0, 45, 9.81)
    fps, n, h, w = 16, 24, 240, 360
    frames = np.full((n, h, w, 3), 0.9, dtype=np.float32)
    scale = 75.0
    for f in range(n):
        t = min(f / fps, gt["t_end"])
        xm = float(np.interp(t, gt["t"], gt["x"]))
        ym = float(np.interp(t, gt["t"], gt["y"]))
        _draw_disc(frames[f], 40.0 + xm * scale, 200.0 - ym * scale, 12, [0.9, 0.1, 0.1])
    res = trackers.eval_projectile(frames, {"v0": 6.0, "angle_deg": 45, "g": 9.81, "h0": 0.0}, color="red", fps=fps)
    assert res["status"] == "ok" and res["passed"], res


def test_tracker_count_order_timing():
    fps, dur = 16, 6
    n, h, w = fps * dur, 240, 360
    frames = np.full((n, h, w, 3), 0.85, dtype=np.float32)
    colors = ["red", "blue", "green", "yellow", "purple"]
    rgbs = [[0.9, 0.1, 0.1], [0.1, 0.25, 0.9], [0.1, 0.8, 0.2], [0.92, 0.92, 0.1], [0.7, 0.15, 0.85]]
    onsets = [0.5, 1.5, 2.5, 3.5, 4.5]
    for f in range(n):
        t = f / fps
        for k, (ons, rgb) in enumerate(zip(onsets, rgbs)):
            if t >= ons:
                _draw_disc(frames[f], 50 + k * 60, 120, 14, rgb)
    res = trackers.eval_count_order_timing(frames, colors, onsets, fps=fps)
    assert res["passed"] and res["order_acc"] == 1.0, res


def test_preservation_local_vs_drifted():
    n, h, w = 16, 120, 160
    bg = rng.uniform(0.2, 0.7, (1, h, w, 3)).astype(np.float32)
    base = np.repeat(bg, n, axis=0)
    local_edit = base.copy()
    mask = np.zeros((n, h, w), dtype=bool)
    mask[:, 45:75, 65:95] = True
    local_edit[:, 45:75, 65:95] = [0.9, 0.1, 0.1]
    res_good = preservation.eval_preservation(base, local_edit, edit_mask=mask)
    assert res_good["passed"] and res_good["outside_mask_psnr"] >= 59.0, res_good

    drifted = np.clip(local_edit + rng.normal(0, 0.08, local_edit.shape).astype(np.float32), 0, 1)
    res_bad = preservation.eval_preservation(base, drifted, edit_mask=mask)
    assert not res_bad["passed"] and res_bad["outside_mask_ucr"] > 0.3, res_bad


def test_cumulative_drift_multi_turn():
    rng = np.random.default_rng(7)
    t1 = np.full((12, 64, 64, 3), 0.35, dtype=np.float32)
    mask = np.zeros((12, 64, 64), dtype=bool)
    mask[:, 16:40, 16:40] = True
    t2 = t1.copy()
    t2[mask] = 0.75
    t3_clean = t2.copy()
    t3_clean[mask] = 0.90
    res_ok = preservation.eval_cumulative_drift(t1, t2, t3_clean, edit_mask=mask)
    assert res_ok["passed"] and res_ok["cumulative_ucr"] == 0.0, res_ok

    # Cumulative subtle drift across turns (4% per turn -> undetectable per turn if small, but fails Turn 1->3)
    t2_d = np.clip(t2 + rng.uniform(-0.04, 0.04, t2.shape).astype(np.float32), 0, 1)
    t3_d = np.clip(t2_d + rng.uniform(0.03, 0.07, t2.shape).astype(np.float32), 0, 1)
    res_drift = preservation.eval_cumulative_drift(t1, t2_d, t3_d, edit_mask=mask, delta=0.05, ucr_max=0.08)
    assert res_drift["cumulative_ucr"] > 0.5 and not res_drift["passed"], res_drift


def test_accuracy_aware_score():
    from eval import pairwise_elo, roi_crops

    high_real_wrong = vlm_judge.accuracy_aware_score(1.0, [False, False, False, False, True])
    high_real_right = vlm_judge.accuracy_aware_score(1.0, [True, True, True, True, True])
    assert high_real_wrong == 0.4 and high_real_right == 1.0

    parsed_010 = vlm_judge._finalize_parsed(
        {"rubrics": [{"id": "r1"}, {"id": "r2"}]},
        {"rubrics": {"r1": True, "r2": True}, "realism_0_10": 8.5, "seam_0_10": 9.0, "notes": "clean"},
    )
    assert parsed_010["realism_0_1"] == 0.85 and parsed_010["accuracy_aware_score"] == 0.85
    assert parsed_010["seam_0_10"] == 9.0

    # Swapped pairwise vote logic & Bradley-Terry MLE Elo ranking
    assert pairwise_elo.resolve_swapped_vote("A", "B") == ("a", True)
    assert pairwise_elo.resolve_swapped_vote("B", "A") == ("b", True)
    assert pairwise_elo.resolve_swapped_vote("A", "A") == ("tie", False)
    matches = [
        {"system_a": "Hybrid", "system_b": "PureDiT", "winner": "a"},
        {"system_a": "Hybrid", "system_b": "PureCode", "winner": "a"},
        {"system_a": "PureCode", "system_b": "PureDiT", "winner": "a"},
        {"system_a": "Hybrid", "system_b": "PureDiT", "winner": "a"},
    ]
    bt = pairwise_elo.fit_bradley_terry_elo(matches, n_bootstrap=200)
    top_sys = [r["system"] for r in bt["rankings"]]
    assert top_sys == ["Hybrid", "PureCode", "PureDiT"], bt

    # ROI box detector on synthetic video
    vid = np.full((8, 240, 320, 3), 0.2, dtype=np.float32)
    vid[:, 40:100, 200:260, :] = 0.8
    for f in range(8):
        vid[f, 120:160, 40 + f * 5 : 70 + f * 5, 0] = 0.95
    boxes = roi_crops.detect_roi_boxes(vid, n_boxes=2, crop_size=120)
    assert len(boxes) == 2 and boxes[0][0] == "ROI-Motion" and boxes[1][0] == "ROI-Detail"

    # Dual native MP4 + ROI comparison plate payload check
    with _fixture_dir() as tmp:
        tp = pathlib.Path(tmp)
        plate = tp / "plate.png"
        va = tp / "a.mp4"
        vb = tp / "b.mp4"
        plate.write_bytes(b"png")
        va.write_bytes(b"mp4a")
        vb.write_bytes(b"mp4b")
        p_vid = pairwise_elo.build_pairwise_payload_parts(plate, "judge", "gemini", va, vb, send_video=True)
        assert [x.get("inline_data", {}).get("mime_type") for x in p_vid[1:]] == ["video/mp4", "video/mp4", "image/png"]
        p_img = pairwise_elo.build_pairwise_payload_parts(plate, "judge", "gemini", va, vb, send_video=False)
        assert [x.get("inline_data", {}).get("mime_type") for x in p_img[1:]] == ["image/png"]


def test_ocr_order_sequence():
    from PIL import Image, ImageDraw, ImageFont

    def _font(sz):
        for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            if pathlib.Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=sz)
                except OSError:
                    pass
        return ImageFont.load_default()

    f_big = _font(40)
    evs = ["00:00", "00:02", "00:04"]
    frames = []
    for label in evs:
        im = Image.new("RGB", (480, 180), (15, 23, 42))
        ImageDraw.Draw(im).text((40, 60), label, fill=(248, 250, 252), font=f_big)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        frames.extend([arr, arr])
    res = ocr_eval.eval_text_order(np.stack(frames, axis=0), evs, cer_max=0.10, n_sample_frames=6)
    assert res["status"] == "ok" and res["order_acc"] == 1.0 and res["passed"], res


def test_ocr_eval_real_text_frame():
    from PIL import Image, ImageDraw, ImageFont

    if not ocr_eval.has_ocr_backend():
        raise AssertionError("Expected rapidocr_onnxruntime or easyocr backend to be installed")

    def _font(sz):
        for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/consola.ttf"):
            if pathlib.Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=sz)
                except OSError:
                    pass
        return ImageFont.load_default()

    f_big = _font(36)
    img_ok = Image.new("RGB", (640, 240), (15, 23, 42))
    d1 = ImageDraw.Draw(img_ok)
    d1.text((40, 40), "ALT 1,420 m", fill=(248, 250, 252), font=f_big)
    d1.text((40, 120), "SPD 68 km/h", fill=(248, 250, 252), font=f_big)
    frames_ok = np.repeat(np.asarray(img_ok, dtype=np.float32)[None] / 255.0, 4, axis=0)
    res_ok = ocr_eval.eval_text_targets(frames_ok, ["ALT 1,420 m", "SPD 68 km/h"], cer_max=0.10, n_sample_frames=2)
    assert res_ok["status"] == "ok" and res_ok["passed"], res_ok

    img_bad = Image.new("RGB", (640, 240), (15, 23, 42))
    d2 = ImageDraw.Draw(img_bad)
    d2.text((40, 40), "XZQ 9999", fill=(248, 250, 252), font=f_big)
    frames_bad = np.repeat(np.asarray(img_bad, dtype=np.float32)[None] / 255.0, 4, axis=0)
    res_bad = ocr_eval.eval_text_targets(frames_bad, ["ALT 1,420 m", "SPD 68 km/h"], cer_max=0.10, n_sample_frames=2)
    assert res_bad["status"] == "ok" and not res_bad["passed"], res_bad


def test_end_to_end_eval_and_compare():
    if importlib.util.find_spec("imageio") is None and importlib.util.find_spec("cv2") is None:
        print("skip test_end_to_end_eval_and_compare (neither imageio nor cv2 installed locally)")
        return
    from eval import compare_systems, run_eval, video_io  # noqa: E402

    root = pathlib.Path(__file__).parent
    with _fixture_dir() as tmp:
        tmp_p = pathlib.Path(tmp)
        sub_a = tmp_p / "sub_a"
        sub_b = tmp_p / "sub_b"
        sub_a.mkdir()
        sub_b.mkdir()

        # Synthetic fixture for R3d_02 projectile (correct physics in sub_a, wrong uniform-line in sub_b)
        gt = P.projectile(6.0, 45, 9.81)
        fps, n, h, w = 24, 36, 240, 360
        fa = np.full((n, h, w, 3), 0.9, dtype=np.float32)
        fb = np.full((n, h, w, 3), 0.9, dtype=np.float32)
        for f in range(n):
            t = min(f / fps, gt["t_end"])
            xm = float(np.interp(t, gt["t"], gt["x"]))
            ym = float(np.interp(t, gt["t"], gt["y"]))
            _draw_disc(fa[f], 40.0 + xm * 75.0, 200.0 - ym * 75.0, 12, [0.9, 0.1, 0.1])
            _draw_disc(fb[f], 40.0 + f * 7.0, 160.0, 12, [0.9, 0.1, 0.1])
        video_io.save_video(fa, sub_a / "R3d_02_t1.mp4", fps=fps)
        video_io.save_video(fb, sub_b / "R3d_02_t1.mp4", fps=fps)

        (sub_a / "R3d_02_t1.json").write_text(json.dumps({
            "task_id": "R3d_02", "workflow": "H5", "system": "SimFixture", "turn_id": 1,
            "video_path": "R3d_02_t1.mp4",
            "compute_proxy": {"dit_calls": 1, "dit_frames_generated": 36, "dit_pixel_fraction": 1.0}
        }), encoding="utf-8")
        (sub_b / "R3d_02_t1.json").write_text(json.dumps({
            "task_id": "R3d_02", "workflow": "D", "system": "NaiveFixture", "turn_id": 1,
            "video_path": "R3d_02_t1.mp4",
            "compute_proxy": {"dit_calls": 1, "dit_frames_generated": 36, "dit_pixel_fraction": 1.0}
        }), encoding="utf-8")

        rep_a = run_eval.evaluate_submissions(root / "tasks" / "v1", sub_a, tmp_p / "rep_a", system_id="H5_Sim",
                                              vision_encoder=_FakeEncoder(), cache_dir=tmp_p / "cache")
        rep_b = run_eval.evaluate_submissions(root / "tasks" / "v1", sub_b, tmp_p / "rep_b", system_id="D_Naive", video_metrics_mode="fast")
        assert rep_a["regime_summary"]["R3_hybrid"]["mean_track1_pass_rate"] == 1.0, rep_a
        assert rep_b["regime_summary"]["R3_hybrid"]["mean_track1_pass_rate"] == 0.0, rep_b
        assert "video_metrics_summary" in rep_a and "rsi_feedback" in rep_a["results"][0]

        md = compare_systems.compare_reports([tmp_p / "rep_a", tmp_p / "rep_b"], tmp_p / "cmp.md", tasks_dir=root / "tasks" / "v1")
        assert "Off-the-Shelf Vision Baselines" in md and "CLIPScore" in md and "DINO-Asset" in md
        result = rep_a["results"][0]
        assert "A_img_courtyard_scale" in result["video_metrics"]["dino"]["asset_fidelity_by_id"]
        assert len(result["video_metrics"]["vision"]["sample_indices"]) == 16
        for group in (rep_a["video_metrics_summary"], rep_a["regime_summary"][result["regime"]],
                      rep_a["subtask_summary"][result["subtask"]]):
            assert group["mean_dino_asset_fidelity"] is not None
            assert group["mean_dino_preservation_similarity"] is None and group["mean_joint_score"] is None
            assert group["mean_clip_text_score"] == round(result["axis_scores"]["clip_text_score"], 4)
        assert rep_b["video_metrics_summary"]["mean_clip_frame_consistency"] is None
        with np.testing.assert_raises_regex(ValueError, "SHA-256 mismatch"):
            run_eval._load_ref_images({"asset_ids": ["bad"]}, {"bad": dict(type="image", path="README.md", sha256="bad")})
        assert "H5_Sim" in md and "D_Naive" in md and "100.0%" in md and "0.0%" in md and "Flow Dyn" in md


def test_video_metrics_scoring_and_blind_judge():
    from eval import compare_systems, scoring, video_metrics

    # 1. Video metrics: blank/frozen detection + optical flow & sharpness + graceful CLIP/DINO skip
    blank = np.zeros((10, 120, 160, 3), dtype=np.float32)
    vm_blank = video_metrics.eval_video_metrics(blank, prompt="test", mode="full", encoder=_FakeEncoder())
    assert vm_blank["temporal"]["is_blank_or_corrupt"] is True
    assert vm_blank["temporal"]["is_frozen_static"] is True
    assert vm_blank["flow_sharpness"]["status"] == "ok"
    assert vm_blank["clip"]["status"] in ("ok", "skipped_missing_dependency")
    assert vm_blank["dino"]["status"] in ("ok", "skipped_missing_dependency")

    moving = np.full((12, 120, 160, 3), 0.25, dtype=np.float32)
    for f in range(12):
        _draw_disc(moving[f], 25 + f * 9, 60, 14, [0.9, 0.2, 0.2])
    vm_mov = video_metrics.eval_video_metrics(moving, prompt="red ball moving", mode="fast")
    assert vm_mov["temporal"]["is_blank_or_corrupt"] is False
    assert vm_mov["temporal"]["is_frozen_static"] is False
    assert vm_mov["flow_sharpness"]["flow_dynamic_degree"] > 0.0

    # 2. Blind leak redaction & style calibration guard
    redacted = vlm_judge.redact_blind_text("Generated by Minimax-H3 via ComfyUI -> foo/bar.mp4 Pure-DiT")
    assert "minimax" not in redacted.lower() and "comfyui" not in redacted.lower() and ".mp4" not in redacted.lower()

    cal = vlm_judge._finalize_parsed(
        {"rubrics": [{"id": "r1"}, {"id": "r2"}]},
        {
            "visual_style_detected": "2d_vector_graphic",
            "graphic_clarity_raw": 0.96,
            "photorealism_raw": 0.88,
            "rubrics": {"r1": 2, "r2": 2},
        },
        presentation_target="mixed",
    )
    assert cal["photorealism_raw"] <= 0.20 and cal["graphic_clarity_raw"] == 0.96

    # 3. Symmetric bottleneck AND-gate: high precision + 0 photorealism FAILS R3 mixed, PASSES R1 graphic_clarity!
    t_r3 = {"task_id": "R3a_01", "regime": "R3_hybrid"}
    t_r1 = {"task_id": "R1_01", "regime": "R1_pure_code"}
    turn = {
        "turn_id": 1,
        "rubrics": [
            {"id": "r1", "dimension": "controllability"},
            {"id": "r2", "dimension": "seam"},
        ],
    }
    vlm_vec = {
        "status": "ok",
        "rubrics": {"r1": 2, "r2": 2},
        "graphic_clarity_raw": 0.98,
        "photorealism_raw": 0.10,
        "visual_style_detected": "2d_vector_graphic",
        "injection_suspected": False,
    }
    s_r3 = scoring.score_turn_decoupled(t_r3, turn, {"c1": {"passed": True}}, vlm_vec, vm_mov)
    assert s_r3["joint_pass"] is False and s_r3["axis_scores"]["presentation"] == 0.10
    assert s_r3["rsi_feedback"]["bottleneck_axis"] == "presentation"

    s_r1 = scoring.score_turn_decoupled(t_r1, turn, {"c1": {"passed": True}}, vlm_vec, vm_mov)
    assert s_r1["joint_pass"] is True and s_r1["axis_scores"]["presentation"] == 0.98

    # Visual prompt-injection flag hard-blocks pass
    vlm_inj = dict(vlm_vec, injection_suspected=True)
    s_inj = scoring.score_turn_decoupled(t_r1, turn, {"c1": {"passed": True}}, vlm_inj, vm_mov)
    assert s_inj["joint_pass"] is False and "injection_suspected" in s_inj["constraint_violations"]

    # 4. Lexicographic ranking prefers passing candidate over high-realism blocked candidate
    k_pass = scoring.lexicographic_rank_key({"joint_pass": True, "constraint_violations": [], "axis_scores": {"joint_score": 0.72}, "rsi_feedback": {"axis_gaps": {"precision": 0.1}}, "compute_proxy": {"dit_pixel_fraction": 0.5, "dit_calls": 1}})
    k_fail = scoring.lexicographic_rank_key({"joint_pass": False, "constraint_violations": ["c1"], "axis_scores": {"joint_score": 0.0}, "rsi_feedback": {"axis_gaps": {"precision": 1.0}}, "compute_proxy": {"dit_pixel_fraction": 1.0, "dit_calls": 1}})
    assert k_pass > k_fail

    # 5. Cross-judge agreement helper
    rep_x = {"results": [{"task_id": "R1_01", "turn_id": 1, "joint_pass": True, "axis_scores": {"joint_score": 0.90}, "vlm_judge": {"rubrics": {"r1": 2, "r2": 2}}}]}
    rep_y = {"results": [{"task_id": "R1_01", "turn_id": 1, "joint_pass": True, "axis_scores": {"joint_score": 0.85}, "vlm_judge": {"rubrics": {"r1": 2, "r2": 1}}}]}
    agr = compare_systems.cross_judge_agreement(rep_x, rep_y)
    assert agr["pass_agreement"] == 1.0 and agr["rubric_within_1"] == 1.0 and agr["rubric_exact"] == 0.5

    # 6. No stale placeholder judge models & blind pairwise prompt
    vlm_src = (pathlib.Path(__file__).parent / "eval" / "vlm_judge.py").read_text(encoding="utf-8")
    elo_src = (pathlib.Path(__file__).parent / "eval" / "pairwise_elo.py").read_text(encoding="utf-8")
    for bad_model in ("gemini-2.5-flash", "gpt-4o", "claude-opus-4-6"):
        assert bad_model not in vlm_src and bad_model not in elo_src, bad_model
    from eval import pairwise_elo as _pe
    bp = _pe.build_pairwise_prompt(t_r3, {"turn_id": 1, "instruction": "test", "rubrics": []})
    assert "R3_hybrid" not in bp and "regime" not in bp.lower()

    # 7. Pure-acting R2 task gets precision=1.0 (no false None joint_pass) & Turn-1 preservation blends into temporal
    t_r2 = {"task_id": "R2_01", "regime": "R2_pure_dit"}
    turn_r2 = {
        "turn_id": 1,
        "rubrics": [
            {"id": "r1", "dimension": "realism"},
            {"id": "r2", "dimension": "preservation"},
        ],
    }
    vlm_r2 = {
        "status": "ok",
        "rubrics": {"r1": 2, "r2": 2},
        "graphic_clarity_raw": 0.80,
        "photorealism_raw": 0.85,
        "visual_style_detected": "photoreal_synthetic",
        "injection_suspected": False,
    }
    s_r2 = scoring.score_turn_decoupled(t_r2, turn_r2, {"c1": {"passed": None}}, vlm_r2, vm_mov)
    assert s_r2["axis_scores"]["precision"] == 1.0, s_r2
    assert s_r2["joint_pass"] is True and s_r2["axis_scores"]["joint_score"] is not None, s_r2
    assert s_r2["axis_scores"]["temporal"] > vm_mov["temporal"]["motion_smoothness"] - 1e-6

    # 8. Zero-leakage manifest_public.jsonl & aligned 8-task seed split
    root = pathlib.Path(__file__).parent
    si = json.loads((root / "tasks" / "seed" / "seed_index.json").read_text(encoding="utf-8"))
    assert si["count"] == 8 and len(si["task_ids"]) == 8
    leak_keys = {"regime", "subtask", "axes", "metrics", "constraints", "rubrics", "physics_ref", "frontier_failure_analysis", "hypothesis"}
    for sp, want_n in (("seed", 8), ("v1", 60), ("v1_full", 120)):
        lines = [json.loads(ln) for ln in (root / "tasks" / sp / "manifest_public.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == want_n, (sp, len(lines))
        for row in lines:
            assert not (set(row.keys()) & leak_keys), (sp, row.get("task_id"))
            for tr in row.get("turns", []):
                assert not (set(tr.keys()) & leak_keys), (sp, row.get("task_id"))

    # 9. Mocked isolated read-only codex_cli backend (outside repo temp dir + stripped env)
    from unittest import mock
    import subprocess as _sp
    captured = {}

    def _fake_run(cmd, cwd, env, input, encoding, capture_output, check, timeout):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        out_idx = cmd.index("-o") + 1
        pathlib.Path(cmd[out_idx]).write_text(
            json.dumps({
                "scene_summary": "ok",
                "visual_style_detected": "2d_vector_graphic",
                "observed_transcriptions": ["RATIO 3:1"],
                "injection_suspected": False,
                "graphic_clarity_raw": 0.9,
                "photorealism_raw": 0.1,
                "realism_0_10": 1.0,
                "seam_0_10": 9.0,
                "rubrics": {"r1": 2, "r2": 2},
                "notes": "mocked codex",
            }),
            encoding="utf-8",
        )
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    with _fixture_dir() as tmp:
        img = pathlib.Path(tmp) / "cs.png"
        img.write_bytes(b"fake_png_bytes_for_codex_mock")
        old_key = vlm_judge.os.environ.get("VLM_API_KEY")
        vlm_judge.os.environ["VLM_API_KEY"] = "SHOULD_BE_STRIPPED"
        try:
            with _fixture_dir() as isolated, mock.patch.object(tempfile, "mkdtemp", return_value=str(isolated)), \
                 mock.patch.object(vlm_judge, "_codex_executable", return_value="codex"), \
                 mock.patch.object(vlm_judge.subprocess, "run", side_effect=_fake_run):
                res_cx = vlm_judge.score_with_vlm(
                    t_r1,
                    {
                        "turn_id": 1,
                        "instruction": "Show planetary gear labeled RATIO 3:1",
                        "rubrics": [
                            {"id": "r1", "dimension": "controllability", "question": "Is RATIO 3:1 sharp?"},
                            {"id": "r2", "dimension": "seam", "question": "Are edges clean?"},
                        ],
                    },
                    img,
                    backend="codex_cli",
                    cache_dir=pathlib.Path(tmp) / "c",
                )
        finally:
            if old_key is None:
                vlm_judge.os.environ.pop("VLM_API_KEY", None)
            else:
                vlm_judge.os.environ["VLM_API_KEY"] = old_key
    assert res_cx["status"] == "ok" and res_cx["backend"] == "codex_cli", res_cx
    assert "VLM_API_KEY" not in captured["env"]
    assert not pathlib.Path(captured["cwd"]).resolve().is_relative_to(root.resolve())
    assert "-s" in captured["cmd"] and "read-only" in captured["cmd"]


class _FakeEncoder:
    """Encode red-channel labels as orthogonal or opposite features on a 2x2 grid."""
    clip_model = "fixture-clip"
    dino_model = "fixture-dino"
    vectors = np.array([[2., 0.], [0., 3.], [-2., 0.]])

    def __init__(self):
        self.calls = 0
        self.batch_sizes = []

    def clip_images(self, frames):
        self.calls += 1
        return self.vectors[frames[:, 0, 0, 0] % 3]

    def clip_text(self, windows):
        self.windows = windows
        return self.vectors[np.arange(len(windows)) % 2]

    def dino_images(self, frames):
        self.calls += 1
        self.batch_sizes.append(len(frames))
        h, w = frames.shape[1:3]
        patches = self.vectors[frames[:, ::h // 2, ::w // 2, 0][:, :2, :2] % 3]
        return patches[:, 0, 0], patches


def _labels(*labels):
    return np.broadcast_to(np.array(labels, dtype=np.uint8)[:, None, None, None], (len(labels), 8, 8, 3)).copy()


def test_dense_vision_and_clip_math():
    from eval import video_metrics as vm
    for n, fps, count in [(6, 30, 6), (40, 60, 16), (120, 24, 20), (300, 24, 32), (40, 0, 32)]:
        np.testing.assert_array_equal(vm._dense_indices(n, fps), np.linspace(0, n - 1, count).round())
    enc = _FakeEncoder()
    out = vm.eval_video_metrics(_labels(0, 1, 1, 2), prompt="x", encoder=enc, mode="full",
                                ref_images={"START": _labels(1)[0], "End": _labels(2)[0], "any": _labels(1)[0]})
    vision = out["vision"]
    for model in ("clip", "dino"):
        assert np.isclose(vision[model + "_adjacent_consistency"], 1/3)
        assert vision[model + "_min_adjacent"] == 0
    assert np.isclose(vision["clip_frame_consistency"], 1/6)
    assert np.isclose(vision["dino_subject_consistency"], 1/6)
    assert vision["clip_temporal_consistency"] == vision["clip_frame_consistency"]
    assert np.isclose(vision["temporal_vision_score"], .7/3 + .3/6)
    assert vision["vision_abrupt_subject_drop"] is True
    assert vision["dino_drift_end"] == 2.0 and vision["dino_first_frame_consistency"] == 0.
    assert out["dino"]["asset_fidelity_by_id"] == {"START": 0., "End": 1., "any": 1.}
    assert np.isclose(vision["dino_asset_fidelity"], 2/3)
    assert vision["clip_text_cosine"] == vision["clip_text_video_sim"] == 0
    assert vision["dino_preservation_similarity"] is None
    res = vm.eval_clip_metrics(_labels(0, 1, 1, 1, 1), "x", prev_frames=_labels(0), encoder=enc)
    assert np.isclose(res["clip_text_score"], .5) and np.isclose(res["clip_edit_shift"], -.8)
    assert vm.eval_clip_metrics(_labels(2), "x", encoder=enc)["clip_text_score"] == 0.
    prompt = " ".join(map(str, range(73)))
    res = vm.eval_clip_metrics(_labels(0), prompt, encoder=enc)
    assert [len(w.split()) for w in enc.windows] == [45, 43] and enc.windows[-1].startswith("30 ")
    assert np.isclose(res["clip_text_cosine"], 1/np.sqrt(2)) and res["clip_text_score"] == 1.
    assert list(vm._prompt_windows(prompt + " 73 74 75"))[-1].endswith("75")


def test_transformers_pooled_output_and_patches():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from eval import video_metrics as vm
    config = SimpleNamespace(num_register_tokens=2)
    hidden = np.arange(14).reshape(1, 7, 2)
    cls, patches = vm._dino_tokens(hidden, config)
    np.testing.assert_array_equal(cls, hidden[:, 0])
    np.testing.assert_array_equal(patches, hidden[:, 3:].reshape(1, 2, 2, 2))
    if not (importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")):
        print("skip optional real Transformers output test (install torch + transformers)")
        return
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    raw = torch.tensor([[2., 0.]])
    pooled = BaseModelOutputWithPooling(last_hidden_state=raw[:, None], pooler_output=raw)
    assert vm._clip_tensor(raw) is raw and vm._clip_tensor(pooled) is raw
    model = Mock()
    model.config.text_config.max_position_embeddings = 77
    model.get_image_features.return_value = pooled
    model.get_text_features.return_value = BaseModelOutputWithPooling(
        last_hidden_state=None, pooler_output=torch.tensor([[3., 0.], [0., 8.]]))
    tok = Mock(return_value={"input_ids": torch.ones((2, 77)), "overflow_to_sample_mapping": torch.zeros(2)})
    proc = Mock()
    proc.return_value.to.return_value = {}
    enc = vm.CLIPDINOEncoder(device="cpu")
    enc._clip = lambda: (proc, tok, model)
    res = vm.eval_clip_metrics(_labels(0), "test", encoder=enc)
    assert np.isclose(res["clip_text_cosine"], 1/np.sqrt(2)), res
    tok.assert_called_once_with(["test"], return_tensors="pt", padding=True, truncation=True,
                                max_length=77, return_overflowing_tokens=True, stride=19)
    assert set(model.get_text_features.call_args.kwargs) == {"input_ids"}
    proc.crop_size = {"height": 224}
    model.config = config
    model.return_value.last_hidden_state = torch.tensor(hidden)
    from unittest.mock import patch
    with patch.dict(vm._DINO_CACHE, {(enc.dino_backend, enc.dino_model, "cpu"): (proc, model)}):
        _, grid = enc.dino_images(_labels(1))
    np.testing.assert_array_equal(grid, patches)
    assert proc.call_args.kwargs["do_center_crop"] is False
    assert proc.call_args.kwargs["size"] == {"height": 224, "width": 224}


def test_open_clip_timm_fallbacks():
    if not importlib.util.find_spec("torch"):
        print("skip optional torch fallback adapters")
        return
    import torch
    from unittest.mock import Mock, patch
    from eval import video_metrics as vm

    clip, timm = Mock(), Mock()
    preprocess = lambda img: torch.ones(3, 4, 4)
    clip_model = Mock()
    clip_model.eval.return_value = clip_model
    clip_model.encode_image.return_value = torch.tensor([[1., 0.], [0., 1.]])
    clip_model.encode_text.return_value = torch.tensor([[1., 0.]])
    clip.create_model_and_transforms.return_value = clip_model, None, preprocess
    clip.get_tokenizer.return_value = lambda texts: torch.ones(len(texts), 77)
    timm.data.resolve_model_data_config.return_value = {}
    timm.data.create_transform.return_value = preprocess
    model = timm.create_model.return_value.to.return_value.eval.return_value
    model.num_register_tokens = 0
    model.forward_features.return_value = torch.ones(2, 5, 2)

    def installed(name):
        return object() if name in {"torch", "timm", "open_clip"} else None

    with patch.object(vm.importlib.util, "find_spec", side_effect=installed):
        enc = vm.CLIPDINOEncoder("openai/clip-vit-base-patch32", "facebook/dinov2-base", "cpu")
    with patch.dict(sys.modules, open_clip=clip, timm=timm), \
         patch.dict(vm._CLIP_CACHE, clear=True), patch.dict(vm._DINO_CACHE, clear=True):
        res = vm.eval_video_metrics(_labels(0, 1), "prompt", mode="full", encoder=enc)
    assert res["clip"]["backend"] == "open_clip" and res["clip"]["clip_text_cosine"] == .5
    assert res["dino"]["backend"] == "timm" and np.isclose(res["dino"]["dino_subject_consistency"], 1.)
    assert timm.data.create_transform.call_args.kwargs["crop_mode"] == "squash"


def test_protected_patches_and_cumulative():
    from eval import video_metrics as vm, scoring
    enc = _FakeEncoder()
    before = _labels(0, 0)
    after = before.copy()
    after[1, :4, :4] = 100
    mask = np.zeros((8, 8), bool)
    mask[:3, :4] = True
    for supplied in (mask, None):
        dino = vm.eval_dino_metrics(after, before, edit_mask=supplied, encoder=enc)
        assert dino["dino_turn_consistency"] == dino["dino_preservation_similarity"] == 1.
    half = mask.copy()
    half[2] = False  # Exactly 50% protected still counts as protected
    for supplied in (half, np.zeros_like(mask), np.ones_like(mask)):
        res = vm.eval_dino_metrics(after, before, edit_mask=supplied, encoder=enc)
        assert res["dino_preservation_similarity"] == .875 and res["dino_preservation_min"] == .75
    assert not vm._localized_mask(before[0], _labels(100)[0]).any()
    assert vm.eval_dino_metrics(_labels(100), before, encoder=enc)["dino_preservation_similarity"] == 0.
    out = vm.eval_video_metrics(after, prev_frames=before, turn1_frames=_labels(100, 100),
                                mode="full", encoder=enc, edit_mask=np.stack([mask, mask]))
    assert out["vision"]["dino_initial_preservation_similarity"] == 0.
    s = scoring.score_turn_decoupled({}, {"turn_id": 3}, {}, None, out)
    assert "cumulative_drift" in s["constraint_violations"]
    seq = _labels(*([0, 1] * 60))
    out = vm.eval_dino_metrics(seq, seq, fps=24, encoder=enc)
    assert enc.batch_sizes[-2:] == [20, 16] and out["dino_preservation_similarity"] == 1.


def test_three_turn_report_and_comparison():
    from unittest.mock import patch
    from eval import compare_systems, run_eval

    with _fixture_dir() as tmp:
        root = pathlib.Path(tmp)
        # Identical content on turns 2 and 3 exercises both no-op and cumulative comparisons.
        for turn in (1, 2, 3):
            video = root / f"{turn}.mp4"
            video.write_bytes(b"first" if turn == 1 else b"later")
            (root / f"{turn}.json").write_text(json.dumps({
                "task_id": "R3c_16", "turn_id": turn, "system": "fixture", "workflow": "C",
                "video_path": video.name,
                "compute_proxy": {"dit_calls": 0, "dit_frames_generated": 0, "dit_pixel_fraction": 0.},
            }), encoding="utf-8")
        seq = np.zeros((40, 32, 32, 3), dtype=np.float32)
        seq[:, 10:20, 10:20] = np.arange(40)[:, None, None, None] % 2 * .4
        later = seq + 100 / 255
        meta = {"fps": 8.}
        judge = dict(status="ok", graphic_clarity_raw=1., photorealism_raw=1., temporal_coherence_raw=1.)
        with patch.object(run_eval.video_io, "load_video", side_effect=[(x, meta) for x in (seq, later, later)]), \
             patch.object(run_eval.ocr_eval, "eval_text_targets", return_value={"passed": True}), \
             patch.object(run_eval.vlm_judge, "score_with_vlm", return_value=judge):
            report = run_eval.evaluate_submissions(run_eval.ROOT / "tasks/v1_full", root, root / "report",
                                                   video_metrics_mode="full", vision_encoder=_FakeEncoder(),
                                                   system_id="Fixture", cache_dir=root / "cache")
        first, second, third = report["results"]
        assert len(first["video_metrics"]["vision"]["sample_indices"]) == 20
        assert first["axis_scores"]["dino_preservation_similarity"] is None
        assert second["axis_scores"]["dino_preservation_similarity"] == 0.
        assert third["axis_scores"]["dino_preservation_similarity"] == 1.
        assert third["video_metrics"]["vision"]["dino_initial_preservation_similarity"] == 0.
        assert {"noop_edit", "cumulative_drift"} <= set(third["constraint_violations"])
        means = report["regime_summary"]["R3_hybrid"]
        assert means["mean_dino_preservation_similarity"] == .5
        assert means["mean_dino_asset_fidelity"] is not None
        assert means["mean_joint_score"] == round(sum(r["axis_scores"]["joint_score"] for r in report["results"]) / 3, 4)
        md = compare_systems.compare_reports([root / "report"])
        assert f"| R3_hybrid | Fixture | {means['mean_clip_text_score']:.4f} |" in md
        assert f"| {means['mean_joint_score']:.4f} | {means['joint_pass_rate']:.1%} |" in md


def test_vision_cache_and_modes():
    from unittest.mock import patch
    from eval import video_metrics as vm
    enc = _FakeEncoder()
    frames = _labels(*([0] * 40))
    with _fixture_dir() as temp:
        kwargs = dict(frames=frames, prompt="test", mode="full", encoder=enc, cache_dir=temp,
                      video_sha256="0" * 64, fps=10, ref_images={"any": frames[0]})
        a = vm.eval_video_metrics(**kwargs)
        calls = enc.calls
        assert a == vm.eval_video_metrics(**kwargs) and enc.calls == calls
        cache = pathlib.Path(temp) / "vision_v1"
        assert len(list(cache.iterdir())) == 1
        for diff in [dict(prompt="modified"), dict(frames=frames + 1), dict(prev_frames=frames),
                     dict(turn1_frames=frames), dict(ref_images={"any": frames[0] + 1}),
                     dict(edit_mask=np.zeros((8, 8))), dict(fps=5), dict(video_sha256="a" * 64)]:
            vm.eval_video_metrics(**dict(kwargs, **diff))
            assert enc.calls > calls, diff.keys()
            calls = enc.calls
        enc.dino_model = "fixture-dino-2"
        vm.eval_video_metrics(**kwargs)
        assert enc.calls > calls and all(p.suffix == ".json" for p in cache.iterdir())
    with patch.dict("os.environ", BOUNDARY_CLIP_MODEL="c", BOUNDARY_DINO_MODEL="d", BOUNDARY_VISION_DEVICE="cpu"):
        adapter = vm.CLIPDINOEncoder()
        assert (adapter.clip_model, adapter.dino_model, adapter.device) == ("c", "d", "cpu")
        assert vm.CLIPDINOEncoder("foo", "bar", "cuda").clip_model == "foo"
    enc.clip_backend = None
    out = vm.eval_video_metrics(frames, encoder=enc, mode="auto")
    assert out["clip"]["status"] == "skipped_missing_dependency" and out["vision"]["temporal_vision_score"] is None
    with np.testing.assert_raises(RuntimeError):
        vm.eval_video_metrics(frames, encoder=enc, mode="full")
    with patch.object(vm, "CLIPDINOEncoder", side_effect=AssertionError):
        assert vm.eval_video_metrics(frames, mode="fast")["vision"]["clip_text_score"] is None


def test_temporal_product_and_vision_gates():
    from eval import scoring
    vlm = vlm_judge._finalize_parsed({"rubrics": []}, {"temporal_coherence_raw": .4,
                                    "graphic_clarity_raw": 1., "photorealism_raw": 1.})
    def evaluate(v, raw=.4, *, flags=None, **vision):
        return scoring.score_turn_decoupled({}, {"turn_id": 1}, {}, dict(vlm, temporal_coherence_raw=raw),
            {"vision": dict(vision, temporal_vision_score=v), "temporal": flags or {"motion_smoothness": .9}})

    assert vlm["temporal_coherence_raw"] == .4
    assert evaluate(.99)["axis_scores"]["temporal"] == .396
    assert evaluate(.6, 1.)["axis_scores"]["temporal"] == .6
    for invalid in (float("nan"), float("inf"), -1., 1.1, None):
        assert evaluate(invalid, invalid)["axis_scores"]["temporal"] == .9
    s = evaluate(.8, 1., flags={"has_abrupt_jump": True}, vision_abrupt_subject_drop=True, clip_text_score=.299)
    assert s["axis_scores"]["temporal"] == .3
    assert s["constraint_violations"] == ["clip_semantic_mismatch"] and s["joint_score"] == 0
    assert all(k in s["rsi_feedback"]["actionable_diagnosis"] for k in ("vision_abrupt_subject_drop", "clip_semantic_mismatch"))
    assert evaluate(1., 1., clip_text_score=.30)["joint_pass"]
    for flag in ("is_blank_or_corrupt", "is_frozen_static"):
        s = evaluate(1., 1., flags={flag: True})
        assert s["axis_scores"]["temporal"] == 0 and flag in s["constraint_violations"]
    turn = {"turn_id": 1, "rubrics": [{"id": "p", "dimension": "preservation"}]}
    s = scoring.score_turn_decoupled({}, turn, {}, dict(vlm, rubrics={"p": 2}),
                                     {"vision": {"temporal_vision_score": .8}})
    assert s["axis_scores"]["temporal"] == .56


def test_pixel_fusion_noop_and_relighting():
    from eval import scoring
    a = np.zeros((4, 16, 16, 3), dtype=np.float32)
    noop = preservation.eval_preservation(a, a)
    assert not noop["passed"] and noop["noop_suspected"]
    mild = preservation.eval_preservation(a, a + .045)
    assert not mild["passed"] and mild["worst_frame_ucr"] == 0.
    single = a.copy()
    single[0, :4] = .1
    assert preservation.eval_preservation(a, single, edit_mask=np.zeros((16, 16), bool))["worst_frame_ucr"] == .25
    cum = preservation.eval_cumulative_drift(a, a + .1, a + .1)
    assert cum["noop_suspected"] and cum["cumulative_drift"]
    for key in ("psnr_min", "ucr_max", "outside_mask_psnr", "worst_frame_ucr"):
        assert cum[key] == noop[key]
    turn = {"turn_id": 2, "rubrics": [{"id": "p", "dimension": "preservation"}]}
    def evaluate(check, pres=.92, rubric=2):
        judge = dict(status="ok", rubrics={"p": rubric}, photorealism_raw=1., graphic_clarity_raw=1.)
        return scoring.score_turn_decoupled({}, turn, {"c": check}, judge if rubric is not None else None,
            {"dino": {"dino_preservation_similarity": pres}})
    assert "noop_edit" in evaluate(noop)["constraint_violations"]
    s = evaluate(mild)
    assert s["joint_pass"] and s["rsi_feedback"]["failed_track1_checks"] == ["c"]
    assert not s["constraint_violations"] and s["axis_scores"]["preservation"] == round(.92**.5, 4)
    assert evaluate(mild, rubric=.75)["axis_scores"]["preservation"] == .75
    assert evaluate(dict(mild, outside_mask_ucr=.05), rubric=None)["axis_scores"]["preservation"] == round((.95*.92)**.5, 4)
    for bad in (dict(mild, outside_mask_psnr=23.99), dict(mild, worst_frame_ucr=.09),
                dict(mild, edited_pixel_fraction=.46), dict(mild, noop_suspected=True)):
        assert "preservation:c" in evaluate(bad)["constraint_violations"]
    assert "cumulative_drift" in evaluate(cum)["constraint_violations"]
    assert "preservation:c" in evaluate(mild, rubric=.74)["constraint_violations"]
    assert "preservation:c" in evaluate(mild, .919)["constraint_violations"]
    s = evaluate(mild, .79)
    assert "dino_preservation_drift" in s["constraint_violations"]
    assert "dino_preservation_drift" in s["rsi_feedback"]["actionable_diagnosis"]


def test_coupled_causality_verifier_and_scoring():
    """Verify Coupled Causality catches static paste, reversed physics, and full-frame drift."""
    from eval import causality, scoring, vlm_judge

    n, h, w = 8, 64, 64
    prev = np.full((n, h, w, 3), 0.5, dtype=np.float32)
    # Shadow starts on right half of response box [0.25, 0.50, 0.75, 0.90]
    prev[:, 32:58, 32:48, :] = 0.12

    spec_shadow = {
        "driver": "light_direction",
        "edit_region": [0.0, 0.0, 0.25, 0.25],
        "response_region": [0.25, 0.50, 0.75, 0.90],
        "invariant_region": [0.75, 0.0, 1.0, 0.50],
        "expected_effect": "luminance_gradient_flip",
        "axis": "x",
        "polarity": "shadow",
        "expected_sign": -1,
        "min_response_delta": 0.08,
        "max_invariant_ucr": 0.08,
    }

    # 1. Naive sticker paste: only edit_region changes; shadow stays static -> FAIL (decoupled_static_response)
    static_paste = prev.copy()
    static_paste[:, :14, :14, :] = 0.95
    r_static = causality.eval_coupled_response(prev, static_paste, spec_shadow)
    assert not r_static["passed"] and r_static["decoupled_static_response"]

    # 2. Reversed shadow direction (light moved right->left, shadow moved further right) -> FAIL
    wrong_dir = prev.copy()
    wrong_dir[:, 32:58, 32:48, :] = 0.5
    wrong_dir[:, 32:58, 40:48, :] = 0.05
    r_wrong = causality.eval_coupled_response(prev, wrong_dir, spec_shadow)
    assert not r_wrong["passed"] and r_wrong["causal_direction_mismatch"]

    # 3. Genuine coupled response: shadow shifts left while invariant region stays untouched -> PASS
    coupled = prev.copy()
    coupled[:, :14, :14, :] = 0.95
    coupled[:, 32:58, 32:48, :] = 0.5
    coupled[:, 32:58, 16:32, :] = 0.12
    r_ok = causality.eval_coupled_response(prev, coupled, spec_shadow)
    assert r_ok["passed"] and r_ok["causality_track1_score"] >= 0.95

    # 4. Full-frame DiT re-roll: shadow shifts correctly, but invariant region drifts -> FAIL (locality_drift)
    drifted = coupled.copy()
    drifted[:, :32, 48:64, :] = 0.9
    r_drift = causality.eval_coupled_response(prev, drifted, spec_shadow)
    assert not r_drift["passed"] and r_drift["causal_locality_drift"]

    # 5. Motion energy coupled response (e.g., doubling speed increases water splash energy)
    spec_splash = {
        "driver": "speed_scale",
        "response_region": [0.25, 0.50, 0.75, 0.90],
        "invariant_region": [0.0, 0.0, 0.25, 0.40],
        "expected_effect": "motion_energy_increase",
        "expected_sign": 1,
        "min_energy_ratio": 1.5,
        "min_response_delta": 0.04,
    }
    rng = np.random.default_rng(7)
    splash_prev = np.full((n, h, w, 3), 0.4, dtype=np.float32)
    splash_prev[:, 32:58, 16:48, :] += rng.normal(0.0, 0.02, size=(n, 26, 32, 3)).astype(np.float32)
    splash_curr = np.full((n, h, w, 3), 0.4, dtype=np.float32)
    splash_curr[:, 32:58, 16:48, :] += rng.normal(0.0, 0.12, size=(n, 26, 32, 3)).astype(np.float32)
    r_splash = causality.eval_coupled_response(np.clip(splash_prev, 0, 1), np.clip(splash_curr, 0, 1), spec_splash)
    assert r_splash["passed"] and r_splash["effect_metric"] > 2.0

    # 6. Decoupled scoring integration + backward compatibility
    task = {"regime": "R3_hybrid", "presentation_target": "mixed"}
    turn_causal = {
        "turn_id": 2,
        "instruction": "Move the key light to the right so shadows cast left.",
        "constraints": [{"id": "c_caus", "type": "coupled_response", "spec": spec_shadow, "verifier": "program"}],
        "rubrics": [
            {"id": "r1", "dimension": "controllability", "question": "Light moved right."},
            {"id": "r2", "dimension": "preservation", "question": "Background unchanged."},
            {"id": "r3", "dimension": "seam", "question": "Clean integration."},
            {"id": "r4", "dimension": "causality", "question": "Shadows shift left consistently."},
        ],
    }
    judge_ok = {
        "status": "ok",
        "rubrics": {"r1": 2, "r2": 2, "r3": 2, "r4": 2},
        "graphic_clarity_raw": 0.9,
        "photorealism_raw": 0.9,
        "seam_0_10": 9.0,
        "causality_0_10": 9.0,
    }
    s_pass = scoring.score_turn_decoupled(task, turn_causal, {"c_caus": r_ok}, judge_ok)
    assert s_pass["joint_pass"] is True and s_pass["axis_scores"]["causality"] >= 0.9

    s_fail = scoring.score_turn_decoupled(task, turn_causal, {"c_caus": r_static}, judge_ok)
    assert s_fail["joint_pass"] is False
    assert "decoupled_static_response" in s_fail["constraint_violations"]
    assert s_fail["rsi_feedback"]["bottleneck_axis"] == "causality"

    # Prompt includes blind causality instructions when turn has causality checks
    prompt = vlm_judge.build_rubric_prompt(task, turn_causal, "dummy.png", before_after_path="ba.png")
    assert "COUPLED CAUSALITY" in prompt and "causality_0_10" in prompt

    # Existing tasks without causality keep causality weight == 0 and causality == None
    turn_plain = {"turn_id": 1, "instruction": "Plain task", "constraints": [], "rubrics": [{"id": "r1", "dimension": "controllability", "question": "Ok"}]}
    s_plain = scoring.score_turn_decoupled({"regime": "R1_pure_code"}, turn_plain, {}, {"status": "ok", "rubrics": {"r1": 2}, "graphic_clarity_raw": 0.9, "photorealism_raw": 0.2})
    assert s_plain["axis_scores"]["causality"] is None and s_plain["joint_pass"] is True


def test_eval_false_negative_regressions():
    """Regression tests for OCR spacing/Unicode, static HUD distractor, and 1-frame fade-in."""
    from eval import video_metrics as vm

    # 1. OCR: space-omitted RapidOCR tokens & Greek/degree/subscript symbols match cleanly,
    #    while wrong digits/strings still fail strictly.
    assert ocr_eval._match_cer(ocr_eval._norm_text("ALL 3 CHECKS PASSED"), ocr_eval._norm_text("ALL3CHECKSPASSED")) == 0.0
    assert ocr_eval._match_cer(ocr_eval._norm_text("delta_min = 38.9 deg"), ocr_eval._norm_text("δ_min = 38.9°")) == 0.0
    assert ocr_eval._match_cer(ocr_eval._norm_text("theta_1 = 42.0 deg"), ocr_eval._norm_text("θ₁ = 42.0°")) == 0.0
    assert ocr_eval._match_cer(ocr_eval._norm_text("theta_1 = 42.0 deg"), ocr_eval._norm_text("θ₁ = 55.0°")) > 0.10
    assert ocr_eval._match_cer(ocr_eval._norm_text("ALL 3 CHECKS PASSED"), ocr_eval._norm_text("ALL 2 CHECKS FAILED")) > 0.20

    # 2. Tracker: static red HUD box larger than the red projectile ball must NOT hijack tracking,
    #    while a physically wrong straight-line ball with the same red HUD box must STILL fail.
    gt = P.projectile(6.0, 45, 9.81)
    fps, n, h, w = 16, 24, 240, 360
    good_hud = np.full((n, h, w, 3), 0.9, dtype=np.float32)
    bad_hud = np.full((n, h, w, 3), 0.9, dtype=np.float32)
    # Huge static red HUD banner (30x120 = 3600 px >> ~450 px ball) present on all frames
    good_hud[:, 10:40, 200:320] = [0.9, 0.1, 0.1]
    bad_hud[:, 10:40, 200:320] = [0.9, 0.1, 0.1]
    scale = 75.0
    for f in range(n):
        t = min(f / fps, gt["t_end"])
        xm = float(np.interp(t, gt["t"], gt["x"]))
        ym = float(np.interp(t, gt["t"], gt["y"]))
        _draw_disc(good_hud[f], 40.0 + xm * scale, 200.0 - ym * scale, 12, [0.9, 0.1, 0.1])
        _draw_disc(bad_hud[f], 40.0 + f * 10.0, 160.0, 12, [0.9, 0.1, 0.1])
    res_good = trackers.eval_projectile(good_hud, {"v0": 6.0, "angle_deg": 45, "g": 9.81, "h0": 0.0}, color="red", fps=fps)
    res_bad = trackers.eval_projectile(bad_hud, {"v0": 6.0, "angle_deg": 45, "g": 9.81, "h0": 0.0}, color="red", fps=fps)
    assert res_good["status"] == "ok" and res_good["passed"], res_good
    assert res_bad["status"] == "ok" and not res_bad["passed"] and not res_bad["concave_down"], res_bad

    # Static stationary ball (no motion at all) still falls back and fails
    still = np.full((n, h, w, 3), 0.9, dtype=np.float32)
    for f in range(n):
        _draw_disc(still[f], 120.0, 140.0, 12, [0.9, 0.1, 0.1])
    res_still = trackers.eval_projectile(still, {"v0": 6.0, "angle_deg": 45, "g": 9.81, "h0": 0.0}, color="red", fps=fps)
    assert not res_still["passed"], res_still

    # 3. Temporal anomalies: 1-frame black fade-in at f=0 (0.8% of 120 frames) is NOT corrupt,
    #    whereas an interior black frame OR >=3 consecutive edge black frames IS corrupt.
    clip = np.full((120, 64, 64, 3), 0.25, dtype=np.float32)
    for f in range(120):
        _draw_disc(clip[f], 10 + (f % 44), 32, 6, [0.85, 0.2, 0.2])
    fade_in = clip.copy()
    fade_in[0] = 0.0
    fade_in[-1] = 0.0
    tm_fade = vm.eval_temporal_anomalies(fade_in, motion_required=True)
    assert tm_fade["is_blank_or_corrupt"] is False and tm_fade["blank_frames"] == [0, 119] and tm_fade["max_blank_run"] == 1

    interior = clip.copy()
    interior[60] = 0.0
    tm_int = vm.eval_temporal_anomalies(interior, motion_required=True)
    assert tm_int["is_blank_or_corrupt"] is True

    long_edge = clip.copy()
    long_edge[:3] = 0.0
    tm_edge = vm.eval_temporal_anomalies(long_edge, motion_required=True)
    assert tm_edge["is_blank_or_corrupt"] is True and tm_edge["max_blank_run"] == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
