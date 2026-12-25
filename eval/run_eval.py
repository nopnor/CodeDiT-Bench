"""Unified evaluation CLI for CodeDiT-Bench (aligned with schema/eval_report.schema.json).

Usage:
  python -m eval.run_eval --tasks tasks/v1 --submissions submissions/<sys> --out reports/<sys>
"""
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image

from . import causality, ocr_eval, preservation, roi_crops, scoring, trackers, video_io, video_metrics, vlm_judge

ROOT = Path(__file__).resolve().parent.parent


def _file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ref_images(task, registry):
    images = {}
    for aid in task.get("asset_ids", []):
        asset = registry[aid]
        if asset["type"] != "image":
            continue
        data = (ROOT / asset["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != asset["sha256"]:
            raise ValueError(f"Asset SHA-256 mismatch for {aid}")
        with Image.open(io.BytesIO(data)) as image:
            images[aid] = np.asarray(image.convert("RGB"))
    return images


def _eval_constraint(task, turn, constraint, frames, meta, prev_frames, turn1_frames=None):
    ctype = constraint["type"]
    spec = constraint["spec"]
    fps = meta["fps"]

    # Physics tasks with analytic/RK4 ground truth
    if "physics_ref" in task:
        pref = task["physics_ref"]
        model, params = pref["model"], pref["params"]
        if model == "incline" and ctype == "physics_quantity":
            return trackers.eval_incline(frames, params, color=spec.get("color", "red"), fps=fps)
        if model == "projectile" and ctype == "trajectory":
            return trackers.eval_projectile(frames, params, color=spec.get("color", "red"), fps=fps)
        if model == "pendulum" and ctype == "physics_quantity":
            return trackers.eval_pendulum(frames, params, color=spec.get("color", "dark_on_light"), fps=fps)
        if model == "elastic_collision_1d" and ctype == "trajectory":
            return trackers.eval_collision_1d(frames, params, colors=tuple(spec.get("colors", ["red", "blue"])), fps=fps)
        if model == "bounce" and ctype == "physics_quantity" and spec.get("quantity") == "rebound_height_ratio":
            return trackers.eval_bounce(frames, params, color=spec.get("color", "green"), fps=fps)

    # Generic count/order/timing if colors & onsets_s provided
    if ctype == "timing" and "colors" in spec and "onsets_s" in spec:
        return trackers.eval_count_order_timing(
            frames,
            spec["colors"],
            spec["onsets_s"],
            fps=fps,
            abs_tol_s=constraint.get("tolerance", {}).get("abs_s", 0.45),
        )

    if ctype == "trajectory" and "waypoints_px" in spec:
        return trackers.eval_waypoint_path(
            frames, spec, fps=fps, rmse_tol_px=constraint.get("tolerance", {}).get("rmse_px", 25.0)
        )

    if ctype == "trajectory" and "direction" in spec and "color" in spec:
        tr = trackers.track_colors(frames, [spec["color"]])[spec["color"]]
        valid = tr["present"]
        if valid.sum() < 4:
            return {"status": "no_object_detected", "detection_rate": tr["detection_rate"], "passed": False}
        dx = float(tr["xy"][valid, 0][-1] - tr["xy"][valid, 0][0])
        ok = (dx > 0.08) if spec["direction"] == "left_to_right" else (dx < -0.08)
        return {"status": "ok", "dx_norm": round(dx, 4), "detection_rate": round(tr["detection_rate"], 4), "passed": ok}

    # Text / OCR constraints
    if constraint["verifier"] == "ocr" and ctype == "order" and "events" in spec:
        cer_max = constraint.get("tolerance", {}).get("cer_max", 0.08)
        return ocr_eval.eval_text_order(frames, spec["events"], cer_max=cer_max)

    if constraint["verifier"] == "ocr" and ("strings" in spec or "lines" in spec):
        targets = spec.get("strings") or spec.get("lines")
        cer_max = constraint.get("tolerance", {}).get("cer_max", 0.05)
        return ocr_eval.eval_text_targets(frames, targets, cer_max=cer_max)

    # Multi-turn preservation outside edit mask
    if ctype == "preserve_region":
        if prev_frames is None:
            return {"status": "missing_prev_turn_video", "passed": None}
        if turn1_frames is not None and turn["turn_id"] >= 3:
            return preservation.eval_cumulative_drift(
                turn1_frames,
                prev_frames,
                frames,
                psnr_min=spec.get("psnr_min", 28.0),
                ucr_max=spec.get("ucr_max", 0.08),
            )
        return preservation.eval_preservation(
            prev_frames,
            frames,
            psnr_min=spec.get("psnr_min", 28.0),
            ucr_max=spec.get("ucr_max", 0.08),
        )

    # Multi-turn coupled causality (secondary physical/lighting/motion response + invariant locality)
    if ctype == "coupled_response":
        if prev_frames is None:
            return {"status": "missing_prev_turn_video", "passed": None}
        return causality.eval_coupled_response(prev_frames, frames, spec)

    return {"status": "requires_vlm_or_custom_verifier", "passed": None}


def _axis_means(items):
    means = {}
    for key in ("clip_text_score", "clip_frame_consistency", "dino_subject_consistency",
                "dino_preservation_similarity", "dino_asset_fidelity", "causality", "joint_score"):
        values = []
        for item in items:
            axes = item.get("axis_scores") or {}
            metrics = item.get("video_metrics") or {}
            block = metrics.get(key.split("_")[0]) or {}
            v = axes.get(key, (metrics.get("vision") or {}).get(key, block.get(key)))
            if isinstance(v, (int, float)) and np.isfinite(v):
                values.append(v)
        means["mean_" + key] = round(float(np.mean(values)), 4) if values else None
    return means


def _aggregate(results, key):
    grouped = {}
    for r in results:
        grouped.setdefault(r[key], []).append(r)
    out = {}
    for k, items in sorted(grouped.items()):
        t1 = [x["track1_pass_rate"] for x in items if x["track1_pass_rate"] is not None]
        jp = [1.0 if x["joint_pass"] else 0.0 for x in items if x["joint_pass"] is not None]
        aa = [
            x["vlm_judge"]["accuracy_aware_score"]
            for x in items
            if x["vlm_judge"].get("status") == "ok" and x["vlm_judge"].get("accuracy_aware_score") is not None
        ]
        out[k] = {
            **_axis_means(items),
            "n_records": len(items),
            "n_track1_scored": len(t1),
            "mean_track1_pass_rate": round(float(np.mean(t1)), 4) if t1 else None,
            "mean_accuracy_aware_score": round(float(np.mean(aa)), 4) if aa else None,
            "joint_pass_rate": round(float(np.mean(jp)), 4) if jp else None,
        }
    return out


def _summarize_video_metrics(results):
    def _m(vals):
        xs = [float(v) for v in vals if isinstance(v, (int, float))]
        return round(float(np.mean(xs)), 4) if xs else None

    return {
        **_axis_means(results),
        "n_records": len(results),
        "mean_temporal_flicker_l1": _m([(r.get("video_metrics", {}).get("temporal") or {}).get("temporal_flicker_l1") for r in results]),
        "mean_motion_smoothness": _m([(r.get("video_metrics", {}).get("temporal") or {}).get("motion_smoothness") for r in results]),
        "mean_flow_dynamic_degree": _m([(r.get("video_metrics", {}).get("flow_sharpness") or {}).get("flow_dynamic_degree") for r in results]),
        "mean_flow_smoothness": _m([(r.get("video_metrics", {}).get("flow_sharpness") or {}).get("flow_motion_smoothness") for r in results]),
        "mean_laplacian_sharpness": _m([(r.get("video_metrics", {}).get("flow_sharpness") or {}).get("laplacian_sharpness") for r in results]),
        "mean_clip_text_video_sim": _m([(r.get("video_metrics", {}).get("clip") or {}).get("clip_text_video_sim") for r in results]),
        "mean_clip_temporal_consistency": _m([(r.get("video_metrics", {}).get("clip") or {}).get("clip_temporal_consistency") for r in results]),
        "mean_dino_first_frame_consistency": _m([(r.get("video_metrics", {}).get("dino") or {}).get("dino_first_frame_consistency") for r in results]),
        "mean_dino_turn_consistency": _m([(r.get("video_metrics", {}).get("dino") or {}).get("dino_turn_consistency") for r in results]),
        "n_blank_or_corrupt": sum(1 for r in results if (r.get("video_metrics", {}).get("temporal") or {}).get("is_blank_or_corrupt")),
        "n_frozen_static": sum(1 for r in results if (r.get("video_metrics", {}).get("temporal") or {}).get("is_frozen_static")),
        "n_abrupt_jump": sum(1 for r in results if (r.get("video_metrics", {}).get("temporal") or {}).get("has_abrupt_jump")),
    }


def evaluate_submissions(
    tasks_dir,
    submissions_dir,
    out_dir,
    vlm_backend="none",
    system_id=None,
    emit_roi=True,
    video_metrics_mode="auto",
    judge_model=None,
    usd_budget=None,
    clip_model=None,
    dino_model=None,
    vision_device=None,
    vision_encoder=None,
    cache_dir=ROOT / "cache",
):
    vlm_judge._load_local_dotenv()
    tasks_dir, submissions_dir, out_dir = Path(tasks_dir), Path(submissions_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contacts_dir = out_dir / "contacts"
    contacts_dir.mkdir(exist_ok=True)

    sub_schema = json.loads((ROOT / "schema" / "submission.schema.json").read_text(encoding="utf-8"))
    rep_schema = json.loads((ROOT / "schema" / "eval_report.schema.json").read_text(encoding="utf-8"))
    if (tasks_dir / "seed_index.json").is_file() and not list(tasks_dir.glob("R*.json")):
        seed_idx = json.loads((tasks_dir / "seed_index.json").read_text(encoding="utf-8"))
        src_dir = tasks_dir.parent / seed_idx.get("source_split", "v1")
        tasks = {}
        for tid in seed_idx.get("task_ids", []):
            obj = json.loads((src_dir / f"{tid}.json").read_text(encoding="utf-8"))
            tasks[obj["task_id"]] = obj
    else:
        tasks = {
            json.loads(p.read_text(encoding="utf-8"))["task_id"]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(tasks_dir.glob("R*.json"))
        }

    records, schema_errors = [], []
    for sub_json in sorted(submissions_dir.glob("*.json")):
        rec = json.loads(sub_json.read_text(encoding="utf-8"))
        for e in jsonschema.Draft7Validator(sub_schema).iter_errors(rec):
            schema_errors.append(f"{sub_json.name}: {'/'.join(map(str, e.absolute_path))}: {e.message}")
        records.append(rec)

    if schema_errors:
        raise ValueError("Submission schema validation failed:\n" + "\n".join(schema_errors))

    registry = {}
    if video_metrics_mode != "fast":
        assets = json.loads((ROOT / "assets" / "registry.json").read_text(encoding="utf-8"))
        registry = {a["asset_id"]: a for a in assets["assets"]}
    current_task = None
    loaded_videos = {}
    loaded_video_paths = {}
    prev_turn_passed_map = {}
    results = []
    for rec in sorted(records, key=lambda r: (r["task_id"], r["turn_id"])):
        tid, turn_id = rec["task_id"], rec["turn_id"]
        if tid not in tasks:
            raise KeyError(f"Unknown task_id '{tid}' in {submissions_dir}")
        task = tasks[tid]
        frames = None
        prev_frames = None
        turn1_frames = None
        if current_task != tid:
            loaded_videos.clear()
            loaded_video_paths.clear()
            gc.collect()
            current_task = tid
            task_ref_images = _load_ref_images(task, registry) if registry else {}
        else:
            gc.collect()
        turn = next(tr for tr in task["turns"] if tr["turn_id"] == turn_id)
        vpath = Path(rec["video_path"])
        if not vpath.is_absolute():
            vpath = submissions_dir / vpath
        frames, meta = video_io.load_video(vpath)
        if len(task["turns"]) > 1:
            loaded_video_paths[(tid, turn_id)] = vpath
            loaded_videos[(tid, turn_id)] = frames
        prev_frames = loaded_videos.get((tid, turn_id - 1)) if turn_id > 1 else None
        turn1_frames = loaded_videos.get((tid, 1)) if turn_id > 2 else None
        lazy_turn1_path = loaded_video_paths.get((tid, 1)) if (turn_id >= 3 and turn1_frames is None) else None

        cs_path = contacts_dir / f"{tid}_t{turn_id}_{rec['workflow']}.png"
        video_io.save_contact_sheet(
            frames, cs_path, title=f"{tid} | Turn {turn_id}"
        )
        roi_path = None
        if emit_roi:
            roi_path = contacts_dir / f"{tid}_t{turn_id}_{rec['workflow']}_roi.png"
            roi_crops.save_roi_zoom_panel(
                frames, roi_path, title=f"{tid} | Turn {turn_id} — Overview + 1:1 ROI"
            )
        ba_path = None
        if emit_roi and prev_frames is not None:
            ba_path = contacts_dir / f"{tid}_t{turn_id}_{rec['workflow']}_before_after.png"
            roi_crops.save_pairwise_plate(
                prev_frames,
                frames,
                ba_path,
                label_a=f"BEFORE (Turn {turn_id - 1})",
                label_b=f"AFTER (Turn {turn_id})",
                title=f"{tid} Edit Comparison (Turn {turn_id - 1} -> {turn_id})",
            )

        motion_req = True
        if task.get("axes", {}).get("precision_axes") == ["none"] or task.get("motion_required") is False:
            motion_req = task.get("motion_required", True)
        vmetrics = video_metrics.eval_video_metrics(
            frames,
            prompt=turn.get("instruction", ""),
            prev_frames=prev_frames,
            motion_required=motion_req,
            mode=video_metrics_mode,
            fps=meta["fps"],
            turn1_frames=turn1_frames,
            ref_images=task_ref_images,
            video_sha256=_file_sha256(vpath) if video_metrics_mode != "fast" else None,
            cache_dir=cache_dir,
            clip_model=clip_model,
            dino_model=dino_model,
            device=vision_device,
            encoder=vision_encoder,
        )

        constraint_evals = {
            c["id"]: _eval_constraint(task, turn, c, frames, meta, prev_frames, turn1_frames=turn1_frames)
            for c in turn["constraints"]
        }
        if lazy_turn1_path is not None:
            pres_cs = [
                c for c in turn["constraints"]
                if c["type"] == "preserve_region" and constraint_evals.get(c["id"], {}).get("status") == "ok"
            ]
            if pres_cs:
                prev_frames = None
                loaded_videos.pop((tid, turn_id - 1), None)
                gc.collect()
                turn1_frames, _ = video_io.load_video(lazy_turn1_path)
                for c in pres_cs:
                    spec = c["spec"]
                    psnr_min = spec.get("psnr_min", 28.0)
                    ucr_max = spec.get("ucr_max", 0.08)
                    step_res = constraint_evals[c["id"]]
                    cum_res = preservation.eval_preservation(
                        turn1_frames, frames, psnr_min=psnr_min, ucr_max=ucr_max
                    )
                    if cum_res.get("status") != "ok":
                        constraint_evals[c["id"]] = cum_res
                    else:
                        cumulative_drift = (
                            cum_res["outside_mask_psnr"] < psnr_min
                            or cum_res["outside_mask_ucr"] > ucr_max
                        )
                        constraint_evals[c["id"]] = {
                            **step_res,
                            "cumulative_psnr": cum_res["outside_mask_psnr"],
                            "cumulative_ucr": cum_res["outside_mask_ucr"],
                            "cumulative_full_ssim": cum_res["full_frame_ssim"],
                            "cumulative_drift": cumulative_drift,
                            "passed": bool(step_res["passed"] and not cumulative_drift),
                        }
                turn1_frames = None
                gc.collect()
        t1_bools = [v["passed"] for v in constraint_evals.values() if isinstance(v.get("passed"), bool)]
        track1_pass_rate = round(sum(t1_bools) / len(t1_bools), 4) if t1_bools else None

        vlm_res = vlm_judge.score_with_vlm(
            task,
            turn,
            cs_path,
            backend=vlm_backend,
            roi_panel_path=roi_path,
            before_after_path=ba_path,
            video_path=vpath,
            model_override=judge_model,
            usd_budget=usd_budget,
        )
        vlm_clean = {k: v for k, v in vlm_res.items() if k != "prompt"}
        if roi_path is not None and "roi_panel" not in vlm_clean:
            vlm_clean["roi_panel"] = str(roi_path)
        if ba_path is not None and "before_after_panel" not in vlm_clean:
            vlm_clean["before_after_panel"] = str(ba_path)

        prev_ok = prev_turn_passed_map.get((tid, turn_id - 1), True) if turn_id > 1 else True
        decoupled = scoring.score_turn_decoupled(
            task, turn, constraint_evals, vlm_clean, video_metrics=vmetrics, prev_turn_passed=prev_ok
        )
        joint_pass = decoupled["joint_pass"]
        if joint_pass is None:
            prev_turn_passed_map[(tid, turn_id)] = (track1_pass_rate is None or track1_pass_rate >= 0.75) and not decoupled["constraint_violations"]
        else:
            prev_turn_passed_map[(tid, turn_id)] = bool(joint_pass)

        results.append({
            "task_id": tid,
            "regime": task["regime"],
            "subtask": task["subtask"],
            "workflow": rec["workflow"],
            "system": rec["system"],
            "turn_id": turn_id,
            "video_meta": meta,
            "compute_proxy": rec["compute_proxy"],
            "signal_diagnostics": trackers.eval_video_basic(frames),
            "video_metrics": vmetrics,
            "constraints": constraint_evals,
            "track1_pass_rate": track1_pass_rate,
            "vlm_judge": vlm_clean,
            "axis_scores": decoupled["axis_scores"],
            "constraint_violations": decoupled["constraint_violations"],
            "rsi_feedback": decoupled["rsi_feedback"],
            "joint_pass": joint_pass,
            "contact_sheet": str(cs_path),
        })
        if video_metrics_mode == "fast" and frames.nbytes > 50_000_000:
            for k in [k for k in loaded_videos if k != (tid, turn_id)]:
                loaded_videos.pop(k, None)
        frames = None
        prev_frames = None
        turn1_frames = None
        gc.collect()

    report = {
        "schema_version": "1.0",
        "system_id": system_id or submissions_dir.name,
        "tasks_dir": str(tasks_dir),
        "submissions_dir": str(submissions_dir),
        "n_evaluated": len(results),
        "regime_summary": _aggregate(results, "regime"),
        "subtask_summary": _aggregate(results, "subtask"),
        "video_metrics_summary": _summarize_video_metrics(results),
        "results": results,
    }
    jsonschema.validate(instance=report, schema=rep_schema)
    (out_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# Evaluation Report: {report['system_id']}",
        "",
        f"Evaluated records: **{len(results)}**",
        "",
        "## Regime Summary",
        "",
        "| Regime | Records | Track-1 Scored | Mean Track-1 Pass | Joint Pass Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for reg, s in report["regime_summary"].items():
        mr = f"{s['mean_track1_pass_rate']:.2%}" if s["mean_track1_pass_rate"] is not None else "N/A"
        jp = f"{s['joint_pass_rate']:.2%}" if s["joint_pass_rate"] is not None else "pending VLM"
        lines.append(f"| {reg} | {s['n_records']} | {s['n_track1_scored']} | {mr} | {jp} |")

    vms = report["video_metrics_summary"]
    lines.extend([
        "",
        "## Video Metrics Summary",
        "",
        f"- Flow dynamic degree: `{vms.get('mean_flow_dynamic_degree')}` | Flow smoothness: `{vms.get('mean_flow_smoothness')}` | Sharpness: `{vms.get('mean_laplacian_sharpness')}`",
        f"- CLIP (text-video / temp): `{vms.get('mean_clip_text_video_sim')}` / `{vms.get('mean_clip_temporal_consistency')}`",
        f"- DINOv2 (subject / first-frame / turn): `{vms.get('mean_dino_subject_consistency')}` / `{vms.get('mean_dino_first_frame_consistency')}` / `{vms.get('mean_dino_turn_consistency')}`",
        f"- CLIPScore / CLIP-Frame / DINO-Subj / DINO-Pres / DINO-Asset: "
        f"{vms['mean_clip_text_score']} / {vms['mean_clip_frame_consistency']} / {vms['mean_dino_subject_consistency']} / "
        f"{vms['mean_dino_preservation_similarity']} / {vms['mean_dino_asset_fidelity']}",
        f"- Mean Joint Score: {vms['mean_joint_score']}",
        f"- Anomalies (blank / frozen / abrupt jump): `{vms.get('n_blank_or_corrupt')}` / `{vms.get('n_frozen_static')}` / `{vms.get('n_abrupt_jump')}`",
        "",
        "## Per-Record Details",
        "",
        "| Task | Turn | Subtask | Workflow | Track-1 Pass | Bottleneck | Details |",
        "|---|---:|---|---|---:|---|---|",
    ])
    for r in results:
        pr = f"{r['track1_pass_rate']:.2%}" if r["track1_pass_rate"] is not None else "—"
        bneck = r.get("rsi_feedback", {}).get("bottleneck_axis", "—")
        bits = [
            f"{cid}:{'pass=' + str(cv.get('passed')) if cv.get('status') == 'ok' else cv.get('status')}"
            for cid, cv in r["constraints"].items()
            if cv.get("status") != "requires_vlm_or_custom_verifier"
        ]
        lines.append(f"| {r['task_id']} | {r['turn_id']} | {r['subtask']} | {r['workflow']} | {pr} | `{bneck}` | {'; '.join(bits) or 'VLM rubric ready'} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="tasks/v1")
    ap.add_argument("--submissions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-id", default=None)
    ap.add_argument(
        "--vlm-backend",
        default="none",
        choices=["none", "openai_compat", "codex_cli", "fal", "gemini", "anthropic", "file_import"],
    )
    ap.add_argument("--judge-model", default=None, help="Override VLM judge model ID")
    ap.add_argument("--usd-budget", type=float, default=None, help="Hard USD spend cap for live VLM calls")
    ap.add_argument("--video-metrics", default="auto", choices=["fast", "auto", "full"],
                    help="fast skips neural metrics, auto attempts available encoders, full requires both")
    ap.add_argument("--clip-model", help="CLIP model ID (overrides BOUNDARY_CLIP_MODEL)")
    ap.add_argument("--dino-model", help="DINOv2 model ID (overrides BOUNDARY_DINO_MODEL)")
    ap.add_argument("--vision-device", help="auto, cpu or cuda[:index] (overrides BOUNDARY_VISION_DEVICE)")
    ap.add_argument("--no-roi", action="store_true", help="Disable generating 1:1 ROI zoom inspection panels")
    args = ap.parse_args()
    rep = evaluate_submissions(
        args.tasks,
        args.submissions,
        args.out,
        vlm_backend=args.vlm_backend,
        system_id=args.system_id,
        emit_roi=not args.no_roi,
        video_metrics_mode=args.video_metrics,
        clip_model=args.clip_model,
        dino_model=args.dino_model,
        vision_device=args.vision_device,
        judge_model=args.judge_model,
        usd_budget=args.usd_budget,
    )
    print(f"Evaluated {rep['n_evaluated']} records -> {args.out}")


if __name__ == "__main__":
    main()
