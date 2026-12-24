# CodeDiT-Bench

Benchmark for mapping the **capability boundary of Pure Code vs. Pure DiT vs. Code+DiT Hybrid** across 2026 frontier video-generation systems.

- **Task Suites**: `tasks/seed/` (**8** aligned smoke-test tasks) · `tasks/dev_rsi/` (**15** RSI dev tasks drawn strictly from `v1_full \ v1`, covering all 11 subtasks with 0 overlap with `v1`) · `tasks/v1/` (**60** core held-out tasks, 8 contrast pairs) · `tasks/v1_full/` (**120** full tasks, 16 contrast pairs) · **12** SHA-256 verified multimodal assets (`assets/`).
- **Zero-Leakage Public Manifests**: `tasks/{seed,dev_rsi,v1,v1_full}/manifest_public.jsonl` strips all internal labels/rubrics/GT (`regime`, `subtask`, `axes`, `metrics`, `constraints`, `rubrics`, `physics_ref`, `frontier_failure_analysis`, `hypothesis`).
- **Isolated Agent & Meta-Harness RSI (`agent/`, `rsi/`)**: Zero-leakage isolated Codex executor (`H0`, 6 fixed ablations, evolved harnesses) + de-spoiled Multimodal Meta-Harness RSI loop (`rsi.loop`, `rsi.proposer`, `rsi.critic_gate`, `rsi.archive`) with automatic `v1` held-out firewall. See [`docs/AGENT_AND_RSI_GUIDE.md`](docs/AGENT_AND_RSI_GUIDE.md).
- **Unified Blind Evaluation (v3.2)**: Track-1 deterministic checks (OCR + temporal order, 5 RK4 physics models, cross-res multi-turn preservation) + standard video metrics (flow/sharpness/anomalies + optional CLIP/DINOv2) + calibrated blind VLM judge (`gpt-6.3-astra`, `codex_cli`, `gemini-4-carbon`, `claude-opus-5.5`) + symmetric bottleneck AND-gate (`rsi_feedback` & `lexicographic_rank_key`) + AB/BA 3-axis Pairwise BT-Elo arena.

```text
tasks/
  seed/                                 8 aligned seed tasks (seed_index.json + manifest_public.jsonl)
  v1/                                   60 Core tasks + contrast_pairs.json + manifest.jsonl + manifest_public.jsonl
  v1_full/                              120 full tasks + contrast_pairs.json + manifest.jsonl + manifest_public.jsonl
assets/                                 12 procedural SVG/PNG/OBJ assets + SHA-256 registry.json
schema/                                 task, asset, submission, eval_report JSON Schemas (Draft-07)
eval/                                   ocr_eval, physics_gt, trackers, preservation, roi_crops, video_metrics,
                                        scoring (symmetric AND gate + RSI), vlm_judge, pairwise_elo, run_eval, compare_systems
scripts/                                build_assets, build_public_manifests, run_local_baselines, run_real_samples_eval,
                                        run_h3_full_bench, generate_h3_report, export_task_review_doc, task_seed_defs
infra/                                  h3_sdcpp_runner.py (HTTP gateway), h3_phase2_worker.py (ControlNet/Inpaint)
audit/                                  eval_workbench.html, benchmark_explorer.html, human_calibration.py, quality_audit.py,
                                        diag_validation/, real_samples_eval/, LaTeX tables
docs/                                   EVALUATION_PLAN_FINAL, 04_evaluation_protocol, SCORING_WORKFLOW_GUIDE,
                                        H3_API_GUIDE, H3_BENCH_EVAL_REPORT, BENCHMARK_TASK_REVIEW_FULL, 01-07 specs
survey/                                 95-entry verified literature CSV + survey reports
build_v1.py / build_v1_full.py / validate.py / test_eval.py / .env.example / requirements.txt
```

## Quick Start

```powershell
# 1. Build zero-leakage public manifests & 8-task seed split
python scripts/build_public_manifests.py

# 2. Offline validation & unit tests ($0 API spend)
python validate.py --split all
python test_eval.py

# 3. Evaluate (zero-cost deterministic + optical flow + rsi_feedback)
python -m eval.run_eval --tasks tasks/seed --submissions submissions/<sys> --out reports/<sys> --video-metrics fast

# 4. Evaluate with live gpt-6.3-astra (copy .env.example -> .env and replace VLM_API_BASE / VLM_API_KEY)
python -m eval.run_eval --tasks tasks/seed --submissions submissions/<sys> --out reports/<sys> `
  --video-metrics full --vlm-backend openai_compat --judge-model gpt-6.3-astra --usd-budget 5.0

#    Or zero-cost local isolated read-only Codex CLI judge:
python -m eval.run_eval --tasks tasks/seed --submissions submissions/<sys> --out reports/<sys> `
  --vlm-backend codex_cli --judge-model gpt-6.3-astra

# 5. Compare systems / cross-judge audit
python -m eval.compare_systems --reports reports/sysA reports/sysB --tasks tasks/v1 --arena reports/arena/arena_results.json --out reports/boundary_matrix.md
python -m eval.compare_systems --cross-judge reports/sysA_astra reports/sysA_opus --out reports/cross_judge.md
```

> **在线 VLM 裁判配置（使用前必读）**：运行在线 VLM 裁判前，请先将 [`.env.example`](.env.example) 复制为 `.env`，并**替换为你自己的 API 接口链接 (`VLM_API_BASE`) 与密钥 (`VLM_API_KEY`)**（`.env` 已被 `.gitignore` 忽略，严禁提交真实 Key）。调试阶段建议用 `python scripts/run_real_samples_eval.py --only R1_01,R1_05,R2_01,R3a_01 --vlm-backend openai_compat --arena-backend openai_compat --usd-budget 5.0` 先测小样本（内置 `cache/` 哈希缓存防重复扣费）。

## v3.2 vision evaluation

Install the core dependencies with `pip install -r requirements.txt`. For CLIP and DINOv2, install a matching PyTorch build and run `pip install torch torchvision "transformers>=4.38,<6"`. Without Transformers, use `open-clip-torch` and `timm>=1.0` with PyTorch.

| CLI mode | Behavior |
|---|---|
| `--video-metrics auto` (default) | Attempts each available encoder. First use may download weights. Check `video_metrics.clip.status` and `video_metrics.dino.status` for skipped metrics. |
| `--video-metrics fast` | Skips neural video metrics. Keeps flow, sharpness and all-frame anomaly checks. |
| `--video-metrics full` | Requires both encoders. A missing backend or inference failure stops evaluation. |

`--clip-model`, `--dino-model` and `--vision-device` override `BOUNDARY_CLIP_MODEL`, `BOUNDARY_DINO_MODEL` and `BOUNDARY_VISION_DEVICE`. Defaults are `openai/clip-vit-base-patch32`, `facebook/dinov2-base` and `auto` (CUDA if available, otherwise CPU). Use the same models and mode across systems. The CLI caches successful vision results under `cache/vision_v1/`.

The [v3.2 protocol](docs/04_evaluation_protocol.md) defines CLIPScore, temporal fusion, edit preservation and hard gates. The five nullable vision diagnostics in `axis_scores` leave the original axis weights intact. Without a VLM verdict, joint score and pass remain pending. The comparison report separates standalone vision means from fused scores by regime and system.

## Key Deliverables & Docs
1. **统一评测方案定稿（v3.2）**: [`docs/EVALUATION_PLAN_FINAL.md`](docs/EVALUATION_PLAN_FINAL.md) · [`docs/04_evaluation_protocol.md`](docs/04_evaluation_protocol.md) · [`docs/SCORING_WORKFLOW_GUIDE.md`](docs/SCORING_WORKFLOW_GUIDE.md)
2. **交互式盲测与校准工作台**: [`audit/eval_workbench.html`](audit/eval_workbench.html) · [`audit/benchmark_explorer.html`](audit/benchmark_explorer.html) · [`audit/human_calibration.py`](audit/human_calibration.py)
3. **MiniMax-H3 服务与接口文档**: [`docs/H3_API_GUIDE.md`](docs/H3_API_GUIDE.md) · [`infra/h3_sdcpp_runner.py`](infra/h3_sdcpp_runner.py) · [`infra/h3_phase2_worker.py`](infra/h3_phase2_worker.py)
4. **120 题全量评审文档**: [`docs/BENCHMARK_TASK_REVIEW_FULL.md`](docs/BENCHMARK_TASK_REVIEW_FULL.md)
5. **Pure-DiT（MiniMax-H3）实测报告与样例**: [`docs/H3_BENCH_EVAL_REPORT.md`](docs/H3_BENCH_EVAL_REPORT.md) · [`docs/h3_full_v1/summary.md`](docs/h3_full_v1/summary.md) · [`docs/H3_SAMPLES_SHOWCASE.md`](docs/H3_SAMPLES_SHOWCASE.md)
