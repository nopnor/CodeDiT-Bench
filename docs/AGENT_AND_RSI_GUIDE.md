# Isolated Video-Creation Agent (`agent/`) & Meta-Harness RSI (`rsi/`) Guide

## 1. Architecture Overview

- **`agent/` — Isolated Video-Creation Executor**
  - Reads strictly zero-leakage `tasks/{seed,v1,v1_full}/manifest_public.jsonl` (refuses any manifest leaking `regime`, `subtask`, `constraints`, `rubrics`, or `physics_ref`).
  - Creates a sterile `CODEX_HOME` + anonymous workspace directory + self-contained `dit-tool` shim on `PATH`.
  - Automatically copies declared multimodal input assets (`.svg`, `.png`, `.obj`) into `./assets/`.
  - Supports **multi-turn sequential editing** (`Turn 1 -> 2 -> 3` for `R3c`) while preserving workspace scripts and `./prev_turn.mp4` across turns with isolated per-turn ledgers.
  - Exports schema-validated `submissions/<system>/<task_id>_t<turn_id>.{mp4,json}` ready for `python -m eval.run_eval`.

- **`rsi/` — Meta-Harness Style Outer-Loop RSI**
  - **Zero-Leakage Dev / Held-out Split**: `tasks/dev_rsi/` contains **15** tasks drawn strictly from `v1_full \ v1` (all 11 subtasks: 4 R1 + 3 R2 + 2× each of R3a/R3b/R3c/R3d), automatically declaring `v1` (60 Core tasks) as the `forbidden_task_ids` held-out firewall in `RSIArchive`.
  - **Three minimal roles**:
    1. **Executor (`agent.runner`)**: runs candidate harness `H_k` on the Dev split with soft-timeout delivery discipline.
    2. **Hard Evaluator (`eval.run_eval`) + 5-Second Gatekeeper Critic (`rsi.critic_gate`)**: uses `CodeDiT-Bench`'s objective `rsi_feedback` & `lexicographic_rank_key` as ground-truth critic, plus a fast pre-GPU gate blocking task-ID hardcoding, verbatim prompt memorization, GT leakage, syntax errors, and sandbox tampering, and an optional Stage-2 non-regression promotion gate (`--promote-tasks`).
    3. **De-Spoiled Multimodal Proposer (`rsi.proposer`)**: inspects **only** the Dev `rsi_archive/` (lineage leaderboard, prior harness source/libs across candidates, raw execution traces, structured `rsi_feedback`, and round-robin balanced visual failure plates) with zero pre-named domain skills or hardcoded workflow hints to propose `H_{k+1}`.

---

## 2. Environment Variables (DiT Backends)

No private IPs are hardcoded. Configure whichever endpoints you want to enable:

```bash
export C2V_H3_FL2VA_URL="http://<host>:<port>"     # enables dit-tool t2v / i2v / fl2v
export C2V_H3_REF2VA_URL="http://<host>:<port>"    # enables dit-tool ref2v
export C2V_INPAINT_URL="http://<host>:<port>"      # optional: enables dit-tool inpaint
```

When an endpoint variable is empty, its commands are automatically omitted from the agent's `AGENTS.md`. Pure-code baselines (`--profile ablation --mode pure_code`) require zero GPU services.

---

## 3. Common Commands

```bash
# 1. Run H0 zero-prior neutral baseline on the 8-task seed split
python -m agent.runner \
  --manifest tasks/seed/manifest_public.jsonl \
  --system codex_H0_seed \
  --profile h0

# 2. Run pure-code ablation on selected tasks (zero DiT deployment needed)
python -m agent.runner \
  --manifest tasks/seed/manifest_public.jsonl \
  --only R1_01,R1_05,R3c_01 \
  --system codex_pure_code \
  --profile ablation --mode pure_code

# 3. Evaluate exported submissions with CodeDiT-Bench
python -m eval.run_eval \
  --tasks tasks/seed \
  --submissions submissions/codex_H0_seed \
  --out reports/codex_H0_seed \
  --video-metrics fast --vlm-backend codex_cli --judge-model gpt-6.3-astra

# 4. Run Meta-Harness RSI outer loop (Dev/Seed funnel -> Gatekeeper Critic -> Promote)
python -m rsi.loop \
  --archive-dir rsi_archive \
  --dev-tasks tasks/dev_rsi \
  --max-iters 3 \
  --vlm-backend codex_cli --judge-model gpt-6-astra --video-metrics fast

# 5. Evaluate an evolved champion harness (e.g. H3_r3_hybrid) on held-out tasks
python -m agent.runner \
  --manifest tasks/v1/manifest_public.jsonl \
  --only R3a_02,R3b_02,R3c_02,R3d_02 \
  --system codex_H3_heldout \
  --profile custom \
  --harness-dir agent/harnesses/H3_r3_hybrid
```

## 4. Empirical RSI Results & Archived Intermediate Artifacts

See [`docs/RSI_EXPERIMENT_REPORT.md`](RSI_EXPERIMENT_REPORT.md) and [`docs/rsi_artifacts/`](rsi_artifacts/) for full `H0 → H1 → H2 → H3` leaderboards, evolved `AGENTS_APPEND.md` / `skills/` / `lib/` snapshots, and visual comparison contact sheets.
