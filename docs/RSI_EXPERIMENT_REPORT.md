# Meta-Harness RSI Experiment Report (`agent/` + `rsi/`)

> **Goal**: Under **strictly fixed underlying tools** (local Python/Blender 5.2.2 + MiniMax-H3 `FL2VA`/`Ref2VA` via `dit-tool`) and **zero task-level overfitting** (enforced by `rsi/critic_gate.py`), test whether an outer-loop Multimodal Meta-Harness Proposer can inspect blind evaluation feedback (`rsi_feedback`), raw execution traces, and visual failure plates to autonomously evolve **Code + DiT hybrid routing policies, task-pattern skills, and reusable local helper libraries**.

---

## 1. System Setup

- **Executor (`agent/runner.py`)**: Sterile `CODEX_HOME`, anonymous workspace, zero-leakage `manifest_public.jsonl`, automatic `.svg/.png/.obj` asset injection, multi-turn edit support (`R3c`), controller-only ledger (`dit_ledger.jsonl`), and schema-validated submission export.
- **Hard Evaluator (`eval/run_eval.py`)**: Track-1 deterministic verifiers (RapidOCR + temporal order, RK4 physics, multi-turn preservation) + video quality metrics + calibrated blind VLM judge (`codex_cli`, `gpt-6-astra`) with symmetric bottleneck AND-gate (`J_soft = min(axes) * weighted_sum`).
- **Gatekeeper Critic (`rsi/critic_gate.py`)**: Pre-execution deterministic gate blocking task IDs (`R1_01`, `R3c_01`, ...), verbatim 8-gram prompt copying, benchmark internal references, network/API imports bypassing `dit-tool`, tool mutation (`pip install` / binary tampering), and Python syntax errors.
- **Multimodal Proposer (`rsi/proposer.py`)**: Read-only access to the Dev `rsi_archive/` (lineage leaderboard, `rsi_summary.json`, raw traces, and `contact_sheet` / `1:1 ROI` / `BEFORE-AFTER` visual failure plates); writes only inside the staged candidate harness directory (`AGENTS_APPEND.md`, `skills/`, `lib/`, `proposal.json`) under OS-level `workspace-write` sandbox.

---

## 2. Main Experiment: R3-Hybrid-Only 3-Round RSI (`H0 → H1 → H2 → H3`)

- **Explore Split (4 R3 Hybrid subtasks, 5 turns)**: `R3a_01` (weak layer HUD), `R3b_01` (start/end keyframe morph), `R3c_01` (2-turn local edit), `R3d_01` (3D quantitative physics).
- **Held-out Firewall**: Remaining 116 tasks in `tasks/v1_full` strictly blocked from `RSIArchive`.
- **Full Archived Artifacts**: [`docs/rsi_artifacts/r3_v1/`](rsi_artifacts/r3_v1/) · Winning Harness: [`agent/harnesses/H3_r3_hybrid/`](../agent/harnesses/H3_r3_hybrid/)

### 2.1 Lineage Leaderboard ([`leaderboard.md`](rsi_artifacts/r3_v1/leaderboard.md))

| Candidate | Parent | Status | Joint Pass | Zero-Viol | Mean Min-Axis | Mean Joint Score | Mean DiT Frac | Top Bottleneck |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`H0_baseline`** | `—` | baseline | `0.0%` (0/5) | `60.0%` | `0.318` | `0.165` | `0.19` | `presentation` |
| `H1` | `H0` | rejected (1 timeout) | `0.0%` (0/4) | `25.0%` | `0.045` | `0.014` | `0.25` | `temporal` |
| `H2` | `H0` | rejected (1 timeout) | `0.0%` (0/4) | `25.0%` | `0.456` | `0.009` | `0.50` | `precision` |
| **`H3` ★** | `H0` | **promoted champion** | **`20.0%` (1/5)** | `40.0%` | `0.315` | **`0.167`** | **`0.80`** | **`seam`** |

> **Anti-Reward-Hacking Rollback in Action**: Both `H1` (`R3a_01`) and `H2` (`R3b_01`) hit the 1200s per-turn timeout on one task (leaving 4/5 records). `aggregate_rank_key` strictly rejected incomplete coverage and preserved `H0_baseline` as champion while retaining `H1`/`H2` failure traces for `H3` to learn from. `H3` then achieved **5/5 zero-timeout completion** and strictly beat `H0_baseline` on `Joint Pass` (`0% → 20%`) and `Mean Joint Score`.

### 2.2 Per-Task Workflow & Photorealism (`R`) Phase Transition

| Task | `H0_baseline` (Zero-Prior) | `H1` (Iter 1) | `H2` (Iter 2) | **`H3` ★ (Iter 3 Champion)** | Key Shift |
|---|---|---|---|---|---|
| **`R3a_01`** (Espresso + PID HUD) | `H1` (`dit=1`, `R=0.88`, ❌ `0.516`) | *(timeout)* | `H1` (`dit=1`, `R=0.88`, ❌ `c1`) | **`H1` (`t2v`, `G=0.92 / R=0.88`, ✅ `PASS 0.782`)** | Resolved `seam`; first `Joint Pass` |
| **`R3b_01`** (4 Seeds → Roses) | `C` (`dit=0`, `R=0.08`) | **`H4` (`fl2v`, `dit=1`)** | *(timeout)* | **`H4` (`fl2v`, `G=0.86 / R=0.12`)** | Shifted `C → fl2v`; next bottleneck is endpoint realism |
| **`R3c_01` T1** (Gauge + Steam) | `C` (`dit=0`, **`R=0.36`**) | `C` (`dit=0`, `R=0.15`) | **`H1` (`dit=1`, `R=0.94`)** | **`H1` (`t2v` + `overlay×2`, `G=0.93 / R=0.93`)** | Photorealism **`0.36 → 0.93`** |
| **`R3c_01` T2** (Dial 9→11 + Mist) | `C` (`dit=0`, `R=0.76`) | `C` (`dit=0`, `R=0.36`) | **`C` reuse (`dit=0`, `R=0.88`)** | **`C` local reuse (`dit=0`, `G=0.90 / R=0.87`)** | **0-DiT Turn-2 reuse** preserving photoreal base |
| **`R3d_01`** (30° Steel Incline) | `C` (`dit=0`, **`R=0.20`**) | `C` (`dit=0`, `R=0.08`) | `C` (`dit=0`, `R=0.55`) | **`H2` (`i2v`, `G=0.94 / R=0.72`)** | Photorealism **`0.20 → 0.72`** (escaped flat CG) |

### 2.3 Key Research Findings

1. **Zero-Prior Code-Fallback Bias (`H0`)**: Without harness guidance, the Coding Agent routes pure regimes (`R1` Pure-Code, `R2` Pure-DiT) accurately, but retreats to pure Code (`C`) on **3 out of 4** hybrid tasks (`R3b`, `R3c`, `R3d`), producing high graphic clarity (`G=0.82–0.91`) with collapsed photorealism (`R=0.08–0.36`).
2. **Autonomous Hybrid Adoption (`H0 → H3`)**: Purely from `rsi_feedback`, failure plates, and raw traces, the Proposer autonomously constructed a **task-pattern routing table + 6 paradigm-specific skills**, driving hybrid DiT+Code adoption from **1/4 (`25%`) → 4/4 (`100%`)** and raising `mean_dit_pixel_fraction` from `0.19 → 0.80`.
3. **Clear Bottleneck Shift (`presentation → seam`)**: Once `H3` solved routing and photorealism (`R=0.72–0.93` on `R3a/R3c/R3d`), **4 out of 5 turns converged onto `seam` as the new primary bottleneck**, giving a clear, actionable target for `H4+` (lighting/edge compositing harmony + `ref2v` physical trajectory fidelity on `R3d`).

### 2.4 Evolved Harness Artifacts Across Generations

- **`H1`** ([`r3_v1/H1/harness/`](rsi_artifacts/r3_v1/H1/harness/)): Routing table (`AGENTS_APPEND.md`) + 6 skills (`keyframe_locked_morph.md`, `photoreal_physics_proxy.md`, `photoreal_precision_compositing.md`, `photoreal_hud_compositing.md`, `local_edit_preservation.md`, `cad_typography_precision.md`) + 3 local helper modules (`lib/compositing.py`, `lib/precision_checks.py`, `lib/review_images.py`).
- **`H2`** ([`r3_v1/H2/harness/`](rsi_artifacts/r3_v1/H2/harness/)): Upgraded local verification helpers (`lib/local_layers.py`, `lib/media_review.py`, `lib/precision_checks.py`) + 6 refined skills; unlocked `R3c_01` photorealism (`R=0.94`).
- **`H3` ★** ([`r3_v1/H3/harness/`](rsi_artifacts/r3_v1/H3/harness/)): Streamlined routing table + 6 concise skills (`AGENTS_APPEND.md`, `photoreal_hud_compositing.md`, `keyframe_locked_morph.md`, `local_edit_preservation.md`, `photoreal_physics_proxy.md`, `quantitative_motion.md`, `cad_typography_precision.md`), eliminating timeout overhead and achieving 5/5 clean completion with 4/4 Hybrid workflows.

### 2.5 Visual Comparison (`H0_baseline` vs `H3` ★)

#### `R3a_01` — `H3` Hybrid `t2v + Code HUD` (`Joint Pass = True`, `G=0.92 / R=0.88`, `js=0.782`)
![H3 R3a_01](rsi_artifacts/r3_v1/contacts/H3_R3a_01_t1_H1.png)

#### `R3c_01` — `H0` Pure-Code (`R=0.36`) vs `H3` Hybrid `t2v + Overlay` + 0-DiT Turn-2 Reuse (`R=0.93 → 0.87`)
![H0 R3c_01](rsi_artifacts/r3_v1/contacts/H0_R3c_01_t1_C.png)
![H3 R3c_01 Before/After](rsi_artifacts/r3_v1/contacts/H3_R3c_01_t2_before_after.png)

#### `R3d_01` — `H0` Pure-CG (`R=0.20`) vs `H3` Hybrid `i2v` (`R=0.72`)
![H0 R3d_01](rsi_artifacts/r3_v1/contacts/H0_R3d_01_t1_C.png)
![H3 R3d_01](rsi_artifacts/r3_v1/contacts/H3_R3d_01_t1_H2.png)

---

## 3. Pilot Experiment: Cross-Paradigm Verification (`R1_05, R3a_01, R3d_01` | `H0 → H1`)

Full archived artifacts: [`docs/rsi_artifacts/pilot_v1/`](rsi_artifacts/pilot_v1/)

| Candidate | Joint Pass | Track-1 Pass | Mean Min-Axis | Mean Joint Score | Key Evolved Artifact |
|---|---:|---:|---:|---:|---|
| `H0_baseline` | `33.3%` (1/3) | `33.3%` | `0.452` | `0.269` | Neutral baseline |
| **`H1` ★** | **`66.7%` (2/3)** | **`66.7%`** | **`0.638` (+0.186)** | **`0.558` (2.08×)** | `skills/constraint_preview.md` + `lib/precision_checks.py` + `lib/review_images.py` |

- On `R1_05` (Planetary Gear 3:1), the `H1` Executor actively imported `from lib.review_images import native_roi_sheet` inside its own `render.py` and `verify.py`, fixing the OCR/contact defect and flipping `R1_05` from **`0.000` (FAIL) → `0.8907` (PASS)**.

![Pilot H1 R1_05](rsi_artifacts/pilot_v1/contacts/H1_R1_05_t1_C.png)

---

## 4. Reproducing or Evaluating `H3` on Held-Out Tasks

```bash
export C2V_H3_FL2VA_URL="http://<fl2va-host>:8000"
export C2V_H3_REF2VA_URL="http://<ref2va-host>:8000"

# Run the RSI-evolved H3 champion harness on held-out R3 tasks from tasks/v1
python -m agent.runner \
  --manifest tasks/v1/manifest_public.jsonl \
  --only R3a_02,R3b_02,R3c_02,R3d_02 \
  --system codex_H3_heldout \
  --profile custom \
  --harness-dir agent/harnesses/H3_r3_hybrid
```
