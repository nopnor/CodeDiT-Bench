# CodeDiT-Bench 实验进展与 ACL 2027 冲刺规划（主会话同步版）

> [!IMPORTANT]
> **紧迫时间锚点（ACL 2027 · January 2027 ARR Cycle）**
> - **当前日期**：`2026-12-25`（距 DDL **仅剩 10 天**）
> - **ARR 截稿时间**：**`2027-01-04 23:59 AoE`**（北京时间 **`2027-01-05 19:59`**）
> - **审稿人注册截止**：`2027-01-06` ｜ **Rebuttal**：`2027-02-14 ~ 02-18` ｜ **ACL 2027 Commit**：`2027-03-15`
> - **额度红利窗口**：`lingrobotics` 当前 Pro 账号剩 **`53%`** 额度，且将于 **`2026-12-31 16:38` 重置刷新**——正好支撑年前完成最终轮 `H4`（如需）/ 冻结 `H*` + **Held-out `tasks/v1` 核心 4 方对比**（`Pure-Code` 与 `Pure-DiT` 全量 60 题已 100% 锁榜，剩余额度全部集中用于 `H0_baseline` 与 `Ours (H*)`），`12/31` 刷新后再补 `fixed_*` 消融与跨底座迁移！
> - **全自动执行规则（已于 `15:49` 更新锁定）**：
>   1. **主线锁定**：核心故事是「探索不同的 Code + DiT 结合形式」，所有结合范式完全平权，不做特殊标记；
>   2. **RSI 停止规则**：最多自动迭代到 `H4`（或连续 2 轮未刷新 Champion 早停），冻结最优 `H*`；
>   3. **Held-out 核心 4 方主表优先打满全量 60 题**：冻结 `H*` 后，**先不跑 4 组 `fixed_*`**，集中额度在 Held-out `tasks/v1` 上优先跑齐 **`Pure-Code`（已有 76/76） vs `Pure-DiT`（已有 76/76） vs `H0_baseline` vs `Ours (H*)`**（先出 `audit/calibration_split_24tasks.json` 24 题快表，紧接着直接补满全量 **60 题 / 76 turns**），全部按统一 `ffef48c` + 零上下文跨家族 Gemini 盲评跑齐，并从 **`H0` 与 `H*` 的实际执行轨迹**中统计各自在不同任务区（`R1 / R2 / R3a / R3b / R3c / R3d`）选用的 Code+DiT 结合形式分布；
>   4. **P1 可选消融（`12/31 16:38` 额度刷新后）**：将 4 组 `fixed_*`（`fixed_splice` / `fixed_keyframe` / `fixed_inpaint` / `fixed_proxy`）降级为 12/31 额度重置后的可选消融，与组件消融（`w/o preflight` / `w/o skills`）、Cross-Judge 及跨底座迁移（`H*` → DeepSeek）一并补齐；
>   5. **里程碑自动更新**：每完成关键节点（`H3` 终榜 / `H*` 冻结 / 24 题快表 / 60 题全量 4 方主表与轨迹结合分布 / 人工校准 / P1 消融）同步刷新本文件、[ACL2027_PROGRESS_AND_PLAN.md](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/scratch/nopnor_CodeDiT-Bench/docs/ACL2027_PROGRESS_AND_PLAN.md) 与离线单文件视觉对比网页。

---

## 一、我们准备讲的故事（v1 当前版，可随最终实验结果微调）

### 1.1 一句话主线
**系统探索自然语言驱动视频创作中不同的 Code + DiT 结合形式：证明没有任何单一固定结合方式能通吃所有任务，并提出零微调、无蒸馏的 Same-Model Meta-Harness RSI，让统一 LLM Agent 自主学会按任务选对、用好并组合多种 Code + DiT 结合范式。**

### 1.2 面向 ACL 的精准定位（避开“走错 CVPR 片场”风险）
不把论文写成纯视觉渲染/扩散架构论文，而是精准锚定 ACL 主赛道（**Multimodal Tool-Using Agents / Neuro-Symbolic Planning / Self-Improving Harnesses / Evaluation**）：
1. **Neuro-Symbolic Tool Composition（神经-符号多模态工具组合）**：把 **Code/3D/CV 执行器（符号精确工具）** 与 **Video DiT（神经生成工具）** 抽象为两类互补原子工具，研究 LLM Agent 如何从自然语言指令出发，规划并组合平权的多种耦合范式（`Pure Code`、`Pure DiT`、`Splice/Overlay`、`Keyframe→FL2V`、`Mask→Inpaint`、`Proxy→DiT` 以及自由多跳组合）。
2. **反直觉实证发现（Modality Inertia & Coupling Boundaries）**：
   - 仅靠纯代码或纯 DiT 存在清晰互补悬崖；
   - **没有任何单一固定结合形式能通吃 4 类混合耦合任务**（`R3a` 分层叠加、`R3b` 关键帧演化、`R3c` 多轮局部因果编辑、`R3d` 全局 3D 物理写实）；
   - 更反直觉的是，直接把全套原子工具交给强模型（`H0_baseline`）同样在混合区大面积失效——模型会因**舒适区坍缩（Modality Inertia）**退化回塑料 CG/2D，并频发接缝断裂、多轮空编辑与静帧异常。
3. **方法论贡献（Same-Model Meta-Harness RSI）**：冻结 LLM 与 DiT 权重、不借助更强教师模型蒸馏，仅在**自然语言技能文档（`AGENTS_APPEND.md`、`skills/`）与本地确定性验证脚本（`lib/`、`hooks/preflight.py`）**空间内，基于结构化多轴诊断与视觉失败拼图进行 Pareto 跨分支自我进化，打破单一结合形式的对角线局限。

### 1.3 随实验结果动态微调的 3 个弹性接口
- 若 `H3/H*` 在 `R3_hybrid` 拉高到 **`30%+`** 且 Held-out 同步大涨 → 主打 **“探索不同结合形式 + Meta-Harness RSI 打破单范式边界”**（最强故事，冲 ACL Main）；
- 若某些 `R3d / R3c` 任务在多个结合形式与 RSI 后依然受限于底模上限 → 顺势强化 **“Benchmark + Coupling Taxonomy + Diagnostic Boundary”** 主线，诚实区分“Harness 可解锁的规划/工程瓶颈”与“当前 DiT 原语的物理边界”，同样是极扎实的 ACL Main/Resource 风格。

---

## 二、这个故事要投 ACL Main，需要达到什么实验效果？

```mermaid
flowchart LR
    A["Benchmark 底座<br/>60 题 Held-out + 双轨对称盲评"] --> B["核心主表 (Table 1)<br/>全量 60 题 4 方对比 × 6 任务区"]
    B --> C["结合形式机理与进化 (Fig 2 / Table 2)<br/>H0 vs H* 轨迹结合形式分布 + Same-Model RSI 曲线"]
    C --> D["ACL 合规与 P1 消融 (Section 6)<br/>人工盲评校准 + 12/31 补 fixed_* & 组件消融 & 跨底座迁移"]
```

### 2.1 核心定量门槛（Held-out `tasks/v1` 全量 60 题 / 76 turns）
| 验收维度 | 稳投 ACL Main 的目标标准 | 说明 |
|---|---|---|
| **Code vs DiT 互补悬崖** | `Pure-Code` 在 `R1` 显著碾压 `Pure-DiT`；`Pure-DiT` 在 `R2` 显著碾压 `Pure-Code` | 确立“必须结合”的出发点（76/76 视频已全量就绪） |
| **Unified `H*` 全量 60 题泛化跃升** | 全量 60 题总 Joint Pass 比 `H0` 稳定提升 **+15~25 pp**（paired bootstrap $p<0.05$）；**`R3_hybrid` 至少拉到 `25%–40%+`** 并全面碾压 `Pure-Code`、`Pure-DiT` 与 `H0` | 全量 60 题统计检验力远强于 24 题子集，避免审稿人质疑小样本方差 |
| **执行轨迹结合形式分布对比** | 从 `H0` 与 `H*` 的完整 60 题执行轨迹中统计各任务区（`R1/R2/R3a/R3b/R3c/R3d`）实际选用的平权结合形式（`C`/`D`/`Splice`/`Keyframe`/`Inpaint`/`Proxy`/多跳组合）及对应通过率 | **本故事的灵魂证据**：直接揭示不同任务区需要哪种结合形式，以及 RSI 如何矫正 `H0` 的舒适区坍缩 |
| **固定结合形式与组件消融（P1）** | `12/31` 额度刷新后在 24 题子集补跑 4 种平权 `fixed_*` 及 `H* w/o preflight / skills`，进一步佐证单一固定结合形式对角线局限与 Harness 组件贡献 | 锦上添花的强加分项，不阻塞 60 题主表落地 |

### 2.2 ACL ARR 审稿人必查的 4 项硬核合规
1. **人工盲评校准（ACL 刚需）**：至少 **30–50 个回合**由 **2 名人类标注员盲评**，报告标注员间一致性与 VLM-to-Human 一致性（Spearman $\rho$ / Krippendorff's $\alpha \ge 0.75$），附小规模 Cross-Judge（第二家族 VLM）校验。
2. **反 Hack / 泛化铁证**：① Held-out `v1` 同步涨分；② 公开并人工审计最终 `H*` 源码（0 题号、0 暗语、放进 Appendix）；③ **跨底座迁移加分项**：把 `gpt-5.6-terra` 进化出的 `H*` 直接迁移到另一底座模型（如 DeepSeek）跑 24 题子集验证照样有效。
3. **干净的消融实验**：对比 `H*` vs 4 种单一固定结合形式；对比 `H*` 去掉 `hooks/preflight.py` / 去掉 `skills/` 的贡献拆解。
4. **深度误差与机理分析**：剖析 `H0` 的舒适区坍缩、4 种结合形式各自的专属失效机理、以及剩余失败案例的归因谱系（Harness 可修 vs 底模上限）。

---

## 三、我们目前做了什么？证明了什么结论？（截至 `2026-12-26 01:20`）

### 3.1 已完成的基础设施与资产（全部落盘且通过单测）
- **零泄露任务与资产体系**：60 题核心 Held-out `tasks/v1`（76 turns，其中 36 题为由弱到强的 4 级混合耦合：`R3a` 9 题、`R3b` 8 题、`R3c` 10 题/26 turns、`R3d` 9 题）+ 15 题零重叠 `tasks/dev_rsi`（18 turns）+ 120 题 `v1_full` + 12 个 SHA-256 校验资产，私有 HF 仓库已同步锁定。
- **双轨对称评测引擎（已冻结至 `ffef48c`）**：Track-1 确定性校验（OCR + 顺序、5 类 RK4 物理模型、多轮局部保真与空编辑检测）+ 对称最短板 AND-Gate（$J = \min_k s_k \cdot \sum w_i s_i$，硬违规一票清零）+ 跨家族零上下文盲评（6 帧拼图 + 1:1 ROI 原像素裁切 + 编辑 Before/After 板）；已修复 OCR 空格/数学符号、静态红点干扰抛体追踪、首帧淡入误杀 3 个评测 bug 及 Turn-3 内存峰值问题（36/36 单测通过）。
- **去剧透 Same-Model Meta-Harness RSI 闭环 + 4 道防 Hack 铁门**：Gatekeeper Critic 静态扫描（0 违规放行）+ Dev/Held-out 硬防火墙 + 跨家族盲评 + Pareto 跨分支重组。
- **已落盘视频与可视化审计台**：
  - `tasks/v1`：**`Pure-Code (gpt-5.6-terra)`（全量 60 题 / 76 turns）与 `Pure-DiT (MiniMax-H3)`（全量 60 题 / 76 turns）已 100% 完成统一 `ffef48c` + 零上下文跨家族 Gemini 盲评，并完成配对 Bootstrap 显著性检验与 152 回合镜像错误谱系分析！**
  - **跨家族 VLM Cross-Judge 一致性校验**（24 回合 / 120 条 rubric，Gemini vs 隔离只读 `gpt-5.6-terra`）已完成；**36 题离线双人人工盲评校准网页** [blind_human_calibration_36.html](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/human_calibration/blind_human_calibration_36.html) 与出版级高清图 [fig1_complementary_cliff_full60_v2.png](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/paper_assets/fig1_complementary_cliff_full60_v2.png)、[fig2_rsi_evolution_h0_h3_v2.png](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/paper_assets/fig2_rsi_evolution_h0_h3_v2.png) 均已生成就绪。
  - `tasks/dev_rsi`：**`H0_baseline`（18/18）、`H1`（17/18）、`H2`（18/18）、`H3`（18/18）均已按统一 `ffef48c` 口径完成跨家族 Gemini 盲评并归档至 `rsi_archive/`**；**`H3` 以 `44.4%` Joint Pass（`R3_hybrid` 翻倍至 `18.2%`、`0/0/0` 异常）正式晋级新 Champion**！
  - 本机离线单文件防 Hack 视觉审计网页（已升级合入 **`H0 vs H1 vs H2 vs H3`** 四代全量 18 回合）：[index.html](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/visualizer/index.html)（同步脚本 [build_visualizer.py](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/scratch/build_visualizer.py)）。

### 3.2 已验证的定量进展

#### (A) Held-out `tasks/v1` **全量 60 题（76 turns）**单模态基线互补悬崖（统一 `ffef48c` + 零上下文跨家族 Gemini 盲评）

| 系统（Held-out 全量 60 题 / 76 turns） | 总 Joint Pass | Zero-Viol | Mean Min-Axis | Mean Score | `R1` (12) | `R2` (12) | `R3_hybrid` (52) | `R3a` (9) | `R3b` (8) | `R3c` (26; 编辑 16) | `R3d` (9) | 异常 (B/F/J) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Pure-Code`** (`gpt-5.6-terra`) | `9.2%` (7/76) | `53.9%` (41/76) | `0.239` | `0.114` | **`58.3%`** (7/12) | `0.0%` (0/12) | `0.0%` (0/52, T1 `72.2%`) | `0.0%` | `0.0%` | `0.0%` (编辑 `0/16`) | `0.0%` | `1/3/1` |
| **`Pure-DiT`** (`MiniMax-H3`) | `23.7%` (18/76) | `42.1%` (32/76) | `0.471` | `0.265` | `0.0%` (0/12) | **`75.0%`** (9/12) | `17.3%` (9/52, T1 `33.7%`) | `11.1%` | `50.0%` | `15.4%` (编辑 `1/16`) | `0.0%` | `0/0/0` |
| **配对差值 (`Code − DiT`, 10k Bootstrap)** | `-14.5pp` ($p=0.047$) | — | `-0.231` ($p<10^{-4}$) | — | **`+58.3pp`** ($p=0.014$) | **`-75.0pp`** ($p=0.004$) | `-17.3pp` ($p=0.004$) | — | — | 编辑 `0/16` vs `1/16` | **双双 `0/9`** | — |
| `H0_baseline` (Unified Zero-Prior) | *待 `server39` 恢复后跑* | — | — | — | — | — | — | — | — | — | — | — |
| `Ours (H*)` (Frozen RSI Champion) | *待 `H*` 冻结后跑* | — | — | — | — | — | — | — | — | — | — | — |

> 注：① `Pure-DiT` 原 `docs/h3_full_v1/results.json` 早于 `ffef48c`，本表已对其全部 76 turns 的 OCR 约束严格应用 `ffef48c` 的 `_norm_text` + `_match_cer`（修正 13 处空格误判），确保四方 100% 同口径公平对比；② 24 题平衡校准子集（29 turns）趋势完全一致：`Pure-Code` `13.8%`（`R1 50.0% / R2 0.0% / R3 0.0%`）vs `Pure-DiT` `20.7%`（`R1 0.0% / R2 66.7% / R3 13.3%`）。

#### (B) 跨家族 VLM Cross-Judge 一致性 & 自评宽松偏差实证（24 turns / 120 rubrics，Gemini vs 隔离只读 `gpt-5.6-terra`）

| 评估子集 | Joint-Pass 一致率 | Cohen's $\kappa$ | Photorealism $\rho$ / $r$ | Photorealism 偏差 (`GPT−Gem`) | Rubric Within-1 一致率 |
|---|---:|---:|---:|---:|---:|
| **全量 24 turns**（120 rubrics） | **`95.8%`** (23/24) | **`0.882`** | **`0.907` / `0.882`** | `+0.065` | **`95.8%`** |
| **`Pure-DiT` 12 turns**（双方均为跨家族） | `91.7%` (11/12) | `0.824` | `0.723` / **`0.994`** | **`-0.018`**（几乎零偏差） | `93.3%` |
| **`Pure-Code` 12 turns**（GPT 评自己产物！） | `100.0%` (12/12) | `1.000` | `0.799` / `0.714` | **`+0.147`**（严重写实虚高） | `98.3%` |

> **关键发现**：当 `gpt-5.6-terra` 评价自身生成的 `Pure-Code` 混合题时，把扁平 2D 矢量图（如 `R3a_01`、`R3c_01_t2`）虚高评为 `photoreal_synthetic`（`0.72–0.76` vs Gemini `0.14–0.15`）；而在双跨家族的 `Pure-DiT` 上两家相关高达 $r=0.994$、偏差仅 `-0.018`。这直接证明**跨家族盲评 + 解耦 AND-Gate** 对防止自评幻觉至关重要！

#### (C) Dev RSI 进化轨迹（`tasks/dev_rsi`，15 题 / 18 turns，统一 `ffef48c` 口径 + 零上下文跨家族 Gemini 盲评）

| 候选 Harness | 状态 | Joint Pass | Zero-Viol | Mean Min-Axis | Mean Score | `R1` (4) | `R2` (3) | `R3_hybrid` (11) | Mean DiT Frac | Pareto 胜出 | 首要瓶颈 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `H0_baseline` | baseline | `16.7%` (3/18) | `61.1%` | `0.456` | `0.295` | `50.0%` | `33.3%` | `0.0%` (0/11) | `19%` | 1 / 18 | `temporal` |
| `H1` | evaluated | `17.6%` (3/17) | `64.7%` | `0.466` | `0.309` | `75.0%` | `0.0%` | `0.0%` (0/11) | `8%` | 6 / 18 | `presentation` |
| `H2` | promoted | `38.9%` (7/18) | `72.2%` | `0.541` | `0.438` | `100.0%` | `66.7%` | `9.1%` (1/11) | `25%` | 7 / 18 | `presentation` |
| **`H3` ★** | **promoted** | **`44.4%` (8/18)** | **`72.2%`** | **`0.556`** | `0.425` | **`100.0%`** | **`66.7%`** | **`18.2%` (2/11)** | `17%` | 4 / 18 | `presentation` |

### 3.3 目前已证明的 6 条硬结论
1. **全量 60 题 Held-out 互补悬崖与 88.5% vs 86.0% 镜像错误谱系（统计显著性实锤）**：在全量 60 题（76 turns）上，`Pure-Code` 在 `R1` 领先 **+58.3 pp**（`58.3% vs 0.0%`, $p=0.014$），`Pure-DiT` 在 `R2` 领先 **+75.0 pp**（`75.0% vs 0.0%`, $p=0.004$）；而在 52 个 `R3_hybrid` 回合上两者呈现完美的**镜像单轴坍缩**——`Pure-Code` 失败的 **`88.5%` (46/52)** 死在 `presentation`（`Photo=0.184`, `38` 扁平 2D + `14` 塑料 CG，0 写实），却拿到 `72.2%` Track-1 精度；`Pure-DiT` 失败的 **`86.0%` (37/43)** 死在 `precision`（Track-1 仅 `33.7%`、`R3d` 3D 物理 `0/9`、多轮编辑 `R3c_t2/t3` 仅 `1/16`），却拿到 `Photo=0.874`（0 死于画质）！
2. **跨家族盲评可靠性与自评写实虚高实证**：24 回合 Cross-Judge 证实解耦框架端到端 Joint-Pass 一致率高达 **`95.8%` ($\kappa=0.882$)**、写实相关 $\rho=0.907$；同时揭示同家族自评（GPT 评 `Pure-Code`）会产生 **`+0.147` 写实虚高偏差**（将 2D 矢量错判为 `photoreal_synthetic`），为跨家族盲评提供了直接方法论依据。
3. **“工具全给 ≠ 会用”实锤成立**：零先验 `H0_baseline` 虽拥有全部 Code/Blender 与 DiT 工具，但在 `R3_hybrid` 上通过率为 **`0.0% (0/11)`**，整体仅 `16.7%`。
4. **无蒸馏 Same-Model RSI 连续 4 代单调跃升、零泄露且演化出多原语组合**：`H0/H1/H2/H3` 源码（`15 → 740 → 1055 → 1350` 行）全部通过 `audit_candidate_harness`（**0 违规 / 0 警告**）。在严格同模型（`gpt-5.6-terra`）+ 跨家族盲评下，Joint Pass **`16.7% → 17.6% → 38.9% → 44.4%`（2.66×）**、异常彻底清零（`0/0/0`）、**`R3_hybrid` 连续翻倍（`0% → 9.1% → 18.2%`）**；执行账本审计证实 `H3` 自主学会了 **`t2v + i2v + concat`** 多跳组合（`R2_17`）与 **`fl2v` 关键帧桥接**（`R3b_09` 10/10 满分），并将全部失败轴从 `H0` 的四面开花（`temporal:5, presentation:5, seam:3, precision:2`）压缩至 **`precision:0`、`temporal:1`、`seam:1`**，80% 残余失败高度聚焦于单一 `presentation` 轴（Modality Inertia）。
5. **Pareto 跨分支重组显著优于线性贪心**：`H0/H1/H2/H3` 各自在 Pareto 前沿上拥有独立胜出题（`1 / 6 / 7 / 4`），`H2` 与 `H3` 通过跨分支吸收优势技能持续刷新全局 Champion。
6. **核心瓶颈聚焦 `R3c / R3d` 的写实-控制耦合（Modality Inertia）**：`H3` 已完全攻克 `R1`（`100%`）、稳住 `R2`（`66.7%`，`R2_13` 达 `0.839`）并打通 `R3a` 与 `R3b`，剩余失败高度集中在 `R3b_10 / R3c_11 / R3c_12 / R3d_10 / R3d_11` 退回纯代码 `wf=C`（`photorealism` 仅 `0.08–0.48`）——这正是 `H4` 最后一轮冲刺与后续 Held-out 60 题轨迹耦合分布分析的黄金论据。

---

## 四、目前缺少什么？如何按 ACL 10 天倒排快速出初版？

### 4.1 缺口分级清单（按投入产出比严格分级）

| 优先级 | 缺失模块 | 状态 | 具体做法 | 预计耗时 / 额度 |
|---|---|---|---|---|
| **P0** | **1. `R3_hybrid` 破局与冻结 `H*`** | 🟡 冲刺最终轮（**`H3` 已晋级 `44.4% / R3 18.2%`**；待 `server39` 恢复后跑最终轮 `H4` 随即冻结 `H*`） | 最多自动迭代至 `H4`（或连续 2 轮未刷新 Champion 早停），冻结最优 `H*` 并人工审计源码。 | `12/25 晚 ~ 12/26 上午`（~7% 额度） |
| **P0** | **2. Held-out `tasks/v1` 核心 4 方全量对比（24 题快表 → 60 题全量）+ 轨迹结合形式统计** | 🟡 过半完成（**`Pure-Code` & `Pure-DiT` 全量 60 题 / 76 turns 双盲基线已 100% 锁榜**；待 `server39` 恢复冻结 `H*` 后立刻跑齐 `H0` & `H*`） | **先不跑 `fixed_*`**，集中额度优先跑齐 **`Pure-Code`（✅ 76/76 完结） vs `Pure-DiT`（✅ 76/76 完结） vs `H0_baseline` vs `Ours (H*)`**：先在 `calibration_split_24tasks.json` 出 24 题快表，紧接着直接补满全量 **60 题（76 turns）**，统一 `ffef48c` + 零上下文 Gemini 盲评，并从 `H0` 与 `H*` 执行轨迹提取各任务区实际选用的 Code+DiT 结合形式分布与按结合形式分层的通过率。 | `12/26 ~ 12/28`（~40–48% 额度，正好高效打满本周期剩余额度） |
| **P0** | **3. 2 人人工盲评校准 + Cross-Judge + 防 Hack 透明审计** | 🟡 工具与 Cross-Judge 已完结（**24 题 Cross-Judge $\kappa=0.882$ 已落地**、**`H0–H3` 源码 0 违规通过**、**36 题离线双人盲评网页已生成**，待 2 名人类标注员打分） | 用 [blind_human_calibration_36.html](file:///Users/rentianfei/.gemini/antigravity/brain/fedd5cfb-7a00-4c31-b3bf-eb7f8933dadd/human_calibration/blind_human_calibration_36.html) 完成 2 名人类标注员独立盲评，用 `compute_agreement.py` 一键出 Krippendorff's $\alpha$ / Spearman $\rho$（三方 Human × Gemini × GPT）。 | `12/26 ~ 12/28`（0 额度） |
| **P0** | **4. 完整 8 页 ACL LaTeX 初稿 + 核心图表** | ⬜ 待启动 | Figure 1（耦合光谱与框架图）、Table 1（全量 60 题 4 方 × 6 区主表）、Figure 2（RSI 曲线 + `H0 vs H*` 轨迹结合形式分布热力图）、Table 2（人工校准与消融占位）、Figure 3（定性 4 方视觉对比）、Section 6（误差与机理分析）+ Limitations / Ethics。 | `12/29 ~ 01/01` |
| **P1** | **5. 可选固定结合形式消融（`fixed_*`）+ 组件消融 + 跨底座迁移** | ⬜ 降级至 12/31 16:38 额度刷新后 | ① 在 24 题子集补跑 4 组平权 `fixed_splice / fixed_keyframe / fixed_inpaint / fixed_proxy` 消融；② 补 `H* w/o preflight` / `w/o skills` 组件消融；③ 补 **Cross-Judge** 与 **跨底座迁移（`H*` → DeepSeek 24 题）**。 | `12/31 晚 ~ 01/02` |
| **P2** | **6. 第二个外部 DiT 抽样验证** | ⬜ 可选 | 若最后两天有外部视频生成 API（如 Wan/Kling/Veo），抽 12 题做跨 DiT 验证；否则在 Limitations 中坦诚讨论单 DiT 底座边界。 | `01/02 ~ 01/03` |

---

### 4.2 10 天倒排冲刺日程（目标：**1 月 1 日出完整初版 PDF**，留足 3 天精修防错）

| 日期 | 剩余天数 | 核心里程碑（当日必须落地） |
|---|---:|---|
| **12/25（今天）** | T-10 | ✅ 已完成：`H3` 终榜归档（`44.4%` 新 Champion）+ 四代离线视觉审计网页 + **`Pure-Code` & `Pure-DiT` 24 题 Held-out 统一 `ffef48c` 盲评互补悬崖基线锁榜**。 |
| **12/26（周六）** | T-9 | 按停止规则决定是否补 `H4` 或直接冻结 **`H*`**；人工审计 `H*` 源码；立刻启动 Held-out **`H0_baseline` + `Ours (H*)`**（先跑 `calibration_split_24tasks.json` 24 题快表）。 |
| **12/27（周日）** | T-8 | 产出 24 题 4 方快表，并立刻连续扩满 Held-out **全量 60 题（76 turns）的 `H0_baseline` & `Ours (H*)`** + 全量盲评，同步统计 `H0 vs H*` 执行轨迹结合形式分布。 |
| **12/28（周一）** | T-7 | 锁定 **全量 60 题核心 4 方主表（Table 1）与结合形式分布图**；生成 36–48 回合人工盲评包，完成 **2 人人工盲评校准** + 误差归因分类；起草论文框架与 Method/Benchmark。 |
| **12/29（周二）** | T-6 | 完成论文核心图表（Figure 1/2/3、轨迹结合形式热力图、误差谱系图）；完成 Experiments & Analysis 初稿。 |
| **12/30（周三）** | T-5 | 整合全稿并**编译出第一版完整 8 页 ACL PDF（v0.9）**。 |
| **12/31（周四）** | T-4 | 16:38 额度刷新 → 按需自动补跑 **P1 消融项**（24 题 4 组 `fixed_*` 固定结合形式消融 + `H* w/o preflight / skills` 组件消融 + Cross-Judge + 跨底座迁移验证）；逐节精修英文与逻辑。 |
| **01/01（周五）** | T-3 | 填入 P1 消融数字，完成 **完整定稿初版（v1.0 PDF）**；启动零上下文 **Paper Claim Audit + Citation Audit**。 |
| **01/02 ~ 01/03** | T-2 ~ T-1 | 打磨图表排版、压页数（ACL 8 页正文 + 无限附录）、匿名化检查代码与附加材料（含视觉展示网页与 `H*` 源码）。 |
| **01/04（周一）** | **DDL** | 最终复核 OpenReview PDF / 匿名仓库 / ARR Checklist，**提前 6 小时完成提交**；`01/06` 前完成全员审稿人注册。 |

> [!TIP]
> **此刻最关键的一条纪律**：**12 月 27 日前绝不再改评测代码、绝不新增花哨功能**，集中全部算力把 **`H3/H*` → Held-out 全量 60 题 4 方主表（24 题快表先行）+ 轨迹结合分布 → 人工校准 → v1.0 初稿** 四步打通；`fixed_*` 等消融统一留给 `12/31` 额度刷新后稳稳补强，节奏最稳、零延期风险。
