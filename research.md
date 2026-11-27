# 🔬 Compact Multi-Task AlphaZero Chess on a Single Consumer GPU

A systems-engineering and empirical ablation report evaluating architectural rebalancing, batched graph search, domain-adapted auxiliary targets, entropy-gated reseeding, and linear concept probing for compact AlphaZero chess agents trained under constrained single-GPU compute budgets.

> [!NOTE]
> **Framing & Provenance**: Rather than introducing new foundational RL algorithms, this repository integrates and adapts five established AlphaZero/KataGo/Go-Exploit techniques into a unified pure-PyTorch chess testbed and evaluates which components yield statistically significant gains—versus null or representation-only effects—under 15–90 minute RTX 5050 GPU budgets. Every quantitative claim below comes exclusively from post-audit runs recorded in [`ablation_results.json`](file:///home/suraj-kumar/Desktop/Chess_RL/ablation_results.json) with `50/50` tests passing.

---

## 📌 Executive Summary

When scaling AlphaZero (*Silver et al., Science 2018*) down to a single consumer GPU (`NVIDIA GeForce RTX 5050 Laptop GPU`), two practical bottlenecks dominate:
1. **Extreme Parameter Misallocation**: A flattened dense policy head (`Linear(2048 -> 4168)`) consumed **95.79%** of our legacy 4-block 64-channel `ChessResNet` (`8,915,870` params), leaving only **3.32%** (`295,936` params) for the residual trunk. Replacing it with a **bilinear query-key spatial policy head + rank-7 1D under-promotion convolution** (`policy_head="conv"`) reduces total parameters by **72.0%** (`8.92M -> 2.49M`) while expanding the trunk `8.0×` (`8` blocks × `128` channels, `94.82%` of all weights) and achieves a **statistically significant win/draw improvement against `Lc0 maia-1100 (1 node)`** across 5 training seeds (`3.50%` vs `0.75%`, paired $t = -5.88$, $p = 0.0042$).
2. **Search Kernel Latency & Shallow-Horizon Limits**: Grouping unexpanded MCTS/MCGS leaves into virtual-loss batches (`eval_batch_size=8`) accelerates search throughput **`5.01×–5.34×`** (`372 -> 1,863 NPS` Tree; `351 -> 1,876 NPS` MCGS). However, testing against a calibrated classical **2-ply Alpha-Beta PST baseline** (which crushes 1-ply Greedy `40-0-0`) and **`maia-1100` / `maia-1500`** shows that 350 self-play games at shallow `n_sims=40` still leaves a clear tactical horizon gap (`0-0-200` vs AlphaBeta-2, `2.25%` vs Maia-1100, `1.00%` vs Maia-1500), even while representation probes (`material_balance` $R^2 = 0.751$) and draw calibration ($P(D) = 0.8212$) mature rapidly.

```mermaid
flowchart TD
    subgraph Enc ["1. Pure-Python Engine & Canonical State"]
        Board["chess_rl/engine.py<br/>FIDE Rules + _effective_ep()"]
        Tensor["chess_rl/encoder.py<br/>(18, 8, 8) Canonical + 4,168 Actions"]
        Board --> Tensor
    end

    subgraph Net ["2. Rebalanced Conv-128x8 Multi-Task ResNet (2.49M Params)"]
        Trunk["8-Block, 128-Channel Trunk<br/>(2,363,392 Params / 94.82%)"]
        Pol["Bilinear Q-K Policy Head + Rank-7 Conv1d<br/>(39,979 Params -> 4,168 Logits)"]
        WDL["Categorical WDL Value Head<br/>Softmax(P_Win, P_Draw, P_Loss)"]
        Mat["Aux Material Head [-1, 1] (MSE)"]
        Thr["Aux 8x8 Spatial Threat Map (BCE)"]
        Tensor --> Trunk
        Trunk --> Pol & WDL & Mat & Thr
    end

    subgraph Search ["3. Batched MCGS & Contempt PUCT (chess_rl/mcts.py)"]
        DAG["Depth/Repetition-Stratified MCGS<br/>(depth, key, rep_count, hm>=100)"]
        Batch["Virtual-Loss Leaf Batching (K=8)<br/>5.01x-5.34x Speedup (cuda:0)"]
        PUCT["Zero-Sum Contempt PUCT<br/>Q + (-1)^d * kappa * P_Draw"]
        Pol & WDL --> PUCT --> Batch --> DAG
    end

    subgraph Loop ["4. Self-Play, Evaluation & Probing"]
        Archive["Entropy-Gated Archive (H(pi)>1.6)<br/>30% Reseed + Playout-Cap (p=0.5)"]
        Probes["5-Split Ridge Probing (600 Boards)<br/>with Majority Baselines"]
        Eval["200-Game Multi-Tier Ladder<br/>Random -> Greedy -> AB-2 -> Maia"]
        DAG --> Archive --> Trunk
        Trunk --> Probes & Eval
    end
```

---

## 📚 Literature Matrix: Prior Art & Our Domain Adaptations

| # | Reference Paper | Venue / Year | Prior Innovation | Domain Adaptation in This Repository |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Mastering Chess & Shogi by Self-Play** (*Silver et al.*) | *Science 2018* | AlphaZero MCTS + shared policy/value ResNet | Compact `Conv-128x8` bilinear Q-K rebalancing (`2.49M` params) in [`model.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py) |
| **2** | **Accelerating Self-Play Learning in Go** (*David J. Wu*, KataGo) | *arXiv:1902.10565* (2019) | Auxiliary dense spatial targets & playout-cap randomization | Chess piece material (`MSE`) + canonical 8×8 enemy attack map (`compute_threat_map`, `BCE`) + `playout_cap_prob=0.5` in [`selfplay.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py) |
| **3** | **Monte-Carlo Graph Search for AlphaZero** (*Czech, Korus, Kersting*) | *ICLR 2021* ([arXiv:2012.11045](https://arxiv.org/abs/2012.11045)) | Transposition-table DAG search merging equivalent states | Depth/repetition/50-move stratified keys `(depth, key, rep_count, hm>=100)` + virtual-loss batching in [`mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/mcts.py) |
| **4** | **Evaluating Lc0 Against Endgame Tablebases** (*Czech et al.*) | *ICGA Journal 2022* ([arXiv:2104.09988](https://arxiv.org/abs/2104.09988)) | Categorical WDL value distribution modeling | 3-class Softmax WDL head + zero-sum alternating-ply contempt `(-1)^d * kappa * P_Draw` in [`mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/mcts.py) |
| **5** | **Targeted Search Control in AlphaZero** (*Trudeau & Bowling*) | *AAMAS 2023* ([arXiv:2302.08581](https://arxiv.org/abs/2302.08581)) | Go-Exploit archive reseeding from informative states | Self-play policy-entropy gating (`H(pi) > 1.6`) into `CriticalStateArchive` (30% reseeding) in [`selfplay.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py) |
| **6** | **Acquisition of Chess Knowledge in AlphaZero** (*McGrath et al.*) | *PNAS 2022* ([arXiv:2111.09259](https://arxiv.org/abs/2111.09259)) | Layer-wise linear concept probing on large TPU nets | Multi-split (`5` random splits) Ridge/Logistic probing across `600` shuffled boards with explicit majority baselines in [`probes.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/probes.py) |

---

## 🏗️ Key System Designs & Mathematical Details

### 1. Spatial Bilinear Policy Rebalancing (`Conv-128x8` vs. Legacy `Dense-64x4`)
Flattening `(B, 32, 8, 8)` into `Linear(2048 -> 4168)` costs `8,540,232` weights (`95.79%` of the legacy network). Instead, [`ChessResNet`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py) (`policy_head="conv"`) extracts 32-dim per-square embeddings $p_{\text{sq}} \in \mathbb{R}^{64 \times 32}$, forms square queries $Q = p_{\text{sq}} W_Q$ and keys $K = p_{\text{sq}} W_K$ ($d_k = 32$), computes normal-move logits via scaled dot products plus source/target biases:
$$\ell_{\text{move}}(i, j) = \frac{Q_i \cdot K_j}{\sqrt{32}} + b_{\text{from}, i} + b_{\text{to}, j}, \quad i, j \in \{0, \dots, 63\}$$
and predicts the 72 under-promotions (`N/B/R` × 3 directions × 8 files) using `Conv1d(32, 9, kernel_size=3, padding=1)` along canonical rank 7 (`row=1`). Both `Dense-64x4` and `Conv-128x8` share the exact `4,168`-action mapping and are auto-detected on checkpoint load.

| Architecture Variant | Channels / Blocks | Total Trainable | Residual Trunk Share | Policy Head Params |
| :--- | :---: | :---: | :---: | :---: |
| **`dense_legacy`** | `C=64, B=4` | 8,915,870 | 295,936 (**3.32%**) | 8,542,376 (95.81%) |
| **`full_conv` (Default)** | `C=128, B=8` | **2,492,513** (`3.58×` smaller) | **2,363,392 (94.82%)** (`8.0×` larger) | **39,979** (1.60%) |

### 2. Multi-Task Losses, Batched MCGS & Zero-Sum Contempt
- **Multi-Task Objective**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{policy}} + \mathcal{L}_{\text{value}} + 0.5\,\mathcal{L}_{\text{wdl}} + 0.2\,\mathcal{L}_{\text{material}} + 0.1\,\mathcal{L}_{\text{threat}}$$
  where target threat maps $\mathcal{T}^* \in \{0, 1\}^{8\times 8}$ canonically encode enemy attacks via boolean `is_attacked(sq, not_turn)` in [`compute_threat_map`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py).
- **Stratified MCGS + Virtual-Loss Batching**:
  Transposition lookup uses `(depth, board.key(), rep_count, board.halfmove >= 100)`, preserving distinct repetition/50-move outcomes while merging identical transpositions. Up to `eval_batch_size=8` unexpanded leaves are collected per batch under temporary virtual visits (`vloss=1.0`) and evaluated in one `predict_boards_batch()` forward pass.
- **Zero-Sum Contempt PUCT**:
  Terminal children receive exact WDL one-hot vectors (`(1,0,0)` / `(0,1,0)` / `(0,0,1)`). Non-terminal action selection adjusts Q-values using alternating ply sign $(-1)^d \kappa$:
  $$Q_{\text{eff}}(s, a) = Q(s, a) + (-1)^d \kappa \cdot p_{\text{draw}}(s')$$

---

## 📊 Empirical Verification (200-Game Ladders & 5-Seed Statistical Study)

> [!NOTE]
> Hardware: Single **NVIDIA GeForce RTX 5050 Laptop GPU** (`cuda:0`), real **`lc0 v0.32.1`** (`maia-1100.pb.gz` @ 1 node, `maia-1500.pb.gz` @ 50 nodes), pure-Python `Board` engine (`max_plies=160` eval). Full raw metrics are stored in [`ablation_results.json`](file:///home/suraj-kumar/Desktop/Chess_RL/ablation_results.json).

### 1. Batched Search Throughput (`N = 100` Sims / Position, 20 Balanced Openings)
Evaluated on [`model_iter_35_conv.pt`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/model_iter_35_conv.pt) (`Conv-128x8`):

| Configuration | Batch Size | Mean Transp. Hits | Mean Depth | Latency / Search | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tree_bs1`** | 1 | 0.00 | 3.80 | 268.42 ms | 372 NPS |
| **`mcgs_bs1`** | 1 | 0.85 | 4.00 | 284.76 ms | 351 NPS |
| **`tree_bs8`** | 8 | 0.00 | 3.60 | **53.67 ms** | **1,863 NPS (5.01×)** |
| **`mcgs_bs8`** | 8 | 0.65 | 3.80 | **53.29 ms** | **1,876 NPS (5.34×)** |

### 2. Calibrated Multi-Tier Playing Strength Ladder (`N = 100–200` Distinct Games)
Using `100` diverse balanced openings played twice with color reversal (`200` games per rung; `100` vs `maia-1500`; `eval_sims=40`, `eval_batch_size=8`). For reference, **`AlphaBeta Depth-2 PST` defeats 1-ply `Greedy` `40–0–0 (100.0%)`**.

| Opponent Tier | Model Stage | Games | W / D / L | Score % (95% CI) | Notes / Relative Rating |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Random Bot** | Iter 0 (Untrained) | 200 | +68 =126 -6 | 65.50% ± 3.64% | Untrained MCTS baseline |
| **Random Bot** | **Iter 35 (`Conv-128x8`)** | 200 | **+90 =109 -1** | **72.25% ± 3.52%** | **+6.75 pp** over Iter 0 (`1` loss in 200g) |
| **Greedy 1-Ply Material** | Iter 0 (Untrained) | 200 | +2 =56 -142 | 15.00% ± 3.33% | Untrained MCTS baseline |
| **Greedy 1-Ply Material** | **Iter 35 (`Conv-128x8`)** | 200 | **+2 =102 -96** | **26.50% ± 3.60%** | **+11.50 pp** over Iter 0 |
| **AlphaBeta Depth-2 PST** | Iter 0 (Untrained) | 200 | +1 =0 -199 | 0.50% ± 0.98% | 2-ply tactical + PST baseline |
| **AlphaBeta Depth-2 PST** | Iter 35 (`Conv-128x8`) | 200 | +0 =0 -200 | 0.00% ± 0.00% | Highlights 40-sim shallow-search tactical limit |
| **Lc0 `maia-1100` (1 node)** | Iter 0 (Untrained) | 200 | +0 =9 -191 | 2.25% ± 1.44% | `444.8 ± 113.7` Elo \| 5.0% policy agreement |
| **Lc0 `maia-1100` (1 node)** | Iter 35 (`Conv-128x8`) | 200 | +0 =9 -191 | 2.25% ± 1.44% | `444.8 ± 113.7` Elo \| **7.0%** policy agreement |
| **Lc0 `maia-1500` (50 nodes)** | Iter 35 (`Conv-128x8`) | 100 | +0 =2 -98 | 1.00% ± 1.38% | `701.7 ± 242.0` Elo (non-floor; 2 draws) |

- **20-Position Curated Tactical Puzzles (`eval_sims=40`)**: improves from **9/20 (45.0%)** at Iter 0 (`mate1`: 8/8, `promo`: 1/2, `capture`: 0/4) to **10/20 (50.0%)** at Iter 35 (`promo`: **2/2**, `capture`: **3/4**, `defense`: **1/2**, `mate1`: 4/8, `fork`: 0/3, `pin`: 0/1).
- **WDL Calibration (`Iter 35`)**: achieves **0.8212** mean `P(Draw)` across 4 theoretical insufficient-material draws (`K vs K = 0.9872`, same-color `K+B vs K+B = 0.9240`, `K+B vs K = 0.6975`, `K+N vs K = 0.6761`) versus **0.3251** on `sharp_two_knights`. Winning material endgames (`win_queen_up P(D)=0.8128`, `win_two_rooks_up P(D)=0.9703`) retain elevated draw probability because early self-play wins frequently hit ply/repetition limits before mate.

### 3. Five-Seed Controlled Ablations (`N = 200` Pooled Games / Variant, Paired & Pooled Tests)
Each variant was trained across **5 seeds (`42, 123, 456, 789, 2026`)** for `12` iterations (`6` games/iter, `32` sims) and evaluated over `40` distinct games/seed (`200` pooled games per variant per opponent):

| Variant | Trainable Params | vs. Random (`200g`) | vs. Greedy (`200g`) | vs. `maia-1100` (`200g`) | Puzzles (`20`) | Block-$N$ Mat $R^2$ | Draw Calib $P(D)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_conv` (`Conv-128x8`)** | 2,492,513 | 61.75% ± 3.10% | 13.50% ± 3.16% | **3.50% ± 1.90%** | 8.6 ± 2.9 | **0.5814 ± 0.0804** | **0.7851 ± 0.1874** |
| **`no_graph_tree`** | 2,492,513 | 62.25% ± 3.30% | **14.75% ± 3.17%** | **4.00% ± 1.88%** | 9.2 ± 2.9 | 0.4844 ± 0.1132 | 0.5622 ± 0.1835 |
| **`no_reseed`** | 2,492,513 | **63.25% ± 3.29%** | 12.75% ± 3.03% | 2.50% ± 1.67% | **9.8 ± 2.8** | 0.5728 ± 0.0923 | **0.3413 ± 0.0151** |
| **`no_aux`** | 2,492,513 | 57.50% ± 3.24% | 13.50% ± 3.08% | 3.50% ± 1.77% | 6.8 ± 1.3 | **0.3456 ± 0.0505** | 0.9052 ± 0.0519 |
| **`dense_legacy` (`Dense-64x4`)** | 8,915,870 | 57.50% ± 3.01% | 10.50% ± 3.00% | **0.75% ± 0.84%** | 8.4 ± 1.8 | 0.4538 ± 0.0590 | 0.5046 ± 0.1533 |

| Comparison vs. `full_conv` | Random ($\Delta$, paired $p$ / pooled $p$) | Greedy ($\Delta$, paired $p$ / pooled $p$) | `maia-1100` ($\Delta$, paired $p$ / pooled $p$) | Statistical Summary |
| :--- | :---: | :---: | :---: | :--- |
| **`no_graph_tree`** | +0.50 pp ($p=0.811$ / $0.829$) | +1.25 pp ($p=0.639$ / $0.584$) | +0.50 pp ($p=0.477$ / $0.715$) | Null at 32 sims (transposition rate $<1\%$) |
| **`no_reseed`** | +1.50 pp ($p=0.702$ / $0.516$) | -0.75 pp ($p=0.683$ / $0.737$) | -1.00 pp ($p=0.294$ / $0.439$) | Null in match score; sharply cuts draw calib ($0.785 \to 0.341$) |
| **`no_aux`** | -4.25 pp ($p=0.159$ / $0.063$) | 0.00 pp ($p=1.000$ / $1.000$) | 0.00 pp ($p=1.000$ / $1.000$) | Null in 72g match; large trunk $R^2$ drop ($0.581 \to 0.346$) |
| **`dense_legacy`** | -4.25 pp ($p=0.305$ / $0.054$) | -3.00 pp ($p=0.329$ / $0.177$) | **-2.75 pp ($p=0.0042$ / $0.0097$)** | **Statistically significant** vs. `maia-1100` (`p < 0.01`) |

- **Contempt Sweep (`100` games/setting on `model_iter_35_conv.pt`)**:
  For $\kappa \in \{-0.3, 0.0, +0.3\}$, Greedy scores were `27.50% ± 5.09%`, `28.50% ± 4.88%`, and `24.50% ± 5.12%`; AlphaBeta-2 scores were `0.0%`, `0.5%`, `0.0%`; `maia-1100` scores were `2.00%` (`0-4-96`), `2.50%` (`0-5-95`), and `3.00%` (`0-6-94`, monotonic 4→5→6 draws, within ±2.3% CIs). Contempt search differences remain within noise at 40 simulations.

### 4. Layer-Wise Concept Probe Emergence (`N = 600` Shuffled Boards, 5 Splits)
Measured on [`model_iter_35_conv.pt`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/model_iter_35_conv.pt):

| Concept | Metric | Baseline | `trunk_in` | `block_1` | `block_4` | `block_8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Material Balance** | $R^2$ | 0.000 | $0.756 \pm 0.021$ | $0.757 \pm 0.033$ | $0.747 \pm 0.042$ | $0.751 \pm 0.037$ |
| **Bishop Pair** | Accuracy | 0.643 | $0.943 \pm 0.012$ | $0.959 \pm 0.005$ | $0.957 \pm 0.007$ | $0.953 \pm 0.008$ |
| **Active Queen** | Accuracy | 0.710 | $0.980 \pm 0.009$ | $0.991 \pm 0.007$ | $0.976 \pm 0.012$ | $0.972 \pm 0.010$ |
| **Passed Pawn** | Accuracy | 0.853 | $0.919 \pm 0.017$ | $0.916 \pm 0.013$ | $0.940 \pm 0.007$ | **$0.949 \pm 0.016$** |
| **King in Check** | Accuracy | 0.962 | $0.955 \pm 0.019$ | $0.955 \pm 0.019$ | $0.955 \pm 0.019$ | $0.955 \pm 0.019$ |
| **Knight Fork** | Accuracy | 0.978 | $0.984 \pm 0.007$ | $0.984 \pm 0.007$ | $0.984 \pm 0.007$ | $0.984 \pm 0.007$ |

---

## 📁 Repository Map

| Component | File Path | Key Symbols | Purpose |
| :--- | :--- | :--- | :--- |
| **Pure-Python FIDE Engine** | [`chess_rl/engine.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/engine.py) | `Board`, `_effective_ep`, `insufficient_material` | Immutable 64-square chess engine |
| **Canonical Tensor & Action Map** | [`chess_rl/encoder.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/encoder.py) | `encode_state`, `move_to_index` | `(18, 8, 8)` tensor & `4,168`-action mapping |
| **Rebalanced Multi-Task Net** | [`chess_rl/model.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py) | `ChessResNet`, `TorchPolicyValueNet`, `predict_boards_batch` | Conv Q-K / Legacy Dense nets, WDL, Material & Threat heads |
| **Batched MCGS Search** | [`chess_rl/mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/mcts.py) | `MCTS`, `Node.select` | Virtual-loss batched DAG search & zero-sum contempt |
| **Self-Play & Aux Targets** | [`chess_rl/selfplay.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py) | `CriticalStateArchive`, `compute_threat_map`, `play_game` | Entropy-gated reseeding & playout-cap randomization |
| **Multi-Tier Baselines** | [`chess_rl/evaluator.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/evaluator.py) | `random_player`, `greedy_player`, `alphabeta_player`, `evaluate` | Random, 1-ply Greedy, 2-ply Alpha-Beta PST harnesses |
| **Opening Suites** | [`chess_rl/openings.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/openings.py) | `STANDARD_OPENINGS`, `get_diverse_opening_suite` | 20 verified ECO lines & 100 balanced variations |
| **Concept Probing** | [`chess_rl/probes.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/probes.py) | `generate_probe_dataset`, `run_detailed_concept_probes` | 5-split Ridge probing with majority baselines |
| **Reproducible Ablation Suite** | [`chess_rl/ablation_runner.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/ablation_runner.py) | `run_full_suite`, `compare_variants_stats`, `TACTICAL_PUZZLES_20` | Resumable 5-seed training, stats & evaluation runner |
| **Dashboard & Tests** | [`app.py`](file:///home/suraj-kumar/Desktop/Chess_RL/app.py), [`tests/test_bugfixes.py`](file:///home/suraj-kumar/Desktop/Chess_RL/tests/test_bugfixes.py) | Streamlit tabs + 50 unit/regression tests | Visual analysis & verification (`50/50` passing) |

---

## 🚀 How to Run & Verify

### 1. Run Full Verification Suite (`50` Tests)
```bash
.venv/bin/pytest -v
```

### 2. Reproduce the 5-Seed + 200-Game Evaluation & Ablation Study
```bash
.venv/bin/python -u -m chess_rl.ablation_runner \
    --output ablation_results.json \
    --eval-main-ckpt checkpoints/model_iter_35_conv.pt \
    --ablation-iters 12 --ablation-games 6 --ablation-sims 32 \
    --ablation-seeds 42 123 456 789 2026 \
    --eval-games 200 --maia1500-games 100 --contempt-games 100 \
    --ablation-eval-games 40 --eval-sims 40 --eval-batch-size 8
```

### 3. Train `Conv-128x8` from Scratch & Launch Streamlit Dashboard
```bash
.venv/bin/python train.py --policy-head conv --channels 128 --num-blocks 8 \
    --iters 35 --games-per-iter 10 --sims 80 --eval-batch-size 8 --max-plies 180
.venv/bin/streamlit run app.py
```

---

## 📖 References
1. **Silver, D., et al.** (2018). *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play.* Science, 362(6419), 1140–1144.
2. **Wu, D. J.** (2019). *Accelerating Self-Play Learning in Go.* arXiv:1902.10565 (KataGo).
3. **Czech, J., Korus, P., & Kersting, K.** (2021). *Monte-Carlo Graph Search for AlphaZero.* ICLR 2021 ([arXiv:2012.11045](https://arxiv.org/abs/2012.11045)).
4. **Czech, J., Willig, M., Beyer, A., & Kersting, K.** (2022). *On the Road to Perfection? Evaluating Leela Chess Zero Against Endgame Tablebases.* ICGA Journal, 44(2) ([arXiv:2104.09988](https://arxiv.org/abs/2104.09988)).
5. **McGrath, T., et al.** (2022). *Acquisition of chess knowledge in AlphaZero.* PNAS, 119(47), e2206625119 ([arXiv:2111.09259](https://arxiv.org/abs/2111.09259)).
6. **Trudeau, A., & Bowling, M.** (2023). *Targeted Search Control in AlphaZero for Effective Policy Improvement.* AAMAS 2023 ([arXiv:2302.08581](https://arxiv.org/abs/2302.08581)).
