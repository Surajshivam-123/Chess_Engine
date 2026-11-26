# ♟️ AlphaZero Chess: Model Training Guide

A complete, practical guide to training, fine-tuning, and evaluating the **AlphaZero Chess Neural Network** in this project with GPU acceleration.

---

## 📋 Table of Contents
1. [Architecture & Training Overview](#1-architecture--training-overview)
2. [Prerequisites & GPU Verification](#2-prerequisites--gpu-verification)
3. [Method 1: Command-Line Training (Recommended)](#3-method-1-command-line-training-recommended)
4. [Method 2: Interactive Training in Jupyter Notebook](#4-method-2-interactive-training-in-jupyter-notebook)
5. [Method 3: Background / Headless Training](#5-method-3-background--headless-training)
6. [Hyperparameter Configuration Guide](#6-hyperparameter-configuration-guide)
7. [Research Gap Features & Ablation Toggles](#7-research-gap-features--ablation-toggles)
8. [Checkpoints & Resuming Training](#8-checkpoints--resuming-training)
9. [Evaluating & Testing Your Trained Model](#9-evaluating--testing-your-trained-model)
10. [Troubleshooting & Performance Tuning](#10-troubleshooting--performance-tuning)

---

## 1. Architecture & Training Overview

The training pipeline implements the **AlphaZero self-play reinforcement learning loop** enhanced with modern algorithmic innovations:

```mermaid
flowchart TD
    subgraph SelfPlay ["1. Autonomous Self-Play"]
        MCTS["MCTS / MCGS Search<br/>(Guided by ResNet priors & PUCT)"]
        Board["Pure-Python Chess Engine<br/>Legal move generation & rules"]
        Noise["Dirichlet Exploration Noise<br/>Dir(α=0.3) at root"]
        Noise --> MCTS
        Board <--> MCTS
        MCTS --> Move["Execute Chosen Move<br/>T=1 (Opening) / T=0 (Greedy)"]
        Move --> Board
    end

    subgraph Memory ["2. Replay Buffer & Archive"]
        Tuple["State Transitions<br/>(State, Mask, MCTS π, Outcome Z, WDL, Aux)"]
        Archive["Go-Exploit Critical State Archive<br/>Gambits & sharp tactics"]
        Move --> Tuple
        Board -.->|High Entropy State| Archive
        Archive -.->|Reseed ~30%| Board
        Tuple --> Buffer["Sliding Replay Buffer<br/>(Default: 10,000 transitions)"]
    end

    subgraph Optimization ["3. GPU Neural Network Optimization"]
        Buffer --> Minibatch["Sample Minibatch<br/>(e.g., batch_size = 16 or 32)"]
        Minibatch --> Loss["Multi-Task Loss Computation<br/>L = L_policy + L_value + 0.5*L_wdl + 0.2*L_mat + 0.1*L_threat"]
        Loss --> Adam["Adam Optimizer<br/>Backpropagation on GPU (CUDA)"]
        Adam --> Weights["Updated Weights<br/>ChessResNet Trunk + Heads"]
    end

    subgraph Persistence ["4. Checkpointing & Benchmark"]
        Weights --> Save["Save to Disk<br/>checkpoints/model_iter_{N}.pt & latest.pt"]
        Save --> Eval["Periodic Benchmarking<br/>vs Random Bot & Greedy Material Bot"]
        Save --> App["Live Streamlit Dashboard & Lc0 Tournament"]
    end

    Weights -.->|Provide Updated Priors & Values| MCTS
```

### The 4 Core Steps of Each Iteration:
1. **Self-Play Episode Generation**: The agent plays `games_per_iter` games against itself using Monte Carlo Tree Search (MCTS) or Monte Carlo Graph Search (MCGS).
2. **Replay Buffer Ingestion**: Positions, MCTS visit distributions ($\pi$), game outcomes ($z \in \{+1, 0, -1\}$), Win-Draw-Loss categorical targets, and auxiliary material/threat targets are saved into the sliding replay buffer.
3. **Minibatch Gradient Descent**: Minibatches are sampled from the buffer, transferred to GPU VRAM, and passed through the dual-head ResNet. Gradients update trunk and head weights via Adam.
4. **Benchmarking & Checkpointing**: The model plays verification games against baseline bots (Random and Greedy), and state dictionaries are serialized to [`checkpoints/`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/).

---

## 2. Prerequisites & GPU Verification

### Step 1: Activate the Virtual Environment
Always ensure you are using the project's dedicated virtual environment:

```bash
cd /home/suraj-kumar/Desktop/Chess_RL
source .venv/bin/activate
```

### Step 2: Verify GPU / CUDA Acceleration
Run the following verification one-liner to verify that PyTorch detects your NVIDIA GPU:

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

**Expected Output (on this machine):**
```text
CUDA Available: True
Device Name: NVIDIA GeForce RTX 5050 Laptop GPU
```

> [!NOTE]
> If CUDA is available, training automatically runs on GPU (`cuda:0`). If no GPU is detected, the pipeline automatically falls back to CPU execution without throwing errors.

---

## 3. Method 1: Command-Line Training (Recommended)

The project includes a command-line training runner module [`chess_rl/trainer.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/trainer.py) invoked via `python -m chess_rl.trainer`.

### Quick Start: Continue Training from Latest Checkpoint
By default, the trainer automatically detects the highest existing iteration in [`checkpoints/`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/) (e.g. `model_iter_40_new.pt`) and continues seamlessly from iteration 41:

```bash
python -m chess_rl.trainer --iters 5
```

### Common Training Presets

#### A. Fast Prototyping / Sanity Check (~1-2 minutes)
Useful when verifying code modifications or quick tests:
```bash
python -m chess_rl.trainer \
  --iters 2 \
  --games-per-iter 1 \
  --sims 10 \
  --steps-per-iter 10 \
  --batch-size 16
```

#### B. Balanced Standard Training (Recommended for Routine Progress)
Generates high-quality self-play games while keeping search throughput high:
```bash
python -m chess_rl.trainer \
  --iters 10 \
  --games-per-iter 4 \
  --sims 25 \
  --steps-per-iter 40 \
  --batch-size 32 \
  --lr 0.001
```

#### C. Deep Tactical Training (High Elo Growth)
Uses deeper MCTS rollouts to discover complex tactical combinations:
```bash
python -m chess_rl.trainer \
  --iters 20 \
  --games-per-iter 6 \
  --sims 50 \
  --steps-per-iter 60 \
  --batch-size 32 \
  --lr 0.0005
```

#### D. Train from Scratch (Reset to Iteration 1)
To train an entirely new model from random initialization into a separate checkpoint folder:
```bash
python -m chess_rl.trainer \
  --no-resume \
  --checkpoint-dir checkpoints_fresh/ \
  --iters 10 \
  --games-per-iter 4 \
  --sims 25
```

---

### Complete CLI Argument Reference

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--iters` | `int` | `3` | Total training iterations to execute in this run. |
| `--games-per-iter` | `int` | `4` | Number of autonomous self-play games played per iteration. |
| `--sims` | `int` | `25` | MCTS lookahead simulations per move during self-play. |
| `--steps-per-iter` | `int` | `40` | Optimization gradient steps per iteration on sampled minibatches. |
| `--batch-size` | `int` | `32` | Minibatch size for gradient updates (16 or 32 recommended for RTX 5050). |
| `--lr` | `float` | `0.001` | Learning rate for Adam optimizer (`1e-3` initial, `1e-4` for fine-tuning). |
| `--buffer-size` | `int` | `10000` | Maximum state transitions kept in sliding replay buffer. |
| `--eval-every` | `int` | `1` | Interval (in iterations) to evaluate against Random and Greedy bots. |
| `--save-freq` | `int` | `1` | Save a numbered checkpoint every `N` iterations. |
| `--tag` | `str` | `'new'` | Tag suffix appended to saved checkpoint filenames (e.g. `model_iter_10_new.pt`). |
| `--seed` | `int` | `42` | Random seed for reproducibility. |
| `--checkpoint-dir` | `str` | `checkpoints` | Directory to read previous weights and save new checkpoints. |
| `--checkpoint-path` | `str` | `None` | Path to an explicit `.pt` checkpoint file to load before starting. |
| `--start-iter` | `int` | `None` | Explicit iteration number to assign to the first iteration. |
| `--no-resume` | `flag` | `False` | Do not load latest checkpoint; start fresh with random weights. |
| `--reseeding-prob` | `float` | `0.3` | Probability (0.0 to 1.0) of starting games from sharp tactical gambit seeds. |
| `--playout-cap-prob` | `float` | `0.0` | Probability of fast rollout searches (e.g., 0.25 yields ~2.5x speedup). |
| `--no-graph` | `flag` | `False` | Disable Monte Carlo Graph Search (MCGS) transposition merging. |
| `--no-aux` | `flag` | `False` | Disable auxiliary material and spatial threat map loss terms. |
| `--channels` | `int` | `64` | Number of convolutional feature channels in ResNet trunk. |
| `--num-blocks` | `int` | `4` | Number of Residual Blocks in ResNet trunk. |

---

## 4. Method 2: Interactive Training in Jupyter Notebook

If you prefer an interactive notebook with visual output, code cells, and inline board inspections:

1. **Open the Notebook**:
   Open [`Chess_RL.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_RL.ipynb) in VS Code or Jupyter Lab:
   ```bash
   jupyter lab Chess_RL.ipynb
   ```

2. **Select the Kernel**:
   Ensure the top-right kernel selector is set to **`Python (.venv - Chess RL)`** (or pointing to `.venv/bin/python`).

3. **Initialize the Components (Cells 1 to 7)**:
   Run the setup cells sequentially:
   - **Cell 1**: Hardware check & GPU auto-detection.
   - **Cell 2**: Pure-Python Chess Rules Engine.
   - **Cell 3**: 18-Plane Canonical Tensor Encoding.
   - **Cell 4**: Neural Network Architecture (`ChessResNet` on GPU).
   - **Cell 5**: Monte Carlo Tree Search (`MCTS`).
   - **Cell 6**: Self-Play Pipeline & Replay Buffer.
   - **Cell 7**: Baseline Bot Definitions & Evaluator.

4. **Execute the Training Loop (Cell 8)**:
   In **Cell 8**, customize the `train_alphazero` function call and press **Shift + Enter**:

   ```python
   # Cell 8 execution snippet
   from chess_rl.model import TorchPolicyValueNet, DEVICE
   from chess_rl.trainer import train_alphazero

   net = TorchPolicyValueNet(channels=64, num_blocks=4, device=DEVICE)

   # Resume from checkpoint and train for 5 iterations
   train_alphazero(
       net=net,
       iters=5,
       games_per_iter=4,
       n_sims=25,
       steps_per_iter=40,
       batch_size=32,
       lr=1e-3,
       resume=True,
       checkpoint_dir="checkpoints"
   )
   ```

5. **Live Output**:
   Cell 8 prints iteration summaries in real time:
   ```text
   Resumed weights from latest checkpoint: checkpoints/model_iter_40.pt (Iteration 40)
   Continuing AlphaZero Training on cuda:0: Iterations 41 to 45 (Previous iteration: 40)...
   Iterations: 5 | Games/Iter: 4 | MCTS Sims: 25 | Batch: 32
   --------------------------------------------------------------------------------
   Iter 41 | Games W/B/D/Cap 2/1/1/0 | Buffer:  380 | Policy Loss: 2.145 | Value Loss: 0.182 | Time: 14.2s
      --> Eval vs Random: +2 =0 -0 | vs Greedy: +2 =0 -0
   ```

---

## 5. Method 3: Background / Headless Training

For longer training sessions (e.g. 50+ iterations) where you do not want the training process to stop if your terminal or editor closes:

### Option A: Using `nohup`
```bash
# Launch training in the background redirected to train.log
nohup python -m chess_rl.trainer \
  --iters 30 \
  --games-per-iter 4 \
  --sims 30 \
  --batch-size 32 > train.log 2>&1 &

# Follow the live training output
tail -f train.log
```

To stop a background training run cleanly:
```bash
# Find the PID
ps aux | grep "chess_rl.trainer"

# Stop the process
kill <PID>
```

### Option B: Using `tmux` (Recommended)
```bash
# Start a new tmux session
tmux new -s chess_train

# Activate environment and start training
source .venv/bin/activate
python -m chess_rl.trainer --iters 20 --games-per-iter 4 --sims 25

# Detach from session (keeps running): Press Ctrl+B, then press D
# To reattach later:
tmux attach -t chess_train
```

---

## 6. Hyperparameter Configuration Guide

Tuning reinforcement learning hyperparameters controls the trade-off between **training speed** and **chess tactical strength**:

| Parameter | Recommended Range | Impact & Trade-offs |
| :--- | :--- | :--- |
| **`n_sims`** | `15` to `100` | **Most influential parameter on speed & quality.**<br>• `15 - 25`: Fast self-play (~2-4s/game). Suitable for opening and tactical pattern discovery.<br>• `50 - 100`: High tactical precision, catches deep tactics. Slower self-play (~15-30s/game). |
| **`games_per_iter`**| `2` to `16` | Number of full self-play games collected per iteration.<br>• More games = richer distribution of positions in the buffer.<br>• Fewer games = faster gradient update cadence. |
| **`steps_per_iter`**| `20` to `100` | Number of gradient updates performed per iteration.<br>• Keep proportional to `games_per_iter` (e.g. 10 steps per game generated). |
| **`batch_size`** | `16`, `32`, or `64` | Number of positions per GPU update.<br>• `32` is optimal for 6GB-8GB VRAM (consumes ~1.2 GB VRAM). |
| **`lr`** | `1e-3` $\to$ `1e-4` | Learning rate for Adam optimizer.<br>• Use `1e-3` for early iterations (1-30).<br>• Reduce to `3e-4` or `1e-4` for later iterations (30+) to refine play without destabilizing policy priors. |
| **`buffer_size`** | `5,000` to `20,000` | Replay buffer sliding window capacity.<br>• Discards obsolete game data generated by earlier, weaker iterations. |

---

## 7. Research Gap Features & Ablation Toggles

This repository incorporates 4 frontier reinforcement learning enhancements addressing known AlphaZero bottlenecks (detailed in [`research.md`](file:///home/suraj-kumar/Desktop/Chess_RL/research.md)):

```mermaid
graph LR
    subgraph Gaps ["Frontier RL Enhancements"]
        G1["MCGS Transposition DAGs<br/>(--no-graph to disable)"]
        G2["Auxiliary Multi-Task Heads<br/>(--no-aux to disable)"]
        G3["Go-Exploit Tactical Archive<br/>(--reseeding-prob 0.3)"]
        G4["Playout-Cap Randomization<br/>(--playout-cap-prob 0.25)"]
    end
```

### 1. Monte Carlo Graph Search (MCGS) Transpositions (`--no-graph`)
- **What it does**: Merges transposition states across different move orders into a single Directed Acyclic Graph (DAG) node.
- **Why it matters**: Eliminates duplicate GPU evaluations when different move orders reach identical board positions (e.g., `1. d4 Nf6 2. c4` vs `1. c4 Nf6 2. d4`).
- **Default**: **Enabled** (`use_graph=True`). Pass `--no-graph` to force standard tree search.

### 2. Dense Auxiliary Heads: Material & Threat Map (`--no-aux`)
- **What it does**: In addition to policy and value loss, backpropagates:
  - Material balance delta ($L_{\text{mat}}$)
  - $8 \times 8$ spatial threat heatmap ($L_{\text{threat}}$) predicting attacked friendly pieces.
- **Why it matters**: Resolves reward sparsity in early self-play by providing dense intermediate gradient signals every ply.
- **Default**: **Enabled** (`use_aux=True`). Pass `--no-aux` to use standard AlphaZero loss only.

### 3. Go-Exploit Critical State Archive (`--reseeding-prob`)
- **What it does**: Curates sharp opening gambits and high-entropy middlegame positions into [`CriticalStateArchive`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py#L70-L103). With probability `reseeding_prob` (default: `0.3`), self-play games start from an archive position rather than standard ply 0.
- **Why it matters**: Forces the agent to practice sharp tactical defense and attack rather than over-sampling boring opening moves.

### 4. Playout-Cap Randomization (`--playout-cap-prob`)
- **What it does**: Runs fast low-simulation searches (e.g. 8 sims) on a portion of plies and deep searches on the rest, storing only full-search plies in the replay buffer.
- **How to use**: Pass `--playout-cap-prob 0.25` for up to **$2.5\times$ self-play speedup** without degrading sample quality.

---

## 8. Checkpoints & Resuming Training

### Checkpoint File Convention & Tagging
Checkpoints are saved inside [`checkpoints/`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/):
- `model_iter_{N}_old.pt`: Baseline legacy model checkpoints saved at milestone iterations 10, 20, 30, 40.
- `model_iter_{N}_new.pt`: Enhanced multi-task model checkpoints saved at new iterations (default `--tag new`).
- `latest.pt` / `latest_new.pt`: Copies of the most recently trained weights.

### How Resumption Works
When running `python -m chess_rl.trainer` with default settings (`resume=True`):
1. The trainer scans [`checkpoints/`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/) for all `model_iter_*.pt` files.
2. It extracts the integer iteration number and sorts them, preferring `_new` over `_old` when both exist for the same iteration.
3. It loads the highest numbered iteration (e.g., `model_iter_40_old.pt`) into the ResNet trunk.
4. It sets `start_iter = 41` (or your explicit `--start-iter`) and runs for the requested number of `--iters`.

### Starting from a Specific Checkpoint
To resume from a specific older checkpoint rather than the latest:
```bash
python -m chess_rl.trainer \
  --checkpoint-path checkpoints/model_iter_30_old.pt \
  --start-iter 31 \
  --iters 10
```

### Storing Periodic Checkpoints (`--save-freq` and `--tag`)
By default (`--save-freq 1`), every iteration saves a numbered checkpoint. For long training runs (such as 40 iterations), saving every single iteration consumes significant disk space (~1.4 GB for 40 checkpoints). 

To store every 10th iteration checkpoint tagged as `new`:
```bash
python -m chess_rl.trainer \
  --iters 40 \
  --save-freq 10 \
  --tag new
```
This generates:
- `checkpoints/latest_new.pt` (and `checkpoints/latest.pt`, continuously refreshed after every iteration to prevent data loss)
- `checkpoints/model_iter_10_new.pt`
- `checkpoints/model_iter_20_new.pt`
- `checkpoints/model_iter_30_new.pt`
- `checkpoints/model_iter_40_new.pt`

---

## 9. Evaluating & Testing Your Trained Model

Once new checkpoints are created, evaluate their progress using three tools:

### 1. Interactive Streamlit Dashboard
Launch the web dashboard to inspect tactical board vectors, policy heatmaps, and MCTS candidate rankings:

```bash
streamlit run app.py
```
- Open `http://localhost:8501`.
- In the sidebar dropdown **"Select Model Checkpoint"**, choose your new checkpoint (e.g. `model_iter_45.pt`).
- Switch between **"⚔️ Play vs Model"** and **"🔬 Deep RL Analysis"**.

### 2. Challenge Your Model in Play Mode
Play directly against the trained AI inside the Streamlit UI or via the notebook (Cell 9):
- Set AI search simulations (e.g., 50 sims for fast play, 200 sims for high strength).
- Toggle MCTS Candidate Overlay to see what moves the AI is considering in real time.

### 3. Tournament Benchmark vs Leela Chess Zero (Lc0)
Benchmark your model against standard balanced opening suites to compute an estimated Elo rating:

```bash
python -m chess_rl.benchmark_runner \
  --checkpoints-dir checkpoints/ \
  --sims 25 \
  --openings 4 \
  --output iteration_analysis_results.json
```

Results are saved to structured JSON and can be viewed directly in the Streamlit **"🏆 Multi-Checkpoint Lc0 Benchmark"** tab.

---

## 10. Troubleshooting & Performance Tuning

### Common Issues & Solutions

#### Issue 1: `CUDA Out of Memory`
- **Cause**: Batch size too large for available GPU VRAM.
- **Fix**: Reduce batch size:
  ```bash
  python -m chess_rl.trainer --batch-size 16
  ```

#### Issue 2: Training Feels Slow
- **Primary bottleneck**: High MCTS simulation counts (`--sims`) during self-play.
- **Fixes**:
  - Reduce `--sims` to `15` or `20` during initial iterations.
  - Enable playout-cap randomization: `--playout-cap-prob 0.3`.
  - Ensure GPU is utilized (verify with `nvidia-smi`).

#### Issue 3: Policy Loss Does Not Decrease
- **Cause**: Learning rate is either too large or replay buffer is too small.
- **Fix**: Lower the learning rate:
  ```bash
  python -m chess_rl.trainer --lr 0.0003 --buffer-size 15000
  ```

#### Issue 4: Warning `Missing ScriptRunContext`
- **Context**: Streamlit emits benign warnings when imported in headless CLI scripts. This does not affect training or model accuracy and can be safely ignored.

---

## 🎯 Quick Cheat-Sheet

```bash
# 1. Activate Environment
source .venv/bin/activate

# 2. Continue Training (5 iterations, GPU)
python -m chess_rl.trainer --iters 5 --games-per-iter 4 --sims 25

# 3. Launch Analytical Dashboard
streamlit run app.py

# 4. Run Lc0 Benchmark Tournament
python -m chess_rl.benchmark_runner --checkpoints-dir checkpoints/ --sims 20
```
