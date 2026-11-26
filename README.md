# ♟️ AlphaZero Chess RL (with GPU Acceleration)

An end-to-end implementation of **AlphaZero for Chess** written from scratch in Python, featuring:
- **Pure Python Chess Engine**: Zero external engine binaries; handles castling, en passant, pawn promotions, checkmate, stalemate, 50-move rule, threefold repetition, and insufficient material.
- **Canonical State & Move Encoding**: 18-plane $8 \times 8$ tensor representation from the side-to-move's view + a 4,168-action policy space.
- **GPU-Accelerated Deep Neural Network (PyTorch)**: Convolutional Residual Network (ResNet) running on NVIDIA CUDA GPUs (e.g. RTX 5050 / RTX 40/30/20 series) with high-throughput batched tensor operations, falling back automatically to PyTorch CPU execution when no GPU is present (plus an autonomous synthetic heuristic mode in `app.py`).
- **Monte Carlo Tree Search (MCTS)**: Guided by policy priors and position values using the PUCT selection formula with root Dirichlet exploration noise.
- **Interactive Jupyter Notebook (`Chess_RL.ipynb`)**: All components united in a clean, self-contained notebook ready for experimentation and visualization.
- **Self-Play Training Loop & Benchmarking**: Experience replay buffer, Adam optimization, periodic evaluation against Random & Greedy bots, checkpointing, and interactive human vs. AI play.

---

## 📐 System Architecture

```mermaid
flowchart TD
    subgraph Environment ["1. Game Environment & Encoding"]
        B["Chess Engine (Board)<br/>Immutable push(move)"]
        S["Canonical State<br/>(18, 8, 8) Tensor"]
        A["Action Space<br/>4,168 Legal Action Space"]
        B --> S
        B --> A
    end

    subgraph GPU_Model ["2. GPU Deep Learning Model (PyTorch)"]
        ResNet["Shared Trunk: ResNet<br/>Conv2D + Residual Blocks (CUDA)"]
        PolHead["Policy Head<br/>Priors P(s, a) over 4,168 moves"]
        ValHead["Value Head<br/>Position Score v in [-1, +1]"]
        S --> ResNet
        ResNet --> PolHead
        ResNet --> ValHead
    end

    subgraph Search ["3. Monte Carlo Tree Search (MCTS)"]
        PUCT["PUCT Selection<br/>Q(s, a) + U(s, a)"]
        Dir["Root Exploration<br/>Dirichlet Noise Dir(α=0.3)"]
        Backprop["Perspective-Inverted Backup<br/>N(s, a) & Q(s, a) Updates"]
        PolHead --> PUCT
        ValHead --> Backprop
        Dir --> PUCT
    end

    subgraph Reinforcement ["4. Self-Play & Reinforcement Learning"]
        SP["Self-Play Data Collection<br/>T=1 (Opening) / T=0 (Greedy)"]
        Buf["Experience Replay Buffer<br/>(s, mask, π, z)"]
        Adam["GPU Minibatch Optimization<br/>Loss = L_policy + L_value + L2"]
        PUCT --> SP
        SP --> Buf
        Buf --> Adam
        Adam -->|Weights Update| ResNet
    end

    subgraph Evaluation ["5. Benchmarking & Checkpoints"]
        Bots["Evaluation Matches<br/>vs Random Bot & Greedy Material Bot"]
        Save["Model Checkpoints<br/>checkpoints/model_iter_*.pt"]
        Adam --> Bots
        Adam --> Save
    end
```

---

## 🔄 Complete AlphaZero Pipeline Walkthrough (With Concrete Examples)

The AlphaZero algorithm achieves mastery without any human game databases or opening books by playing against itself in a continuous reinforcement learning loop. The entire pipeline executes across six sequential stages:

```mermaid
flowchart TD
    subgraph Step1 ["1. Board State Encoding"]
        B["Chess Board (FEN)"] -->|"Mirror if Black's turn"| C["Canonical (18, 8, 8) Tensor"]
    end

    subgraph Step2 ["2. Neural Forward Pass"]
        C --> ResNet["ChessResNet (GPU)"]
        ResNet --> P["Policy Head P(s, a)"]
        ResNet --> V["Value Head v(s) in [-1, +1]"]
    end

    subgraph Step3 ["3. MCTS Guided Search"]
        P --> PUCT["PUCT Formula Selection"]
        V --> PUCT
        PUCT --> Tree["Tree Exploration & Backup"]
        Tree --> Move["Best Move = argmax N(s, a)"]
    end

    subgraph Step4 ["4. Self-Play Data Generation"]
        Move --> Play["Execute Move on Board"]
        Play -->|"Terminal Outcome Z"| Tuple["Dataset Tuple: (s_t, pi_t, z_t)"]
    end

    subgraph Step5 ["5. Neural Network Training"]
        Tuple --> Batch["Sample GPU Minibatch"]
        Batch --> Loss["Loss = CrossEntropy(pi, p) + MSE(z, v)"]
        Loss --> Adam["Adam Optimizer Updates Weights"]
        Adam -->|"Refreshed Weights"| ResNet
    end

    subgraph Step6 ["6. Evaluation & Checkpoint Selection"]
        Adam --> Save["Save checkpoints/model_iter_*.pt"]
        Save --> Streamlit["Streamlit Dashboard Selector"]
        Save --> Lc0["Tournament vs Lc0 Benchmark"]
    end
```

---

### Step 1: Board State to 18-Plane Canonical Tensor ($s$)
* **File Reference**: [`chess_rl/encoder.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/encoder.py)
* **How it Works**: A chess board position is converted into an $18 \times 8 \times 8$ binary/float tensor. Crucially, AlphaZero only ever "sees" the game from the perspective of the **active player** (the side to move). If it is Black's turn, the board is mirrored vertically (`square ^ 56`) and piece colors are swapped so the network only needs to learn one unified set of chess principles.

#### 📌 Small Example
Consider White opening with `1. e4`:
```text
After 1. e4, it is Black's turn to move.
The board is mirrored so Black's pieces are at Ranks 1-2 (Planes 0-5),
and White's advanced e4 pawn appears at square e5 from the opponent's view (Planes 6-11).
```
**Tensor Slice Breakdown (18 Planes of $8 \times 8$)**:
| Planes | Feature Represented | Value in Example |
| :--- | :--- | :--- |
| **0 – 5** | Friendly Pieces ($P, N, B, R, Q, K$) | $1$ where Black pieces stand, $0$ elsewhere |
| **6 – 11** | Opponent Pieces ($p, n, b, r, q, k$) | $1$ where White pieces stand ($e4 \to e5$ on Plane 6) |
| **12 – 13** | Friendly Castling Rights ($0-0, 0-0-0$) | Both $1.0$ (Black can castle both sides) |
| **14 – 15** | Opponent Castling Rights ($0-0, 0-0-0$) | Both $1.0$ (White can castle both sides) |
| **16** | En Passant Target Square | $1.0$ at square `e6` ($e3$ mirrored), $0$ elsewhere |
| **17** | 50-Move Clock / Halfmove Count | $\min(\text{halfmove}, 100) / 100.0 = 0.0$ |

---

### Step 2: Dual-Head Neural Network Prediction ($P, v$)
* **File Reference**: [`chess_rl/model.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py)
* **How it Works**: The tensor `(batch_size, 18, 8, 8)` is passed into [`ChessResNet`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py#L51-L93) running on GPU. A shared convolutional trunk (4 Residual Blocks with skip connections) extracts spatial chess patterns, which then branch into two heads:
  1. **Policy Head $P(s, a)$**: Predicts prior probabilities across all **4,168** possible moves. Illegal moves are masked out with $-\infty$ before softmax, ensuring illegal moves receive strictly $0\%$ probability mass.
  2. **Value Head $v(s)$**: Uses a `tanh` activation to produce a single scalar in $[-1.0, +1.0]$, representing the expected outcome ($+1.0 = \text{certain win}$, $0.0 = \text{draw}$, $-1.0 = \text{certain loss}$) from the active player's viewpoint.

#### 📌 Small Example
The network evaluates the position after `1. e4`:
```python
logits, v = model(tensor_in)  # shapes: (1, 4168) and (1,)
```
- **Value Head output**: $v = -0.05$ (evaluates position as roughly equal, with White having a negligible opening tempo).
- **Policy Head outputs (masked softmax over legal moves)**:
  - `e7e5` (King's Pawn): $P = 42.1\%$ (strong prior instinct)
  - `c7c5` (Sicilian Defense): $P = 31.4\%$ (solid prior instinct)
  - `e7e6` (French Defense): $P = 14.8\%$
  - `a7a6` (Passive flank move): $P = 0.4\%$ (low prior instinct)
  - Illegal moves (e.g. `e7e4` or `e8e1`): $P = 0.0\%$ (strictly masked)

---

### Step 3: Monte Carlo Tree Search (MCTS) Verification
* **File Reference**: [`chess_rl/mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/mcts.py)
* **How it Works**: Prior probabilities $P(s, a)$ are only initial guesses. MCTS runs multiple lookahead simulations (e.g. 50 to 800) to verify which move actually holds up under tactical counter-play using the **PUCT** selection formula:
  $$\text{PUCT Score}(s, a) = Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$$

#### 📌 Small Example: Catching a Tactical Blunder
Suppose the network initially assigns a high prior $P = 0.50$ to a flashy candidate move `Qxf7+`, and a moderate prior $P = 0.25$ to a solid positional move `Nf3`:
1. **Simulation 1**: The search explores `Qxf7+` because of its high prior $P$. At the child node, the opponent plays `Kxf7` (the queen is captured for nothing!). The Value Head returns $v_{\text{child}} = +0.95$ for the opponent, which backpropagates as $Q = -0.95$ for the active player.
2. **Simulation 2**: The $Q$-value of `Qxf7+` has plummeted to $-0.95$. The PUCT score for `Qxf7+` drops drastically.
3. **Simulations 3 to 100**: The search now redirects almost all remaining simulations to `Nf3`, where lines remain safe and winning ($Q = +0.40$).
4. **Final Visit Counts**:
   ```text
   N('Nf3')   = 84 visits (84% visit share) -> CHOSEN BEST MOVE!
   N('Qxf7+') =  2 visits (refuted and abandoned)
   N('d4')    = 14 visits
   ```
The engine plays `Nf3`, completely avoiding the queen blunder.

---

### Step 4: Autonomous Self-Play Episode Generation
* **File Reference**: [`chess_rl/selfplay.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/selfplay.py)
* **How it Works**: The neural network plays games against itself from start to finish without human supervision.
  - **Exploration Noise**: At the root node, Dirichlet noise ($\alpha = 0.3, \epsilon = 0.25$) is mixed into priors:
    $$P'(s, a) = 0.75 \cdot P(s, a) + 0.25 \cdot \text{Dir}(\alpha=0.3)$$
    This ensures the model explores novel opening variations rather than repeating the exact same game.
  - **Temperature Control**: For the first 16 plies (`temp_moves=16`), moves are sampled proportionally to visits $\pi(a) \propto N(a)^{1/T}$ ($T = 1.0$) for opening variety; thereafter, moves are chosen greedily from the maximum-visit actions.
  - **Terminal Valuation**: When the game terminates (checkmate, stalemate, 50-move rule), the final result $Z \in \{+1.0 \text{ (White win)}, -1.0 \text{ (Black win)}, 0.0 \text{ (Draw)}\}$ is recorded.

#### 📌 Small Example
A self-play game finishes in 36 moves with a win for White ($Z = +1$):
```text
Ply  0 (White to move): State s_0, Search Visits π_0, Terminal Value z_0 = +1.0 (White won)
Ply  1 (Black to move): State s_1, Search Visits π_1, Terminal Value z_1 = -1.0 (Black lost)
Ply  2 (White to move): State s_2, Search Visits π_2, Terminal Value z_2 = +1.0
...
Each tuple (s_t, mask_t, π_t, z_t) is saved into the Experience Replay Buffer.
```

---

### Step 5: Dual-Loss Gradient Descent Optimization
* **File Reference**: [`chess_rl/trainer.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/trainer.py) & [`chess_rl/model.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py#L128-L161)
* **How it Works**: The network parameters $\theta$ are trained using minibatches sampled from the replay buffer. The loss function combines policy agreement and value accuracy:
  $$L(\theta) = \underbrace{-\sum_a \pi_t(a) \log p_\theta(s_t, a)}_{\text{Policy Cross-Entropy Loss}} + \underbrace{\left(z_t - v_\theta(s_t)\right)^2}_{\text{Value MSE Loss}} + c \|\theta\|^2$$

#### 📌 Small Example with Real Numbers
Suppose for a training position:
- **Target MCTS visit distribution**: $\pi = [\text{'e4'}: 0.75, \text{'d4'}: 0.25]$
- **Raw network output prior**: $p = [\text{'e4'}: 0.50, \text{'d4'}: 0.50]$
  $$\text{Policy Loss} = -[0.75 \cdot \ln(0.50) + 0.25 \cdot \ln(0.50)] = - \ln(0.50) \approx 0.693$$
- **Actual game outcome**: $z = +1.0$ (win)
- **Network value prediction**: $v = +0.20$
  $$\text{Value Loss} = (1.0 - 0.20)^2 = 0.80^2 = 0.640$$
- **Combined Step Loss**: $0.693 + 0.640 = 1.333$

The Adam optimizer computes gradients $\nabla_\theta L$ and updates all convolution and dense layer weights via backpropagation, pushing $p(\text{'e4'})$ closer to $0.75$ and $v$ closer to $+1.0$.

---

### Step 6: Checkpoints, Evaluation & Dashboard Selection
* **File Reference**: [`chess_rl/checkpoint_scanner.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/checkpoint_scanner.py) & [`app.py`](file:///home/suraj-kumar/Desktop/Chess_RL/app.py)
* **How it Works**:
  1. **Checkpointing**: Every iteration weights are serialized to `checkpoints/model_iter_{N}.pt`.
  2. **Automated Discovery**: [`ModelDirectoryScanner`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/checkpoint_scanner.py) scans and sorts all model checkpoints (`model_iter_{N}.pt` and `latest.pt`).
  3. **Interactive Selection**: In the Streamlit dashboard, users can choose any model from the sidebar dropdown. The dashboard immediately loads the weights into [`ChessResNet`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/model.py), updating all live tactical board vectors, policy heatmaps, MCTS candidate rankings, and game-wide confidence trajectories.
  4. **Tournament Benchmarking**: Checkpoints can be pit against **Leela Chess Zero (Lc0)** across standard opening suites to track true Elo growth over training iterations.

---

## 📁 Repository Structure

All engine components, neural network models, MCTS search algorithms, and training loops have been completely consolidated into the **self-contained Jupyter Notebook** for interactive exploration and GPU execution:

| File / Folder | Description |
| :--- | :--- |
| [`train.py`](file:///home/suraj-kumar/Desktop/Chess_RL/train.py) | **Top-Level Training CLI**: Convenient root runner delegating to [`chess_rl/trainer.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/trainer.py) (`python train.py` or `python -m chess_rl.trainer`). |
| [`chess_rl/trainer.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/trainer.py) | **Training Loop & CLI**: High-throughput GPU self-play training loop with CLI hyperparameter flags and automatic checkpoint resumption. |
| [`TRAINING_GUIDE.md`](file:///home/suraj-kumar/Desktop/Chess_RL/TRAINING_GUIDE.md) | **Model Training Guide**: Comprehensive manual detailing self-play training, presets, background runs, and hyperparameter tuning. |
| [`app.py`](file:///home/suraj-kumar/Desktop/Chess_RL/app.py) | **Streamlit Visualization Dashboard**: Interactive analytical dashboard visualizing MCTS search, policy priors, confidence curves, and checkpoint analytics. |
| [`chess_rl/`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/) | **Modular Engine & RL Package**: Pure-Python engine, 18-plane canonical encoder, PyTorch ResNet, MCTS, self-play, evaluator, and Lc0 benchmark suite. |
| [`Chess_RL.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_RL.ipynb) | **Master Interactive Notebook**: Self-contained notebook with all engine components, GPU training, and interactive play. |
| [`checkpoints/`](file:///home/suraj-kumar/Desktop/Chess_RL/checkpoints/) | Directory where trained neural network weights (`model_iter_*.pt` or `*.npz`) are automatically saved. |
| [`.venv/`](file:///home/suraj-kumar/Desktop/Chess_RL/.venv/) | Virtual environment configured with `torch==2.11.0+cu128` (CUDA 12.8 Blackwell `sm_120`), `streamlit`, and Jupyter. |

---

## ⚙️ Virtual Environment & GPU Setup

### 1. Create and Activate the Virtual Environment

```bash
# In the project directory:
python3 -m venv .venv

# Activate the virtual environment:
source .venv/bin/activate
```

### 2. Install PyTorch with CUDA for GPU Acceleration

For NVIDIA RTX GPUs (such as RTX 5050 / RTX 50-series Blackwell with CUDA 12.8+):

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy ipykernel notebook jupyterlab
```

### 3. Verify GPU Acceleration

Verify that PyTorch recognizes your NVIDIA GPU:

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 4. Register the Jupyter Kernel

Register the virtual environment as an interactive kernel in Jupyter:

```bash
python -m ipykernel install --user --name=chess_rl --display-name "Python (Chess RL)"
```

---

## 🚀 Running the Project

### Option A: Interactive Streamlit Dashboard (Full RL Visualization)

Launch the modern browser dashboard visualizing all 6 pillars of AlphaZero RL:

```bash
source .venv/bin/activate
streamlit run app.py
```

Then navigate to `http://localhost:8501` to explore:
- **18-Plane Canonical Tensor Inspector**: Interactive heatmap of spatial board states and perspective flipping.
- **Dual-Head ResNet Viewer**: Policy prior probabilities $P(s, a)$ and value evaluations $v(s)$ with move arrows.
- **MCTS & PUCT Search Decomposition**: Live simulation with breakdown of $Q(s, a) + U(s, a)$ and visit distributions.
- **Self-Play Scrubber**: Step-by-step trace through AlphaZero autonomous games.
- **Training Loss & Benchmark Dashboard**: Live GPU training loop with convergence charts and bot win rates.
- **Play vs AI**: Interactive human vs. AlphaZero browser match.

### Option B: Interactive Jupyter Notebook


1. **In VS Code / Antigravity IDE**:
   - Open [`Chess_RL.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_RL.ipynb).
   - In the top-right kernel selector, choose **Python (.venv - Chess RL)** (or enter path: `.venv/bin/python`).
   - Run the cells sequentially:
     - **Cell 1**: Hardware check & GPU auto-detection.
     - **Cell 2**: Chess rules engine.
     - **Cell 3**: 18-plane canonical encoding & action masking.
     - **Cell 4**: Neural network initialization (`ChessResNet` on GPU).
     - **Cell 5**: MCTS search with tactical mate-in-one verification.
     - **Cell 6**: Self-play game generation & batch tensor preparation.
     - **Cell 7**: Baseline bot definitions & benchmark matches.
     - **Cell 8**: Interactive AlphaZero training loop with live progress tracking.
     - **Cell 9**: Interactive Human vs. AI chess board.

2. **Via Jupyter Browser Interface**:
   ```bash
   jupyter notebook Chess_RL.ipynb
   ```

### Option C: Command-Line Model Training (GPU-Accelerated)

Run autonomous self-play reinforcement learning directly from your terminal:

```bash
# Continue training for 5 iterations from latest checkpoint (GPU)
python -m chess_rl.trainer --iters 5 --games-per-iter 4 --sims 25

# Or start training a fresh model from scratch:
python -m chess_rl.trainer --no-resume --checkpoint-dir checkpoints_fresh/ --iters 10
```

> 📖 For complete training presets, background execution, hyperparameter tuning, and ablation studies, refer to the [**Model Training Guide (`TRAINING_GUIDE.md`)**](file:///home/suraj-kumar/Desktop/Chess_RL/TRAINING_GUIDE.md).

---

## 🧪 Built-in Verification & Tactical Puzzles

All verification tests are embedded directly within the notebook cells:
- **Move Generation & FEN Test (Cell 2)**: Verifies 20 opening moves and rules legality.
- **Roundtrip & Symmetry Test (Cell 3)**: Checks $18 \times 8 \times 8$ tensor dimensions and color-flip symmetry.
- **Tactical MCTS Puzzle (Cell 5)**: Solves the classic back-rank mate-in-one (`a1a8#`) and verifies blunder avoidance (`g8h8`).
- **Baseline Evaluation (Cell 7)**: Pits the greedy material bot against the random bot.

---

## 🧠 Algorithmic Details

### 1. Canonical State Encoding (18 Planes of $8 \times 8$)
Every board state is normalized from the perspective of the side whose turn it is to move:
- If Black is to move, the board is flipped vertically (`sq ^ 56`) and colors are swapped.
- **Planes 0–5**: Current player's pieces ($P, N, B, R, Q, K$).
- **Planes 6–11**: Opponent's pieces ($p, n, b, r, q, k$).
- **Planes 12–13**: Current player's castling rights (kingside, queenside).
- **Planes 14–15**: Opponent's castling rights (kingside, queenside).
- **Plane 16**: En passant target square indicator.
- **Plane 17**: 50-move clock counter ($\min(\text{halfmove}, 100) / 100$).

### 2. Move Policy Encoding (4,168 Actions)
- **Indices 0 to 4,095**: Moves encoded as $\text{from\_sq} \times 64 + \text{to\_sq}$. Queen promotions and all standard non-promotions use this space.
- **Indices 4,096 to 4,167**: Under-promotions encoded as $4096 + (\text{piece} \times 3 + \text{direction}) \times 8 + \text{from\_col}$, where piece is Knight/Bishop/Rook, and direction is capture-left / straight / capture-right.
- Illegal moves are masked out via $-\infty$ in logits prior to softmax, ensuring the network outputs **zero probability** for illegal moves.

### 3. PUCT Tree Search Formula
During each simulation step in MCTS, the child move maximizing PUCT is selected:
$$a^* = \arg\max_a \left[ Q(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \right]$$
- $Q(s, a) = W(s, a) / N(s, a)$ is the average reward for action $a$.
- $P(s, a)$ is the prior probability predicted by the neural network.
- $N(s, a)$ is the visit count.
- At the root node during self-play, Dirichlet noise is injected into the priors:
  $$P(s, a) \leftarrow (1 - \epsilon) P(s, a) + \epsilon \cdot \eta_a, \quad \eta \sim \text{Dir}(\alpha = 0.3)$$

### 4. Perspective Inversion Backup
Because chess is a zero-sum two-player game, when backpropagating the evaluated leaf value $v \in [-1, 1]$ up the tree:
$$v_{\text{parent}} = -v_{\text{child}}$$
This naturally alternates advantages between White and Black plies without needing separate minimax tables.

---

## 🎮 Playing Against Your AI

You can challenge your trained AI directly in the Jupyter Notebook or via Python:

```python
from chess_rl import Board, TorchPolicyValueNet, DEVICE, net_player

# Load trained PyTorch model weights
net = TorchPolicyValueNet(channels=64, num_blocks=4, device=DEVICE)
net.load("checkpoints/latest.pt")

# Challenge the bot via Cell 9 in Chess_RL.ipynb
```

Moves are entered in standard UCI notation (e.g. `e2e4`, `g1f3`, `e7e8q`). Type `quit` to exit at any time.

---

## 🌐 Streamlit Visual RL Dashboard & Checkpoint Analytics

Launch the full interactive visualization suite in your browser:

```bash
# Activate virtual environment
source .venv/bin/activate

# Launch Streamlit app on port 8501
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 🏆 Multi-Checkpoint Lc0 Benchmark & Elo Trajectory System

Benchmark AlphaZero model iterations across training progression against **Leela Chess Zero (Lc0)** baseline networks over standard opening suites.

### 1. Multi-Checkpoint Discovery (`ModelDirectoryScanner`)
- Automatically discovers and sorts all model checkpoints (`.pt`, `.pth`, `.npz`, `.onnx`) by iteration/step number.
- Extracts checkpoint metadata (iteration index, parameter count, file size, timestamp).

### 2. Leela Chess Zero UCI Integration (`Lc0Evaluator`)
- Asynchronous UCI protocol wrapper communicating with `lc0` engine binary.
- Supports loading specified weights files (e.g. `T1-256x10.pb`, `T40`, or `.onnx`).
- Parses Lc0 outputs: Win/Draw/Loss (WDL) probabilities, centipawn evaluations, and MCTS candidate tree visit statistics.

### 3. Automated Benchmark Runner (`MultiCheckpointEvaluator`)
- Evaluates checkpoints in balanced tournament matches using standard balanced 8-ply opening books (alternating White/Black colors to eliminate first-move advantage bias).
- Calculates:
  - **Estimated Elo Rating** with 95% Confidence Intervals (logistic Bradley-Terry model).
  - **Win / Draw / Loss percentages** (overall and White vs. Black performance).
  - **MCTS Search Efficiency** (nodes expanded per move, search throughput).
  - **Policy Prior Agreement Rate** (measuring how closely AlphaZero intuition aligns with Lc0 top moves).
- Exports results to structured schema `iteration_analysis_results.json`.

```bash
# Run automated multi-checkpoint evaluation against Lc0 baseline
python -m chess_rl.benchmark_runner --checkpoints-dir checkpoints/ --games-per-opening 2 --sims 30 --output iteration_analysis_results.json
```

---

## ⚡ Hardware & GPU Acceleration Notes

- **GPU Acceleration**: When PyTorch with CUDA is installed, tensor batch evaluations and gradient backpropagation are executed directly on the GPU, yielding a **10x to 50x throughput speedup** over CPU-only loops.
- **VRAM Footprint**: The default ResNet architecture uses under **1.5 GB of VRAM**, fitting comfortably on 4GB, 6GB, and 8GB laptop and desktop GPUs (such as NVIDIA RTX 5050).
- **CPU / Heuristic Fallback**: When no CUDA GPU is detected, PyTorch executes automatically on CPU. In the Streamlit dashboard ([`app.py`](file:///home/suraj-kumar/Desktop/Chess_RL/app.py)), users can also toggle the synthetic heuristic engine mode without loading model weights.
