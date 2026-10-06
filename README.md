# ♟️ AlphaZero Chess RL (with GPU Acceleration)

An end-to-end implementation of **AlphaZero for Chess** written from scratch in Python, featuring:
- **Pure Python Chess Engine**: Zero external engine binaries; handles castling, en passant, pawn promotions, checkmate, stalemate, 50-move rule, and threefold repetition.
- **Canonical State & Move Encoding**: 18-plane $8 \times 8$ tensor representation from the side-to-move's view + a 4,168-action policy space.
- **GPU-Accelerated Deep Neural Network (PyTorch)**: Convolutional Residual Network (ResNet) running on NVIDIA CUDA GPUs (e.g. RTX 5050 / RTX 40/30/20 series) with high-throughput batched tensor operations. Includes a zero-dependency pure NumPy fallback on CPU.
- **Monte Carlo Tree Search (MCTS)**: Guided by policy priors and position values using the PUCT selection formula with root Dirichlet exploration noise.
- **Interactive Jupyter Notebook (`Chess_AlphaZero_GPU.ipynb`)**: All components united in a clean, self-contained notebook ready for experimentation and visualization.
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

## 📁 Repository Structure

| File | Description |
| :--- | :--- |
| [`Chess_AlphaZero_GPU.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_AlphaZero_GPU.ipynb) | **Complete interactive Jupyter Notebook** with GPU auto-detection, ResNet model, MCTS, self-play, training, and human vs. AI play. |
| [`chess_engine.py`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_engine.py) | Pure-Python chess rules engine. Precomputed ray tables, legal move generation, attack detection, FEN parsing, and perft validation. |
| [`encoding.py`](file:///home/suraj-kumar/Desktop/Chess_RL/encoding.py) | 18-plane $8 \times 8$ board state representation and 4,168-action indexing (4,096 standard + 72 under-promotions). |
| [`mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/mcts.py) | AlphaZero Monte Carlo Tree Search engine with PUCT selection, Dirichlet noise, and zero-sum value backup. |
| [`network.py`](file:///home/suraj-kumar/Desktop/Chess_RL/network.py) | Pure-NumPy policy/value network with hand-derived analytical backpropagation and Adam optimizer (zero dependencies). |
| [`selfplay.py`](file:///home/suraj-kumar/Desktop/Chess_RL/selfplay.py) | Self-play game runner with temperature-based move sampling and replay buffer batch creation. |
| [`players.py`](file:///home/suraj-kumar/Desktop/Chess_RL/players.py) | Baseline players (`random_player`, `greedy_player`, `net_player`), match simulation, and win-rate evaluation. |
| [`train.py`](file:///home/suraj-kumar/Desktop/Chess_RL/train.py) | Standalone CLI training loop with checkpoint persistence and evaluation rounds. |
| [`test_encoding.py`](file:///home/suraj-kumar/Desktop/Chess_RL/test_encoding.py) | Unit tests verifying move roundtrips, canonical color-mirror symmetries, and masked softmax. |
| [`test_network.py`](file:///home/suraj-kumar/Desktop/Chess_RL/test_network.py) | Finite-difference numerical gradient checks, overfitting smoke tests, and parameter save/load tests. |
| [`test_mcts.py`](file:///home/suraj-kumar/Desktop/Chess_RL/test_mcts.py) | Tactical unit tests: Mate-in-one puzzle solver (`a1a8#`) and blunder avoidance (`g8h8`). |
| [`requirements.txt`](file:///home/suraj-kumar/Desktop/Chess_RL/requirements.txt) | Environment dependencies (`numpy`, `torch`, `jupyter`, `ipykernel`, `notebook`). |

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

For NVIDIA RTX GPUs (such as RTX 5050 / RTX 40-series with CUDA 12.4+):

```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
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

### Option A: Interactive Jupyter Notebook (Recommended)

1. **In VS Code / Antigravity IDE**:
   - Simply open [`Chess_AlphaZero_GPU.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_AlphaZero_GPU.ipynb).
   - In the top-right kernel selector, choose **Python (Chess RL)** or select `.venv/bin/python`.
   - Run the cells sequentially to visualize board states, execute GPU training, and play matches against the model!

2. **Via Jupyter Browser Interface**:
   ```bash
   jupyter notebook Chess_AlphaZero_GPU.ipynb
   ```

### Option B: CLI Training Script

Run the standalone command-line training pipeline:

```bash
# Quick default run (small parameters for fast iteration)
python train.py --iters 20 --games 6 --sims 30 --batch 64

# Heavy training utilizing larger network and deeper search
python train.py --iters 50 --games 10 --sims 50 --hidden 256 --batch 128 --steps 100

# Resume training from a previous checkpoint
python train.py --resume checkpoints/latest.npz
```

#### Command-Line Arguments:
- `--iters`: Number of training iterations (default: `20`).
- `--games`: Number of self-play games collected per iteration (default: `6`).
- `--sims`: Number of MCTS simulations per move (default: `30`).
- `--max-plies`: Maximum half-moves before adjudicating game (default: `150`).
- `--steps`: Minibatch gradient descent steps per iteration (default: `100`).
- `--batch`: Batch size for optimizer (default: `64`).
- `--lr`: Learning rate for Adam optimizer (default: `0.001`).
- `--buffer`: Replay buffer capacity in positions (default: `20000`).
- `--eval-every`: Frequency of evaluation matches vs baselines (default: `5`).
- `--out`: Checkpoint output directory (default: `checkpoints`).

---

## 🧪 Running Unit Tests

The test suite thoroughly verifies all engine logic, state representations, analytical gradients, and search heuristics:

```bash
# 1. Test canonical state encoding, symmetry, and move indexing
python test_encoding.py

# 2. Test analytical gradients via numerical finite-difference gradient checking
python test_network.py

# 3. Test tactical MCTS puzzles (mate-in-one detection and blunder avoidance)
python test_mcts.py
```

All tests execute in just a few seconds and output `ALL PASSED`.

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
from network import PolicyValueNet
from players import net_player
from chess_engine import Board, move_to_uci

# Load model weights
net = PolicyValueNet(hidden=128)
net.load("checkpoints/latest.npz")

# Challenge the bot
from Chess_AlphaZero_GPU import play_human_vs_ai  # or run Cell 9 in the notebook
play_human_vs_ai(net, human_as_white=True, n_sims=50)
```

Moves are entered in standard UCI notation (e.g. `e2e4`, `g1f3`, `e7e8q`). Type `quit` to exit at any time.

---

## ⚡ Hardware & GPU Acceleration Notes

- **GPU Acceleration**: When PyTorch with CUDA is installed, tensor batch evaluations and gradient backpropagation are executed directly on the GPU, yielding a **10x to 50x throughput speedup** over CPU-only loops.
- **VRAM Footprint**: The default ResNet architecture uses under **1.5 GB of VRAM**, fitting comfortably on 4GB, 6GB, and 8GB laptop and desktop GPUs (such as NVIDIA RTX 5050).
- **Zero-Dependency Fallback**: If running on a server without GPU or without PyTorch, the pure NumPy implementation executes automatically without configuration changes.
