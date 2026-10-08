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

All engine components, neural network models, MCTS search algorithms, and training loops have been completely consolidated into the **self-contained Jupyter Notebook** for interactive exploration and GPU execution:

| File / Folder | Description |
| :--- | :--- |
| [`app.py`](file:///home/suraj-kumar/Desktop/Chess_RL/app.py) | **Streamlit Visualization Dashboard**: 7 interactive tabs visualizing the entire RL pipeline + Gemini vs AlphaZero arena. |
| [`chess_rl/`](file:///home/suraj-kumar/Desktop/Chess_RL/chess_rl/) | **Modular Engine & RL Package**: Pure-Python engine, 18-plane canonical encoder, PyTorch ResNet, MCTS, self-play, evaluator, and Gemini LLM player. |
| [`ui_components/`](file:///home/suraj-kumar/Desktop/Chess_RL/ui_components/) | **Dashboard UI Components**: Zero-dependency vector SVG board, tensor heatmaps, PUCT tables, and Gemini arena mind cards. |
| [`Chess_AlphaZero_GPU.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_AlphaZero_GPU.ipynb) | **Master Interactive Notebook**: Self-contained notebook with all engine components, GPU training, and interactive play. |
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
   - Open [`Chess_AlphaZero_GPU.ipynb`](file:///home/suraj-kumar/Desktop/Chess_RL/Chess_AlphaZero_GPU.ipynb).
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
   jupyter notebook Chess_AlphaZero_GPU.ipynb
   ```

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

## 🌐 Streamlit Visual RL Dashboard & Gemini Arena

Launch the full interactive visualization suite in your browser:

```bash
# Activate virtual environment
source .venv/bin/activate

# Launch Streamlit app on port 8501
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

### The 7 Core RL Pillars Visualized
1. **♟️ Board & 18-Plane Canonical State**: Interactive piece selector and side-by-side 18-plane feature intensity maps ($1,152$ features).
2. **🧠 Neural Network (Dual-Head ResNet)**: Visualizes policy priors $P(s, a)$ and value scalar $v(s)$ directly evaluated on the GPU.
3. **🌲 Monte Carlo Tree Search (PUCT)**: Full tree breakdown showing how prior $P(s,a)$, exploration bonus $U(s,a)$, and action value $Q(s,a)$ balance action selection.
4. **🔄 Self-Play & Replay Buffer**: Step-by-step match scrubber and buffer inspector.
5. **📈 Training Loop & Convergence**: Multi-metric loss curves (Policy, Value, Total Loss) and evaluation bot win rate bars.
6. **⚔️ Play vs AlphaZero AI**: Direct browser-based match against the trained GPU model.
7. **🤖 Gemini vs AlphaZero Arena**: Pit Google's Gemini Large Language Model against AlphaZero!

---

## 🤖 Google Gemini vs. AlphaZero Arena

Benchmark your trained AlphaZero GPU model against Google Gemini LLM:

### 1. Dual Play Modes
- **⚔️ Live Exhibition Match**: Watch moves unfold turn-by-turn with side-by-side agent telemetry:
  - **Gemini Mind**: Explains tactical reasoning, strategic plans, and move decisions.
  - **AlphaZero Mind**: Displays neural evaluation $v(s)$ and top MCTS visit actions with probabilities.
- **🏆 Automated Benchmark Tournament**: Run an automated series of matches (2, 4, 6, 8, or 10 games) alternating colors (50% White, 50% Black). Computes:
  - Head-to-head score (AlphaZero Wins / Draws / Gemini Wins)
  - Competitive score percentage: `(Wins + 0.5 * Draws) / Total`
  - Performance split as White vs as Black
  - Detailed game log table with opening sequences and ending adjudication reasons.

### 2. Gemini API Credentials
- Provide your API key in the Streamlit sidebar under **Google Gemini Settings** or export:
  ```bash
  export GEMINI_API_KEY="AIzaSy..."
  ```
- **Instant Play / No Key Required**: If no API key is provided, the arena automatically activates a built-in **Grandmaster Heuristic Engine** with tactical center-control and material evaluation so you can test instantly without waiting for an API key.

---

## ⚡ Hardware & GPU Acceleration Notes

- **GPU Acceleration**: When PyTorch with CUDA is installed, tensor batch evaluations and gradient backpropagation are executed directly on the GPU, yielding a **10x to 50x throughput speedup** over CPU-only loops.
- **VRAM Footprint**: The default ResNet architecture uses under **1.5 GB of VRAM**, fitting comfortably on 4GB, 6GB, and 8GB laptop and desktop GPUs (such as NVIDIA RTX 5050).
- **Zero-Dependency Fallback**: If running on a server without GPU or without PyTorch, the pure NumPy implementation executes automatically without configuration changes.
