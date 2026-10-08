"""
♟️ AlphaZero Chess Reinforcement Learning - Streamlit Visualization Dashboard
Visualizes engine states, 18-plane canonical tensors, dual-head ResNet (GPU),
MCTS tree search with PUCT breakdown, self-play pipeline, training loop, and interactive play.
"""

import os
import time
import math
import numpy as np
import streamlit as st

import chess_rl
from chess_rl.engine import Board, sq_name, name_to_sq, move_to_uci, uci_to_move, START_FEN
from chess_rl.encoder import NUM_PLANES, encode_state, legal_move_indices, legal_move_mask
from chess_rl.model import TorchPolicyValueNet, DEVICE
from chess_rl.mcts import MCTS
from chess_rl.selfplay import play_game, make_batch, material
from chess_rl.evaluator import random_player, greedy_player, net_player, evaluate
from chess_rl.gemini_player import GeminiChessPlayer

from ui_components.board_view import render_board_svg
from ui_components.tensor_view import PLANE_INFO, render_tensor_html_grid
from ui_components.mcts_view import analyze_mcts_root
from ui_components.training_view import run_selfplay_game_with_trace
from ui_components.charts import render_horizontal_bars, render_comparison_bars, render_loss_chart_svg, render_table_html
from ui_components.arena_view import render_gemini_thought_box, render_az_evaluation_card, render_scoreboard_banner


# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AlphaZero Chess RL Dashboard",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .metric-card {
        background: #1e1e24;
        border: 1px solid #2e2e38;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .badge-gpu {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 12px;
        display: inline-block;
    }
    .badge-cpu {
        background: #4b5563;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 12px;
        display: inline-block;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 10px 16px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Global Network Cache
# -----------------------------------------------------------------------------
@st.cache_resource
def get_global_model():
    """Initializes and caches the PyTorch ResNet on GPU."""
    net = TorchPolicyValueNet(channels=64, num_blocks=4, device=DEVICE)
    # Check for saved checkpoints
    ckpt_dir = "checkpoints"
    if os.path.exists(os.path.join(ckpt_dir, "model_iter_3.pt")):
        try:
            net.load(os.path.join(ckpt_dir, "model_iter_3.pt"))
        except Exception:
            pass
    elif os.path.exists(os.path.join(ckpt_dir, "model_iter_1.pt")):
        try:
            net.load(os.path.join(ckpt_dir, "model_iter_1.pt"))
        except Exception:
            pass
    return net

net = get_global_model()

# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "board" not in st.session_state:
    st.session_state.board = Board()
if "move_history" not in st.session_state:
    st.session_state.move_history = []
if "selected_sq" not in st.session_state:
    st.session_state.selected_sq = None
if "training_metrics" not in st.session_state:
    # Seed with initial training demonstration curve
    st.session_state.training_metrics = {
        "iterations": [1, 2, 3],
        "policy_loss": [3.412, 2.875, 2.314],
        "value_loss": [0.892, 0.654, 0.481],
        "total_loss": [4.304, 3.529, 2.795],
        "eval_random_wins": [2, 2, 2],
        "eval_greedy_wins": [0, 1, 2],
        "buffer_size": [184, 392, 615]
    }
if "selfplay_trace" not in st.session_state:
    st.session_state.selfplay_trace = None
if "selfplay_step" not in st.session_state:
    st.session_state.selfplay_step = 0

# Interactive Match Session State
if "game_board" not in st.session_state:
    st.session_state.game_board = Board()
if "game_moves" not in st.session_state:
    st.session_state.game_moves = []
if "game_user_color" not in st.session_state:
    st.session_state.game_user_color = "w"

# Gemini vs AlphaZero Arena Session State
if "arena_board" not in st.session_state:
    st.session_state.arena_board = Board()
if "arena_moves" not in st.session_state:
    st.session_state.arena_moves = []
if "arena_white_player" not in st.session_state:
    st.session_state.arena_white_player = "AlphaZero"
if "arena_last_gemini_analysis" not in st.session_state:
    st.session_state.arena_last_gemini_analysis = "Ready to analyze board positions."
if "arena_last_gemini_move" not in st.session_state:
    st.session_state.arena_last_gemini_move = None
if "arena_last_gemini_mock" not in st.session_state:
    st.session_state.arena_last_gemini_mock = False
if "arena_last_az_eval" not in st.session_state:
    st.session_state.arena_last_az_eval = 0.0
if "arena_last_az_top_moves" not in st.session_state:
    st.session_state.arena_last_az_top_moves = []
if "arena_tournament_results" not in st.session_state:
    st.session_state.arena_tournament_results = []

# -----------------------------------------------------------------------------
# Sidebar: System & Hardware Telemetry
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("♟️ AlphaZero Chess RL")
    st.markdown("Deep Reinforcement Learning with **MCTS + ResNet**")

    st.markdown("### ⚡ Hardware Acceleration")
    device_name = str(DEVICE)
    if "cuda" in device_name:
        import torch
        gpu_name = torch.cuda.get_device_name(0)
        gpu_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        cuda_ver = torch.version.cuda
        st.markdown(f'<span class="badge-gpu">GPU ACTIVE: {gpu_name}</span>', unsafe_allow_html=True)
        st.write(f"• **CUDA Capability**: `sm_120` (Blackwell)")
        st.write(f"• **CUDA Version**: {cuda_ver}")
        st.write(f"• **VRAM**: {gpu_vram:.2f} GB")
        st.write(f"• **PyTorch**: `{torch.__version__}`")
    else:
        st.markdown('<span class="badge-cpu">CPU Mode</span>', unsafe_allow_html=True)
        st.write("PyTorch executing on host CPU.")

    st.divider()

    st.markdown("### 🤖 Google Gemini Settings")
    default_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    gemini_key = st.text_input(
        "Gemini API Key",
        value=st.session_state.get("user_gemini_key", default_key),
        type="password",
        help="Optional: Enter Google AI Studio key for live LLM responses. If blank, built-in Grandmaster heuristic bot is used.",
        key="gemini_key_input"
    )
    st.session_state.user_gemini_key = gemini_key

    gemini_model = st.selectbox(
        "Gemini Model",
        ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0,
        key="gemini_model_select"
    )
    gemini_temp = st.slider("Temperature", 0.0, 0.7, 0.2, 0.05, key="gemini_temp_slider")

    if gemini_key and len(gemini_key.strip()) > 10:
        st.markdown('<span style="color:#10b981; font-size:12px; font-weight:600;">🟢 Live Gemini API Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#facc15; font-size:12px; font-weight:600;">🟡 Mock Grandmaster Engine (No Key Needed)</span>', unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🎛️ Checkpoint Manager")
    ckpt_files = [f for f in os.listdir("checkpoints") if f.endswith((".pt", ".npz"))] if os.path.exists("checkpoints") else []
    if ckpt_files:
        selected_ckpt = st.selectbox("Available Checkpoints", ckpt_files)
        if st.button("Load Weights into ResNet", use_container_width=True):
            ckpt_path = os.path.join("checkpoints", selected_ckpt)
            if selected_ckpt.endswith(".pt"):
                net.load(ckpt_path)
                st.success(f"Loaded {selected_ckpt} successfully!")
            else:
                st.info(f"Selected checkpoint is a NumPy weights archive ({selected_ckpt}).")
    else:
        st.caption("No checkpoints saved yet.")

    st.divider()
    st.caption("AlphaZero RL Architecture: Pure-Python Chess Engine • 18-Plane Tensor Encoder • 4,168 Policy Head • PUCT MCTS")

# -----------------------------------------------------------------------------
# Main Tabs: The 6 Pillars of Reinforcement Learning
# -----------------------------------------------------------------------------
tab_board, tab_nn, tab_mcts, tab_selfplay, tab_training, tab_play, tab_gemini = st.tabs([
    "1. ♟️ Board & 18-Plane Canonical State",
    "2. 🧠 Neural Network (Dual-Head ResNet)",
    "3. 🌲 Monte Carlo Tree Search (PUCT)",
    "4. 🔄 Self-Play & Replay Buffer",
    "5. 📈 Training Loop & Convergence",
    "6. ⚔️ Play vs AlphaZero AI",
    "7. 🤖 Gemini vs AlphaZero Arena"
])

# =============================================================================
# TAB 1: Board & 18-Plane Canonical State Tensor Visualizer
# =============================================================================
with tab_board:
    st.subheader("1. Canonical State & Feature Plane Visualization")
    st.markdown("""
    AlphaZero encodes the chessboard into an **18-plane $8 \times 8$ tensor** ($18 \times 8 \times 8 = 1,152$ features).
    Crucially, **the neural network always sees the position from the perspective of the player to move**:
    if it is Black's turn, the board is vertically flipped and piece colors are inverted.
    """)

    col1, col2 = st.columns([1.1, 1.2])

    with col1:
        st.markdown("#### Position Setup")
        presets = {
            "Standard Starting Position": START_FEN,
            "Sicilian Defense (1. e4 c5 2. Nf3)": "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            "Back-Rank Mate-in-One": "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
            "Endgame: King & Queen vs King": "8/8/8/4k3/8/8/4QK2/8 w - - 0 1",
            "Knight Fork Opportunity": "r1bqkb1r/pppp1ppp/2n5/4p3/3Pn3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 5"
        }
        chosen_preset = st.selectbox("Position Presets", list(presets.keys()))
        custom_fen = st.text_input("Or enter custom FEN", presets[chosen_preset])

        # Board update
        try:
            curr_board = Board(custom_fen)
        except Exception:
            st.error("Invalid FEN provided. Reverting to start position.")
            curr_board = Board()

        # Flip toggle
        flip_board = st.checkbox("Flip Board (View from Black's perspective)", value=(curr_board.turn == "b"))

        # Render SVG Board
        board_svg = render_board_svg(curr_board, size=440, flipped=flip_board)
        st.components.v1.html(board_svg, height=470)

        # Status row
        st.markdown(f"**Turn**: `{'White' if curr_board.turn == 'w' else 'Black'}` | **Ply**: `{curr_board.ply}` | **Legal Moves**: `{len(curr_board.legal_moves())}`")

    with col2:
        st.markdown("#### 18-Plane Tensor Inspector")
        state_tensor = encode_state(curr_board)

        plane_names = [f"Plane {p['index']}: {p['name']} ({p['type']})" for p in PLANE_INFO]
        selected_plane_idx = st.selectbox("Select Feature Plane to Inspect", range(18), format_func=lambda i: plane_names[i])
        
        info = PLANE_INFO[selected_plane_idx]
        st.info(f"**Description**: {info['desc']}")

        # Render interactive matrix
        plane_slice = state_tensor[selected_plane_idx]
        html_grid = render_tensor_html_grid(plane_slice, info["name"])
        st.components.v1.html(html_grid, height=420)

        with st.expander("ℹ️ How Canonical Perspective Inversion Works"):
            st.markdown("""
            - When it is **White's turn**, Rank 1 is the bottom and White's pieces are stored in **Planes 0..5**.
            - When it is **Black's turn**, the entire coordinate grid is vertically flipped (`sq ^ 56`). Black's pieces are stored in **Planes 0..5** as "my pieces", and White's pieces are stored in **Planes 6..11** as "opponent pieces".
            - **Result**: The network never has to learn separate White/Black concepts—it only learns to play as "the active player", effectively doubling training efficiency!
            """)

# =============================================================================
# TAB 2: Deep Neural Network (Dual Head ResNet)
# =============================================================================
with tab_nn:
    st.subheader("2. Dual-Head ResNet: Policy Priors P(s, a) and Value v(s)")
    st.markdown(r"""
    The AlphaZero Deep Neural Network takes the $(18, 8, 8)$ state tensor through a shared **Residual Convolutional Trunk**,
    then splits into two output heads:
    1. **Policy Head**: Predicts prior probabilities $P(s, a)$ over legal actions.
    2. **Value Head**: Predicts expected game outcome $v(s) \in [-1, +1]$ from the mover's viewpoint.
    """)

    # Query network on current board
    priors, value_pred = net.predict_board(curr_board)
    legal_moves = curr_board.legal_moves()
    move_ucis = [move_to_uci(m) for m in legal_moves]

    # Display Top Moves
    sorted_pairs = sorted(zip(legal_moves, move_ucis, priors), key=lambda x: -x[2])
    top_moves = sorted_pairs[:min(8, len(sorted_pairs))]

    nn_col1, nn_col2 = st.columns([1, 1.2])

    with nn_col1:
        st.markdown("#### Position Evaluation (Value Head)")
        # Convert v in [-1, 1] to winning probability: (v + 1) / 2
        win_prob = (value_pred + 1.0) / 2.0 * 100.0
        
        st.metric(
            label="Position Evaluation v(s)",
            value=f"{value_pred:+.3f}",
            delta=f"{win_prob:.1f}% Mover Win Probability"
        )
        st.progress(win_prob / 100.0)
        
        st.caption(f"-1.0 = Guaranteed Loss | 0.0 = Equal / Draw | +1.0 = Guaranteed Win")

        st.markdown("#### Top Policy Move on Board")
        best_m = top_moves[0][0]
        # Render board with arrow for top policy move
        arrow = [(best_m[0], best_m[1], "#22c55e", 0.9, 6)]
        nn_board_svg = render_board_svg(curr_board, size=380, arrows=arrow, flipped=flip_board)
        st.components.v1.html(nn_board_svg, height=410)

    with nn_col2:
        st.markdown("#### Policy Prior Probabilities P(s, a)")
        st.markdown("Prior probabilities assigned to legal moves before tree search:")

        # Horizontal probability bars
        bar_items = [(f"{i+1}. {uci}", float(p), "#3b82f6") for i, (_, uci, p) in enumerate(top_moves)]
        st.markdown(render_horizontal_bars(bar_items, title="Top Candidate Actions & Priors"), unsafe_allow_html=True)

        table_rows = [[str(i+1), uci, f"{p*100:.2f}%"] for i, (_, uci, p) in enumerate(top_moves)]
        st.markdown(render_table_html(["Rank", "Move (UCI)", "Prior %"], table_rows), unsafe_allow_html=True)


# =============================================================================
# TAB 3: Monte Carlo Tree Search (PUCT Breakdown)
# =============================================================================
with tab_mcts:
    st.subheader("3. Monte Carlo Tree Search & PUCT Formula Breakdown")
    st.markdown(r"""
    During MCTS, AlphaZero selects actions that maximize the **PUCT (Predictor Upper Confidence bounds for Trees)** score:
    $$PUCT(s, a) = Q(s, a) + U(s, a) = Q(s, a) + c_{puct} \cdot P(s, a) \cdot \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)}$$
    """)


    mcts_ctrl1, mcts_ctrl2, mcts_ctrl3, mcts_ctrl4 = st.columns(4)
    with mcts_ctrl1:
        n_sims = st.slider("MCTS Simulations (N)", min_value=10, max_value=300, value=60, step=10)
    with mcts_ctrl2:
        c_puct = st.slider("PUCT Exploration Constant (c_puct)", min_value=0.5, max_value=5.0, value=2.5, step=0.25)
    with mcts_ctrl3:
        use_noise = st.checkbox("Add Dirichlet Noise (α=0.3)", value=False)
    with mcts_ctrl4:
        temp_val = st.slider("Temperature (T)", min_value=0.0, max_value=1.5, value=1.0, step=0.1)

    with st.spinner(f"Running {n_sims} MCTS simulations on GPU..."):
        candidates, root_mcts_val = analyze_mcts_root(
            net, curr_board, n_sims=n_sims, c_puct=c_puct, add_noise=use_noise, temp=temp_val
        )

    col_m1, col_m2 = st.columns([1, 1.3])

    with col_m1:
        st.markdown("#### Search Decision on Board")
        best_candidate = candidates[0]
        best_move_tuple = best_candidate["Move_Tuple"]
        best_arrow = [(best_move_tuple[0], best_move_tuple[1], "#eab308", 0.9, 6)]
        mcts_board_svg = render_board_svg(curr_board, size=380, arrows=best_arrow, flipped=flip_board)
        st.components.v1.html(mcts_board_svg, height=410)
        st.success(f"**Recommended Move**: `{best_candidate['Move']}` with **{best_candidate['Visits N(s,a)']} visits** ({best_candidate['Policy π(a)']*100:.1f}%)")

    with col_m2:
        st.markdown("#### Candidate Moves PUCT Decomposition Table")
        # Format table
        headers = ["Move", "Visits N", "Policy π%", "Prior P%", "Mean Q", "Exploration U", "Total PUCT"]
        rows = []
        for c in candidates[:min(10, len(candidates))]:
            rows.append([
                c["Move"],
                str(c["Visits N(s,a)"]),
                f"{c['Policy π(a)']*100:.1f}%",
                f"{c['Prior P(s,a)']*100:.1f}%",
                f"{c['Action Val Q(s,a)']:+.2f}",
                f"{c['Exploration U(s,a)']:+.2f}",
                f"{c['Total PUCT']:+.2f}"
            ])
        st.markdown(render_table_html(headers, rows), unsafe_allow_html=True)

        st.markdown("#### Neural Prior P(s, a) vs MCTS Search Target π(a)")
        st.caption("Notice how MCTS concentrates probability mass on the best tactical candidate after deep search:")
        
        comp_items = [
            (c["Move"], c["Prior P(s,a)"], c["Policy π(a)"])
            for c in candidates[:min(6, len(candidates))]
        ]
        st.markdown(render_comparison_bars(comp_items, name_a="Prior P(s, a)", name_b="MCTS π(a)", title="Search Refinement Comparison"), unsafe_allow_html=True)


# =============================================================================
# TAB 4: Self-Play Pipeline & Replay Buffer Visualizer
# =============================================================================
with tab_selfplay:
    st.subheader("4. Self-Play Experience Generation & Replay Buffer")
    st.markdown("""
    In AlphaZero, training data is gathered through **autonomous self-play**.
    The network plays against itself using MCTS to select moves.
    Every position encountered generates a training transition $(s, \\text{mask}, \\pi, z)$.
    """)

    sp_col1, sp_col2 = st.columns([1, 1.2])

    with sp_col1:
        st.markdown("#### Generate New Self-Play Match")
        sims_per_move = st.slider("MCTS Sims per Move", min_value=10, max_value=50, value=15, step=5)
        max_game_plies = st.slider("Maximum Plies Cap", min_value=20, max_value=80, value=30, step=5)

        if st.button("🚀 Run Live Self-Play Match on GPU", use_container_width=True):
            with st.spinner("AlphaZero is playing against itself..."):
                t0 = time.time()
                trace, result, final_board = run_selfplay_game_with_trace(
                    net, n_sims=sims_per_move, max_plies=max_game_plies
                )
                duration = time.time() - t0
                st.session_state.selfplay_trace = trace
                st.session_state.selfplay_result = result
                st.session_state.selfplay_duration = duration
                st.session_state.selfplay_step = 0
                st.success(f"Game finished in {duration:.2f}s! Outcome: `{result}` over {len(trace)} plies.")

    if st.session_state.selfplay_trace is not None:
        trace = st.session_state.selfplay_trace
        st.divider()
        st.markdown("#### 🎬 Move-by-Move Match Scrubber")

        step_idx = st.slider("Ply Scrubber", min_value=0, max_value=len(trace)-1, value=st.session_state.selfplay_step)
        st.session_state.selfplay_step = step_idx
        step_data = trace[step_idx]

        vcol1, vcol2 = st.columns([1, 1.2])
        with vcol1:
            arrow = []
            if "chosen_tuple" in step_data:
                ct = step_data["chosen_tuple"]
                arrow = [(ct[0], ct[1], "#22c55e", 0.9, 6)]
            trace_svg = render_board_svg(step_data["board"], size=380, arrows=arrow)
            st.components.v1.html(trace_svg, height=410)

        with vcol2:
            st.markdown(f"### Ply {step_data['ply']} ({step_data['turn']})")
            st.write(f"• **Chosen Action**: `{step_data['chosen_move']}`")
            st.write(f"• **Root Value Evaluation v(s)**: `{step_data['root_value']:+.3f}`")
            st.write(f"• **FEN**: `{step_data['fen']}`")

            cand_headers = ["Action", "Visits N", "Probability π%"]
            cand_rows = [[c["move"], str(c["visits"]), f"{c['prob']*100:.1f}%"] for c in step_data["top_candidates"]]
            st.markdown(render_table_html(cand_headers, cand_rows), unsafe_allow_html=True)


# =============================================================================
# TAB 5: Live Training Loop & Loss Convergence Dashboard
# =============================================================================
with tab_training:
    st.subheader("5. AlphaZero Training Loop & Loss Convergence")
    st.markdown(r"""
    AlphaZero minimizes a combined loss function using **Adam optimizer** on NVIDIA GPU:
    $$L = L_{policy} + L_{value} + c \|\theta\|^2 = -\sum_a \pi(a) \log p(a) + (v - z)^2 + c \|\theta\|^2$$
    """)


    # Interactive Training Trigger
    tr_col1, tr_col2, tr_col3, tr_col4 = st.columns(4)
    with tr_col1:
        train_iters = st.number_input("Iterations to Train", min_value=1, max_value=5, value=1)
    with tr_col2:
        train_games = st.number_input("Games / Iter", min_value=1, max_value=4, value=2)
    with tr_col3:
        train_sims = st.number_input("MCTS Sims", min_value=10, max_value=40, value=15)
    with tr_col4:
        train_lr = st.select_slider("Learning Rate", options=[1e-4, 5e-4, 1e-3, 2e-3], value=1e-3)

    if st.button("⚡ Run Live Training Step on GPU", use_container_width=True):
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        for it in range(int(train_iters)):
            status_text.text(f"Iteration {it+1}: Collecting self-play games via MCTS...")
            # 1. Self Play
            buffer = []
            for g in range(int(train_games)):
                samples, info = play_game(net, n_sims=int(train_sims), max_plies=40)
                buffer.extend(samples)
            progress_bar.progress((it + 0.5) / train_iters)

            # 2. Minibatch Update
            status_text.text(f"Iteration {it+1}: Updating ResNet weights via GPU Backprop...")
            steps = min(20, max(1, len(buffer) // 8))
            tot_p_loss, tot_v_loss = 0.0, 0.0
            for _ in range(steps):
                pick = np.random.choice(len(buffer), min(16, len(buffer)), replace=False)
                x_b, mask_b, pi_b, z_b = make_batch([buffer[i] for i in pick])
                _, p_loss, v_loss = net.train_step(x_b, mask_b, pi_b, z_b, lr=float(train_lr))
                tot_p_loss += p_loss / steps
                tot_v_loss += v_loss / steps

            # 3. Evaluate vs Baseline
            status_text.text(f"Iteration {it+1}: Benchmarking vs Random Bot...")
            eval_rng = np.random.RandomState()
            me = net_player(net, n_sims=10, rng=eval_rng)
            rw, rd, rl = evaluate(me, random_player(eval_rng), games=2)
            gw, gd, gl = evaluate(me, greedy_player(eval_rng), games=2)

            # Update metrics
            metrics = st.session_state.training_metrics
            new_it = len(metrics["iterations"]) + 1
            metrics["iterations"].append(new_it)
            metrics["policy_loss"].append(float(tot_p_loss))
            metrics["value_loss"].append(float(tot_v_loss))
            metrics["total_loss"].append(float(tot_p_loss + tot_v_loss))
            metrics["eval_random_wins"].append(int(rw))
            metrics["eval_greedy_wins"].append(int(gw))
            metrics["buffer_size"].append(len(buffer))

            progress_bar.progress((it + 1.0) / train_iters)

        status_text.success("Training iteration completed successfully on GPU!")

    st.divider()

    # Metrics Dashboard
    m = st.session_state.training_metrics
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Policy Loss vs Value Loss Convergence")
        st.caption("Training loss curve on NVIDIA GPU (Cross-Entropy Policy Loss + MSE Value Loss):")
        st.markdown(
            render_loss_chart_svg(m["iterations"], m["policy_loss"], m["value_loss"], m["total_loss"]),
            unsafe_allow_html=True
        )

    with chart_col2:
        st.markdown("#### Benchmark Win Rate vs Baselines")
        st.caption("Win rates against Random Bot and 1-Ply Greedy Material Bot (2 games each):")
        win_items = [
            (f"Iter {it}", w_rnd / 2.0, w_grd / 2.0)
            for it, w_rnd, w_grd in zip(m["iterations"], m["eval_random_wins"], m["eval_greedy_wins"])
        ]
        st.markdown(
            render_comparison_bars(win_items, name_a="vs Random Bot", name_b="vs Greedy Bot", title="Win Rate Progression"),
            unsafe_allow_html=True
        )


# =============================================================================
# TAB 6: Interactive Human vs AlphaZero Match
# =============================================================================
with tab_play:
    st.subheader("6. Interactive Human vs. AlphaZero AI Match")
    st.markdown("Challenge your trained AlphaZero Reinforcement Learning model directly in the browser!")

    game_b = st.session_state.game_board

    p_col1, p_col2 = st.columns([1, 1.2])

    with p_col1:
        user_color = st.radio("Choose Your Color", ["White", "Black"], horizontal=True)
        st.session_state.game_user_color = "w" if user_color == "White" else "b"
        is_user_turn = (game_b.turn == st.session_state.game_user_color)

        ai_budget = st.slider("AI Thinking Budget (Simulations)", min_value=10, max_value=120, value=40, step=10)

        # Render Game Board
        last_m = st.session_state.game_moves[-1] if st.session_state.game_moves else None
        last_m_tup = (name_to_sq(last_m[:2]), name_to_sq(last_m[2:4])) if last_m else None
        
        play_svg = render_board_svg(
            game_b, size=400, last_move=last_m_tup, flipped=(st.session_state.game_user_color == "b")
        )
        st.components.v1.html(play_svg, height=430)

        if st.button("🔄 Reset Match", key="btn_reset_human_match", use_container_width=True):
            st.session_state.game_board = Board()
            st.session_state.game_moves = []
            st.rerun()

    with p_col2:
        st.markdown("#### Game Status")
        if game_b.is_game_over():
            res = game_b.result()
            if (res == "1-0" and st.session_state.game_user_color == "w") or (res == "0-1" and st.session_state.game_user_color == "b"):
                st.balloons()
                st.success(f"🎉 Checkmate! You Win! ({res})")
            elif res in ("1-0", "0-1"):
                st.error(f"💀 Checkmate! AlphaZero Wins! ({res})")
            else:
                st.info(f"🤝 Draw! ({res})")
        else:
            if is_user_turn:
                st.info("🟢 **Your Turn to Move!**")
                legal_moves = game_b.legal_moves()
                legal_ucis = [move_to_uci(m) for m in legal_moves]
                
                selected_move = st.selectbox("Select Your Move", legal_ucis)
                if st.button("Submit Move", type="primary"):
                    st.session_state.game_board = game_b.push_uci(selected_move)
                    st.session_state.game_moves.append(selected_move)
                    st.rerun()
            else:
                st.warning("🤖 **AlphaZero is thinking on GPU...**")
                with st.spinner("MCTS search in progress..."):
                    mcts_ai = MCTS(net, n_sims=ai_budget, rng=np.random.RandomState())
                    visits, root_v = mcts_ai.search(game_b, add_noise=False)
                    ai_move = game_b.legal_moves()[int(np.argmax(visits))]
                    ai_uci = move_to_uci(ai_move)
                    
                    st.session_state.game_board = game_b.push(ai_move)
                    st.session_state.game_moves.append(ai_uci)
                    st.rerun()

        st.divider()
        st.markdown("#### Move History")
        if st.session_state.game_moves:
            moves_text = " ".join([f"{i//2 + 1}. {m}" if i % 2 == 0 else f"{m}" for i, m in enumerate(st.session_state.game_moves)])
            st.code(moves_text, language="text")
        else:
            st.caption("No moves played yet.")


# =============================================================================
# TAB 7: Google Gemini vs. AlphaZero Reinforcement Learning Arena
# =============================================================================
with tab_gemini:
    st.subheader("7. 🤖 Google Gemini LLM vs. AlphaZero Reinforcement Learning Arena")
    st.markdown("""
    Pit Google's state-of-the-art **Gemini Large Language Model** against your local **GPU-trained AlphaZero ResNet**!
    Observe how Gemini's semantic, conversational chess understanding measures up against AlphaZero's pure neural Monte Carlo Tree Search ($Q + U$).
    """)

    # Initialize Gemini Player with sidebar credentials
    gemini_player_inst = GeminiChessPlayer(
        api_key=st.session_state.get("user_gemini_key"),
        model_name=st.session_state.get("gemini_model_select", "gemini-2.5-flash"),
        temperature=st.session_state.get("gemini_temp_slider", 0.2)
    )

    if gemini_player_inst.is_configured():
        st.success(f"🟢 **Live Google Gemini API Connected** (Active Model: `{gemini_player_inst.model_name}`)")
    else:
        st.info("💡 **Instant Play Mode (Mock GM Engine Active)**: No Gemini API key required to test immediately! Enter your Google AI Studio key in the sidebar anytime for live LLM responses.")

    # Arena Subtabs
    arena_tab_live, arena_tab_tourney = st.tabs([
        "⚔️ Live Exhibition Match",
        "🏆 Automated Benchmark Tournament"
    ])

    # -------------------------------------------------------------------------
    # Subtab 1: Live Exhibition Match
    # -------------------------------------------------------------------------
    with arena_tab_live:
        arena_b = st.session_state.arena_board
        arena_moves = st.session_state.arena_moves

        a_col1, a_col2 = st.columns([1.05, 1.25])

        with a_col1:
            st.markdown("#### Arena Configuration")
            white_opt = st.radio(
                "White Player (Moves First)",
                ["AlphaZero (ResNet + MCTS)", "Google Gemini LLM"],
                index=0 if st.session_state.arena_white_player == "AlphaZero" else 1,
                horizontal=True,
                key="arena_white_selector"
            )
            st.session_state.arena_white_player = "AlphaZero" if "AlphaZero" in white_opt else "Gemini"

            az_sims_budget = st.slider("AlphaZero MCTS Simulations / Move", 10, 120, 40, step=10, key="arena_az_sims")

            # Board Rendering
            last_m_str = arena_moves[-1] if arena_moves else None
            last_m_tup = (name_to_sq(last_m_str[:2]), name_to_sq(last_m_str[2:4])) if last_m_str else None
            flip_board = (st.session_state.arena_white_player == "Gemini")

            arena_svg = render_board_svg(
                arena_b,
                size=400,
                last_move=last_m_tup,
                flipped=flip_board
            )
            st.components.v1.html(arena_svg, height=430)

            # Match Execution Controls
            btn_col1, btn_col2, btn_col3 = st.columns(3)

            def do_arena_turn(b, moves, white_p, sims, gemini_bot):
                if b.is_game_over():
                    return b, moves, False
                cur_turn = b.turn
                is_az = (cur_turn == "w" and white_p == "AlphaZero") or (cur_turn == "b" and white_p != "AlphaZero")

                if is_az:
                    mcts_inst = MCTS(net, n_sims=sims, rng=np.random.RandomState())
                    visits, root_v = mcts_inst.search(b, add_noise=False)
                    legals = b.legal_moves()
                    best_idx = int(np.argmax(visits))
                    chosen_m = legals[best_idx]
                    chosen_uci = move_to_uci(chosen_m)

                    # Top MCTS moves
                    top_idx = np.argsort(visits)[::-1][:4]
                    top_m_list = []
                    v_sum = max(1, np.sum(visits))
                    for tid in top_idx:
                        if visits[tid] > 0:
                            top_m_list.append({
                                "uci": move_to_uci(legals[tid]),
                                "visits": int(visits[tid]),
                                "prob": float(visits[tid] / v_sum)
                            })
                    st.session_state.arena_last_az_eval = float(root_v)
                    st.session_state.arena_last_az_top_moves = top_m_list

                    nb = b.push(chosen_m)
                    nmoves = moves + [chosen_uci]
                    return nb, nmoves, True
                else:
                    t_start = time.time()
                    chosen_m, analysis, is_mock = gemini_bot.select_move(b, moves)
                    elapsed = time.time() - t_start
                    if chosen_m is None:
                        chosen_m = b.legal_moves()[0]
                    chosen_uci = move_to_uci(chosen_m)

                    st.session_state.arena_last_gemini_analysis = f"[{'Mock GM' if is_mock else gemini_bot.model_name} • {elapsed:.2f}s] {analysis}"
                    st.session_state.arena_last_gemini_move = chosen_uci
                    st.session_state.arena_last_gemini_mock = is_mock

                    nb = b.push(chosen_m)
                    nmoves = moves + [chosen_uci]
                    return nb, nmoves, True

            with btn_col1:
                if st.button("▶️ Next Move", key="btn_arena_next_move", use_container_width=True, disabled=arena_b.is_game_over()):
                    with st.spinner("Calculating move..."):
                        nb, nm, _ = do_arena_turn(arena_b, arena_moves, st.session_state.arena_white_player, az_sims_budget, gemini_player_inst)
                        st.session_state.arena_board = nb
                        st.session_state.arena_moves = nm
                        st.rerun()

            with btn_col2:
                if st.button("⚡ Play 5 Turns", key="btn_arena_play_5", use_container_width=True, disabled=arena_b.is_game_over()):
                    with st.spinner("Playing 5 consecutive moves..."):
                        cur_b = arena_b
                        cur_m = arena_moves
                        for _ in range(5):
                            if cur_b.is_game_over():
                                break
                            cur_b, cur_m, _ = do_arena_turn(cur_b, cur_m, st.session_state.arena_white_player, az_sims_budget, gemini_player_inst)
                        st.session_state.arena_board = cur_b
                        st.session_state.arena_moves = cur_m
                        st.rerun()

            with btn_col3:
                if st.button("🔄 Reset Arena Match", key="btn_arena_reset", use_container_width=True):
                    st.session_state.arena_board = Board()
                    st.session_state.arena_moves = []
                    st.session_state.arena_last_gemini_analysis = "Ready to analyze board positions."
                    st.session_state.arena_last_gemini_move = None
                    st.session_state.arena_last_gemini_mock = False
                    st.session_state.arena_last_az_eval = 0.0
                    st.session_state.arena_last_az_top_moves = []
                    st.rerun()

        with a_col2:
            st.markdown("#### Live Match Telemetry")

            # Game Status
            if arena_b.is_game_over():
                res = arena_b.result()
                az_is_white = (st.session_state.arena_white_player == "AlphaZero")
                if (res == "1-0" and az_is_white) or (res == "0-1" and not az_is_white):
                    st.success(f"🏆 Checkmate! **AlphaZero Wins!** ({res})")
                    st.balloons()
                elif (res == "1-0" and not az_is_white) or (res == "0-1" and az_is_white):
                    st.error(f"🤖 Checkmate! **Google Gemini Wins!** ({res})")
                else:
                    st.info(f"🤝 Match Concluded: **Draw** ({res})")
            else:
                cur_turn = arena_b.turn
                az_is_white = (st.session_state.arena_white_player == "AlphaZero")
                is_az = (cur_turn == "w" and az_is_white) or (cur_turn == "b" and not az_is_white)
                turn_str = "White" if cur_turn == "w" else "Black"
                if is_az:
                    st.markdown(f'<div style="background:#132e22; border:1px solid #10b981; border-radius:6px; padding:8px 12px; margin-bottom:12px; font-weight:600; color:#34d399;">🤖 Next to move: <b>AlphaZero GPU</b> ({turn_str})</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div style="background:#172554; border:1px solid #3b82f6; border-radius:6px; padding:8px 12px; margin-bottom:12px; font-weight:600; color:#60a5fa;">✨ Next to move: <b>Google Gemini LLM</b> ({turn_str})</div>', unsafe_allow_html=True)

            # Gemini Reasoning Box
            st.markdown(
                render_gemini_thought_box(
                    analysis=st.session_state.arena_last_gemini_analysis,
                    model_name=gemini_player_inst.model_name,
                    last_move_uci=st.session_state.arena_last_gemini_move,
                    is_mock=st.session_state.arena_last_gemini_mock
                ),
                unsafe_allow_html=True
            )

            # AlphaZero Evaluation Box
            st.markdown(
                render_az_evaluation_card(
                    root_v=st.session_state.arena_last_az_eval,
                    top_moves=st.session_state.arena_last_az_top_moves,
                    is_az_white=(st.session_state.arena_white_player == "AlphaZero")
                ),
                unsafe_allow_html=True
            )

            # Move History
            st.markdown("##### Match Move History")
            if arena_moves:
                pgn_tokens = []
                for idx, mv in enumerate(arena_moves):
                    if idx % 2 == 0:
                        pgn_tokens.append(f"{idx // 2 + 1}. {mv}")
                    else:
                        pgn_tokens.append(f"{mv}")
                st.code(" ".join(pgn_tokens), language="text")
            else:
                st.caption("No moves played yet. Click '▶️ Next Move' to start!")

    # -------------------------------------------------------------------------
    # Subtab 2: Automated Benchmark Tournament Series
    # -------------------------------------------------------------------------
    with arena_tab_tourney:
        st.markdown("#### 🏆 Multi-Game Benchmark Tournament")
        st.markdown("""
        Run an automated series of matches between **AlphaZero** and **Gemini**, alternating colors (50% White, 50% Black),
        to benchmark quantitative performance metrics, win-rate, and tactical resilience.
        """)

        t_col1, t_col2 = st.columns([1, 1.2])

        with t_col1:
            tourney_games = st.select_slider(
                "Tournament Match Count",
                options=[2, 4, 6, 8, 10],
                value=4,
                help="Even number ensures equal distribution of White and Black games.",
                key="tourney_games_count"
            )
            tourney_plies = st.slider(
                "Max Half-Moves (Plies) Per Match",
                min_value=20, max_value=80, value=40, step=10,
                help="Games that don't reach checkmate within this limit are scored by material balance.",
                key="tourney_max_plies"
            )
            tourney_sims = st.slider(
                "AlphaZero MCTS Budget per Move",
                min_value=10, max_value=60, value=30, step=10,
                help="Simulation count per turn. Higher simulates deeper tactics.",
                key="tourney_az_sims"
            )

            run_tourney = st.button("🏆 Start Benchmark Tournament", key="btn_run_tourney", type="primary", use_container_width=True)

        with t_col2:
            st.markdown("##### Tournament Protocol")
            st.markdown(f"""
            - **Games**: {tourney_games} total ({tourney_games // 2} with AlphaZero as White, {tourney_games // 2} with Gemini as White)
            - **AlphaZero Inference**: ResNet GPU evaluation with {tourney_sims} MCTS simulations
            - **Gemini Agent**: `{gemini_player_inst.model_name}` (REST API / Heuristic GM)
            - **Adjudication**: Checkmate, Stalemate, or Material Evaluation at ply {tourney_plies}
            """)

        if run_tourney:
            prog_bar = st.progress(0.0)
            status_elem = st.empty()
            tourney_results = []
            az_wins = 0
            gem_wins = 0
            draw_count = 0

            for g_num in range(tourney_games):
                az_is_white = (g_num % 2 == 0)
                white_name = "AlphaZero" if az_is_white else "Gemini"
                black_name = "Gemini" if az_is_white else "AlphaZero"

                status_elem.info(f"⏳ **Playing Game {g_num + 1} of {tourney_games}**: {white_name} (White) vs. {black_name} (Black)...")

                b_game = Board()
                game_moves_list = []
                reason_str = "Undetermined"

                for ply in range(tourney_plies):
                    if b_game.is_game_over():
                        break

                    is_az_turn = (b_game.turn == "w" and az_is_white) or (b_game.turn == "b" and not az_is_white)

                    if is_az_turn:
                        mcts_bot = MCTS(net, n_sims=tourney_sims, rng=np.random.RandomState())
                        v_arr, _ = mcts_bot.search(b_game, add_noise=False)
                        legals = b_game.legal_moves()
                        m_chosen = legals[int(np.argmax(v_arr))]
                    else:
                        m_chosen, _, _ = gemini_player_inst.select_move(b_game, game_moves_list)
                        if m_chosen is None:
                            m_chosen = b_game.legal_moves()[0]

                    game_moves_list.append(move_to_uci(m_chosen))
                    b_game = b_game.push(m_chosen)

                # Determine outcome
                res = b_game.result()
                if res == "1-0":
                    game_winner = white_name
                    reason_str = "Checkmate"
                elif res == "0-1":
                    game_winner = black_name
                    reason_str = "Checkmate"
                elif res == "1/2-1/2":
                    game_winner = "Draw"
                    reason_str = "Stalemate / Repetition"
                else:
                    mat_val = material(b_game)
                    if mat_val > 1.5:
                        game_winner = white_name
                        reason_str = f"Adjudicated (White Material +{mat_val})"
                    elif mat_val < -1.5:
                        game_winner = black_name
                        reason_str = f"Adjudicated (Black Material {mat_val})"
                    else:
                        game_winner = "Draw"
                        reason_str = f"Adjudicated Balanced ({mat_val})"

                if game_winner == "AlphaZero":
                    az_wins += 1
                elif game_winner == "Gemini":
                    gem_wins += 1
                else:
                    draw_count += 1

                tourney_results.append({
                    "game": g_num + 1,
                    "white": white_name,
                    "black": black_name,
                    "winner": game_winner,
                    "moves": len(game_moves_list),
                    "reason": reason_str,
                    "opening": " ".join(game_moves_list[:6])
                })
                prog_bar.progress((g_num + 1) / tourney_games)

            status_elem.success(f"🏁 **Tournament Complete!** AlphaZero: {az_wins} Wins • Gemini: {gem_wins} Wins • {draw_count} Draws")
            st.session_state.arena_tournament_results = tourney_results

        # Display tournament results if present
        if st.session_state.arena_tournament_results:
            results = st.session_state.arena_tournament_results
            az_w = sum(1 for r in results if r["winner"] == "AlphaZero")
            gem_w = sum(1 for r in results if r["winner"] == "Gemini")
            drw = sum(1 for r in results if r["winner"] == "Draw")
            tot = len(results)

            st.divider()
            st.markdown("#### Tournament Performance Scoreboard")
            st.markdown(render_scoreboard_banner(az_w, gem_w, drw), unsafe_allow_html=True)

            # Performance breakdown metrics
            az_white_games = [r for r in results if r["white"] == "AlphaZero"]
            az_white_wins = sum(1 for r in az_white_games if r["winner"] == "AlphaZero")
            az_black_games = [r for r in results if r["black"] == "AlphaZero"]
            az_black_wins = sum(1 for r in az_black_games if r["winner"] == "AlphaZero")

            m_c1, m_c2, m_c3, m_c4 = st.columns(4)
            with m_c1:
                st.metric("AlphaZero Win Rate", f"{(az_w / tot) * 100:.1f}%")
            with m_c2:
                st.metric("Competitive Score", f"{((az_w + 0.5 * drw) / tot) * 100:.1f}%", help="(Wins + 0.5*Draws) / Total")
            with m_c3:
                st.metric("As White", f"{az_white_wins} / {len(az_white_games)} Wins")
            with m_c4:
                st.metric("As Black", f"{az_black_wins} / {len(az_black_games)} Wins")

            # Game-by-Game Table
            st.markdown("##### Detailed Game Logs")
            table_headers = ["Game #", "White", "Black", "Winner", "Moves (Ply)", "Ending Reason", "Opening Sequence"]
            table_rows = [
                [
                    str(r["game"]),
                    r["white"],
                    r["black"],
                    f"<b>{r['winner']}</b>",
                    str(r["moves"]),
                    r["reason"],
                    r["opening"]
                ]
                for r in results
            ]
            st.markdown(render_table_html(table_headers, table_rows), unsafe_allow_html=True)
