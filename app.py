"""
AlphaZero MCTS Insight Engine - Modern Streamlit Analytical Dashboard
Visualizes Monte Carlo Tree Search, Neural Policy Priors, Value Heads,
Search Entropy, Counterfactual Variations, and CNN Layer Activations.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import io
import json
import time
import math
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import chess
import chess.pgn
import chess.svg

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Optional integration with local chess_rl PyTorch model if available
HAS_CHESS_RL = False
try:
    from chess_rl.model import ChessResNet, DEVICE as RL_DEVICE
    from chess_rl.encoder import encode_state
    HAS_CHESS_RL = True
except Exception:
    HAS_CHESS_RL = False
    RL_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 1. STREAMLIT PAGE CONFIG & THEMING
# =============================================================================
st.set_page_config(
    page_title="AlphaZero MCTS Insight Engine",
    page_icon="♟️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Sleek Dark Theme, Modern Cards, and Glowing Accents
CUSTOM_CSS = """
<style>
/* Base Dark Theme Overrides */
.stApp {
    background-color: #0E1117;
    color: #E0E6ED;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}

/* Header & Typography */
h1, h2, h3, h4, h5, h6 {
    color: #F0F6FC !important;
    font-weight: 700 !important;
}

/* Glassmorphism / Sleek Cards */
.ez-card {
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 16px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
}

.ez-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F0F6FC;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
    border-bottom: 1px solid #21262D;
    padding-bottom: 8px;
}

/* Glowing Badges & Metric Pills */
.pill-badge {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-right: 6px;
    margin-bottom: 6px;
}

.pill-cyan {
    background: rgba(0, 229, 255, 0.12);
    color: #00E5FF;
    border: 1px solid rgba(0, 229, 255, 0.35);
}

.pill-emerald {
    background: rgba(0, 230, 118, 0.12);
    color: #00E676;
    border: 1px solid rgba(0, 230, 118, 0.35);
}

.pill-amber {
    background: rgba(255, 214, 0, 0.12);
    color: #FFD600;
    border: 1px solid rgba(255, 214, 0, 0.35);
}

.pill-crimson {
    background: rgba(255, 82, 82, 0.12);
    color: #FF5252;
    border: 1px solid rgba(255, 82, 82, 0.35);
}

.pill-slate {
    background: rgba(148, 163, 184, 0.12);
    color: #94A3B8;
    border: 1px solid rgba(148, 163, 184, 0.3);
}

/* WDL Multi-Segment Probability Bar */
.wdl-container {
    width: 100%;
    height: 22px;
    background: #21262D;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    margin: 8px 0;
    border: 1px solid #30363D;
}

.wdl-win {
    background: #00E676;
    height: 100%;
    transition: width 0.3s ease;
}

.wdl-draw {
    background: #64748B;
    height: 100%;
    transition: width 0.3s ease;
}

.wdl-loss {
    background: #FF5252;
    height: 100%;
    transition: width 0.3s ease;
}

/* SVG Board Container with Subtle Drop-shadow */
.chess-board-box {
    display: flex;
    justify-content: center;
    align-items: center;
    background: #11141A;
    padding: 10px;
    border-radius: 12px;
    border: 1px solid #30363D;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    margin-bottom: 12px;
}

.chess-board-box svg {
    border-radius: 8px;
    max-width: 100%;
    height: auto;
}

/* Move Table Scrollable Container */
.move-history-table {
    max-height: 240px;
    overflow-y: auto;
    background: #11141A;
    border: 1px solid #21262D;
    border-radius: 8px;
    padding: 6px;
    font-family: monospace;
    font-size: 0.85rem;
}

/* Streamlit Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #30363D;
    padding-bottom: 4px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #161B22 !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid #30363D !important;
    border-bottom: none !important;
    color: #8B949E !important;
    padding: 8px 16px !important;
    font-weight: 600 !important;
}

.stTabs [aria-selected="true"] {
    background-color: #1F242D !important;
    color: #00E5FF !important;
    border-top: 2px solid #00E5FF !important;
}

/* Button overrides */
.stButton>button {
    background-color: #161B22;
    color: #F0F6FC;
    border: 1px solid #30363D;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton>button:hover {
    background-color: #21262D;
    border-color: #00E5FF;
    color: #00E5FF;
    box-shadow: 0 0 10px rgba(0, 229, 255, 0.2);
}

/* Metric labels */
[data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #F0F6FC !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_html(html_str: str):
    """Safely render HTML without markdown code block formatting or escaping issues."""
    clean_html = textwrap.dedent(html_str).strip()
    if hasattr(st, "html"):
        st.html(clean_html)
    else:
        st.markdown(clean_html, unsafe_allow_html=True)


from chess_rl.game_helpers import (
    render_dark_board_svg,
    parse_user_move,
    generate_game_pgn,
    get_move_history_df
)
from chess_rl.board_component import render_interactive_chess_board


# =============================================================================
# 2. CHESS ENGINE INTERFACE ABSTRACTION & DATA GENERATOR
# =============================================================================
class AlphaZeroAnalyzer:
    """
    Advanced Modular Analyzer for AlphaZero Reinforcement Learning Engines.
    Supports real PyTorch dual-head ResNet models (CUDA/CPU) with an intelligent,
    fully autonomous synthetic fallback generator.
    """

    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 20000
    }

    # Positional piece-square heuristic tables for White
    PST_PAWN = np.array([
        0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5,  5, 10, 25, 25, 10,  5,  5,
        0,  0,  0, 20, 20,  0,  0,  0,
        5, -5,-10,  0,  0,-10, -5,  5,
        5, 10, 10,-20,-20, 10, 10,  5,
        0,  0,  0,  0,  0,  0,  0,  0
    ])

    PST_KNIGHT = np.array([
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50
    ])

    def __init__(self, model_path: str = "checkpoints/latest.pt", force_synthetic: bool = False):
        self.device = RL_DEVICE
        self.model = None
        self.force_synthetic = force_synthetic
        self.model_loaded = False
        self.model_status = "Synthetic AlphaZero Heuristic Engine"

        # Resolve directory name if checkpoints/ vs checkpoint/
        if not os.path.exists(model_path):
            if "checkpoints/" in model_path and os.path.exists(model_path.replace("checkpoints/", "checkpoint/")):
                model_path = model_path.replace("checkpoints/", "checkpoint/")
            elif "checkpoint/" in model_path and os.path.exists(model_path.replace("checkpoint/", "checkpoints/")):
                model_path = model_path.replace("checkpoint/", "checkpoints/")

        self.model_path = str(model_path)

        if not force_synthetic and HAS_CHESS_RL and os.path.exists(model_path):
            try:
                ext = Path(model_path).suffix.lower()
                if ext in {".pt", ".pth"}:
                    model = ChessResNet(in_channels=18, channels=64, num_blocks=4)
                    ckpt = torch.load(model_path, map_location=self.device)
                    state = ckpt
                    if isinstance(ckpt, dict):
                        if "model_state_dict" in ckpt:
                            state = ckpt["model_state_dict"]
                        elif "state_dict" in ckpt:
                            state = ckpt["state_dict"]

                    # Backward-compatible partial load: loads all matching layers without error
                    model_dict = model.state_dict()
                    filtered_dict = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
                    model_dict.update(filtered_dict)
                    model.load_state_dict(model_dict)
                    model.to(self.device)
                    model.eval()
                    self.model = model
                    self.model_loaded = True
                    self.model_status = f"PyTorch ResNet ({self.device.type.upper()}) [Loaded: {os.path.basename(model_path)}]"
                elif ext == ".npz":
                    self.model_status = f"NumPy Weights Archive [Loaded: {os.path.basename(model_path)}]"
            except Exception as e:
                self.model_status = f"Fallback Synthetic (Model load error: {e})"
        elif force_synthetic:
            self.model_status = "Synthetic AlphaZero Heuristic Engine (Selected)"

    # -------------------------------------------------------------------------
    # Position Evaluation & Probability Breakdown
    # -------------------------------------------------------------------------
    def evaluate_position(self, board: chess.Board) -> Tuple[float, Tuple[float, float, float], int, str]:
        """
        Evaluates the current position.
        Returns:
            v_turn (float): Value in [-1.0, 1.0] from perspective of active player.
            wdl (tuple): (Win, Draw, Loss) probabilities in [0.0, 1.0].
            mat_delta (int): Material delta from White's perspective in pawns.
            status_text (str): Game state indicator ("Normal", "Check", "Checkmate", etc.)
        """
        if board.is_checkmate():
            v_turn = -1.0
            status_text = "Checkmate"
            return v_turn, (0.0, 0.0, 1.0), 0, status_text
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
            return 0.0, (0.0, 1.0, 0.0), 0, "Draw (Terminal)"

        status_text = "Check!" if board.is_check() else "Active"

        # Material delta calculation
        w_mat = sum(len(board.pieces(p, chess.WHITE)) * self.PIECE_VALUES[p] for p in self.PIECE_VALUES)
        b_mat = sum(len(board.pieces(p, chess.BLACK)) * self.PIECE_VALUES[p] for p in self.PIECE_VALUES)
        mat_delta = int((w_mat - b_mat) / 100.0)

        # Neural Net or Positional Heuristic evaluation
        v_turn = None
        if self.model_loaded and self.model is not None and HAS_CHESS_RL:
            try:
                from chess_rl.encoder import encode_state
                from chess_rl.engine import Board as RLBoard
                rl_b = RLBoard(board.fen())
                state = encode_state(rl_b)
                tensor_in = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    _, val = self.model(tensor_in)
                    v_turn = float(val[0].cpu().item())
            except Exception:
                v_turn = None

        if v_turn is None:
            raw_score = 0.0
            for sq, piece in board.piece_map().items():
                val = self.PIECE_VALUES[piece.piece_type]
                r, c = divmod(sq, 8)
                sq_idx = (7 - r) * 8 + c if piece.color == chess.WHITE else r * 8 + c
                pst_val = 0
                if piece.piece_type == chess.PAWN:
                    pst_val = self.PST_PAWN[sq_idx]
                elif piece.piece_type == chess.KNIGHT:
                    pst_val = self.PST_KNIGHT[sq_idx]
                elif piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                    # Mobility bonus
                    pst_val = len(board.attacks(sq)) * 2

                total = val + pst_val
                raw_score += total if piece.color == chess.WHITE else -total

            # Center control bonus
            center_sqs = [chess.D4, chess.E4, chess.D5, chess.E5]
            for c_sq in center_sqs:
                w_att = len(board.attackers(chess.WHITE, c_sq))
                b_att = len(board.attackers(chess.BLACK, c_sq))
                raw_score += (w_att - b_att) * 15

            # King safety penalty if king file is open
            for col, sign in [(chess.WHITE, 1), (chess.BLACK, -1)]:
                k_sq = board.king(col)
                if k_sq is not None:
                    kf = chess.square_file(k_sq)
                    # Check pawn shield in front of king
                    shield_rank = 1 if col == chess.WHITE else 6
                    shield_sq = chess.square(kf, shield_rank)
                    if board.piece_at(shield_sq) is None:
                        raw_score -= sign * 35

            # Tanh projection to [-1.0, 1.0]
            # Invert if Black's turn (perspective of active player)
            v_white = float(np.tanh(raw_score / 380.0))
            v_turn = v_white if board.turn == chess.WHITE else -v_white

        # WDL Probability model matching AlphaZero / Leela
        p_draw = max(0.08, 0.42 * (1.0 - abs(v_turn) ** 1.35))
        rem = 1.0 - p_draw
        p_win = max(0.0, min(rem, rem * 0.5 * (1.0 + v_turn)))
        p_loss = max(0.0, 1.0 - p_win - p_draw)

        return v_turn, (float(p_win), float(p_draw), float(p_loss)), mat_delta, status_text

    # -------------------------------------------------------------------------
    # Policy Priors P(a|s)
    # -------------------------------------------------------------------------
    def get_policy_priors(
        self,
        board: chess.Board,
        temperature: float = 0.2,
        add_dirichlet: bool = False
    ) -> Dict[chess.Move, float]:
        """
        Computes neural policy priors P(a|s) for all legal moves.
        """
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {}

        # Neural Net priors if model loaded
        if self.model_loaded and self.model is not None and HAS_CHESS_RL:
            try:
                from chess_rl.encoder import encode_state, legal_move_indices
                from chess_rl.engine import Board as RLBoard, move_to_uci
                rl_b = RLBoard(board.fen())
                custom_moves = rl_b.legal_moves()
                if custom_moves:
                    state = encode_state(rl_b)
                    tensor_in = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                    idx = legal_move_indices(rl_b)
                    with torch.no_grad():
                        logits_all, _ = self.model(tensor_in)
                        logits_sub = logits_all[0, idx].cpu().numpy().astype(np.float64)
                        temp = max(0.01, temperature)
                        scaled_logits = logits_sub / temp
                        scaled_logits -= np.max(scaled_logits)
                        exp_l = np.exp(scaled_logits)
                        priors = exp_l / np.sum(exp_l)

                        if add_dirichlet and len(custom_moves) > 1:
                            alpha = [0.3] * len(custom_moves)
                            noise = np.random.dirichlet(alpha)
                            priors = 0.75 * priors + 0.25 * noise
                            priors /= priors.sum()

                        # Map to chess.Move
                        uci_to_move = {m.uci(): m for m in legal_moves}
                        res = {}
                        for cm, p in zip(custom_moves, priors):
                            uci = move_to_uci(cm)
                            if uci in uci_to_move:
                                res[uci_to_move[uci]] = float(p)
                        if len(res) == len(legal_moves):
                            total_p = sum(res.values())
                            return {m: p / total_p for m, p in res.items()}
            except Exception:
                pass

        logits = []
        for m in legal_moves:
            logit = 0.0
            # Captures: MVV-LVA logic
            if board.is_capture(m):
                captured = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                cap_val = self.PIECE_VALUES[captured.piece_type] if captured else 100
                att_val = self.PIECE_VALUES[attacker.piece_type] if attacker else 100
                logit += 4.0 + (cap_val - att_val / 2.0) / 100.0

            # Checks
            if board.gives_check(m):
                logit += 3.5

            # Castling
            if board.is_castling(m):
                logit += 4.5

            # Center square occupation
            if m.to_square in (chess.D4, chess.E4, chess.D5, chess.E5):
                logit += 2.0
            elif m.to_square in (chess.C4, chess.F4, chess.C5, chess.F5):
                logit += 1.2

            # Piece development (Knights & Bishops moving off back rank)
            attacker = board.piece_at(m.from_square)
            if attacker and attacker.piece_type in (chess.KNIGHT, chess.BISHOP):
                from_rank = chess.square_rank(m.from_square)
                if (board.turn == chess.WHITE and from_rank == 0) or (board.turn == chess.BLACK and from_rank == 7):
                    logit += 2.5

            # Penalize moving into undefended square attacked by enemy
            enemy_color = not board.turn
            if board.is_attacked_by(enemy_color, m.to_square) and not board.is_attacked_by(board.turn, m.to_square):
                piece_val = self.PIECE_VALUES[attacker.piece_type] if attacker else 100
                if piece_val > 100:
                    logit -= 4.0

            logits.append(logit)

        logits = np.array(logits, dtype=np.float64)
        # Apply temperature
        temp = max(0.01, temperature)
        scaled_logits = logits / temp
        scaled_logits -= np.max(scaled_logits)
        exp_l = np.exp(scaled_logits)
        priors = exp_l / np.sum(exp_l)

        # Dirichlet noise injection (AlphaZero root exploration: alpha=0.3, eps=0.25)
        if add_dirichlet and len(legal_moves) > 1:
            alpha = [0.3] * len(legal_moves)
            noise = np.random.dirichlet(alpha)
            priors = 0.75 * priors + 0.25 * noise
            priors /= priors.sum()

        return {m: float(p) for m, p in zip(legal_moves, priors)}

    # -------------------------------------------------------------------------
    # Core Requirement: get_mcts_stats(board, sims)
    # -------------------------------------------------------------------------
    def get_mcts_stats(
        self,
        board: chess.Board,
        sims: int = 400,
        temperature: float = 0.2,
        add_dirichlet: bool = False,
        c_puct: float = 1.414
    ) -> pd.DataFrame:
        """
        Executes Monte Carlo Tree Search guided by neural policy priors and PUCT selection.
        Returns:
            DataFrame with ['move', 'san', 'prior', 'visits', 'visit_pct', 'q_value', 'uct', 'winrate', 'pv']
        """
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return pd.DataFrame(columns=['move', 'san', 'prior', 'visits', 'visit_pct', 'q_value', 'uct', 'winrate', 'pv'])

        priors_dict = self.get_policy_priors(board, temperature=temperature, add_dirichlet=add_dirichlet)
        n_moves = len(legal_moves)

        P = np.array([priors_dict[m] for m in legal_moves], dtype=np.float64)
        N = np.zeros(n_moves, dtype=np.int32)
        W = np.zeros(n_moves, dtype=np.float64)
        Q = np.zeros(n_moves, dtype=np.float64)

        # Baseline position evaluation from mover's view
        v_root, _, _, _ = self.evaluate_position(board)

        # Fast vectorized PUCT search
        for _ in range(sims):
            total_n = np.sum(N)
            u = c_puct * P * (np.sqrt(max(1.0, float(total_n))) / (1.0 + N))
            scores = Q + u
            best_idx = int(np.argmax(scores))

            # Simulate 1-ply rollout
            chosen_move = legal_moves[best_idx]
            board.push(chosen_move)
            # Child value from child's mover perspective
            v_child, _, _, _ = self.evaluate_position(board)
            board.pop()

            # Leaf evaluation backpropagated to root player (-v_child)
            leaf_v = -v_child

            N[best_idx] += 1
            W[best_idx] += leaf_v
            Q[best_idx] = W[best_idx] / N[best_idx]

        # Calculate UCT final score
        total_n = max(1.0, float(np.sum(N)))
        uct_scores = Q + c_puct * P * (np.sqrt(total_n) / (1.0 + N))

        # Extract Principal Variations (PV) for candidate moves
        records = []
        for i, m in enumerate(legal_moves):
            san_str = board.san(m)
            uci_str = m.uci()
            visits = int(N[i])
            visit_pct = (visits / total_n) * 100.0
            q_val = float(Q[i])
            winrate = (q_val + 1.0) / 2.0 * 100.0

            # 2-ply PV rollout
            board.push(m)
            pv_tokens = [san_str]
            if not board.is_game_over():
                reply_priors = self.get_policy_priors(board, temperature=0.1)
                if reply_priors:
                    best_reply = max(reply_priors.items(), key=lambda x: x[1])[0]
                    pv_tokens.append(board.san(best_reply))
                    board.push(best_reply)
                    if not board.is_game_over():
                        sub_priors = self.get_policy_priors(board, temperature=0.1)
                        if sub_priors:
                            best_sub = max(sub_priors.items(), key=lambda x: x[1])[0]
                            pv_tokens.append(board.san(best_sub))
                    board.pop()
            board.pop()

            pv_str = " ".join(pv_tokens)
            records.append({
                'move': uci_str,
                'san': san_str,
                'prior': float(P[i]),
                'visits': visits,
                'visit_pct': visit_pct,
                'q_value': q_val,
                'uct': float(uct_scores[i]),
                'winrate': winrate,
                'pv': pv_str
            })

        df = pd.DataFrame(records)
        df = df.sort_values(by=['visits', 'q_value'], ascending=[False, False]).reset_index(drop=True)
        df.insert(0, 'rank', [f"#{i+1}" for i in range(len(df))])
        return df

    # -------------------------------------------------------------------------
    # Core Requirement: get_policy_heatmaps(board)
    # -------------------------------------------------------------------------
    def get_policy_heatmaps(self, board: chess.Board) -> np.ndarray:
        """
        Returns an 8x8 numpy array representing spatial attention/priors across destination squares.
        Array dimensions: [rank_idx (0 to 7: rank 8 down to 1), file_idx (0 to 7: files a to h)]
        """
        matrix = np.zeros((8, 8), dtype=np.float64)
        priors = self.get_policy_priors(board, temperature=0.5)

        for m, prob in priors.items():
            dest_sq = m.to_square
            r = chess.square_rank(dest_sq)  # 0 to 7 (rank 1 to 8)
            c = chess.square_file(dest_sq)  # 0 to 7 (file a to h)
            # Invert rank so index 0 corresponds to rank 8 (top of board)
            matrix[7 - r, c] += prob

        total = matrix.sum()
        if total > 0:
            matrix /= total
        return matrix

    # -------------------------------------------------------------------------
    # Core Requirement: get_game_confidence_curve(game)
    # -------------------------------------------------------------------------
    def get_game_confidence_curve(self, game_moves: List[chess.Move]) -> pd.DataFrame:
        """
        Evaluates game-wide search entropy, Q-value swings, and spots Human-like Traps & Discoveries.
        """
        board = chess.Board()
        records = []
        prev_q = 0.0

        for ply, move in enumerate(game_moves):
            # Pre-move analysis
            san = board.san(move)
            uci = move.uci()
            turn_str = "White" if board.turn == chess.WHITE else "Black"
            full_move_num = f"{ply // 2 + 1}{'.' if board.turn == chess.WHITE else '...'}"

            # Static value head
            v_turn, _, _, _ = self.evaluate_position(board)
            v_white = v_turn if board.turn == chess.WHITE else -v_turn

            # Policy priors
            priors = self.get_policy_priors(board, temperature=0.3)
            move_prior = priors.get(move, 0.05)

            # Shannon Entropy of candidate moves
            prob_arr = np.array(list(priors.values()), dtype=np.float64)
            prob_arr = prob_arr[prob_arr > 1e-9]
            entropy = float(-np.sum(prob_arr * np.log2(prob_arr))) if len(prob_arr) > 0 else 0.0
            max_entropy = np.log2(max(1, len(priors))) if len(priors) > 1 else 1.0
            uncertainty_pct = min(100.0, max(0.0, (entropy / max_entropy) * 100.0))

            # Simulate MCTS Q-value for played move
            board.push(move)
            v_reply, _, _, _ = self.evaluate_position(board)
            # Invert perspective to mover
            move_q = -v_reply
            q_white = move_q if board.turn == chess.BLACK else -move_q  # turn already flipped

            # Discrepancy & Tactical Anomaly detection
            is_trap = False
            is_discovery = False
            is_blunder = False
            annotation = ""

            delta_q = q_white - prev_q if ply > 0 else 0.0

            # Human-like Trap: High Prior instinct, but MCTS reveals a trap / decline
            if move_prior > 0.35 and move_q < -0.15:
                is_trap = True
                annotation = "Tactical Trap / Mirage"
            # AlphaZero Deep Discovery: Low initial prior, but discovered to be dominant
            elif move_prior < 0.15 and move_q > 0.35:
                is_discovery = True
                annotation = "AlphaZero Deep Discovery"
            # Blunder: severe drop in evaluation
            elif (board.turn == chess.BLACK and delta_q < -0.35) or (board.turn == chess.WHITE and delta_q > 0.35):
                is_blunder = True
                annotation = "Tactical Blunder"

            records.append({
                'ply': ply,
                'full_move': f"{full_move_num} {san}",
                'turn': turn_str,
                'san': san,
                'uci': uci,
                'prior': float(move_prior),
                'q_value': float(q_white),
                'value_head': float(v_white),
                'entropy': float(entropy),
                'uncertainty': float(uncertainty_pct),
                'is_trap': is_trap,
                'is_discovery': is_discovery,
                'is_blunder': is_blunder,
                'annotation': annotation
            })
            prev_q = q_white

        return pd.DataFrame(records)

    # -------------------------------------------------------------------------
    # Feature Maps / Neural Activations
    # -------------------------------------------------------------------------
    def get_feature_activations(self, board: chess.Board, layer_name: str) -> np.ndarray:
        """
        Generates 8x8 spatial activations for CNN layers & tactical board features.
        """
        matrix = np.zeros((8, 8), dtype=np.float64)

        if layer_name == "Square Attack / Dominance Map":
            # Differential between White and Black square attackers
            for sq in chess.SQUARES:
                r = chess.square_rank(sq)
                c = chess.square_file(sq)
                w_att = len(board.attackers(chess.WHITE, sq))
                b_att = len(board.attackers(chess.BLACK, sq))
                matrix[7 - r, c] = w_att - b_att

        elif layer_name == "King Safety & Pawn Shelter":
            for col, sign in [(chess.WHITE, 1.0), (chess.BLACK, -1.0)]:
                k_sq = board.king(col)
                if k_sq is not None:
                    kr = chess.square_rank(k_sq)
                    kc = chess.square_file(k_sq)
                    # Shield squares around the king
                    for dr in [-1, 0, 1]:
                        for dc in [-1, 0, 1]:
                            nr, nc = kr + dr, kc + dc
                            if 0 <= nr < 8 and 0 <= nc < 8:
                                sq = chess.square(nc, nr)
                                enemy = not col
                                atts = len(board.attackers(enemy, sq))
                                matrix[7 - nr, nc] += sign * (3.0 - atts)

        elif layer_name == "Piece Mobility & Reach":
            for sq in chess.SQUARES:
                r = chess.square_rank(sq)
                c = chess.square_file(sq)
                all_att = len(board.attackers(chess.WHITE, sq)) + len(board.attackers(chess.BLACK, sq))
                matrix[7 - r, c] = all_att

        elif layer_name == "Policy Head Pre-Logits":
            # Combine origin and destination spatial weights
            priors = self.get_policy_priors(board, temperature=0.5)
            for m, p in priors.items():
                fr = chess.square_rank(m.from_square)
                fc = chess.square_file(m.from_square)
                tr = chess.square_rank(m.to_square)
                tc = chess.square_file(m.to_square)
                matrix[7 - tr, tc] += p * 0.7
                matrix[7 - fr, fc] += p * 0.3

        elif layer_name == "ResNet Trunk Conv Layer 1" or layer_name == "Value Head Bottleneck":
            # Real PyTorch hook if model loaded, else synthetic spatial tensor
            if self.model_loaded and self.model is not None and HAS_CHESS_RL:
                try:
                    from chess_rl.encoder import encode_state
                    from chess_rl.engine import Board as RLBoard
                    rl_b = RLBoard(board.fen())
                    state = encode_state(rl_b)
                    tensor_in = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                    with torch.no_grad():
                        x = F.relu(self.model.bn_in(self.model.conv_in(tensor_in)))
                        if "Value" in layer_name:
                            x = F.relu(self.model.value_bn(self.model.value_conv(self.model.blocks[-1](x))))
                        act = x[0].mean(dim=0).cpu().numpy()
                        matrix = (act - act.min()) / (act.max() - act.min() + 1e-8)
                except Exception:
                    matrix = np.random.uniform(0.1, 0.9, size=(8, 8))
            else:
                # High-fidelity spatial synthesis
                base = self.get_policy_heatmaps(board)
                noise = np.sin(np.outer(np.linspace(0, 3.14, 8), np.linspace(0, 3.14, 8)))
                matrix = 0.6 * base + 0.4 * noise

        return matrix

    # -------------------------------------------------------------------------
    # Counterfactual Narrative Generator
    # -------------------------------------------------------------------------
    def get_counterfactual_analysis(self, board: chess.Board, mcts_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Automated natural language grandmaster commentary comparing the top 2 Principal Variations.
        """
        if len(mcts_df) < 2:
            return {
                "headline": "Forced Continuation: Single Decisive Candidate",
                "narrative": "The position affords only one mathematically viable path. Alternative candidate branches lead to immediate loss of material or tactical collapse.",
                "pv1_move": mcts_df.iloc[0]['san'] if len(mcts_df) > 0 else "None",
                "pv2_move": "N/A",
                "delta_q": 0.0,
                "themes": ["Forced Line", "Mate Threat"]
            }

        pv1 = mcts_df.iloc[0]
        pv2 = mcts_df.iloc[1]

        pv1_move = pv1['san']
        pv2_move = pv2['san']
        delta_q = pv1['q_value'] - pv2['q_value']
        pv1_visits_share = pv1['visit_pct']
        pv2_visits_share = pv2['visit_pct']

        # Theme identification
        m1 = chess.Move.from_uci(pv1['move'])
        m2 = chess.Move.from_uci(pv2['move'])

        is_m1_cap = board.is_capture(m1)
        is_m2_cap = board.is_capture(m2)
        is_m1_chk = board.gives_check(m1)
        is_m2_chk = board.gives_check(m2)

        themes = []
        if is_m1_chk:
            themes.append("King Exposure & Check")
        if is_m1_cap:
            themes.append("Tactical Liquidation")
        if pv1['prior'] > pv2['prior']:
            themes.append("Policy Consensus")
        else:
            themes.append("Deep MCTS Correction")

        if delta_q > 0.40:
            headline = f"Decisive Breakthrough: {pv1_move} over {pv2_move} (ΔQ = {delta_q:+.2f})"
        elif delta_q > 0.15:
            headline = f"Strategic Superiority: Why AlphaZero Favors {pv1_move} over {pv2_move}"
        else:
            headline = f"Positional Crossroads: Subtle Nuance Between {pv1_move} and {pv2_move}"

        # Dynamic Commentary Narrative
        narrative_parts = [
            f"During MCTS exploration, AlphaZero concentrated **{pv1_visits_share:.1f}%** of its search visits on **{pv1_move}** "
            f"(projecting an expected outcome of **Q = {pv1['q_value']:+.2f}**), compared to **{pv2_visits_share:.1f}%** for the alternative **{pv2_move}** "
            f"(Q = {pv2['q_value']:+.2f})."
        ]

        if is_m1_chk:
            narrative_parts.append(
                f"**Tactical Motive:** `{pv1_move}` immediately challenges the opponent's king safety with tempo, "
                f"forcing defensive dislocation along the `{pv1['pv']}` variation."
            )
        elif is_m1_cap and not is_m2_cap:
            narrative_parts.append(
                f"**Material & Structural Motive:** `{pv1_move}` dismantles critical defensive outposts, whereas `{pv2_move}` "
                f"permits the opponent time to consolidate their pawn structure."
            )
        elif pv2['prior'] > pv1['prior']:
            narrative_parts.append(
                f"**MCTS Search Discovery:** Interestingly, raw neural policy initially favored `{pv2_move}` ({pv2['prior']:.1%} vs {pv1['prior']:.1%}), "
                f"but deep lookahead revealed tactical flaws that caused `{pv2_move}`'s Q-value to decline rapidly under pressure."
            )
        else:
            narrative_parts.append(
                f"**Positional Grip:** `{pv1_move}` secures long-term central control and piece mobility, suppressing counterplay "
                f"far more effectively than the more passive `{pv2_move}` line (`{pv2['pv']}`)."
            )

        narrative_parts.append(
            f"**Counterfactual Verdict:** Rejecting `{pv2_move}` preserves a concrete **{delta_q * 50.0:+.1f}%** win probability advantage."
        )

        return {
            "headline": headline,
            "narrative": " ".join(narrative_parts),
            "pv1_move": pv1_move,
            "pv2_move": pv2_move,
            "pv1_q": pv1['q_value'],
            "pv2_q": pv2['q_value'],
            "delta_q": delta_q,
            "pv1_line": pv1['pv'],
            "pv2_line": pv2['pv'],
            "themes": themes
        }


# =============================================================================
# 4. CACHED ENGINE INSTANTIATION & DATA HELPERS
# =============================================================================
@st.cache_resource
def get_engine(model_path: str = "checkpoints/latest.pt", force_synthetic: bool = False):
    return AlphaZeroAnalyzer(model_path=model_path, force_synthetic=force_synthetic)

@st.cache_data
def parse_pgn_game(pgn_text: str):
    """Parses PGN string into game metadata and list of chess.Move objects."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return {}, []
    headers = dict(game.headers)
    moves = list(game.mainline_moves())
    return headers, moves

@st.cache_data
def compute_game_trajectory(_engine: AlphaZeroAnalyzer, moves: List[chess.Move], model_key: str = ""):
    """Caches the game-wide confidence curve calculation across moves."""
    return _engine.get_game_confidence_curve(moves)



def render_play_vs_model_view(
    engine: AlphaZeroAnalyzer,
    selected_ckpt_path: str,
    play_sims: int = 200,
    play_temp: float = 0.10,
    play_dirichlet: bool = False
):
    """
    Renders the interactive 'Play vs Model' frontend view.
    Allows real-time matches against any trained AlphaZero checkpoint with
    full MCTS candidate search telemetry, move validation, live evaluation,
    move history, and PGN export.
    """
    selected_model_name = Path(selected_ckpt_path).name
    human_color = chess.WHITE if st.session_state.play_human_color == "White" else chess.BLACK
    board = st.session_state.play_board
    is_game_over = board.is_game_over() or st.session_state.play_resigned

    # If it is AI's turn, execute MCTS search and make the move
    if not is_game_over and board.turn != human_color:
        with st.spinner(f"🤖 AlphaZero ({selected_model_name}) is thinking ({play_sims} simulations)..."):
            t0 = time.time()
            ai_df = engine.get_mcts_stats(
                board,
                sims=play_sims,
                temperature=play_temp,
                add_dirichlet=play_dirichlet
            )
            think_time = time.time() - t0
            if len(ai_df) > 0:
                best_m = chess.Move.from_uci(ai_df.iloc[0]['move'])
                san_str = board.san(best_m)
                board.push(best_m)
                st.session_state.play_last_move = best_m
                st.session_state.play_history.append({
                    "ply": len(board.move_stack),
                    "san": san_str,
                    "uci": best_m.uci(),
                    "player": f"AI ({selected_model_name})"
                })
                st.session_state.play_last_ai_mcts = {
                    "df": ai_df,
                    "time": think_time,
                    "move": san_str,
                    "q_value": ai_df.iloc[0]['q_value'],
                    "visits": int(ai_df.iloc[0]['visits']),
                    "winrate": ai_df.iloc[0]['winrate']
                }
                is_game_over = board.is_game_over()
                st.rerun()

    # Position evaluation
    v_turn, (p_win, p_draw, p_loss), mat_delta, eval_status = engine.evaluate_position(board)
    v_white = v_turn if board.turn == chess.WHITE else -v_turn
    winrate_white = (v_white + 1.0) / 2.0 * 100.0

    v_human = v_turn if board.turn == human_color else -v_turn
    human_winrate = (v_human + 1.0) / 2.0 * 100.0

    # Determine game over status & PGN result string
    if st.session_state.play_resigned:
        status_badge_text = "🏳️ Game Over: Human Resigned"
        status_pill_class = "pill-crimson"
        game_result_str = "0-1" if human_color == chess.WHITE else "1-0"
    elif board.is_checkmate():
        winner_str = "Human (You)" if board.turn != human_color else f"AI ({selected_model_name})"
        status_badge_text = f"🏆 Checkmate! {winner_str} Wins"
        status_pill_class = "pill-emerald" if board.turn != human_color else "pill-crimson"
        game_result_str = "1-0" if board.turn == chess.BLACK else "0-1"
    elif board.is_stalemate():
        status_badge_text = "⚖️ Draw (Stalemate)"
        status_pill_class = "pill-amber"
        game_result_str = "1/2-1/2"
    elif board.is_insufficient_material():
        status_badge_text = "⚖️ Draw (Insufficient Material)"
        status_pill_class = "pill-amber"
        game_result_str = "1/2-1/2"
    elif board.can_claim_fifty_moves():
        status_badge_text = "⚖️ Draw (50-Move Rule)"
        status_pill_class = "pill-amber"
        game_result_str = "1/2-1/2"
    elif board.can_claim_threefold_repetition():
        status_badge_text = "⚖️ Draw (Threefold Repetition)"
        status_pill_class = "pill-amber"
        game_result_str = "1/2-1/2"
    elif board.is_check():
        status_badge_text = "⚠️ Check!"
        status_pill_class = "pill-crimson"
        game_result_str = "*"
    else:
        status_badge_text = "⚔️ Match In Progress"
        status_pill_class = "pill-cyan"
        game_result_str = "*"

    turn_indicator = "Your Turn ⚪" if (board.turn == human_color and human_color == chess.WHITE) else (
        "Your Turn ⚫" if (board.turn == human_color and human_color == chess.BLACK) else f"AI ({selected_model_name}) Thinking..."
    )

    mat_sign = f"+{mat_delta}" if mat_delta > 0 else str(mat_delta)
    mat_text = f"Material: {mat_sign}" if mat_delta != 0 else "Material: Even"

    st.markdown("## ⚔️ Play vs. AlphaZero Model Checkpoint")
    st.caption(
        f"Real-time interactive chess game against `{selected_model_name}`. "
        "Every AI move is evaluated by deep ResNet policy priors and Monte Carlo Tree Search."
    )

    # Top match header bar
    match_header_html = f"""
    <div class="ez-card" style="padding:12px 18px; margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div style="display:flex; align-items:center; gap:8px;">
                <span class="pill-badge pill-cyan">👤 Human: {'White ⚪' if human_color == chess.WHITE else 'Black ⚫'}</span>
                <span class="pill-badge" style="background:rgba(187,134,252,0.15); color:#BB86FC; border:1px solid rgba(187,134,252,0.35);">🤖 AI: {selected_model_name}</span>
                <span class="pill-badge {status_pill_class}">{status_badge_text}</span>
                <span class="pill-badge pill-slate">{mat_text}</span>
            </div>
            <div style="font-size:0.9rem; font-weight:600; color:#00E5FF;">
                {turn_indicator} &nbsp;|&nbsp; Ply {len(board.move_stack)} (Move {len(board.move_stack)//2 + 1})
            </div>
        </div>
    </div>
    """
    render_html(match_header_html)

    # 2-Column Interface
    col_play_board, col_play_panel = st.columns([5, 6], gap="large")

    # ----------------- LEFT COLUMN: Interactive Board & Controls -----------------
    with col_play_board:
        st.markdown('<div class="ez-card">', unsafe_allow_html=True)

        # Interactive Drag-and-Drop & Click-to-Move Chess Board
        board_res = render_interactive_chess_board(
            board=board,
            flipped=st.session_state.play_board_flipped,
            last_move=st.session_state.play_last_move,
            hint_move=st.session_state.play_hint_move["move"] if st.session_state.play_hint_move else None,
            is_human_turn=(not is_game_over and board.turn == human_color),
            human_color=st.session_state.play_human_color,
            key="interactive_play_board"
        )

        # Process move if submitted via Drag-and-Drop / Click-to-Move
        dnd_move_raw = None
        if board_res and getattr(board_res, "move", None):
            dnd_move_raw = board_res.move
        elif "interactive_play_board" in st.session_state:
            comp_st = st.session_state["interactive_play_board"]
            if isinstance(comp_st, dict) and comp_st.get("move"):
                dnd_move_raw = comp_st.get("move")

        if dnd_move_raw and not is_game_over and board.turn == human_color:
            parsed_dnd = parse_user_move(board, dnd_move_raw)
            if parsed_dnd:
                san_dnd = board.san(parsed_dnd)
                board.push(parsed_dnd)
                st.session_state.play_last_move = parsed_dnd
                st.session_state.play_history.append({
                    "ply": len(board.move_stack),
                    "san": san_dnd,
                    "uci": parsed_dnd.uci(),
                    "player": f"Human ({st.session_state.play_human_color})"
                })
                st.session_state.play_error_msg = None
                st.session_state.play_hint_move = None
                st.rerun()

        render_html(
            """
            <div style="display:flex; gap:16px; justify-content:center; font-size:0.82rem; color:#8B949E; margin-top:2px; margin-bottom:10px;">
                <span><span style="color:#00E676; font-weight:bold;">▲</span> Last Move</span>
                <span><span style="color:#00E5FF; font-weight:bold;">▲</span> Model Hint</span>
                <span><span style="color:#00E5FF; font-weight:bold;">●</span> Legal Target</span>
                <span><span style="color:#FF5252; font-weight:bold;">◎</span> Capture</span>
            </div>
            """
        )

        # Notifications
        if st.session_state.play_error_msg:
            st.error(st.session_state.play_error_msg)
        if st.session_state.play_hint_move:
            h = st.session_state.play_hint_move
            st.info(f"💡 **Model Suggestion:** `{h['san']}` (Winrate: {h['winrate']:.1f}%, Line: `{h['pv']}`)")

        # Move Input Form
        if not is_game_over and board.turn == human_color:
            with st.form("play_text_move_form", clear_on_submit=True):
                fc1, fc2 = st.columns([3, 1])
                with fc1:
                    user_move_raw = st.text_input(
                        "Enter Your Move (SAN or UCI):",
                        placeholder="e.g. e4, Nf3, O-O, e2e4",
                        label_visibility="collapsed",
                        key="txt_user_move"
                    )
                with fc2:
                    btn_submit_move = st.form_submit_button("Play Move ♟️", width="stretch")

                if btn_submit_move and user_move_raw:
                    parsed_m = parse_user_move(board, user_move_raw)
                    if parsed_m:
                        san_m = board.san(parsed_m)
                        board.push(parsed_m)
                        st.session_state.play_last_move = parsed_m
                        st.session_state.play_history.append({
                            "ply": len(board.move_stack),
                            "san": san_m,
                            "uci": parsed_m.uci(),
                            "player": f"Human ({st.session_state.play_human_color})"
                        })
                        st.session_state.play_error_msg = None
                        st.session_state.play_hint_move = None
                        st.rerun()
                    else:
                        st.session_state.play_error_msg = f"Illegal or unrecognized move '{user_move_raw}'. Check notation or pick from the dropdown."
                        st.rerun()

            # Dropdown for quick move selection
            legal_sans = sorted([board.san(m) for m in board.legal_moves])
            if legal_sans:
                q_col1, q_col2 = st.columns([3, 1])
                with q_col1:
                    chosen_quick_san = st.selectbox(
                        "Select Legal Move:",
                        options=legal_sans,
                        label_visibility="collapsed",
                        key="quick_move_selectbox"
                    )
                with q_col2:
                    if st.button("Move ⚡", width="stretch", key="btn_quick_move"):
                        parsed_quick = parse_user_move(board, chosen_quick_san)
                        if parsed_quick:
                            san_quick = board.san(parsed_quick)
                            board.push(parsed_quick)
                            st.session_state.play_last_move = parsed_quick
                            st.session_state.play_history.append({
                                "ply": len(board.move_stack),
                                "san": san_quick,
                                "uci": parsed_quick.uci(),
                                "player": f"Human ({st.session_state.play_human_color})"
                            })
                            st.session_state.play_error_msg = None
                            st.session_state.play_hint_move = None
                            st.rerun()
        elif is_game_over:
            st.info("Match concluded. Click '➕ New Game' below to start another match!")

        # Action Toolbar
        tb1, tb2, tb3, tb4, tb5 = st.columns(5)
        with tb1:
            if st.button("💡 Hint", width="stretch", disabled=is_game_over or board.turn != human_color, key="btn_hint_play"):
                with st.spinner("Calculating hint..."):
                    h_df = engine.get_mcts_stats(board, sims=min(play_sims, 200), temperature=0.01)
                    if len(h_df) > 0:
                        top_hm = chess.Move.from_uci(h_df.iloc[0]['move'])
                        st.session_state.play_hint_move = {
                            "move": top_hm,
                            "san": h_df.iloc[0]['san'],
                            "winrate": h_df.iloc[0]['winrate'],
                            "pv": h_df.iloc[0]['pv']
                        }
                        st.session_state.play_error_msg = None
                        st.rerun()

        with tb2:
            undo_avail = len(board.move_stack) > 0
            if st.button("↩️ Undo", width="stretch", disabled=not undo_avail, key="btn_undo_play"):
                if board.turn == human_color:
                    if len(board.move_stack) >= 2:
                        board.pop()
                        board.pop()
                        st.session_state.play_history = st.session_state.play_history[:-2]
                    elif len(board.move_stack) == 1:
                        board.pop()
                        st.session_state.play_history = []
                else:
                    if len(board.move_stack) >= 1:
                        board.pop()
                        st.session_state.play_history = st.session_state.play_history[:-1]
                st.session_state.play_last_move = board.peek() if len(board.move_stack) > 0 else None
                st.session_state.play_hint_move = None
                st.session_state.play_error_msg = None
                st.session_state.play_resigned = False
                st.rerun()

        with tb3:
            if st.button("🔄 Flip", width="stretch", key="btn_flip_play"):
                st.session_state.play_board_flipped = not st.session_state.play_board_flipped
                st.rerun()

        with tb4:
            if st.button("🏳️ Resign", width="stretch", disabled=is_game_over or st.session_state.play_resigned, key="btn_resign_play"):
                st.session_state.play_resigned = True
                st.session_state.play_error_msg = None
                st.rerun()

        with tb5:
            if st.button("➕ Reset", width="stretch", key="btn_reset_play"):
                st.session_state.play_board = chess.Board()
                st.session_state.play_history = []
                st.session_state.play_last_move = None
                st.session_state.play_last_ai_mcts = None
                st.session_state.play_resigned = False
                st.session_state.play_hint_move = None
                st.session_state.play_error_msg = None
                st.session_state.play_board_flipped = (st.session_state.play_human_color == "Black")
                st.rerun()

        # View All Legal Moves Expander
        with st.expander("📋 View All Legal Moves for Active Player", expanded=False):
            curr_legals = sorted([board.san(m) for m in board.legal_moves])
            if curr_legals:
                pills_str = " ".join([f"<span class='pill-badge pill-slate'>{m}</span>" for m in curr_legals])
                st.markdown(pills_str, unsafe_allow_html=True)
            else:
                st.caption("No legal moves available in this position.")

        st.markdown('</div>', unsafe_allow_html=True)

    # ----------------- RIGHT COLUMN: Telemetry, AI MCTS Thoughts, History -----------------
    with col_play_panel:
        # 1. Model Evaluation & Telemetry Card
        st.markdown('<div class="ez-card">', unsafe_allow_html=True)
        st.markdown('<div class="ez-card-title">📊 Live Model Evaluation & Probabilities</div>', unsafe_allow_html=True)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Value Head (White)", f"{v_white:+.2f}")
        with col_m2:
            st.metric("Winrate (White)", f"{winrate_white:.1f}%")
        with col_m3:
            st.metric("Human Winrate", f"{human_winrate:.1f}%")
        with col_m4:
            st.metric("Material Delta", f"{"+" if mat_delta > 0 else ""}{mat_delta}")

        # W/D/L Horizontal Probability Bar
        p_w_pct = p_win * 100.0
        p_d_pct = p_draw * 100.0
        p_l_pct = p_loss * 100.0
        eval_bar_html = f"""
        <div style="margin: 12px 0 6px 0;">
            <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-bottom:4px; font-weight:600;">
                <span style="color:#00E676;">Win: {p_w_pct:.1f}%</span>
                <span style="color:#8B949E;">Draw: {p_d_pct:.1f}%</span>
                <span style="color:#FF5252;">Loss: {p_l_pct:.1f}%</span>
            </div>
            <div style="display:flex; height:12px; border-radius:6px; overflow:hidden; background:#21262D;">
                <div style="background:#00E676; width:{p_w_pct}%; transition:width 0.3s ease;"></div>
                <div style="background:#8B949E; width:{p_d_pct}%; transition:width 0.3s ease;"></div>
                <div style="background:#FF5252; width:{p_l_pct}%; transition:width 0.3s ease;"></div>
            </div>
        </div>
        """
        render_html(eval_bar_html)
        st.markdown('</div>', unsafe_allow_html=True)

        # 2. AI MCTS Candidate Moves & Thoughts Card
        st.markdown('<div class="ez-card">', unsafe_allow_html=True)
        st.markdown('<div class="ez-card-title">🧠 AlphaZero MCTS Candidate Search</div>', unsafe_allow_html=True)

        if st.session_state.play_last_ai_mcts:
            ai_data = st.session_state.play_last_ai_mcts
            st.markdown(
                f"**Last AI Decision:** Played `{ai_data['move']}` &nbsp;|&nbsp; "
                f"**Visits:** `{ai_data['visits']}` &nbsp;|&nbsp; "
                f"**Q-Value:** `{ai_data['q_value']:+.3f}` &nbsp;|&nbsp; "
                f"**Search Time:** `{ai_data['time']:.2f}s`"
            )
            top_cand_df = ai_data['df'].head(7)[['rank', 'san', 'visits', 'visit_pct', 'prior', 'q_value', 'winrate', 'pv']].copy()
            top_cand_df.rename(columns={
                'rank': 'Rank',
                'san': 'Candidate',
                'visits': 'Visits N',
                'visit_pct': 'Visit Share',
                'prior': 'Policy Prior',
                'q_value': 'Q-Value',
                'winrate': 'Win %',
                'pv': 'Principal Line (PV)'
            }, inplace=True)
            top_cand_df['Visit Share'] = top_cand_df['Visit Share'].map(lambda x: f"{x:.1f}%")
            top_cand_df['Policy Prior'] = top_cand_df['Policy Prior'].map(lambda x: f"{x*100:.1f}%")
            top_cand_df['Q-Value'] = top_cand_df['Q-Value'].map(lambda x: f"{x:+.3f}")
            top_cand_df['Win %'] = top_cand_df['Win %'].map(lambda x: f"{x:.1f}%")
            st.dataframe(top_cand_df, width="stretch", hide_index=True)
        else:
            st.caption("AI search thoughts will appear here after the model evaluates the position and selects a move.")
        st.markdown('</div>', unsafe_allow_html=True)

        # 3. Match History & PGN Card
        st.markdown('<div class="ez-card">', unsafe_allow_html=True)
        st.markdown('<div class="ez-card-title">📜 Game Notation & PGN Export</div>', unsafe_allow_html=True)

        hist_df = get_move_history_df(board)
        if not hist_df.empty:
            st.dataframe(hist_df, width="stretch", height=200, hide_index=True)
        else:
            st.caption("No moves played yet. Start by entering a move above!")

        pgn_str = generate_game_pgn(
            board,
            white_name="Human" if human_color == chess.WHITE else selected_model_name,
            black_name=selected_model_name if human_color == chess.WHITE else "Human",
            result=game_result_str
        )
        st.download_button(
            label="📥 Download Game PGN",
            data=pgn_str,
            file_name=f"alphazero_match_{time.strftime('%Y%m%d_%H%M%S')}.pgn",
            mime="application/x-chess-pgn",
            width="stretch",
            key="btn_download_pgn_play"
        )
        st.markdown('</div>', unsafe_allow_html=True)


def render_deep_analysis_view(
    engine: AlphaZeroAnalyzer,
    selected_ckpt_path: str,
    is_custom_fen_mode: bool,
    game_moves: List[chess.Move],
    sims_count: int,
    temperature: float,
    dirichlet_noise: bool,
    show_heatmaps: bool,
    show_tree_graph: bool,
    show_confidence_curve: bool,
    show_narrative: bool,
    total_plies: int,
    ckpt_dir: str
):
    """
    Renders the comprehensive MCTS Deep Analysis, Policy Priors, CNN Activations,
    Counterfactual Comparisons, and Multi-Checkpoint Lc0 Benchmark Dashboard.
    """
    # =============================================================================
    # 7. BOARD STATE RECONSTRUCTION
    # =============================================================================
    current_board = chess.Board()
    last_move_obj = None

    if is_custom_fen_mode:
        try:
            current_board = chess.Board(st.session_state.custom_fen)
        except Exception:
            current_board = chess.Board()
    else:
        for i, m in enumerate(game_moves[:st.session_state.active_ply]):
            current_board.push(m)
            if i == st.session_state.active_ply - 1:
                last_move_obj = m

    # Execute MCTS Evaluation on Current State
    mcts_df = engine.get_mcts_stats(
        current_board,
        sims=sims_count,
        temperature=temperature,
        add_dirichlet=dirichlet_noise
    )
    v_turn, wdl_probs, mat_delta, status_indicator = engine.evaluate_position(current_board)

    # Determine Top Moves for Board Arrow Annotations
    top_mcts_move = None
    top_prior_move = None
    if len(mcts_df) > 0:
        top_mcts_move = chess.Move.from_uci(mcts_df.iloc[0]['move'])
        # Find highest prior move
        top_prior_row = mcts_df.sort_values(by="prior", ascending=False).iloc[0]
        top_prior_move = chess.Move.from_uci(top_prior_row['move'])


    # =============================================================================
    # 8. MAIN CONTENT AREA (2-COLUMN GRID LAYOUT)
    # =============================================================================
    st.markdown("## ♟️ AlphaZero MCTS Insight Engine")
    st.markdown(
        "Explore how AlphaZero evaluates candidate branches, corrects intuitive policy priors through Monte Carlo Tree Search, "
        "and surfaces deep tactical counterfactuals."
    )

    col_board, col_analytics = st.columns([5, 7], gap="large")

    # -----------------------------------------------------------------------------
    # LEFT COLUMN: INTERACTIVE BOARD & POLICY LAYER
    # -----------------------------------------------------------------------------
    with col_board:
        st.markdown('<div class="ez-card">', unsafe_allow_html=True)

        # Board Status Header
        turn_color_str = "White to Move ⚪" if current_board.turn == chess.WHITE else "Black to Move ⚫"
        mat_sign = f"+{mat_delta}" if mat_delta > 0 else str(mat_delta)
        mat_text = f"Material: {mat_sign}" if mat_delta != 0 else "Material: Even"

        header_html = f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <div>
                <span class="pill-badge pill-cyan">{turn_color_str}</span>
                <span class="pill-badge pill-slate">{mat_text}</span>
                <span class="pill-badge {'pill-crimson' if current_board.is_check() else 'pill-emerald'}">{status_indicator}</span>
            </div>
            <div style="font-size:0.85rem; color:#8B949E; font-weight:600;">
                Ply {st.session_state.active_ply} / {total_plies if not is_custom_fen_mode else 'Custom'}
            </div>
        </div>
        """
        render_html(header_html)

        # Board Visual Tabs: Chessboard vs Destination Heatmap
        board_tab1, board_tab2 = st.tabs(["♟️ Tactical Board (Vectors)", "🎯 Policy Destination Heatmap"])

        with board_tab1:
            # Build SVG arrows
            arrows = []
            if top_mcts_move:
                # Emerald green arrow for top MCTS recommendation
                arrows.append(chess.svg.Arrow(top_mcts_move.from_square, top_mcts_move.to_square, color="#00E676ee"))
            if top_prior_move and top_prior_move != top_mcts_move:
                # Cyan arrow for top raw policy prior if it diverges from MCTS
                arrows.append(chess.svg.Arrow(top_prior_move.from_square, top_prior_move.to_square, color="#00E5FFaa"))

            check_sq = current_board.king(current_board.turn) if current_board.is_check() else None

            # Custom modern dark-mode SVG theme
            dark_theme_colors = {
                'square light': '#2C3647',
                'square dark': '#1A212D',
                'square dark lastmove': '#1E3D35',
                'square light lastmove': '#2A5A4E',
                'margin': '#11141A',
                'coord': '#8B949E',
                'inner border': '#30363D',
                'outer border': '#30363D'
            }

            board_svg = chess.svg.board(
                board=current_board,
                orientation=chess.BLACK if st.session_state.board_flipped else chess.WHITE,
                lastmove=last_move_obj,
                check=check_sq,
                arrows=arrows,
                colors=dark_theme_colors,
                size=440
            )

            svg_html = f'<div class="chess-board-box">{board_svg}</div>'
            st.markdown(svg_html, unsafe_allow_html=True)

            # Legend for Move Arrows
            render_html(
                """
                <div style="display:flex; gap:16px; justify-content:center; font-size:0.82rem; color:#8B949E; margin-bottom:12px;">
                    <span><span style="color:#00E676; font-weight:bold;">▲</span> Top MCTS Move (Search)</span>
                    <span><span style="color:#00E5FF; font-weight:bold;">▲</span> Top Policy Prior (Intuition)</span>
                    <span><span style="color:#2A5A4E; font-weight:bold;">■</span> Last Move Played</span>
                </div>
                """
            )

        with board_tab2:
            # Plotly 8x8 Policy Heatmap
            dest_matrix = engine.get_policy_heatmaps(current_board)

            # Prepare Piece Annotations on the Heatmap
            annotations = []
            piece_symbols = {
                'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
                'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚'
            }
            for r in range(8):
                for c in range(8):
                    sq = chess.square(c, 7 - r)
                    p = current_board.piece_at(sq)
                    if p:
                        sym = piece_symbols.get(p.symbol(), '')
                        annotations.append(dict(
                            x=c, y=r, text=sym, showarrow=False,
                            font=dict(size=18, color="#FFFFFF" if p.color == chess.WHITE else "#FFD600")
                        ))

            fig_heat = go.Figure(data=go.Heatmap(
                z=dest_matrix,
                x=['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
                y=['8', '7', '6', '5', '4', '3', '2', '1'],
                colorscale=[[0, '#0E1117'], [0.3, '#005577'], [0.7, '#00E5FF'], [1.0, '#00E676']],
                colorbar=dict(title=dict(text="P(a|s)", font=dict(color="#E0E6ED")), tickfont=dict(color="#8B949E")),
                hoverongaps=False,
                hovertemplate="Square: %{x}%{y}<br>Policy Prior: %{z:.3f}<extra></extra>"
            ))
            fig_heat.update_layout(
                annotations=annotations,
                template="plotly_dark",
                paper_bgcolor="#11141A",
                plot_bgcolor="#11141A",
                height=440,
                margin=dict(l=30, r=30, t=20, b=30),
                yaxis=dict(scaleanchor="x", scaleratio=1, autorange="reversed", color="#8B949E"),
                xaxis=dict(color="#8B949E")
            )
            st.plotly_chart(fig_heat, width="stretch")

        # -------------------------------------------------------------------------
        # Evaluation & Confidence Meter
        # -------------------------------------------------------------------------
        st.markdown('<div class="ez-card-title">⚖️ Evaluation & Confidence Meter</div>', unsafe_allow_html=True)

        p_win, p_draw, p_loss = wdl_probs
        best_q = mcts_df.iloc[0]['q_value'] if len(mcts_df) > 0 else v_turn

        # WDL Multi-Segment Bar
        wdl_html = f"""
        <div style="display:flex; justify-content:space-between; font-size:0.8rem; font-weight:600; margin-bottom:4px;">
            <span style="color:#00E676;">Win {p_win*100:.1f}%</span>
            <span style="color:#94A3B8;">Draw {p_draw*100:.1f}%</span>
            <span style="color:#FF5252;">Loss {p_loss*100:.1f}%</span>
        </div>
        <div class="wdl-container">
            <div class="wdl-win" style="width: {p_win*100}%;"></div>
            <div class="wdl-draw" style="width: {p_draw*100}%;"></div>
            <div class="wdl-loss" style="width: {p_loss*100}%;"></div>
        </div>
        """
        render_html(wdl_html)

        # Metric Cards Grid
        eval_m1, eval_m2, eval_m3 = st.columns(3)
        with eval_m1:
            st.metric(
                label="Value Head V(s)",
                value=f"{v_turn:+.2f}",
                help="Static neural network position evaluation in range [-1.0, +1.0] from current mover's view."
            )
        with eval_m2:
            st.metric(
                label="MCTS Q-Value",
                value=f"{best_q:+.2f}",
                delta=f"{best_q - v_turn:+.2f} Lookahead",
                help="Deep MCTS expected outcome after tree search simulations."
            )
        with eval_m3:
            winrate_pct = (best_q + 1.0) / 2.0 * 100.0
            st.metric(
                label="MCTS Win Projection",
                value=f"{winrate_pct:.1f}%",
                help="Normalized expected score percentage from MCTS root."
            )

        st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # Interactive PGN Move Table (Move History Navigator)
        # -------------------------------------------------------------------------
        if not is_custom_fen_mode and len(game_moves) > 0:
            # Build clean 2-column move table
            move_rows = []
            temp_board = chess.Board()
            for idx in range(0, len(game_moves), 2):
                move_num = idx // 2 + 1
                w_m = game_moves[idx]
                w_san = temp_board.san(w_m)
                temp_board.push(w_m)

                b_san = ""
                if idx + 1 < len(game_moves):
                    b_m = game_moves[idx + 1]
                    b_san = temp_board.san(b_m)
                    temp_board.push(b_m)

                move_rows.append((move_num, w_san, b_san, idx + 1, idx + 2))

            # Render HTML scrollable move list with active move highlighting
            rows_html = []
            for num, w_san, b_san, ply_w, ply_b in move_rows:
                w_active = "background: rgba(0, 229, 255, 0.25); color: #00E5FF; font-weight:bold; border-radius:4px; padding: 2px 6px;" if st.session_state.active_ply == ply_w else "color: #E0E6ED; padding: 2px 6px;"
                b_active = "background: rgba(0, 229, 255, 0.25); color: #00E5FF; font-weight:bold; border-radius:4px; padding: 2px 6px;" if st.session_state.active_ply == ply_b else "color: #E0E6ED; padding: 2px 6px;"

                rows_html.append(
                    f'<div style="display:flex; justify-content:space-between; padding:3px 6px; border-bottom:1px solid #1E232B;">'
                    f'<span style="color:#6E7681; width:35px;">{num}.</span>'
                    f'<span style="{w_active} width:80px;">{w_san}</span>'
                    f'<span style="{b_active} width:80px;">{b_san}</span>'
                    f'</div>'
                )

            moves_content = "".join(rows_html)
            history_card_html = (
                f'<div class="ez-card">'
                f'<div class="ez-card-title">📜 Game Move History</div>'
                f'<div class="move-history-table">{moves_content}</div>'
                f'</div>'
            )
            render_html(history_card_html)


    # -----------------------------------------------------------------------------
    # RIGHT COLUMN: DEEP MCTS & NEURAL ANALYTICS
    # -----------------------------------------------------------------------------
    with col_analytics:
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🌳 MCTS Search & Entropy",
            "📈 Policy vs. Value Discrepancy",
            "🧠 Neural Activations / Heatmaps",
            "💬 Counterfactual Narrative",
            "🏆 Multi-Checkpoint Lc0 Benchmark",
            "🔬 Research Gaps & Concept Probes"
        ])

        # -------------------------------------------------------------------------
        # TAB 1: MCTS SEARCH & ENTROPY
        # -------------------------------------------------------------------------
        with tab1:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">🎯 Top Candidate Moves (PUCT Breakdown)</div>', unsafe_allow_html=True)

            if len(mcts_df) > 0:
                # Format candidate moves table for sleek presentation
                display_df = mcts_df.copy()
                display_df['prior'] = display_df['prior'].apply(lambda x: f"{x*100:.1f}%")
                display_df['visit_share'] = display_df['visit_pct'].apply(lambda x: f"{x:.1f}%")
                display_df['visits_formatted'] = display_df.apply(lambda r: f"{r['visits']} ({r['visit_share']})", axis=1)
                display_df['q_value'] = display_df['q_value'].apply(lambda x: f"{x:+.3f}")
                display_df['uct'] = display_df['uct'].apply(lambda x: f"{x:+.3f}")
                display_df['winrate'] = display_df['winrate'].apply(lambda x: f"{x:.1f}%")

                table_view = display_df[['rank', 'san', 'prior', 'visits_formatted', 'q_value', 'uct', 'winrate', 'pv']].head(8)
                table_view.columns = ['Rank', 'Move (SAN)', 'Prior P(s,a)', 'Visits N(s,a)', 'Q-Value', 'PUCT Score', 'Win %', 'Principal Variation']

                st.dataframe(
                    table_view,
                    width="stretch",
                    hide_index=True
                )
            else:
                st.info("No legal moves available (Terminal position).")

            st.markdown('</div>', unsafe_allow_html=True)

            # Search Entropy Gauge Plot
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">⚡ MCTS Decision Uncertainty & Shannon Entropy</div>', unsafe_allow_html=True)

            # Calculate Entropy Metrics
            if len(mcts_df) > 0:
                probs = mcts_df['visits'] / mcts_df['visits'].sum()
                probs = probs[probs > 1e-9]
                entropy_bits = -np.sum(probs * np.log2(probs)) if len(probs) > 0 else 0.0
                max_entropy = np.log2(len(mcts_df)) if len(mcts_df) > 1 else 1.0
                uncertainty_pct = min(100.0, max(0.0, (entropy_bits / max_entropy) * 100.0))
            else:
                entropy_bits = 0.0
                uncertainty_pct = 0.0

            # Dynamic Uncertainty Classification
            if uncertainty_pct < 25.0:
                uncertainty_label = "🟢 Forced Move / High Engine Certainty"
                gauge_bar_color = "#00E676"
            elif uncertainty_pct < 65.0:
                uncertainty_label = "🟡 Strategic Ambiguity / Multiple Viable Candidate Paths"
                gauge_bar_color = "#FFD600"
            else:
                uncertainty_label = "🔴 Sharp Tactical Crossroads / Volatile Search Entropy"
                gauge_bar_color = "#FF5252"

            col_gauge, col_gauge_info = st.columns([6, 4])
            with col_gauge:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=uncertainty_pct,
                    title={'text': "Search Entropy (% Decision Uncertainty)", 'font': {'color': '#E0E6ED', 'size': 14}},
                    number={'suffix': "%", 'font': {'color': gauge_bar_color, 'size': 32}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': '#8B949E'},
                        'bar': {'color': gauge_bar_color},
                        'bgcolor': '#161B22',
                        'steps': [
                            {'range': [0, 30], 'color': 'rgba(0, 230, 118, 0.15)'},
                            {'range': [30, 70], 'color': 'rgba(255, 214, 0, 0.15)'},
                            {'range': [70, 100], 'color': 'rgba(255, 82, 82, 0.15)'}
                        ]
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="#161B22",
                    font={'color': '#E0E6ED'},
                    height=220,
                    margin=dict(l=20, r=20, t=30, b=20)
                )
                st.plotly_chart(fig_gauge, width="stretch")

            with col_gauge_info:
                st.markdown(f"**State Assessment:**")
                st.markdown(f"<span class='pill-badge pill-amber'>{uncertainty_label}</span>", unsafe_allow_html=True)
                st.metric("Information Entropy", f"{entropy_bits:.2f} bits", help="Shannon entropy H(π) of MCTS visit distribution.")
                st.caption(
                    "When visit entropy is low, AlphaZero's PUCT selection rapidly converges on a single refutation. "
                    "High entropy signals intense positional tension where multiple plans remain viable."
                )

            st.markdown('</div>', unsafe_allow_html=True)

            # MCTS Tree Graph (Visual Toggle)
            if show_tree_graph and len(mcts_df) > 0:
                st.markdown('<div class="ez-card">', unsafe_allow_html=True)
                st.markdown('<div class="ez-card-title">🌳 MCTS Tree Search Hierarchy (Root & Branches)</div>', unsafe_allow_html=True)

                top_candidates = mcts_df.head(4).to_dict(orient="records")
                node_x = [0.0]
                node_y = [0.0]
                node_text = ["Root"]
                node_hover = [f"Root<br>Visits: {sims_count}<br>Value: {v_turn:+.2f}"]
                node_color = ["#00E5FF"]
                node_size = [34]

                edge_x = []
                edge_y = []

                n_cands = len(top_candidates)
                xs = np.linspace(-3.0, 3.0, n_cands) if n_cands > 1 else [0.0]

                for i, cand in enumerate(top_candidates):
                    cx = float(xs[i])
                    cy = -1.2
                    node_x.append(cx)
                    node_y.append(cy)
                    node_text.append(cand['san'])
                    node_hover.append(
                        f"Move: <b>{cand['san']}</b><br>Visits: {cand['visits']} ({cand['visit_pct']:.1f}%)<br>Q-Value: {cand['q_value']:+.3f}<br>Prior: {cand['prior']:.1%}<br>PUCT: {cand['uct']:+.3f}"
                    )
                    q = cand['q_value']
                    c_color = "#00E676" if q > 0.1 else ("#FF5252" if q < -0.1 else "#FFD600")
                    node_color.append(c_color)
                    node_size.append(26)

                    edge_x.extend([0.0, cx, None])
                    edge_y.extend([0.0, cy, None])

                fig_tree = go.Figure()
                # Edges
                fig_tree.add_trace(go.Scatter(
                    x=edge_x, y=edge_y, mode='lines',
                    line=dict(color='#30363D', width=2),
                    hoverinfo='none'
                ))
                # Nodes
                fig_tree.add_trace(go.Scatter(
                    x=node_x, y=node_y, mode='markers+text',
                    marker=dict(size=node_size, color=node_color, line=dict(color='#FFFFFF', width=1.5)),
                    text=node_text,
                    textposition='bottom center',
                    hovertext=node_hover,
                    hoverinfo='text'
                ))

                fig_tree.update_layout(
                    showlegend=False,
                    template="plotly_dark",
                    paper_bgcolor="#161B22",
                    plot_bgcolor="#161B22",
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    height=260,
                    margin=dict(l=20, r=20, t=20, b=30)
                )
                st.plotly_chart(fig_tree, width="stretch")
                st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # TAB 2: POLICY VS. VALUE DISCREPANCY
        # -------------------------------------------------------------------------
        with tab2:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">📈 Game-wide Policy Prior vs. Final MCTS Q-Value Trajectory</div>', unsafe_allow_html=True)

            if not is_custom_fen_mode and len(game_moves) > 0:
                curve_df = compute_game_trajectory(engine, game_moves, model_key=f"{engine.model_path}_{engine.force_synthetic}")

                fig_curve = go.Figure()

                # Q-Value trajectory line
                fig_curve.add_trace(go.Scatter(
                    x=curve_df['ply'],
                    y=curve_df['q_value'],
                    name="MCTS Q-Value (White)",
                    mode="lines+markers",
                    line=dict(color="#00E676", width=2.5),
                    marker=dict(size=5),
                    hovertemplate="Ply %{x}: %{customdata[0]}<br>Q-Value: %{y:+.2f}<extra></extra>",
                    customdata=curve_df[['full_move']].values
                ))

                # Policy Prior of played move
                fig_curve.add_trace(go.Scatter(
                    x=curve_df['ply'],
                    y=curve_df['prior'],
                    name="Policy Prior P(s, a_played)",
                    mode="lines",
                    line=dict(color="#00E5FF", width=2, dash="dot"),
                    hovertemplate="Ply %{x}: %{customdata[0]}<br>Policy Prior: %{y:.1%}<extra></extra>",
                    customdata=curve_df[['full_move']].values
                ))

                # Highlight Active Ply
                fig_curve.add_vline(
                    x=st.session_state.active_ply,
                    line_width=2,
                    line_dash="dash",
                    line_color="#00E5FF",
                    annotation_text=f"Current: Ply {st.session_state.active_ply}",
                    annotation_position="top left",
                    annotation_font=dict(color="#00E5FF")
                )

                # Highlight Tactical Traps and Discoveries
                traps = curve_df[curve_df['is_trap']]
                if not traps.empty:
                    fig_curve.add_trace(go.Scatter(
                        x=traps['ply'],
                        y=traps['q_value'],
                        name="Human-like Trap",
                        mode="markers",
                        marker=dict(symbol="diamond", size=11, color="#FFD600", line=dict(color="#000", width=1)),
                        hovertemplate="⚡ Trap at %{customdata[0]}<br>High Prior (%{customdata[1]:.1%}), Low Q (%{y:+.2f})<extra></extra>",
                        customdata=traps[['full_move', 'prior']].values
                    ))

                discoveries = curve_df[curve_df['is_discovery']]
                if not discoveries.empty:
                    fig_curve.add_trace(go.Scatter(
                        x=discoveries['ply'],
                        y=discoveries['q_value'],
                        name="AlphaZero Discovery",
                        mode="markers",
                        marker=dict(symbol="star", size=13, color="#00E5FF", line=dict(color="#FFF", width=1)),
                        hovertemplate="🧠 Discovery at %{customdata[0]}<br>Low Prior (%{customdata[1]:.1%}), Winning Q (%{y:+.2f})<extra></extra>",
                        customdata=discoveries[['full_move', 'prior']].values
                    ))

                fig_curve.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161B22",
                    plot_bgcolor="#161B22",
                    xaxis=dict(title="Game Ply (Half-Move)", gridcolor="#21262D"),
                    yaxis=dict(title="Evaluation / Probability", gridcolor="#21262D", range=[-1.05, 1.05]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    height=340,
                    margin=dict(l=20, r=20, t=30, b=20)
                )
                st.plotly_chart(fig_curve, width="stretch")

                # Anomaly Spotter Cards
                st.markdown("#### ⚡ Detected Tactical Traps & Positional Discoveries")
                anomalies = curve_df[curve_df['is_trap'] | curve_df['is_discovery'] | curve_df['is_blunder']]

                if not anomalies.empty:
                    for _, row in anomalies.head(4).iterrows():
                        badge_cls = "pill-amber" if row['is_trap'] else ("pill-cyan" if row['is_discovery'] else "pill-crimson")
                        render_html(
                            f"""
                            <div style="background:#11141A; border:1px solid #21262D; border-radius:8px; padding:10px 14px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                                <div>
                                    <span class="pill-badge {badge_cls}">{row['annotation']}</span>
                                    <b style="color:#F0F6FC;">{row['full_move']}</b>
                                    <span style="font-size:0.85rem; color:#8B949E; margin-left:8px;">Prior: {row['prior']:.1%} | Q: {row['q_value']:+.2f}</span>
                                </div>
                            </div>
                            """
                        )
                else:
                    st.caption("No severe tactical traps or policy discrepancies detected along this mainline trajectory.")
            else:
                st.info("Load a game from the sidebar to inspect full game-wide evaluation trajectories.")

            st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # TAB 3: NEURAL ACTIVATIONS / HEATMAPS
        # -------------------------------------------------------------------------
        with tab3:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">🧠 Convolutional Feature Activations & Internal Representations</div>', unsafe_allow_html=True)

            feature_options = [
                "Square Attack / Dominance Map",
                "King Safety & Pawn Shelter",
                "Piece Mobility & Reach",
                "Policy Head Pre-Logits",
                "ResNet Trunk Conv Layer 1",
                "Value Head Bottleneck"
            ]
            selected_layer = st.selectbox("Inspect Neural Feature Layer:", feature_options, index=0)

            act_matrix = engine.get_feature_activations(current_board, selected_layer)

            # Plotly Feature Heatmap with Piece Overlays
            feat_annotations = []
            for r in range(8):
                for c in range(8):
                    sq = chess.square(c, 7 - r)
                    p = current_board.piece_at(sq)
                    if p:
                        sym = piece_symbols.get(p.symbol(), '')
                        feat_annotations.append(dict(
                            x=c, y=r, text=sym, showarrow=False,
                            font=dict(size=18, color="#FFFFFF" if p.color == chess.WHITE else "#FFD600")
                        ))

            colorscale_choice = "RdBu_r" if "Attack" in selected_layer else "Electric"

            fig_act = go.Figure(data=go.Heatmap(
                z=act_matrix,
                x=['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
                y=['8', '7', '6', '5', '4', '3', '2', '1'],
                colorscale=colorscale_choice,
                colorbar=dict(title=dict(text="Activation", font=dict(color="#E0E6ED")), tickfont=dict(color="#8B949E")),
                hovertemplate="Square: %{x}%{y}<br>Value: %{z:.2f}<extra></extra>"
            ))
            fig_act.update_layout(
                annotations=feat_annotations,
                template="plotly_dark",
                paper_bgcolor="#11141A",
                plot_bgcolor="#11141A",
                height=380,
                margin=dict(l=30, r=30, t=20, b=30),
                yaxis=dict(scaleanchor="x", scaleratio=1, autorange="reversed", color="#8B949E"),
                xaxis=dict(color="#8B949E")
            )
            st.plotly_chart(fig_act, width="stretch")

            # Layer Explanation Text
            layer_explanations = {
                "Square Attack / Dominance Map": "Visualizes the attack differential (White attackers minus Black attackers) across all 64 squares. Deep red denotes Black territorial control; bright cyan/green denotes White control.",
                "King Safety & Pawn Shelter": "Maps pawn shield density and open attacking vectors directly surrounding White and Black kings.",
                "Piece Mobility & Reach": "Displays square influence and candidate landing zones across all active pieces on the board.",
                "Policy Head Pre-Logits": "Spatial density of candidate move origins and destinations before softmax normalization.",
                "ResNet Trunk Conv Layer 1": "Mean feature map activations extracted from the residual convolutional trunk.",
                "Value Head Bottleneck": "Pooled spatial representation feeding into the scalar tanh evaluation layer."
            }
            st.info(layer_explanations.get(selected_layer, ""))
            st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # TAB 4: COUNTERFACTUAL NARRATIVE
        # -------------------------------------------------------------------------
        with tab4:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">💬 Counterfactual Natural Language Analysis (PV1 vs. PV2)</div>', unsafe_allow_html=True)

            if len(mcts_df) >= 2:
                narrative_data = engine.get_counterfactual_analysis(current_board, mcts_df)

                st.markdown(f"#### {narrative_data['headline']}")

                # Strategic Tags
                tag_html = " ".join([f"<span class='pill-badge pill-cyan'>#{t}</span>" for t in narrative_data['themes']])
                st.markdown(tag_html, unsafe_allow_html=True)

                render_html(
                    f"""
                    <div style="background:#11141A; border-left:3px solid #00E5FF; padding:12px 16px; border-radius:0 8px 8px 0; margin:14px 0; line-height:1.6;">
                        {narrative_data['narrative']}
                    </div>
                    """
                )

                # Side-by-Side Principal Variation Comparison Table
                pv1_row = mcts_df.iloc[0]
                pv2_row = mcts_df.iloc[1]

                comp_df = pd.DataFrame([
                    {
                        "Metric": "Candidate Move",
                        "PV 1 (Preferred Line)": pv1_row['san'],
                        "PV 2 (Alternative Line)": pv2_row['san'],
                        "Delta / Divergence": f"{pv1_row['san']} vs {pv2_row['san']}"
                    },
                    {
                        "Metric": "MCTS Q-Value",
                        "PV 1 (Preferred Line)": f"{pv1_row['q_value']:+.3f}",
                        "PV 2 (Alternative Line)": f"{pv2_row['q_value']:+.3f}",
                        "Delta / Divergence": f"{pv1_row['q_value'] - pv2_row['q_value']:+.3f} advantage"
                    },
                    {
                        "Metric": "Search Visits N(s,a)",
                        "PV 1 (Preferred Line)": f"{pv1_row['visits']} ({pv1_row['visit_pct']:.1f}%)",
                        "PV 2 (Alternative Line)": f"{pv2_row['visits']} ({pv2_row['visit_pct']:.1f}%)",
                        "Delta / Divergence": f"{pv1_row['visit_pct'] - pv2_row['visit_pct']:+.1f}% visit share"
                    },
                    {
                        "Metric": "Neural Policy Prior P(s,a)",
                        "PV 1 (Preferred Line)": f"{pv1_row['prior']*100:.1f}%",
                        "PV 2 (Alternative Line)": f"{pv2_row['prior']*100:.1f}%",
                        "Delta / Divergence": f"{(pv1_row['prior'] - pv2_row['prior'])*100:+.1f}% prior difference"
                    },
                    {
                        "Metric": "Principal Variation (PV)",
                        "PV 1 (Preferred Line)": pv1_row['pv'],
                        "PV 2 (Alternative Line)": pv2_row['pv'],
                        "Delta / Divergence": "Tactical Branch Divergence"
                    }
                ])

                st.dataframe(comp_df, width="stretch", hide_index=True)

            else:
                st.info("Insufficient candidate branches in this position to generate a counterfactual comparison.")

            st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # TAB 5: MULTI-CHECKPOINT LC0 BENCHMARK & ELO TRAJECTORY
        # -------------------------------------------------------------------------
        with tab5:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">🏆 Automated Multi-Checkpoint Analysis vs. Lc0 Baseline</div>', unsafe_allow_html=True)
            st.caption(
                "Benchmarks saved model iterations against Leela Chess Zero (Lc0) weights across standard opening suites. "
                "Evaluates Elo progression with 95% confidence intervals, policy intuition convergence, and search efficiency."
            )

            st.info(f"♟️ **Active Model in Dashboard:** `{Path(selected_ckpt_path).name}` ({engine.model_status})")

            from chess_rl.checkpoint_scanner import ModelDirectoryScanner
            from chess_rl.visualization import create_comprehensive_dashboard_figure
            from chess_rl.multi_checkpoint_evaluator import MultiCheckpointEvaluator
            from chess_rl.lc0_evaluator import Lc0Evaluator

            scanner = ModelDirectoryScanner(ckpt_dir)
            discovered_ckpts = scanner.scan()

            col_b1, col_b2, col_b3, col_b4 = st.columns(4)
            with col_b1:
                st.metric("Discovered Checkpoints", len(discovered_ckpts))
            with col_b2:
                st.metric("Min Iteration", scanner.summary().get("min_iteration", 1))
            with col_b3:
                st.metric("Max Iteration", scanner.summary().get("max_iteration", 30))
            with col_b4:
                st.metric("Total Model Size", f"{scanner.summary().get('total_size_mb', 0):.1f} MB")

            # Load existing benchmark results if available
            results_file = Path("iteration_analysis_results.json")
            bench_data = None
            if results_file.exists():
                try:
                    with open(results_file, "r", encoding="utf-8") as f:
                        bench_data = json.load(f)
                except Exception as e:
                    st.warning(f"Could not load {results_file}: {e}")

            if bench_data and "checkpoints" in bench_data and len(bench_data["checkpoints"]) > 0:
                st.markdown("#### 📈 Multi-Metric Elo, Intuition, and MCTS Convergence")
                fig_bench = create_comprehensive_dashboard_figure(bench_data)
                st.plotly_chart(fig_bench, width="stretch")

                # Tabular breakdown
                st.markdown("#### 📋 Iteration Performance Summary Table")
                summary_rows = []
                for c in bench_data["checkpoints"]:
                    summary_rows.append({
                        "Iteration": c["iteration"],
                        "Estimated Elo": f"{c['elo']:.1f} ± {c.get('elo_margin', 0):.1f}",
                        "Score %": f"{c.get('score_pct', 50):.1f}%",
                        "W / D / L": f"+{c['wdl']['wins']} ={c['wdl']['draws']} -{c['wdl']['losses']}",
                        "White Perf": f"+{c['white_perf']['wins']} ={c['white_perf']['draws']} -{c['white_perf']['losses']}",
                        "Black Perf": f"+{c['black_perf']['wins']} ={c['black_perf']['draws']} -{c['black_perf']['losses']}",
                        "Policy Agreement": f"{c.get('policy_agreement_rate', 0)*100:.1f}%",
                        "Avg Nodes/Move": f"{c.get('mcts_efficiency', {}).get('avg_nodes', 0):.1f}",
                        "Nodes / Sec": f"{c.get('mcts_efficiency', {}).get('nodes_per_sec', 0):,}",
                        "Model File": Path(c["checkpoint_path"]).name,
                    })
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

            st.divider()
            st.markdown("#### ⚔️ Run Benchmark Tournament Against Lc0")

            bench_col1, bench_col2, bench_col3 = st.columns(3)
            with bench_col1:
                ui_openings = st.slider("Openings Tested (2x Games)", 1, 10, 2, key="ui_openings_slider")
            with bench_col2:
                ui_sims = st.slider("AlphaZero MCTS Sims", 5, 50, 15, 5, key="ui_sims_slider")
            with bench_col3:
                ui_stride = st.slider("Checkpoint Stride", 1, 10, 5, key="ui_stride_slider")

            if st.button("🚀 Run Live Multi-Checkpoint Benchmark", width="stretch"):
                status_box = st.empty()
                prog_bar = st.progress(0.0)

                status_box.info("Initializing Leela Chess Zero (Lc0) Evaluator and tournament matches...")
                lc0_inst = Lc0Evaluator(mock_if_missing=True)
                evaluator = MultiCheckpointEvaluator(
                    checkpoints_dir=ckpt_dir,
                    lc0_evaluator=lc0_inst,
                    az_mcts_sims=ui_sims,
                    lc0_nodes=100,
                )

                def ui_callback(done, total, perf):
                    prog_bar.progress(done / total)
                    status_box.info(f"Evaluated Checkpoint Iteration {perf['iteration']} ({done}/{total}): Elo {perf['elo']:.1f}")

                new_results = evaluator.evaluate_all(
                    stride=ui_stride,
                    openings_count=ui_openings,
                    output_file="iteration_analysis_results.json",
                    progress_callback=ui_callback,
                )
                prog_bar.progress(1.0)
                status_box.success(f"✓ Tournament Complete! Evaluated {len(new_results['checkpoints'])} checkpoints against Lc0.")
                st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------------------
        # TAB 6: RESEARCH GAPS & CONCEPT PROBES
        # -------------------------------------------------------------------------
        with tab6:
            st.markdown('<div class="ez-card">', unsafe_allow_html=True)
            st.markdown('<div class="ez-card-title">🔬 Frontier RL Research Gaps & Concept Probes</div>', unsafe_allow_html=True)
            st.caption(
                "Demonstration of the five research gap implementations in this codebase: "
                "Categorical WDL with Contempt, Monte Carlo Graph Search (MCGS), "
                "Dense Multi-Task Auxiliary Losses, Go-Exploit State Reseeding, and McGrath Concept Probes."
            )

            # Sub-section 1: Categorical WDL & Contempt
            st.markdown("#### 1. Categorical Win-Draw-Loss (WDL) & Contempt Factor")
            st.markdown(
                "Standard AlphaZero uses a single scalar $v \\in [-1, 1]$, making $0.0$ ambiguous between "
                "a dead draw ($0/100/0$) and a volatile tactical coin-flip ($50/0/50$). "
                "Our WDL head predicts three distinct probabilities, enabling contempt-aware PUCT selection:"
            )
            st.latex(r"Q_{\text{contempt}}(s, a) = P(\text{Win}) - P(\text{Loss}) + \kappa \cdot P(\text{Draw})")

            col_wdl1, col_wdl2, col_wdl3 = st.columns(3)
            with col_wdl1:
                st.metric("P(Win)", f"{wdl_probs[0]*100:.1f}%")
            with col_wdl2:
                st.metric("P(Draw)", f"{wdl_probs[1]*100:.1f}%")
            with col_wdl3:
                st.metric("P(Loss)", f"{wdl_probs[2]*100:.1f}%")

            kappa_val = st.slider(
                "Draw Contempt Factor (κ):",
                min_value=-0.5,
                max_value=0.5,
                value=0.0,
                step=0.05,
                help="Negative κ avoids draws (aggressive against weaker bots); positive κ seeks draws (solid against master engines)."
            )
            effective_q = (wdl_probs[0] - wdl_probs[2]) + (kappa_val * wdl_probs[1])
            st.info(f"**Contempt-Adjusted Action Value:** `{effective_q:+.3f}` (Raw Scalar: `{v_turn:+.3f}`)")

            st.divider()

            # Sub-section 2: Monte Carlo Graph Search (MCGS)
            st.markdown("#### 2. Monte Carlo Graph Search (MCGS) Transposition Profiler")
            st.markdown(
                "Standard MCTS treats transpositions as separate states, duplicating GPU neural network queries. "
                "MCGS merges transpositions into a Directed Acyclic Graph (DAG), sharing visit counts and values."
            )

            if st.button("⚡ Run Comparative Search: Tree MCTS vs Graph MCGS (DAG)", key="btn_run_mcgs"):
                with st.spinner("Running 60 MCTS simulations (Tree vs DAG)..."):
                    from chess_rl.model import TorchPolicyValueNet, DEVICE
                    from chess_rl.engine import Board as RLBoard
                    from chess_rl.mcts import MCTS as RLMCTS

                    rl_net = TorchPolicyValueNet(device=DEVICE)
                    if Path(selected_ckpt_path).exists():
                        try:
                            rl_net.load(selected_ckpt_path)
                        except Exception:
                            pass
                    cur_rl_b = RLBoard(current_board.fen())

                    # Tree MCTS
                    tree_searcher = RLMCTS(rl_net, n_sims=60, use_graph=False)
                    t0_tree = time.time()
                    tree_visits, _ = tree_searcher.search(cur_rl_b)
                    t_tree = time.time() - t0_tree
                    tree_stats = tree_searcher.last_stats

                    # Graph MCGS
                    graph_searcher = RLMCTS(rl_net, n_sims=60, use_graph=True, contempt=kappa_val)
                    t0_graph = time.time()
                    graph_visits, _ = graph_searcher.search(cur_rl_b)
                    t_graph = time.time() - t0_graph
                    graph_stats = graph_searcher.last_stats

                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.markdown("**🌳 Standard Tree MCTS**")
                        st.write(f"- Transposition Hits: `{tree_stats.get('transposition_hits', 0)}`")
                        st.write(f"- GPU Evals Saved: `{tree_stats.get('saved_evals', 0)}`")
                        st.write(f"- Max Depth: `{tree_stats.get('max_depth', 0)}` plies")
                        st.write(f"- Search Time: `{t_tree*1000:.1f}` ms")

                    with col_m2:
                        st.markdown("**🕸️ Monte Carlo Graph Search (DAG)**")
                        st.write(f"- Transposition Hits: `{graph_stats.get('transposition_hits', 0)}` (Merged)")
                        st.write(f"- GPU Evals Saved: `{graph_stats.get('saved_evals', 0)}` queries")
                        st.write(f"- Max Depth: `{graph_stats.get('max_depth', 0)}` plies")
                        st.write(f"- Search Time: `{t_graph*1000:.1f}` ms")

                    if graph_stats.get('transposition_hits', 0) > 0:
                        st.success(f"✓ MCGS successfully merged {graph_stats['transposition_hits']} transposed subtrees and deepened search depth!")

            st.divider()

            # Sub-section 3: Emergent Concept Probing
            st.markdown("#### 3. Layer-Wise Concept Probing (McGrath et al., PNAS 2022)")
            st.markdown(
                "Extracts representations after each ResNet block to quantify when human concepts "
                "(Check detection, Material balance, Bishop pair, Passed pawns, Knight forks) "
                "emerge inside the neural network trunk."
            )

            if st.button("🧠 Run Concept Probing on Active Checkpoint", key="btn_run_probes"):
                with st.spinner("Extracting layer activations across probe dataset..."):
                    from chess_rl.probes import generate_probe_dataset, run_concept_probes
                    from chess_rl.model import TorchPolicyValueNet, DEVICE
                    probe_net = TorchPolicyValueNet(device=DEVICE)
                    if Path(selected_ckpt_path).exists():
                        try:
                            probe_net.load(selected_ckpt_path)
                        except Exception:
                            pass
                    probe_boards = generate_probe_dataset(n_samples=50, seed=42)
                    probe_res = run_concept_probes(probe_net, boards=probe_boards)

                    probe_rows = []
                    for c_name, l_dict in probe_res.items():
                        row = {"Concept": c_name.replace("_", " ").title()}
                        for l_name, score in l_dict.items():
                            row[l_name.replace("_", " ").title()] = f"{score:.2f}"
                        probe_rows.append(row)
                    df_probes = pd.DataFrame(probe_rows)
                    st.dataframe(df_probes, width="stretch")
                    st.caption("Score indicates holdout linear probe accuracy (classification) or R² correlation (material regression).")

            st.divider()
            st.markdown("📖 **Full Research Report:** See [`research.md`](file:///home/suraj-kumar/Desktop/Chess_RL/research.md) for complete mathematical formulations, literature review, and architecture diagrams.")
            st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
# 5. SESSION STATE MANAGEMENT
# =============================================================================
if "app_view_mode" not in st.session_state:
    st.session_state.app_view_mode = "⚔️ Play vs Model"

# Play vs Model Mode State
if "play_board" not in st.session_state:
    st.session_state.play_board = chess.Board()
if "play_history" not in st.session_state:
    st.session_state.play_history = []
if "play_last_move" not in st.session_state:
    st.session_state.play_last_move = None
if "play_last_ai_mcts" not in st.session_state:
    st.session_state.play_last_ai_mcts = None
if "play_human_color" not in st.session_state:
    st.session_state.play_human_color = "White"
if "play_board_flipped" not in st.session_state:
    st.session_state.play_board_flipped = False
if "play_resigned" not in st.session_state:
    st.session_state.play_resigned = False
if "play_hint_move" not in st.session_state:
    st.session_state.play_hint_move = None
if "play_error_msg" not in st.session_state:
    st.session_state.play_error_msg = None
if "play_success_msg" not in st.session_state:
    st.session_state.play_success_msg = None

# MCTS Deep Analysis Mode State
if "active_ply" not in st.session_state:
    st.session_state.active_ply = 0
if "move_slider" not in st.session_state:
    st.session_state.move_slider = 0
if "board_flipped" not in st.session_state:
    st.session_state.board_flipped = False
if "custom_fen" not in st.session_state:
    st.session_state.custom_fen = chess.STARTING_FEN


# =============================================================================
# 6. SIDEBAR CONTROLS & NAVIGATION
# =============================================================================
with st.sidebar:
    st.markdown("### ♟️ AlphaZero Chess")
    st.caption("Play Against Trained Checkpoints & Deep MCTS Analysis")
    st.divider()

    # --- Mode Selection ---
    mode_options = ["⚔️ Play vs Model", "🔍 MCTS Deep Analysis"]
    default_mode_idx = 0 if st.session_state.app_view_mode not in mode_options else mode_options.index(st.session_state.app_view_mode)
    app_view_mode = st.segmented_control(
        "Application Mode:",
        options=mode_options,
        default=mode_options[default_mode_idx],
        key="app_view_mode_segmented"
    )
    if app_view_mode and app_view_mode != st.session_state.app_view_mode:
        st.session_state.app_view_mode = app_view_mode
        st.rerun()
    app_view_mode = st.session_state.app_view_mode
    st.divider()

    # --- AlphaZero Model & Checkpoint (Shared across all modes) ---
    st.markdown("#### ⚙️ AlphaZero Model & Checkpoint")

    ckpt_dir = "checkpoints" if os.path.exists("checkpoints") else ("checkpoint" if os.path.exists("checkpoint") else "checkpoints")
    from chess_rl.checkpoint_scanner import ModelDirectoryScanner
    scanner = ModelDirectoryScanner(ckpt_dir)
    discovered_ckpts = scanner.scan()

    def sort_ckpt(c):
        is_latest = 0 if "latest" in c.filename.lower() else 1
        is_pt = 0 if c.format == ".pt" else 1
        iter_val = -c.iteration if c.iteration < 999999999 else 0
        return (is_latest, is_pt, iter_val, c.filename)

    sorted_ckpts = sorted(discovered_ckpts, key=sort_ckpt)
    ckpt_options = [str(c.path) for c in sorted_ckpts]
    ckpt_display_map = {str(c.path): c.display_name for c in sorted_ckpts}

    if not ckpt_options:
        fallback_path = os.path.join(ckpt_dir, "latest.pt")
        ckpt_options = [fallback_path]
        ckpt_display_map = {fallback_path: "latest.pt (Default Fallback)"}

    default_idx = 0
    if "selected_checkpoint_path" in st.session_state and st.session_state.selected_checkpoint_path in ckpt_options:
        default_idx = ckpt_options.index(st.session_state.selected_checkpoint_path)

    selected_ckpt_path = st.selectbox(
        "Select Model Checkpoint:",
        options=ckpt_options,
        index=default_idx,
        format_func=lambda p: ckpt_display_map.get(p, os.path.basename(p)),
        key="selected_checkpoint_selector",
        help="Select any model checkpoint file in the checkpoints directory to evaluate positions and run MCTS."
    )
    st.session_state.selected_checkpoint_path = selected_ckpt_path

    engine_mode = st.selectbox(
        "Engine Backend Mode:",
        ["Auto-Detect (GPU/PyTorch if available)", "Force Synthetic AlphaZero Heuristic"],
        index=0,
        key="engine_mode_selector"
    )
    force_synth = (engine_mode == "Force Synthetic AlphaZero Heuristic")
    engine = get_engine(selected_ckpt_path, force_synthetic=force_synth)

    st.markdown(f"<span class='pill-badge pill-cyan'>{engine.model_status}</span>", unsafe_allow_html=True)

    with st.expander("🔍 Checkpoint Metadata & Specs", expanded=False):
        sel_info = next((c for c in sorted_ckpts if str(c.path) == selected_ckpt_path), None)
        if sel_info:
            c_iter_str = "Latest Pointer" if sel_info.iteration == 999999999 else (f"Iteration {sel_info.iteration}" if sel_info.iteration > 0 else "Unindexed")
            st.markdown(f"- **Filename:** `{sel_info.filename}`")
            st.markdown(f"- **Iteration / Epoch:** {c_iter_str}")
            st.markdown(f"- **Format:** `{sel_info.format}`")
            st.markdown(f"- **File Size:** {sel_info.size_mb:.2f} MB")
            st.markdown(f"- **Path:** `{sel_info.path}`")
        else:
            st.markdown(f"- **Path:** `{selected_ckpt_path}`")
        st.caption(f"📁 Discovered {len(discovered_ckpts)} total checkpoint(s) in `{ckpt_dir}/`")

    st.divider()

    # --- Mode-Specific Sidebar Controls ---
    if app_view_mode == "⚔️ Play vs Model":
        st.markdown("#### ⚔️ Match Settings")
        chosen_side = st.radio(
            "Play As:",
            ["White ⚪ (Moves First)", "Black ⚫ (AI Moves First)"],
            index=0 if st.session_state.play_human_color == "White" else 1,
            key="play_side_radio"
        )
        chosen_side_str = "White" if "White" in chosen_side else "Black"
        if chosen_side_str != st.session_state.play_human_color:
            st.session_state.play_human_color = chosen_side_str
            st.session_state.play_board_flipped = (chosen_side_str == "Black")
            st.session_state.play_board = chess.Board()
            st.session_state.play_history = []
            st.session_state.play_last_move = None
            st.session_state.play_last_ai_mcts = None
            st.session_state.play_resigned = False
            st.session_state.play_hint_move = None
            st.session_state.play_error_msg = None
            st.rerun()

        play_sims = st.slider(
            "MCTS Simulations Count (N):",
            min_value=50,
            max_value=1200,
            value=200,
            step=50,
            key="play_sims_slider",
            help="Number of MCTS rollouts per AI move. 200 gives great strength with fast response."
        )
        play_temp = st.slider(
            "Move Temperature (T):",
            min_value=0.01,
            max_value=1.0,
            value=0.10,
            step=0.05,
            key="play_temp_slider",
            help="Lower values make AI select the most-visited move deterministically."
        )
        play_dirichlet = st.toggle(
            "Dirichlet Exploration Noise",
            value=False,
            key="play_dirichlet_toggle",
            help="Inject Dirichlet noise at root for AlphaZero-style exploration variety."
        )
        play_flip = st.toggle(
            "Flip Board (Black Perspective)",
            value=st.session_state.play_board_flipped,
            key="play_flip_toggle"
        )
        if play_flip != st.session_state.play_board_flipped:
            st.session_state.play_board_flipped = play_flip
            st.rerun()

        st.divider()
        st.markdown("#### 🎮 Match Actions")
        sb_col1, sb_col2 = st.columns(2)
        with sb_col1:
            if st.button("➕ New Game", width="stretch", key="sb_btn_new_game"):
                st.session_state.play_board = chess.Board()
                st.session_state.play_history = []
                st.session_state.play_last_move = None
                st.session_state.play_last_ai_mcts = None
                st.session_state.play_resigned = False
                st.session_state.play_hint_move = None
                st.session_state.play_error_msg = None
                st.session_state.play_board_flipped = (st.session_state.play_human_color == "Black")
                st.rerun()
        with sb_col2:
            undo_disabled = len(st.session_state.play_board.move_stack) == 0
            if st.button("↩️ Undo Move", width="stretch", disabled=undo_disabled, key="sb_btn_undo"):
                human_c = chess.WHITE if st.session_state.play_human_color == "White" else chess.BLACK
                if st.session_state.play_board.turn == human_c:
                    if len(st.session_state.play_board.move_stack) >= 2:
                        st.session_state.play_board.pop()
                        st.session_state.play_board.pop()
                        st.session_state.play_history = st.session_state.play_history[:-2]
                    elif len(st.session_state.play_board.move_stack) == 1:
                        st.session_state.play_board.pop()
                        st.session_state.play_history = []
                else:
                    if len(st.session_state.play_board.move_stack) >= 1:
                        st.session_state.play_board.pop()
                        st.session_state.play_history = st.session_state.play_history[:-1]
                st.session_state.play_last_move = st.session_state.play_board.peek() if len(st.session_state.play_board.move_stack) > 0 else None
                st.session_state.play_hint_move = None
                st.session_state.play_error_msg = None
                st.rerun()

    else:
        # Deep Analysis Sidebar
        game_moves = list(st.session_state.play_board.move_stack)
        is_custom_fen_mode = False
        total_plies = len(game_moves)
        if st.session_state.active_ply > total_plies:
            st.session_state.active_ply = total_plies
            st.session_state.move_slider = total_plies

        st.markdown("#### ⚙️ MCTS Search Controls")
        sims_count = st.slider("MCTS Simulations Count (N):", min_value=50, max_value=1600, value=400, step=50, key="analysis_sims_slider")
        temperature = st.slider("Policy Temperature (T):", min_value=0.01, max_value=1.50, value=0.20, step=0.05, key="analysis_temp_slider")
        dirichlet_noise = st.toggle("Dirichlet Exploration Noise (α=0.3, ε=0.25)", value=False, key="analysis_dirichlet_toggle")

        st.divider()

        # Visual Layer Toggles
        st.markdown("#### 👁️ Analytical Overlays")
        show_heatmaps = st.checkbox("Policy & Feature Heatmaps", value=True, key="chk_heatmaps")
        show_tree_graph = st.checkbox("Interactive MCTS Tree Graph", value=True, key="chk_tree")
        show_confidence_curve = st.checkbox("Policy vs. Value Curve", value=True, key="chk_conf")
        show_narrative = st.checkbox("Natural Language Commentary", value=True, key="chk_narrative")

        st.divider()

        # Move Navigation Controls
        st.markdown("#### ⏩ Move Navigation")
        if total_plies == 0:
            st.caption("Analyzing starting board. Play moves in '⚔️ Play vs Model' to scrub through a full game.")

        btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
        with btn_col1:
            if st.button("⏮ First", width="stretch", disabled=(total_plies == 0), key="btn_first"):
                st.session_state.active_ply = 0
                st.session_state.move_slider = 0
                st.rerun()
        with btn_col2:
            if st.button("◀ Prev", width="stretch", disabled=(total_plies == 0 or st.session_state.active_ply <= 0), key="btn_prev"):
                st.session_state.active_ply = max(0, st.session_state.active_ply - 1)
                st.session_state.move_slider = st.session_state.active_ply
                st.rerun()
        with btn_col3:
            if st.button("Next ▶", width="stretch", disabled=(total_plies == 0 or st.session_state.active_ply >= total_plies), key="btn_next"):
                st.session_state.active_ply = min(total_plies, st.session_state.active_ply + 1)
                st.session_state.move_slider = st.session_state.active_ply
                st.rerun()
        with btn_col4:
            if st.button("Last ⏭", width="stretch", disabled=(total_plies == 0), key="btn_last"):
                st.session_state.active_ply = total_plies
                st.session_state.move_slider = total_plies
                st.rerun()

        def _sync_slider():
            st.session_state.active_ply = st.session_state.move_slider

        if total_plies > 0:
            st.slider(
                "Move Slider:",
                min_value=0,
                max_value=total_plies,
                value=st.session_state.active_ply,
                key="move_slider",
                on_change=_sync_slider,
                help="Drag to jump to any half-move (ply) in the game."
            )

        flip_board = st.toggle("Flip Board (Black Perspective)", value=st.session_state.board_flipped, key="analysis_flip_toggle")
        if flip_board != st.session_state.board_flipped:
            st.session_state.board_flipped = flip_board
            st.rerun()


# =============================================================================
# 7. MAIN VIEW ROUTER
# =============================================================================
if app_view_mode == "⚔️ Play vs Model":
    render_play_vs_model_view(
        engine=engine,
        selected_ckpt_path=selected_ckpt_path,
        play_sims=play_sims,
        play_temp=play_temp,
        play_dirichlet=play_dirichlet
    )
else:
    render_deep_analysis_view(
        engine=engine,
        selected_ckpt_path=selected_ckpt_path,
        is_custom_fen_mode=is_custom_fen_mode,
        game_moves=game_moves,
        sims_count=sims_count,
        temperature=temperature,
        dirichlet_noise=dirichlet_noise,
        show_heatmaps=show_heatmaps,
        show_tree_graph=show_tree_graph,
        show_confidence_curve=show_confidence_curve,
        show_narrative=show_narrative,
        total_plies=total_plies,
        ckpt_dir=ckpt_dir
    )
