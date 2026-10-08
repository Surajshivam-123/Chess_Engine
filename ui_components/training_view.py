"""
Training & Self-Play Simulation Manager for AlphaZero Chess.
Provides real-time training step tracking, self-play game recording, and evaluation benchmarks.
"""

import time
import numpy as np
from chess_rl.engine import Board, move_to_uci
from chess_rl.selfplay import play_game, make_batch
from chess_rl.evaluator import random_player, greedy_player, net_player, evaluate
from chess_rl.mcts import MCTS

def run_selfplay_game_with_trace(net, n_sims=20, max_plies=60, temp_moves=10, rng=None):
    """
    Simulates a self-play game and records the complete step-by-step trace
    (FEN at each ply, top-3 move candidates, visits, Q values, and chosen action).
    
    Returns:
        trace (list of dict): Step-by-step game history.
        result (str): Terminal game result.
    """
    rng = rng or np.random.RandomState()
    board = Board()
    mcts = MCTS(net, n_sims=n_sims, rng=rng)
    trace = []

    while board.result() is None and board.ply < max_plies:
        ply_info = {
            "ply": board.ply,
            "turn": "White" if board.turn == "w" else "Black",
            "fen": board.fen(),
            "board": board,
        }
        visits, root_v = mcts.search(board, add_noise=True)
        moves = board.legal_moves()
        probs = visits / max(1, visits.sum())

        # Top 3 moves
        top_indices = np.argsort(-visits)[:min(3, len(moves))]
        top_candidates = [
            {"move": move_to_uci(moves[idx]), "visits": int(visits[idx]), "prob": float(probs[idx])}
            for idx in top_indices
        ]
        ply_info["top_candidates"] = top_candidates
        ply_info["root_value"] = float(root_v)

        # Move selection
        if board.ply < temp_moves:
            choice = rng.choice(len(moves), p=probs)
        else:
            choice = int(np.argmax(visits))

        chosen_move = moves[choice]
        ply_info["chosen_move"] = move_to_uci(chosen_move)
        ply_info["chosen_tuple"] = chosen_move
        trace.append(ply_info)

        board = board.push(chosen_move)

    result = board.result() or "cap"
    return trace, result, board
