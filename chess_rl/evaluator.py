# =============================================================================
# Cell 7: Baseline Bots & Evaluation Benchmark
# =============================================================================
# Purpose:
#   Provides standard baseline bots and an automated match evaluator to benchmark
#   the neural network's playing strength and monitor Elo progress over training.
#
# Baseline Bots:
#   1. Random Bot: Selects a uniform random legal move.
#   2. Greedy Material Bot: 1-ply heuristic that seizes immediate checkmate or captures
#      the highest value enemy piece.
#   3. Net Bot: Uses MCTS search (without exploration noise) guided by the trained ResNet.
# =============================================================================

import numpy as np
from chess_rl.engine import Board
from chess_rl.mcts import MCTS
from chess_rl.selfplay import material

def random_player(rng):
    """Baseline Bot: Selects a legal move uniformly at random."""
    def play(board):
        moves = board.legal_moves()
        return moves[rng.randint(len(moves))]
    return play

def greedy_player(rng):
    """
    Baseline Bot: 1-ply heuristic search.
    Prioritizes immediate checkmate (+1000), avoids unfavorable draws when ahead,
    and maximizes 1-ply material balance.
    """
    def play(board):
        sign = 1 if board.turn == "w" else -1
        best, best_moves = -1e9, []
        for m in board.legal_moves():
            nb = board.push(m)
            res = nb.result()
            if res in ("1-0", "0-1"):
                score = 1000  # Checkmate
            elif res is not None:
                score = 0 if material(nb) * sign <= 0 else -50  # Draw
            else:
                score = material(nb) * sign  # Material gain
            if score > best:
                best, best_moves = score, [m]
            elif score == best:
                best_moves.append(m)
        return best_moves[rng.randint(len(best_moves))]
    return play

def net_player(net, n_sims=30, rng=None, use_graph=True):
    """
    AlphaZero Agent: Plays competitively using MCTS/MCGS search without Dirichlet noise.
    Greedily selects the move with the highest visit count.
    """
    mcts = MCTS(net, n_sims=n_sims, use_graph=use_graph, rng=rng)
    def play(board):
        visits, _ = mcts.search(board, add_noise=False)
        return board.legal_moves()[int(np.argmax(visits))]
    return play

def play_match(white, black, max_plies=150):
    """
    Plays a single match between two bot strategies until completion or ply limit.
    
    Returns:
        str: Result string ('1-0', '0-1', '1/2-1/2').
    """
    board = Board()
    while board.result() is None and board.ply < max_plies:
        board = board.push((white if board.turn == "w" else black)(board))
    return board.result() or "1/2-1/2"

def evaluate(player, opponent, games=4, max_plies=150):
    """
    Benchmarks `player` against `opponent` over an even number of games,
    alternating colors (White and Black) to ensure fairness.
    
    Returns:
        (wins, draws, losses): Win/draw/loss record for `player`.
    """
    w = d = l = 0
    for g in range(games):
        if g % 2 == 0:
            # Player plays as White
            r = play_match(player, opponent, max_plies)
            score = {"1-0": 1, "0-1": -1}.get(r, 0)
        else:
            # Player plays as Black
            r = play_match(opponent, player, max_plies)
            score = {"0-1": 1, "1-0": -1}.get(r, 0)
        w += score == 1
        d += score == 0
        l += score == -1
    return w, d, l

if __name__ == "__main__":
    # Quick baseline evaluation: Greedy Bot vs Random Bot
    eval_rng = np.random.RandomState(42)
    gw, gd, gl = evaluate(greedy_player(eval_rng), random_player(eval_rng), games=4)
    print(f"Greedy Bot vs Random Bot: +{gw} ={gd} -{gl}")

