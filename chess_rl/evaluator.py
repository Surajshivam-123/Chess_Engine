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


# Standard simplified centipawn piece values + Piece-Square Tables (from White's perspective, index 0 = a8)
_CP_VALUES = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}
_PST_PAWN = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
]
_PST_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]
_PST_BISHOP = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]
_PST_ROOK = [
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10, 10, 10, 10, 10,  5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
    0,  0,  0,  5,  5,  0,  0,  0,
]
_PST_QUEEN = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]
_PST_KING = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]
_PST_BY_PIECE = {
    "P": _PST_PAWN,
    "N": _PST_KNIGHT,
    "B": _PST_BISHOP,
    "R": _PST_ROOK,
    "Q": _PST_QUEEN,
    "K": _PST_KING,
}


def _static_eval_cp(board):
    """Side-to-move centipawn + PST static evaluation."""
    score = 0
    squares = board.squares
    for sq, ch in enumerate(squares):
        if ch == ".":
            continue
        up = ch.upper()
        if ch.isupper():
            score += _CP_VALUES[up] + _PST_BY_PIECE[up][sq]
        else:
            mirror_sq = (7 - (sq // 8)) * 8 + (sq % 8)
            score -= _CP_VALUES[up] + _PST_BY_PIECE[up][mirror_sq]
    return score if board.turn == "w" else -score


def _order_moves(board, moves):
    """Fast MVV-LVA + promotion move ordering for Alpha-Beta pruning."""
    squares = board.squares
    scored = []
    for m in moves:
        frm, to, promo = m
        s = 0
        cap = squares[to]
        if cap != ".":
            s += 10 * _CP_VALUES.get(cap.upper(), 100) - _CP_VALUES.get(squares[frm].upper(), 100)
        if promo:
            s += 800 if promo == "q" else 300
        scored.append((s, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored]


def alphabeta_player(depth=2, rng=None):
    """
    Stronger Classical Baseline Bot: Fixed-depth Negamax Alpha-Beta search with
    MVV-LVA move ordering and Piece-Square Tables (PST).
    """
    if rng is None:
        rng = np.random.RandomState(42)

    def negamax(board, d, alpha, beta):
        res = board.result()
        if res is not None:
            if res == "1/2-1/2":
                return 0
            # Side to move was just checkmated (prefer faster mates)
            return -90000 - d * 100
        if d <= 0:
            return _static_eval_cp(board)

        moves = _order_moves(board, board.legal_moves())
        best = -1_000_000
        for m in moves:
            val = -negamax(board.push(m), d - 1, -beta, -alpha)
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
        return best

    def play(board):
        moves = _order_moves(board, board.legal_moves())
        best_val = -1_000_000
        best_moves = []
        alpha, beta = -1_000_000, 1_000_000
        for m in moves:
            val = -negamax(board.push(m), depth - 1, -beta, -alpha)
            if val > best_val:
                best_val = val
                best_moves = [m]
            elif val == best_val:
                best_moves.append(m)
            if val > alpha:
                alpha = val
        return best_moves[rng.randint(len(best_moves))]

    return play

def net_player(net, n_sims=30, rng=None, use_graph=True, contempt=0.0, eval_batch_size=1):
    """
    AlphaZero Agent: Plays competitively using MCTS/MCGS search without Dirichlet noise.
    Greedily selects the move with the highest visit count.
    """
    mcts = MCTS(
        net,
        n_sims=n_sims,
        use_graph=use_graph,
        contempt=contempt,
        rng=rng,
        eval_batch_size=eval_batch_size,
    )
    def play(board):
        visits, _ = mcts.search(board, add_noise=False)
        return board.legal_moves()[int(np.argmax(visits))]
    return play

def play_match(white, black, max_plies=150, start_fen=None):
    """
    Plays a single match between two bot strategies until completion or ply limit.
    
    Returns:
        str: Result string ('1-0', '0-1', '1/2-1/2').
    """
    board = Board(start_fen) if start_fen else Board()
    while board.result() is None and board.ply < max_plies:
        board = board.push((white if board.turn == "w" else black)(board))
    return board.result() or "1/2-1/2"

def evaluate(player, opponent, games=4, max_plies=150, openings=None):
    """
    Benchmarks `player` against `opponent` over an even number of games,
    alternating colors (White and Black) to ensure fairness. If `openings`
    is supplied (list of FENs or OpeningPosition objects), each opening is
    played once as White and once as Black.
    
    Returns:
        (wins, draws, losses): Win/draw/loss record for `player`.
    """
    w = d = l = 0
    if openings is not None:
        fens = [op.fen if hasattr(op, "fen") else str(op) for op in openings]
        pair_count = min(len(fens), max(1, games // 2))
        schedule = []
        for idx in range(pair_count):
            fen = fens[idx]
            schedule.append((True, fen))
            schedule.append((False, fen))
        while len(schedule) < games:
            fen = fens[len(schedule) // 2 % len(fens)]
            schedule.append((len(schedule) % 2 == 0, fen))
        schedule = schedule[:games]
    else:
        schedule = [(g % 2 == 0, None) for g in range(games)]

    for is_white, fen in schedule:
        if is_white:
            r = play_match(player, opponent, max_plies, start_fen=fen)
            score = {"1-0": 1, "0-1": -1}.get(r, 0)
        else:
            r = play_match(opponent, player, max_plies, start_fen=fen)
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

