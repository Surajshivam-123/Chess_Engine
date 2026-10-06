"""
players.py -- simple opponents and match play, used to measure progress.

A "player" is any function  f(board) -> move.
"""
import numpy as np
from mcts import MCTS

PIECE_VALUE = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}


def material(board):
    """White material minus Black material (in pawns)."""
    total = 0
    for p in board.squares:
        if p != ".":
            v = PIECE_VALUE[p.upper()]
            total += v if p.isupper() else -v
    return total


def random_player(rng):
    def play(board):
        moves = board.legal_moves()
        return moves[rng.randint(len(moves))]
    return play


def greedy_player(rng):
    """Takes mate if available, otherwise maximises material after its move (1-ply)."""
    def play(board):
        sign = 1 if board.turn == "w" else -1
        best, best_moves = -1e9, []
        for m in board.legal_moves():
            nb = board.push(m)
            res = nb.result()
            if res in ("1-0", "0-1"):
                score = 1000                                   # checkmate
            elif res is not None:
                score = 0 if material(nb) * sign <= 0 else -50  # avoid throwing away a win
            else:
                score = material(nb) * sign
            if score > best:
                best, best_moves = score, [m]
            elif score == best:
                best_moves.append(m)
        return best_moves[rng.randint(len(best_moves))]
    return play


def net_player(net, n_sims, rng=None):
    """MCTS-guided player, no exploration noise, picks the most-visited move."""
    mcts = MCTS(net, n_sims=n_sims, rng=rng)

    def play(board):
        visits, _ = mcts.search(board, add_noise=False)
        return board.legal_moves()[int(np.argmax(visits))]
    return play


def play_match(white, black, max_plies=200):
    """Returns '1-0', '0-1' or '1/2-1/2' (move cap counts as a draw)."""
    from chess_engine import Board
    board = Board()
    while board.result() is None and board.ply < max_plies:
        board = board.push((white if board.turn == "w" else black)(board))
    return board.result() or "1/2-1/2"


def evaluate(player, opponent, games=10, max_plies=200):
    """`player` plays half the games as White, half as Black. Returns (wins, draws, losses)."""
    w = d = l = 0
    for g in range(games):
        if g % 2 == 0:
            r = play_match(player, opponent, max_plies)
            score = {"1-0": 1, "0-1": -1}.get(r, 0)
        else:
            r = play_match(opponent, player, max_plies)
            score = {"0-1": 1, "1-0": -1}.get(r, 0)
        w += score == 1
        d += score == 0
        l += score == -1
    return w, d, l