"""
selfplay.py -- generate training data by letting the network play against itself.

Each position in a game yields one training sample:
    (state, legal_move_indices, visit_distribution, outcome)
  state              flattened 1152-vector, side-to-move view
  visit distribution MCTS visit counts, normalised   -> policy target
  outcome            +1 / 0 / -1 for the side to move -> value target

Samples store the policy sparsely (indices + probabilities) because a dense
4168-float target per position would waste a lot of memory.
"""
import numpy as np
from chess_engine import Board
from encoding import encode_state_flat, legal_move_indices, POLICY_SIZE, INPUT_SIZE
from mcts import MCTS
from players import material


def play_game(net, n_sims=50, max_plies=200, temp_moves=16, rng=None,
              adjudicate=True, fen=None):
    """
    Play one self-play game. Returns (samples, info).

    temp_moves : for the first N plies moves are SAMPLED from the visit counts
                 (variety); afterwards the most-visited move is played.
    adjudicate : if the game hits max_plies, score it by material balance
                 (small value, clipped to +-0.5) instead of a flat draw. This is mild
                 reward shaping that gives early, untrained games some signal.
    """
    rng = rng or np.random.RandomState()
    board = Board(fen) if fen else Board()
    mcts = MCTS(net, n_sims=n_sims, rng=rng)
    history = []

    while True:
        result = board.result()
        if result is not None or board.ply >= max_plies:
            break
        visits, _ = mcts.search(board, add_noise=True)
        moves = board.legal_moves()
        probs = visits / visits.sum()
        history.append((encode_state_flat(board),
                        np.array(legal_move_indices(board), dtype=np.int32),
                        probs.astype(np.float32), board.turn))
        if board.ply < temp_moves:
            choice = rng.choice(len(moves), p=probs)
        else:
            top = np.flatnonzero(visits == visits.max())
            choice = rng.choice(top)
        board = board.push(moves[choice])

    if result == "1-0":
        white_score = 1.0
    elif result == "0-1":
        white_score = -1.0
    elif result is None and adjudicate:                       # hit the move cap
        white_score = float(np.clip(material(board) / 20.0, -0.5, 0.5))
    else:
        white_score = 0.0

    samples = [(x, idx, p, white_score if turn == "w" else -white_score)
               for x, idx, p, turn in history]
    info = {"result": result or "cap", "plies": board.ply, "white_score": white_score}
    return samples, info


def make_batch(samples):
    """List of samples -> (x, mask, pi, z) dense arrays for PolicyValueNet.train_step."""
    B = len(samples)
    x = np.empty((B, INPUT_SIZE), dtype=np.float32)
    mask = np.zeros((B, POLICY_SIZE), dtype=bool)
    pi = np.zeros((B, POLICY_SIZE), dtype=np.float32)
    z = np.empty(B, dtype=np.float32)
    for i, (xi, idx, probs, zi) in enumerate(samples):
        x[i] = xi
        mask[i, idx] = True
        pi[i, idx] = probs
        z[i] = zi
    return x, mask, pi, z