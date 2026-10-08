# =============================================================================
# Cell 6: Self-Play Data Generation
# =============================================================================
# Purpose:
#   Generates training data by having the neural network play against itself via MCTS.
#
# AlphaZero Self-Play Workflow:
#   1. In each position, MCTS performs searches with Dirichlet noise at the root.
#   2. Move probabilities pi are calculated from normalized MCTS visit counts:
#      pi = N(s, a) / sum_b N(s, b)
#   3. Exploration Schedule (Temperature):
#      - Plies < 16: Moves are sampled probabilistically according to pi (explores diverse openings).
#      - Plies >= 16: Move with maximum visit count is picked greedily (plays best tactical moves).
#   4. After game concludes, final outcome z in {+1, -1, 0} is assigned to each position:
#      - +1.0 for player who won
#      - -1.0 for player who lost
#      -  0.0 for draw
#   5. Transitions (s, mask, pi, z) are packed into batches for GPU training.
# =============================================================================

import time
import numpy as np
from chess_rl.engine import Board
from chess_rl.encoder import encode_state, legal_move_indices, NUM_PLANES, INPUT_SIZE, POLICY_SIZE
from chess_rl.mcts import MCTS

HAS_TORCH = True

# Standard piece material values used for position evaluation heuristics
PIECE_VALUE = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}

def material(board):
    """Calculates material balance from White's perspective (positive = White ahead)."""
    total = 0
    for p in board.squares:
        if p != ".":
            v = PIECE_VALUE[p.upper()]
            total += v if p.isupper() else -v
    return total

def play_game(net, n_sims=30, max_plies=150, temp_moves=16, rng=None, adjudicate=True):
    """
    Plays a complete self-play game and records state-action-outcome training samples.
    
    Args:
        net: Neural network model guiding MCTS search.
        n_sims (int): MCTS simulations per turn.
        max_plies (int): Maximum half-moves before adjudicating.
        temp_moves (int): Number of opening moves to use temperature exploration T=1.
        rng (np.random.RandomState): Random number generator.
        adjudicate (bool): If True, assigns clipped material score if game reaches move cap.
        
    Returns:
        samples (list): List of tuples (state, legal_indices, pi_target, z_outcome).
        info (dict): Game outcome statistics (result, plies, score).
    """
    rng = rng or np.random.RandomState()
    board = Board()
    mcts = MCTS(net, n_sims=n_sims, rng=rng)
    history = []

    # Self-Play move loop
    while True:
        result = board.result()
        if result is not None or board.ply >= max_plies:
            break
            
        # Run MCTS search with root Dirichlet noise
        visits, _ = mcts.search(board, add_noise=True)
        moves = board.legal_moves()
        probs = visits / visits.sum()
        
        # Store state representation (18x8x8 for PyTorch ResNet, flat 1152 for NumPy MLP)
        state_repr = encode_state(board) if HAS_TORCH else encode_state_flat(board)
        history.append((state_repr,
                        np.array(legal_move_indices(board), dtype=np.int32),
                        probs.astype(np.float32), board.turn))
                        
        # Move Selection Strategy:
        if board.ply < temp_moves:
            # Stochastic opening exploration (T = 1)
            choice = rng.choice(len(moves), p=probs)
        else:
            # Deterministic tactical play: pick move with maximum visits (T -> 0)
            top = np.flatnonzero(visits == visits.max())
            choice = rng.choice(top)
        board = board.push(moves[choice])

    # Assign terminal outcome score (White's perspective)
    if result == "1-0":
        white_score = 1.0
    elif result == "0-1":
        white_score = -1.0
    elif result is None and adjudicate:
        # Adjudicate games hitting ply limit using clipped material balance
        white_score = float(np.clip(material(board) / 20.0, -0.5, 0.5))
    else:
        white_score = 0.0  # Draw

    # Align outcome z with player's turn perspective (+1 if side to move won, -1 if lost)
    samples = [(x, idx, p, white_score if turn == "w" else -white_score)
               for x, idx, p, turn in history]
    info = {"result": result or "cap", "plies": board.ply, "white_score": white_score}
    return samples, info

def make_batch(samples):
    """
    Assembles a list of sample tuples into dense, contiguous NumPy arrays
    ready for GPU tensor transfer.
    
    Returns:
        x    (np.ndarray): Input states of shape (B, 18, 8, 8) or (B, 1152).
        mask (np.ndarray): Boolean legality masks of shape (B, 4168).
        pi   (np.ndarray): Target policy probability vectors of shape (B, 4168).
        z    (np.ndarray): Target outcome scalars of shape (B,).
    """
    B = len(samples)
    if HAS_TORCH:
        x = np.empty((B, NUM_PLANES, 8, 8), dtype=np.float32)
    else:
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

if __name__ == "__main__":
    from chess_rl.model import TorchPolicyValueNet, DEVICE
    net = TorchPolicyValueNet(device=DEVICE)
    # Smoke test: play 1 self-play game
    t0 = time.time()
    samples, info = play_game(net, n_sims=10, max_plies=20)
    print(f"Generated {len(samples)} samples in {time.time() - t0:.2f}s | Result: {info['result']}, Plies: {info['plies']}")

