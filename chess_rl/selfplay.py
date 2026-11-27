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
from chess_rl.encoder import encode_state, encode_state_flat, legal_move_indices, NUM_PLANES, INPUT_SIZE, POLICY_SIZE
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

def normalized_material(board):
    """Calculates material balance from the active mover's perspective in [-1, +1]."""
    mat = material(board)
    mat_active = mat if board.turn == "w" else -mat
    return float(np.clip(mat_active / 15.0, -1.0, 1.0))

def compute_threat_map(board):
    """
    Calculates an 8x8 binary float map indicating which friendly pieces
    are under direct attack by the opponent (from side-to-move's perspective).
    """
    enemy_is_white = (board.turn != "w")
    threat = np.zeros((8, 8), dtype=np.float32)
    for sq in range(64):
        piece = board.squares[sq]
        if piece != ".":
            is_friendly = piece.isupper() if board.turn == "w" else piece.islower()
            if is_friendly and board.is_attacked(sq, enemy_is_white):
                # Mirror vertically if Black's turn to match canonical perspective
                row = (sq ^ 56) // 8 if board.turn == "b" else sq // 8
                col = (sq ^ 56) % 8 if board.turn == "b" else sq % 8
                threat[row, col] = 1.0
    return threat

def policy_entropy(probs):
    """Computes Shannon entropy H(p) over legal move distributions."""
    p = probs[probs > 1e-6]
    return float(-np.sum(p * np.log(p))) if len(p) > 0 else 0.0

class CriticalStateArchive:
    """
    Archive buffer of critical, high-entropy, or tactical chess positions
    for Go-Exploit targeted search control (Trudeau & Bowling, AAMAS 2023).
    """
    def __init__(self, capacity=500):
        self.capacity = capacity
        self.states = []
        self._seed_default_tactics()

    def _seed_default_tactics(self):
        # Curated canonical opening gambits and sharp middlegame tactical positions
        seeds = [
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
            "r1bqk2r/pppp1ppp/2n5/4P3/1bB1n3/2N2N2/PPP2PPP/R1BQK2R b KQkq - 0 6",
            "r2qkb1r/pp2pppp/2n2n2/3p4/3P2b1/2NB1N2/PPP2PPP/R1BQK2R w KQkq - 3 7",
            "r1bq1rk1/ppp2ppp/2np4/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
            "r3k2r/pbppqppp/1pn2n2/4p3/1bPPP3/2N2N2/PP1BBPPP/R2QK2R w KQkq - 0 8"
        ]
        for fen in seeds:
            self.add(fen)

    def add(self, fen):
        if len(self.states) >= self.capacity:
            self.states.pop(0)
        self.states.append(fen)

    def sample(self, rng=None):
        if not self.states:
            return None
        rng = rng or np.random.RandomState()
        return rng.choice(self.states)

def play_game(net, n_sims=30, max_plies=150, temp_moves=16, rng=None, adjudicate=True,
              archive=None, reseeding_prob=0.0, playout_cap_prob=0.0, fast_sims=8,
              use_graph=True, contempt=0.0, collect_aux=True, eval_batch_size=1):
    """
    Plays a complete self-play game and records state-action-outcome training samples.
    
    Supports:
        - Research Gap 1: Categorical WDL outcome assignment & contempt-guided MCTS.
        - Research Gap 2: Monte Carlo Graph Search (MCGS) transposition DAGs.
        - Research Gap 3: Dense Auxiliary targets (material delta and spatial threat map).
        - Research Gap 4: Go-Exploit archive reseeding and playout-cap randomization.
    """
    rng = rng or np.random.RandomState()

    # Research Gap 4: Go-Exploit Reseeding from Critical State Archive
    if archive is not None and reseeding_prob > 0.0 and rng.rand() < reseeding_prob:
        sampled_fen = archive.sample(rng)
        board = Board(sampled_fen) if sampled_fen else Board()
    else:
        board = Board()

    mcts = MCTS(
        net,
        n_sims=n_sims,
        use_graph=use_graph,
        contempt=contempt,
        rng=rng,
        eval_batch_size=eval_batch_size,
    )
    history = []

    # Self-Play move loop
    while True:
        result = board.result()
        if result is not None or board.ply >= max_plies:
            break

        # Research Gap 4: Playout-Cap Randomization (fast rollouts vs deep search)
        is_fast_rollout = False
        if playout_cap_prob > 0.0 and rng.rand() < playout_cap_prob:
            is_fast_rollout = True
            current_sims = fast_sims
        else:
            current_sims = n_sims

        mcts.n_sims = current_sims
        visits, _ = mcts.search(board, add_noise=True)
        moves = board.legal_moves()
        sum_v = visits.sum()
        probs = visits / sum_v if sum_v > 0 else np.ones(len(moves)) / max(1, len(moves))

        # Check for high-entropy critical state to archive
        ent = policy_entropy(probs)
        if archive is not None and ent > 1.6 and board.ply > 4:
            archive.add(board.fen())

        # Only store training samples from full-depth searches (playout-cap efficiency)
        if not is_fast_rollout:
            state_repr = encode_state(board) if HAS_TORCH else encode_state_flat(board)
            aux_mat = normalized_material(board) if collect_aux else 0.0
            aux_threat = compute_threat_map(board) if collect_aux else np.zeros((8, 8), dtype=np.float32)
            history.append({
                "state": state_repr,
                "legal_indices": np.array(legal_move_indices(board), dtype=np.int32),
                "probs": probs.astype(np.float32),
                "turn": board.turn,
                "mat": aux_mat,
                "threat": aux_threat
            })

        # Move Selection Strategy:
        if board.ply < temp_moves:
            choice = rng.choice(len(moves), p=probs)
        else:
            top = np.flatnonzero(visits == visits.max())
            choice = rng.choice(top)
        board = board.push(moves[choice])

    # Assign terminal outcome score (White's perspective)
    if result == "1-0":
        white_score = 1.0
        white_wdl = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif result == "0-1":
        white_score = -1.0
        white_wdl = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    elif result is None and adjudicate:
        # Adjudicate games hitting ply limit using clipped material balance
        mat_bal = material(board)
        white_score = float(np.clip(mat_bal / 20.0, -0.5, 0.5))
        # Continuous WDL allocation based on material advantage
        w_p = float(np.clip(0.33 + (white_score * 0.6), 0.0, 1.0))
        l_p = float(np.clip(0.33 - (white_score * 0.6), 0.0, 1.0))
        d_p = max(0.0, 1.0 - (w_p + l_p))
        white_wdl = np.array([w_p, d_p, l_p], dtype=np.float32)
    else:
        white_score = 0.0  # Draw
        white_wdl = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # Invert WDL perspective for Black moves: [Win, Draw, Loss] -> [Loss, Draw, Win]
    black_wdl = np.array([white_wdl[2], white_wdl[1], white_wdl[0]], dtype=np.float32)

    samples = []
    for h in history:
        turn = h["turn"]
        z = white_score if turn == "w" else -white_score
        wdl = white_wdl if turn == "w" else black_wdl
        samples.append((h["state"], h["legal_indices"], h["probs"], z, wdl, h["mat"], h["threat"]))

    info = {"result": result or "cap", "plies": board.ply, "white_score": white_score}
    return samples, info

def make_batch(samples, return_aux=False):
    """
    Assembles a list of sample tuples into dense, contiguous NumPy arrays.
    
    If return_aux=False:
        Returns: (x, mask, pi, z)
    If return_aux=True:
        Returns: (x, mask, pi, z, wdl, mat, threat)
    """
    B = len(samples)
    if HAS_TORCH:
        x = np.empty((B, NUM_PLANES, 8, 8), dtype=np.float32)
    else:
        x = np.empty((B, INPUT_SIZE), dtype=np.float32)
    mask = np.zeros((B, POLICY_SIZE), dtype=bool)
    pi = np.zeros((B, POLICY_SIZE), dtype=np.float32)
    z = np.empty(B, dtype=np.float32)
    wdl = np.zeros((B, 3), dtype=np.float32)
    mat = np.zeros(B, dtype=np.float32)
    threat = np.zeros((B, 8, 8), dtype=np.float32)

    for i, item in enumerate(samples):
        # Handle both legacy 4-tuples and enriched 7-tuples
        xi = item[0]
        idx = item[1]
        probs = item[2]
        zi = item[3]

        x[i] = xi
        mask[i, idx] = True
        pi[i, idx] = probs
        z[i] = zi

        if len(item) >= 7:
            wdl[i] = item[4]
            mat[i] = item[5]
            threat[i] = item[6]
        else:
            # Reconstruct default WDL from z
            if zi > 0.33:
                wdl[i] = [1.0, 0.0, 0.0]
            elif zi < -0.33:
                wdl[i] = [0.0, 0.0, 1.0]
            else:
                wdl[i] = [0.0, 1.0, 0.0]
            mat[i] = 0.0
            threat[i] = 0.0

    if return_aux:
        return x, mask, pi, z, wdl, mat, threat
    return x, mask, pi, z

if __name__ == "__main__":
    from chess_rl.model import TorchPolicyValueNet, DEVICE
    net = TorchPolicyValueNet(device=DEVICE)
    # Smoke test: play 1 self-play game
    t0 = time.time()
    samples, info = play_game(net, n_sims=10, max_plies=20)
    print(f"Generated {len(samples)} samples in {time.time() - t0:.2f}s | Result: {info['result']}, Plies: {info['plies']}")

