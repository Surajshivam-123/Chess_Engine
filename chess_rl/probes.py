"""
Concept Probing and Interpretability Framework for AlphaZero Chess Networks.
Inspired by McGrath et al. (PNAS 2022): 'Acquisition of chess knowledge in AlphaZero'.

This module extracts intermediate layer representations from ChessResNet
and trains linear probes to evaluate the emergence of strategic and tactical
chess concepts across training iterations.
"""

import numpy as np
import torch
import torch.nn.functional as F
from chess_rl.engine import Board
from chess_rl.encoder import encode_state, NUM_PLANES
from chess_rl.model import TorchPolicyValueNet, DEVICE

PIECE_VALUE = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}

# -----------------------------------------------------------------------------
# 1. Ground-Truth Concept Extractors
# -----------------------------------------------------------------------------

def extract_concept_in_check(board):
    """Binary: Is the active player's King in check?"""
    return 1.0 if board.in_check() else 0.0

def extract_concept_material(board):
    """Continuous: Material advantage from active player's perspective."""
    tot = 0
    for p in board.squares:
        if p != ".":
            val = PIECE_VALUE[p.upper()]
            is_friendly = p.isupper() if board.turn == "w" else p.islower()
            tot += val if is_friendly else -val
    return float(tot)

def extract_concept_bishop_pair(board):
    """Binary: Does the active player possess two or more bishops?"""
    b_char = "B" if board.turn == "w" else "b"
    count = sum(1 for p in board.squares if p == b_char)
    return 1.0 if count >= 2 else 0.0

def extract_concept_queen_present(board):
    """Binary: Does the active player have a Queen on the board?"""
    q_char = "Q" if board.turn == "w" else "q"
    return 1.0 if q_char in board.squares else 0.0

def extract_concept_passed_pawn(board):
    """Binary: Does the active player have a passed pawn?"""
    p_char = "P" if board.turn == "w" else "p"
    opp_p_char = "p" if board.turn == "w" else "P"
    friendly_pawns = [i for i, p in enumerate(board.squares) if p == p_char]

    for sq in friendly_pawns:
        col = sq % 8
        row = sq // 8
        # Check files (col-1, col, col+1) in front of pawn
        is_passed = True
        for enemy_sq in [i for i, p in enumerate(board.squares) if p == opp_p_char]:
            e_col = enemy_sq % 8
            e_row = enemy_sq // 8
            if abs(e_col - col) <= 1:
                # In this engine: row 0 is rank 8, row 7 is rank 1.
                # White pawns advance toward row 0 (decreasing row index).
                # Black pawns advance toward row 7 (increasing row index).
                if board.turn == "w" and e_row < row:
                    is_passed = False
                    break
                elif board.turn == "b" and e_row > row:
                    is_passed = False
                    break
        if is_passed:
            return 1.0
    return 0.0

def extract_concept_knight_fork(board):
    """Binary: Can any friendly knight attack 2 or more major/minor pieces?"""
    n_char = "N" if board.turn == "w" else "n"
    opp_color = "b" if board.turn == "w" else "w"
    knights = [i for i, p in enumerate(board.squares) if p == n_char]
    offsets = [-17, -15, -10, -6, 6, 10, 15, 17]

    for k_sq in knights:
        r, c = k_sq // 8, k_sq % 8
        valuable_targets = 0
        for off in offsets:
            t = k_sq + off
            if 0 <= t < 64 and abs((t // 8) - r) <= 2 and abs((t % 8) - c) <= 2:
                target_p = board.squares[t]
                if target_p != ".":
                    is_opp = target_p.islower() if board.turn == "w" else target_p.isupper()
                    # King and any minor/major piece (Queen, Rook, Bishop, Knight) count as valuable targets
                    if is_opp and (target_p.upper() == "K" or PIECE_VALUE[target_p.upper()] >= 3):
                        valuable_targets += 1
        if valuable_targets >= 2:
            return 1.0
    return 0.0

CONCEPTS = {
    "material_balance": {"type": "regression", "fn": extract_concept_material},
    "in_check": {"type": "classification", "fn": extract_concept_in_check},
    "bishop_pair": {"type": "classification", "fn": extract_concept_bishop_pair},
    "queen_active": {"type": "classification", "fn": extract_concept_queen_present},
    "passed_pawn": {"type": "classification", "fn": extract_concept_passed_pawn},
    "knight_fork": {"type": "classification", "fn": extract_concept_knight_fork}
}

# -----------------------------------------------------------------------------
# 2. Diverse Concept Dataset Generation
# -----------------------------------------------------------------------------

def generate_probe_dataset(n_samples=120, seed=42):
    """
    Generates a deduplicated, shuffled set of diverse chess board positions across
    openings, middlegames, tactical forks, and endgames.
    """
    rng = np.random.RandomState(seed)
    boards = []
    seen_keys = set()

    # Curated tactical, endgame, and opening seed positions
    seeds = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r1bqk2r/pppp1ppp/2n5/4P3/1bB1n3/2N2N2/PPP2PPP/R1BQK2R b KQkq - 0 6",
        "r2qkb1r/pp2pppp/2n2n2/3p4/3P2b1/2NB1N2/PPP2PPP/R1BQK2R w KQkq - 3 7",
        "r1bq1rk1/ppp2ppp/2np4/2b1p3/2B1P1n1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 40",
        "8/5pk1/7p/8/8/5QP1/8/6K1 w - - 0 35",
        "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1",
        "r3k2r/pbppqppp/1pn2n2/4p3/1bPPP3/2N2N2/PP1BBPPP/R2QK2R w KQkq - 0 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ]

    for s in seeds:
        b = Board(s)
        if b.key() not in seen_keys:
            seen_keys.add(b.key())
            boards.append(b)

    # Generate deduplicated rollouts up to 45 plies to capture endgames, checks, passed pawns
    while len(boards) < n_samples:
        b = Board(rng.choice(seeds))
        plies = rng.randint(2, 45)
        for _ in range(plies):
            moves = b.legal_moves()
            if not moves or b.is_game_over():
                break
            b = b.push(moves[rng.choice(len(moves))])
            if len(boards) < n_samples and rng.rand() < 0.45:
                k = b.key()
                if k not in seen_keys:
                    seen_keys.add(k)
                    boards.append(b)

    perm = rng.permutation(len(boards))
    return [boards[i] for i in perm[:n_samples]]

# -----------------------------------------------------------------------------
# 3. Layer Activation Extraction & Linear Probing
# -----------------------------------------------------------------------------

def extract_features_for_boards(net, boards, batch_size=128):
    """
    Extracts Global Average Pooled activations from each network layer
    (trunk_in and block_1..block_N) in memory-bounded minibatches.
    """
    net.model.eval()
    gap_chunks = {}
    with torch.inference_mode():
        for start in range(0, len(boards), batch_size):
            chunk_boards = boards[start:start + batch_size]
            tensors = [encode_state(b) for b in chunk_boards]
            x_batch = torch.from_numpy(np.array(tensors, dtype=np.float32)).to(net.device)
            activations = net.model.extract_layer_representations(x_batch)
            for layer_name, tensor in activations.items():
                gap = F.adaptive_avg_pool2d(tensor, (1, 1)).squeeze(-1).squeeze(-1).cpu().numpy()
                gap_chunks.setdefault(layer_name, []).append(gap)

    return {k: np.concatenate(v, axis=0) for k, v in gap_chunks.items()}

def fit_linear_probe(X, y, concept_type="classification", alpha=1.0, test_ratio=0.25, seed=None):
    """
    Fits a linear probe with L2 (Ridge) regularization and returns evaluation score:
      - Classification: Accuracy on holdout set.
      - Regression: R^2 correlation score on holdout set.
    """
    N = len(X)
    if seed is not None:
        perm = np.random.RandomState(seed).permutation(N)
        X = X[perm]
        y = y[perm]
    split_idx = int(N * (1.0 - test_ratio))

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Add bias column
    X_train_b = np.hstack([X_train, np.ones((len(X_train), 1))])
    X_test_b = np.hstack([X_test, np.ones((len(X_test), 1))])

    # Closed-form Ridge Regression: w = (X^T X + alpha * I)^(-1) X^T y
    d = X_train_b.shape[1]
    reg_matrix = alpha * np.eye(d)
    reg_matrix[-1, -1] = 0.0  # Do not regularize bias
    
    try:
        w = np.linalg.solve(X_train_b.T @ X_train_b + reg_matrix, X_train_b.T @ y_train)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(X_train_b.T @ X_train_b + reg_matrix) @ (X_train_b.T @ y_train)

    y_pred = X_test_b @ w

    if concept_type == "classification":
        pred_labels = (y_pred >= 0.5).astype(float)
        score = float(np.mean(pred_labels == y_test))
    else:
        # R^2 score for regression
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        score = float(1.0 - (ss_res / (ss_tot + 1e-8)))
        score = max(-1.0, min(1.0, score))  # Clip between -1 and 1

    return score

# -----------------------------------------------------------------------------
# 4. End-to-End Probing Suite
# -----------------------------------------------------------------------------

def run_concept_probes(net, boards=None, n_samples=100, concepts=None):
    """
    Runs full linear probe analysis across all ResNet blocks for a given network.
    
    Returns:
        results (dict): {concept_name: {layer_name: probe_score}}
    """
    if boards is None:
        boards = generate_probe_dataset(n_samples=n_samples)

    if concepts is None:
        concepts = CONCEPTS

    features = extract_features_for_boards(net, boards)
    results = {}

    for concept_name, c_info in concepts.items():
        y = np.array([c_info["fn"](b) for b in boards], dtype=np.float32)
        results[concept_name] = {}
        for layer_name, X in features.items():
            score = fit_linear_probe(X, y, concept_type=c_info["type"])
            results[concept_name][layer_name] = score

    return results


def run_detailed_concept_probes(net, boards=None, n_samples=600, seeds=(0, 1, 2, 3, 4), concepts=None):
    """
    Runs multi-split linear probing with majority-class / mean-predictor baselines
    and mean +/- std across holdout splits.
    """
    if boards is None:
        boards = generate_probe_dataset(n_samples=n_samples, seed=42)
    if concepts is None:
        concepts = CONCEPTS

    features = extract_features_for_boards(net, boards)
    summary = {"n_samples": len(boards), "concepts": {}}

    for concept_name, c_info in concepts.items():
        y = np.array([c_info["fn"](b) for b in boards], dtype=np.float32)
        ctype = c_info["type"]
        if ctype == "classification":
            pos_rate = float(np.mean(y >= 0.5))
            majority_baseline = max(pos_rate, 1.0 - pos_rate)
        else:
            pos_rate = None
            majority_baseline = 0.0  # Mean predictor R^2 = 0.0

        layers_out = {}
        for layer_name, X in features.items():
            split_scores = [
                fit_linear_probe(X, y, concept_type=ctype, seed=s)
                for s in seeds
            ]
            layers_out[layer_name] = {
                "mean": float(np.mean(split_scores)),
                "std": float(np.std(split_scores)),
            }

        summary["concepts"][concept_name] = {
            "type": ctype,
            "positive_rate": pos_rate,
            "baseline": float(majority_baseline),
            "layers": layers_out,
        }
    return summary

if __name__ == "__main__":
    net = TorchPolicyValueNet(device=DEVICE)
    print(f"Testing Concept Probing Pipeline on {DEVICE}...")
    boards = generate_probe_dataset(n_samples=60)
    print(f"Generated {len(boards)} diverse probe board positions.")
    results = run_concept_probes(net, boards=boards)
    for c_name, layer_scores in results.items():
        print(f"Concept: {c_name:<16} | Scores: " +
              " ".join([f"{k}: {v:.2f}" for k, v in layer_scores.items()]))
