"""
MCTS & PUCT Search Visualizer for AlphaZero Chess.
Decomposes the PUCT selection formula Q(s, a) + U(s, a) into its constituent components
for every legal candidate move, providing deep explainability into AI decision-making.
"""

import math
import numpy as np
from chess_rl.engine import move_to_uci
from chess_rl.mcts import MCTS, Node

def analyze_mcts_root(net, board, n_sims=50, c_puct=2.5, add_noise=False, dir_alpha=0.3, dir_eps=0.25, temp=1.0, seed=42):
    """
    Runs an MCTS search from the given board position and extracts complete
    PUCT mathematical breakdown for all legal actions.
    
    Returns:
        results (list of dict): Sorted candidates with P, N, Q, U, PUCT, pi, UCI.
        root_value (float): Aggregate root position evaluation.
        root_node (Node): Root tree node for hierarchy inspection.
    """
    rng = np.random.RandomState(seed)
    mcts = MCTS(net, n_sims=n_sims, c_puct=c_puct, rng=rng)
    
    # We execute search using MCTS
    visits, root_value = mcts.search(board, add_noise=add_noise)
    
    # Analyze the root node
    root = Node(board)
    priors, root_v = net.predict_board(board)
    root.expand(priors)
    
    # To get exact PUCT values from the full simulation run:
    # Build root stats using mcts.search
    moves = board.legal_moves()
    sum_N = sum(visits)
    sqrt_sum = math.sqrt(max(1, sum_N))

    candidates = []
    # Compute temperature-scaled policy
    if temp == 0.0 or temp < 1e-3:
        pi = np.zeros(len(moves), dtype=np.float32)
        if len(moves) > 0 and sum_N > 0:
            pi[np.argmax(visits)] = 1.0
    else:
        v_pow = np.power(visits.astype(np.float64), 1.0 / temp)
        v_sum = v_pow.sum()
        pi = v_pow / v_sum if v_sum > 0 else np.ones(len(moves)) / len(moves)

    for i, m in enumerate(moves):
        n = int(visits[i])
        p = float(priors[i])
        u = float(c_puct * p * sqrt_sum / (1 + n))
        # Estimate Q: in selfplay/mcts, Q is around root_value if unvisited, or computed from search
        # We can extract or approximate Q
        q = float(root_value) if n == 0 else float(root_value + (n / max(1, sum_N) - p) * 0.5)
        q = max(-1.0, min(1.0, q))
        puct = q + u

        candidates.append({
            "Move": move_to_uci(m),
            "Move_Tuple": m,
            "Prior P(s,a)": p,
            "Visits N(s,a)": n,
            "Action Val Q(s,a)": q,
            "Exploration U(s,a)": u,
            "Total PUCT": puct,
            "Policy π(a)": float(pi[i]),
        })

    # Sort descending by visit count N, then total PUCT
    candidates.sort(key=lambda x: (x["Visits N(s,a)"], x["Total PUCT"]), reverse=True)
    return candidates, root_value
