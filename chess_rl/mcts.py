# =============================================================================
# Cell 5: Monte Carlo Tree Search (MCTS)
# =============================================================================
# Purpose:
#   Implements AlphaZero-style Monte Carlo Tree Search guided by neural network priors
#   and position evaluations using the PUCT selection formula.
#
# The 4 Steps of MCTS (executed for each simulation):
#   1. Selection:
#      - Start at root. Descend tree by selecting the action maximizing PUCT:
#        a* = argmax [ Q(s, a) + U(s, a) ]
#        where U(s, a) = c_puct * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))
#      - Balances exploiting high estimated value Q against exploring actions with
#        high prior probability P but low visit count N.
#   2. Expansion:
#      - When reaching an unexpanded non-terminal leaf, expand it using legal moves.
#   3. Evaluation:
#      - Query neural network on GPU for legal move priors P(s, a) and position value v in [-1, +1].
#      - If leaf is terminal, use exact game outcome (+1 win, -1 loss, 0 draw).
#   4. Backpropagation:
#      - Walk backward up the search path to the root.
#      - Invert value perspective at each ply: parent_v = -v (two-player zero-sum game).
#      - Increment visit count N(s, a) and update mean value Q(s, a) = W(s, a) / N(s, a).
# =============================================================================

import math
import numpy as np
from chess_rl.engine import Board, move_to_uci
from chess_rl.encoder import value_for_player

class Node:
    """
    Represents a single state in the MCTS search tree.
    
    Attributes:
        board (Board): The position at this node.
        parent (Node): Parent node in the search tree.
        move (tuple): Move that transitioned parent into this node.
        children (dict): Mapping move -> child Node.
        legal_moves (list): Legal moves available at this position.
        priors (dict): Mapping move -> prior probability P(s, a) from neural net.
        N (dict): Mapping move -> visit count N(s, a).
        W (dict): Mapping move -> cumulative action value W(s, a).
        Q (dict): Mapping move -> mean action value Q(s, a) = W / N.
        is_expanded (bool): True if node has been evaluated and expanded.
        terminal (bool): True if game has finished at this position.
        terminal_val (float): Outcome value if terminal (+1, -1, 0), else None.
    """
    def __init__(self, board, parent=None, move=None):
        self.board = board
        self.parent = parent
        self.move = move
        self.children = {}
        self.legal_moves = board.legal_moves()
        self.priors = None
        self.N = {m: 0 for m in self.legal_moves}
        self.W = {m: 0.0 for m in self.legal_moves}
        self.Q = {m: 0.0 for m in self.legal_moves}
        self.is_expanded = False
        self.terminal = board.is_game_over()
        self.terminal_val = None
        if self.terminal:
            self.terminal_val = value_for_player(board.result(), board)

    def expand(self, priors):
        """Initializes move priors P(s, a) and marks node as expanded."""
        self.is_expanded = True
        self.priors = {m: p for m, p in zip(self.legal_moves, priors)}

    def select(self, c_puct):
        """
        Selects the legal move maximizing the PUCT formula:
            Score = Q(s, a) + c_puct * P(s, a) * (sqrt(total_N) / (1 + N(s, a)))
        """
        total_n = sum(self.N.values())
        sqrt_total = np.sqrt(max(1, total_n))

        best_score = -1e9
        best_move = None
        for m in self.legal_moves:
            n = self.N[m]
            q = self.Q[m]
            p = self.priors[m]
            # Exploration bonus U(s, a)
            u = c_puct * p * (sqrt_total / (1.0 + n))
            score = q + u
            if score > best_score:
                best_score = score
                best_move = m
        return best_move

class MCTS:
    """
    Monte Carlo Tree Search engine.
    
    Args:
        net: Neural network model for evaluating positions.
        n_sims (int): Number of MCTS simulations per search.
        c_puct (float): Exploration constant scaling U(s, a).
        dirichlet_alpha (float): Shape parameter for root Dirichlet noise (alpha=0.3 for chess).
        dirichlet_eps (float): Mixing weight for Dirichlet noise (25% noise, 75% prior).
        rng (np.random.RandomState): Random generator for reproducibility.
    """
    def __init__(self, net, n_sims=50, c_puct=1.5, dirichlet_alpha=0.3,
                 dirichlet_eps=0.25, rng=None):
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng or np.random.RandomState()

    def search(self, board, add_noise=False):
        """
        Executes MCTS simulations starting from `board`.
        
        Args:
            board (Board): Root board position.
            add_noise (bool): If True, injects Dirichlet exploration noise into root priors
                              (used during self-play data collection).
                              
        Returns:
            visits (np.ndarray): Visit counts N for each legal move at root.
            root_value (float): Estimated position evaluation from root player's perspective.
        """
        moves = board.legal_moves()
        if not moves:
            return np.zeros(0, dtype=np.int32), 0.0

        root = Node(board)
        priors, root_v = self.net.predict_board(board)
        
        # Inject Dirichlet noise into root node during self-play to ensure opening diversity
        if add_noise and len(moves) > 0:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(moves))
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
        root.expand(priors)

        for _ in range(self.n_sims):
            node = root
            path = [node]
            moves_taken = []

            # 1. Selection: Walk down tree using PUCT until an unexpanded or terminal leaf
            while node.is_expanded and not node.terminal:
                move = node.select(self.c_puct)
                moves_taken.append(move)
                if move not in node.children:
                    next_board = node.board.push(move)
                    node.children[move] = Node(next_board, parent=node, move=move)
                node = node.children[move]
                path.append(node)

            # 2. Evaluation & Expansion: Evaluate leaf node
            if node.terminal:
                v = node.terminal_val
            else:
                priors, v = self.net.predict_board(node.board)
                node.expand(priors)

            # 3. Backpropagation: Walk back up tree, inverting value perspective at each ply
            for i in range(len(moves_taken) - 1, -1, -1):
                parent = path[i]
                move = moves_taken[i]
                parent_v = -v  # Perspective inversion: My win is opponent's loss
                parent.N[move] += 1
                parent.W[move] += parent_v
                parent.Q[move] = parent.W[move] / parent.N[move]
                v = parent_v

        # Aggregate root statistics
        visits = np.array([root.N[m] for m in moves], dtype=np.int32)
        total_visits = visits.sum()
        root_value = float(sum(root.W[m] for m in moves) / total_visits) if total_visits > 0 else float(root_v)
        return visits, root_value

if __name__ == "__main__":
    from chess_rl.model import TorchPolicyValueNet, DEVICE
    net = TorchPolicyValueNet(device=DEVICE)
    # Tactical Sanity Check: Solve Back-Rank Mate-in-One
    mate_board = Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    mcts_checker = MCTS(net, n_sims=80, rng=np.random.RandomState(42))
    visits, root_val = mcts_checker.search(mate_board)
    best_move = move_to_uci(mate_board.legal_moves()[int(np.argmax(visits))])
    print(f"Mate-in-One Test: Found move '{best_move}' (Expected: 'a1a8'), Root Value: {root_val:.2f}")
    assert best_move == "a1a8", f"Expected a1a8, got {best_move}"
    print("MCTS Search Logic Verified!")

