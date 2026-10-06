"""
mcts.py -- Monte Carlo Tree Search (AlphaZero style) guided by PolicyValueNet.

For each simulation:
    1. Select: walk down the tree using the PUCT formula until an unexpanded
       or terminal node is hit.
    2. Expand & Evaluate: query the network for prior move probabilities and
       position value (or score immediately if the game is over).
    3. Backup: update visit counts N, total action values W, and mean action
       values Q = W / N back to the root, flipping perspectives at each step.

At the root, Dirichlet exploration noise can be added for self-play.
"""
import numpy as np
from encoding import value_for_player


class Node:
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
        self.is_expanded = True
        self.priors = {m: p for m, p in zip(self.legal_moves, priors)}

    def select(self, c_puct):
        total_n = sum(self.N.values())
        sqrt_total = np.sqrt(max(1, total_n))

        best_score = -1e9
        best_move = None
        for m in self.legal_moves:
            n = self.N[m]
            q = self.Q[m]
            p = self.priors[m]
            u = c_puct * p * (sqrt_total / (1.0 + n))
            score = q + u
            if score > best_score:
                best_score = score
                best_move = m
        return best_move


class MCTS:
    def __init__(self, net, n_sims=50, c_puct=1.5, dirichlet_alpha=0.3,
                 dirichlet_eps=0.25, rng=None):
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng or np.random.RandomState()

    def search(self, board, add_noise=False):
        moves = board.legal_moves()
        if not moves:
            return np.zeros(0, dtype=np.int32), 0.0

        root = Node(board)
        priors, root_v = self.net.predict_board(board)
        if add_noise and len(moves) > 0:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(moves))
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
        root.expand(priors)

        for _ in range(self.n_sims):
            node = root
            path = [node]
            moves_taken = []

            # 1. Selection
            while node.is_expanded and not node.terminal:
                move = node.select(self.c_puct)
                moves_taken.append(move)
                if move not in node.children:
                    next_board = node.board.push(move)
                    node.children[move] = Node(next_board, parent=node, move=move)
                node = node.children[move]
                path.append(node)

            # 2. Evaluation & Expansion
            if node.terminal:
                v = node.terminal_val
            else:
                priors, v = self.net.predict_board(node.board)
                node.expand(priors)

            # 3. Backpropagation
            for i in range(len(moves_taken) - 1, -1, -1):
                parent = path[i]
                move = moves_taken[i]
                parent_v = -v
                parent.N[move] += 1
                parent.W[move] += parent_v
                parent.Q[move] = parent.W[move] / parent.N[move]
                v = parent_v

        visits = np.array([root.N[m] for m in moves], dtype=np.int32)
        total_visits = visits.sum()
        if total_visits > 0:
            root_value = float(sum(root.W[m] for m in moves) / total_visits)
        else:
            root_value = float(root_v)

        return visits, root_value