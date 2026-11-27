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

import inspect
import math
import numpy as np
from chess_rl.engine import Board, move_to_uci
from chess_rl.encoder import value_for_player


def _supports_wdl(net):
    """Returns True if `net.predict_board` supports and has an active WDL head."""
    if not getattr(net, "has_wdl_head", True):
        return False
    predict_fn = getattr(net, "predict_board", None)
    if predict_fn is None:
        return False
    try:
        return "return_wdl" in inspect.signature(predict_fn).parameters
    except (TypeError, ValueError):
        return False


def _terminal_wdl(terminal_val):
    if terminal_val > 0:
        return {"win": 1.0, "draw": 0.0, "loss": 0.0}
    if terminal_val < 0:
        return {"win": 0.0, "draw": 0.0, "loss": 1.0}
    return {"win": 0.0, "draw": 1.0, "loss": 0.0}

class Node:
    """
    Represents a single state in the MCTS / MCGS search structure.
    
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
        wdl (dict): Categorical Win-Draw-Loss probabilities (win, draw, loss).
        is_expanded (bool): True if node has been evaluated and expanded.
        terminal (bool): True if game has finished at this position.
        terminal_val (float): Outcome value if terminal (+1, -1, 0), else None.
    """
    def __init__(self, board, parent=None, move=None):
        self.board = board
        self.key = board.key()
        self.parent = parent
        self.move = move
        self.children = {}
        self.legal_moves = board.legal_moves()
        self.priors = None
        self.wdl = None
        self.N = {m: 0 for m in self.legal_moves}
        self.W = {m: 0.0 for m in self.legal_moves}
        self.Q = {m: 0.0 for m in self.legal_moves}
        self.is_expanded = False
        self.terminal = board.is_game_over()
        self.terminal_val = None
        self._leaf_v = None
        if self.terminal:
            self.terminal_val = value_for_player(board.result(), board)
            self.wdl = _terminal_wdl(self.terminal_val)

    def expand(self, priors):
        """Initializes move priors P(s, a) and marks node as expanded."""
        self.is_expanded = True
        self.priors = {m: p for m, p in zip(self.legal_moves, priors)}

    def select(self, c_puct, contempt=0.0):
        """
        Selects the legal move maximizing the PUCT formula with optional draw contempt:
            Score = (Q(s, a) + contempt * P_draw) + c_puct * P(s, a) * (sqrt(total_N) / (1 + N(s, a)))
        """
        total_n = sum(self.N.values())
        sqrt_total = math.sqrt(max(1, total_n))

        best_score = -1e9
        best_move = None
        for m in self.legal_moves:
            n = self.N[m]
            q = self.Q[m]
            p = self.priors[m]

            # Research Gap 1: Contempt factor adjusting draw attractiveness
            effective_q = q
            if contempt != 0.0 and m in self.children:
                child = self.children[m]
                if getattr(child, 'wdl', None) is not None:
                    draw_prob = child.wdl.get("draw", 0.0)
                    effective_q = q + contempt * draw_prob

            # Exploration bonus U(s, a)
            u = c_puct * p * (sqrt_total / (1.0 + n))
            score = effective_q + u
            if score > best_score:
                best_score = score
                best_move = m
        return best_move

class MCTS:
    """
    Monte Carlo Tree Search engine supporting Monte Carlo Graph Search (MCGS),
    transposition table caching, and contempt-guided PUCT.
    
    Args:
        net: Neural network model for evaluating positions.
        n_sims (int): Number of MCTS simulations per search.
        c_puct (float): Exploration constant scaling U(s, a).
        dirichlet_alpha (float): Shape parameter for root Dirichlet noise (alpha=0.3 for chess).
        dirichlet_eps (float): Mixing weight for Dirichlet noise (25% noise, 75% prior).
        use_graph (bool): If True, merges transpositions into a Directed Acyclic Graph (MCGS).
        contempt (float): Root-player draw contempt parameter in [-1, +1] (+ = draw seeking,
                          - = draw averse); automatically inverted on opponent plies.
        rng (np.random.RandomState): Random generator for reproducibility.
    """
    def __init__(self, net, n_sims=50, c_puct=1.5, dirichlet_alpha=0.3,
                 dirichlet_eps=0.25, use_graph=True, contempt=0.0, rng=None,
                 max_depth=120, eval_batch_size=1):
        self.net = net
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.use_graph = use_graph
        self.contempt = contempt
        self.rng = rng or np.random.RandomState()
        self.max_depth = max_depth
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.last_stats = {}
        self.last_root_wdl = None

    def search(self, board, add_noise=False):
        """
        Executes MCTS/MCGS simulations starting from `board`.
        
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
        # In MCGS DAG, transpositions are indexed by (search_depth, key, rep_count, fifty_move_draw)
        # so merging only occurs at the same depth level with matching repetition/50-move state.
        tt = {(0, root.key, board.repetition_count(), board.halfmove >= 100): root} if self.use_graph else {}
        self.stats = {
            "simulations": self.n_sims,
            "transposition_hits": 0,
            "saved_evals": 0,
            "max_depth": 0
        }

        if root.terminal:
            self.last_stats = self.stats
            self.last_root = root
            self.last_root_wdl = root.wdl
            return np.zeros(len(moves), dtype=np.int32), float(root.terminal_val)

        use_wdl = _supports_wdl(self.net)

        # Predict board with WDL awareness if supported
        if use_wdl:
            priors, root_v, root_wdl = self.net.predict_board(board, return_wdl=True)
            root.wdl = root_wdl
            self.last_root_wdl = root_wdl
        else:
            priors, root_v = self.net.predict_board(board)
            self.last_root_wdl = None
        root._leaf_v = float(root_v)

        # Inject Dirichlet noise into root node during self-play to ensure opening diversity
        if add_noise and len(moves) > 0:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(moves))
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
        root.expand(priors)

        can_batch = self.eval_batch_size > 1 and hasattr(self.net, "predict_boards_batch")
        if not can_batch:
            for _ in range(self.n_sims):
                node = root
                path = [node]
                moves_taken = []
                depth = 0

                # 1. Selection: Walk down tree/graph using PUCT until an unexpanded or terminal leaf
                # Depth is bounded by self.max_depth to prevent any possibility of infinite descent.
                while node.is_expanded and not node.terminal and depth < self.max_depth:
                    # Contempt is defined from root player's perspective; negate on opponent plies (zero-sum)
                    ply_contempt = self.contempt if (depth % 2 == 0) else -self.contempt
                    move = node.select(self.c_puct, contempt=ply_contempt)
                    moves_taken.append(move)
                    depth += 1

                    if move not in node.children:
                        next_board = node.board.push(move)
                        b_key = (depth, next_board.key(), next_board.repetition_count(), next_board.halfmove >= 100)

                        # Research Gap 2: MCGS Transposition DAG linking at same depth level
                        if self.use_graph and b_key in tt:
                            child_node = tt[b_key]
                            self.stats["transposition_hits"] += 1
                            self.stats["saved_evals"] += 1
                        else:
                            child_node = Node(next_board, parent=node, move=move)
                            if self.use_graph:
                                tt[b_key] = child_node
                        node.children[move] = child_node

                    node = node.children[move]
                    path.append(node)

                if len(moves_taken) > self.stats["max_depth"]:
                    self.stats["max_depth"] = len(moves_taken)

                # 2. Evaluation & Expansion: Evaluate leaf node
                if node.terminal:
                    v = node.terminal_val
                else:
                    if not node.is_expanded:
                        if use_wdl:
                            priors, v, leaf_wdl = self.net.predict_board(node.board, return_wdl=True)
                            node.wdl = leaf_wdl
                        else:
                            priors, v = self.net.predict_board(node.board)
                        node._leaf_v = float(v)
                        node.expand(priors)
                    else:
                        # Depth cap hit on an already-expanded node
                        tot_n = sum(node.N.values())
                        if tot_n > 0:
                            v = float(sum(node.W.values()) / tot_n)
                        elif node._leaf_v is not None:
                            v = node._leaf_v
                        else:
                            _, v = self.net.predict_board(node.board)
                            node._leaf_v = float(v)

                # 3. Backpropagation: Walk back up traversed path, inverting perspective at each ply
                for i in range(len(moves_taken) - 1, -1, -1):
                    parent = path[i]
                    move = moves_taken[i]
                    parent_v = -v  # Perspective inversion: My win is opponent's loss
                    parent.N[move] += 1
                    parent.W[move] += parent_v
                    parent.Q[move] = parent.W[move] / parent.N[move]
                    v = parent_v
        else:
            sims_done = 0
            while sims_done < self.n_sims:
                batch_k = min(self.eval_batch_size, self.n_sims - sims_done)
                trajectories = []
                pending_nodes = []
                seen_pending = set()

                for _ in range(batch_k):
                    node = root
                    path = [node]
                    moves_taken = []
                    depth = 0

                    while node.is_expanded and not node.terminal and depth < self.max_depth:
                        ply_contempt = self.contempt if (depth % 2 == 0) else -self.contempt
                        move = node.select(self.c_puct, contempt=ply_contempt)
                        moves_taken.append(move)
                        depth += 1

                        if move not in node.children:
                            next_board = node.board.push(move)
                            b_key = (depth, next_board.key(), next_board.repetition_count(), next_board.halfmove >= 100)
                            if self.use_graph and b_key in tt:
                                child_node = tt[b_key]
                                self.stats["transposition_hits"] += 1
                                self.stats["saved_evals"] += 1
                            else:
                                child_node = Node(next_board, parent=node, move=move)
                                if self.use_graph:
                                    tt[b_key] = child_node
                            node.children[move] = child_node

                        # Apply virtual loss (+1 visit, -1 value) along path for batch diversity
                        node.N[move] += 1
                        node.W[move] -= 1.0
                        node.Q[move] = node.W[move] / node.N[move]

                        node = node.children[move]
                        path.append(node)

                    if len(moves_taken) > self.stats["max_depth"]:
                        self.stats["max_depth"] = len(moves_taken)

                    trajectories.append((node, path, moves_taken))
                    if not node.terminal and not node.is_expanded and id(node) not in seen_pending:
                        seen_pending.add(id(node))
                        pending_nodes.append(node)

                if pending_nodes:
                    eval_boards = [n.board for n in pending_nodes]
                    batch_preds = self.net.predict_boards_batch(eval_boards, return_wdl=use_wdl)
                    for n, pred in zip(pending_nodes, batch_preds):
                        if use_wdl:
                            priors, v, leaf_wdl = pred
                            n.wdl = leaf_wdl
                        else:
                            priors, v = pred
                        n._leaf_v = float(v)
                        n.expand(priors)

                for node, path, moves_taken in trajectories:
                    # Revert virtual loss before actual backup
                    for i in range(len(moves_taken)):
                        parent = path[i]
                        move = moves_taken[i]
                        parent.N[move] -= 1
                        parent.W[move] += 1.0
                        parent.Q[move] = parent.W[move] / parent.N[move] if parent.N[move] > 0 else 0.0

                    if node.terminal:
                        v = node.terminal_val
                    else:
                        tot_n = sum(node.N.values())
                        if node._leaf_v is not None and tot_n == 0:
                            v = node._leaf_v
                        elif tot_n > 0:
                            v = float(sum(node.W.values()) / tot_n)
                        else:
                            v = 0.0

                    for i in range(len(moves_taken) - 1, -1, -1):
                        parent = path[i]
                        move = moves_taken[i]
                        parent_v = -v
                        parent.N[move] += 1
                        parent.W[move] += parent_v
                        parent.Q[move] = parent.W[move] / parent.N[move]
                        v = parent_v

                sims_done += batch_k

        # Aggregate root statistics
        visits = np.array([root.N[m] for m in moves], dtype=np.int32)
        total_visits = visits.sum()
        root_value = float(sum(root.W[m] for m in moves) / total_visits) if total_visits > 0 else float(root_v)
        self.last_stats = self.stats
        self.last_root = root
        return visits, root_value

    def search_with_stats(self, board, add_noise=False):
        """Returns (visits, root_value, stats_dict) including MCGS transposition hits."""
        visits, root_val = self.search(board, add_noise=add_noise)
        return visits, root_val, self.last_stats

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

