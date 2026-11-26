# =============================================================================
# Cell 3: Canonical State & Move Encoding
# =============================================================================
# Purpose:
#   Transforms raw chess positions and moves into canonical tensor representations
#   suitable for neural network input and policy probability distributions.
#
# AlphaZero Canonical View Principle:
#   The neural network ALWAYS sees the board from the perspective of the player
#   whose turn it is to move. If it is Black's turn:
#     - The board is vertically flipped (sq ^ 56).
#     - Piece colors are inverted (Black pieces become "my pieces").
#   This halves the state-space dimensionality that the network needs to master.
#
# Tensor Structure (18 x 8 x 8):
#   - Planes 0..5   : Current player's pieces (P, N, B, R, Q, K)
#   - Planes 6..11  : Opponent's pieces (p, n, b, r, q, k)
#   - Plane 12      : Current player Kingside castling right (all 1.0 or 0.0)
#   - Plane 13      : Current player Queenside castling right
#   - Plane 14      : Opponent Kingside castling right
#   - Plane 15      : Opponent Queenside castling right
#   - Plane 16      : En passant target square (single 1.0)
#   - Plane 17      : 50-move halfmove clock normalized (halfmove / 100.0)
#
# Action Space (4,168 Discrete Policies):
#   - 0..4095       : 64 from_sq * 64 to_sq (all regular moves + Queen promotions)
#   - 4096..4167    : 72 under-promotions (3 piece types: N, B, R x 3 directions x 8 columns)
# =============================================================================

import numpy as np
from chess_rl.engine import Board

NUM_PLANES = 18
INPUT_SIZE = NUM_PLANES * 64   # 1152 spatial features
POLICY_SIZE = 4096 + 72        # 4168 discrete action indices

# Index offset for each piece type in canonical planes
_PIECE_PLANE = {p: i for i, p in enumerate("PNBRQK")}

# Underpromotion piece encoding offsets (Queen promotions are mapped to standard moves)
_UNDERPROMO = {"n": 0, "b": 1, "r": 2}
_UNDERPROMO_INV = "nbr"

def _flip(sq):
    """
    Vertically inverts a square index across ranks (e.g., rank 1 <-> rank 8).
    
    Bitwise Logic:
      sq ^ 56 toggles bits 3, 4, 5 (representing rank index r * 8),
      changing rank r into (7 - r) while preserving column c (sq % 8).
    """
    return sq ^ 56

def encode_state(board):
    """
    Encodes the given board into an (18, 8, 8) float32 tensor from the current
    player's perspective.
    
    Args:
        board (Board): The position to encode.
        
    Returns:
        np.ndarray: Float32 array of shape (18, 8, 8).
    """
    white = board.turn == "w"
    planes = np.zeros((NUM_PLANES, 64), dtype=np.float32)

    # 1. Encode Pieces (Planes 0..11)
    for sq, p in enumerate(board.squares):
        if p == ".": continue
        mine = p.isupper() == white
        # Planes 0..5 for mover's pieces, 6..11 for opponent's pieces
        idx = _PIECE_PLANE[p.upper()] + (0 if mine else 6)
        # Flip square coordinate if Black to move so mover attacks toward rank 8
        planes[idx, sq if white else _flip(sq)] = 1.0

    # 2. Encode Castling Rights (Planes 12..15)
    cr = board.castling
    my_k, my_q, th_k, th_q = ("K", "Q", "k", "q") if white else ("k", "q", "K", "Q")
    planes[12, :] = my_k in cr
    planes[13, :] = my_q in cr
    planes[14, :] = th_k in cr
    planes[15, :] = th_q in cr

    # 3. Encode En Passant Target Square (Plane 16)
    if board.ep != -1:
        planes[16, board.ep if white else _flip(board.ep)] = 1.0

    # 4. Encode Normalized 50-Move Halfmove Clock (Plane 17)
    planes[17, :] = min(board.halfmove, 100) / 100.0

    return planes.reshape(NUM_PLANES, 8, 8)

def encode_state_flat(board):
    """Returns the flattened 1D representation of shape (1152,) for MLP fallback."""
    return encode_state(board).reshape(-1)

def move_to_index(move, board):
    """
    Maps an internal move tuple (frm, to, promo) to a unique policy index in [0..4167].
    Respects canonical perspective by flipping squares when Black is to move.
    """
    frm, to, promo = move
    if board.turn == "b":
        frm, to = _flip(frm), _flip(to)
        
    # Under-promotions (Knight, Bishop, Rook) map to indices [4096..4167]
    if promo and promo != "q":
        # Direction: 0 = capture left, 1 = move straight, 2 = capture right
        direction = (to % 8) - (frm % 8) + 1
        return 4096 + (_UNDERPROMO[promo] * 3 + direction) * 8 + (frm % 8)
        
    # Standard moves (and Queen promotions) map to indices [0..4095]
    return frm * 64 + to

def index_to_move(index, board):
    """
    Decodes a discrete policy index in [0..4167] back into an internal move tuple
    (frm, to, promo) relative to the actual board.
    """
    if index >= 4096:
        # Decode under-promotion
        k = index - 4096
        col = k % 8
        piece, direction = divmod(k // 8, 3)
        frm = 1 * 8 + col
        to = 0 * 8 + col + direction - 1
        promo = _UNDERPROMO_INV[piece]
    else:
        # Decode standard from-to move
        frm, to = divmod(index, 64)
        promo = ""
        
    if board.turn == "b":
        frm, to = _flip(frm), _flip(to)
        
    # Auto-detect Queen promotion if pawn reaches back rank without explicit underpromotion
    if not promo and board.squares[frm].upper() == "P" and to // 8 in (0, 7):
        promo = "q"
    return (frm, to, promo)

def legal_move_indices(board):
    """Returns list of action indices corresponding to all currently legal moves."""
    return [move_to_index(m, board) for m in board.legal_moves()]

def legal_move_mask(board):
    """Returns a boolean array of shape (4168,) marking legal moves as True."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    mask[legal_move_indices(board)] = True
    return mask

def masked_softmax(logits, mask):
    """
    Computes numerically stable softmax strictly over legal moves,
    assigning zero probability (-inf logit) to illegal actions.
    """
    if not np.any(mask):
        return np.zeros(len(logits), dtype=np.float64)
    z = np.where(mask, logits, -np.inf)
    z = z - z.max()  # Numerical stability subtraction
    e = np.exp(z)
    return e / e.sum()

def visit_counts_to_policy(board, visit_counts):
    """
    Converts MCTS visit counts into a target probability vector pi of shape (4168,)
    used as ground-truth for training the policy head.
    """
    target = np.zeros(POLICY_SIZE, dtype=np.float32)
    if isinstance(visit_counts, dict):
        items = visit_counts.items()
    else:
        items = zip(board.legal_moves(), visit_counts)
    for move, n in items:
        target[move_to_index(move, board)] = n
    total = target.sum()
    if total > 0:
        return target / total
    legal = board.legal_moves()
    if legal:
        for m in legal:
            target[move_to_index(m, board)] = 1.0 / len(legal)
    return target

def value_for_player(result, board):
    """
    Computes the terminal outcome value in [-1, +1] relative to the player
    whose turn it is to move on `board`.
    """
    if result == "1/2-1/2": return 0.0
    white_won = result == "1-0"
    return 1.0 if white_won == (board.turn == "w") else -1.0

if __name__ == "__main__":
    # Verify encoding
    board = Board()
    state_tensor = encode_state(board)
    print(f"Encoded state shape: {state_tensor.shape} (Expected: (18, 8, 8))")
    print(f"Total legal action indices: {len(legal_move_indices(board))}")

