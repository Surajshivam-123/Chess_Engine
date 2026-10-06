"""
encoding.py -- turns Board objects into numbers for the neural network, and
network outputs back into moves.  Only dependency: numpy.

CANONICAL VIEW
--------------
The network always sees the position from the side-to-move's point of view:
"my" pieces are at the bottom of the board moving up, "their" pieces on top.
When Black is to move we mirror the board vertically (sq ^ 56) and swap colours.
This halves what the network must learn, and a position and its colour-mirrored
twin produce identical input.

STATE ENCODING   (18 planes of 8x8, float32)
--------------------------------------------
 0-5   my   P N B R Q K
 6-11  their P N B R Q K
 12    my   king-side castling right   (whole plane = 1 if available)
 13    my   queen-side castling right
 14    their king-side castling right
 15    their queen-side castling right
 16    en passant target square (single 1)
 17    halfmove clock / 100  (whole plane)

Flattened this is 18 * 64 = 1152 inputs for a dense network.

MOVE ENCODING   (POLICY_SIZE = 4168)
------------------------------------
 0..4095     from_sq * 64 + to_sq   (canonical squares). Queen promotion and every
                                    non-promotion move use this range.
 4096..4167  under-promotions: 4096 + (piece*3 + direction)*8 + from_col
               piece     0=knight 1=bishop 2=rook
               direction 0=capture left, 1=push straight, 2=capture right
               from_col  0..7 (pawn is always on canonical row 1)
"""
import numpy as np
from chess_engine import Board

NUM_PLANES = 18
INPUT_SIZE = NUM_PLANES * 64
POLICY_SIZE = 4096 + 72

_PIECE_PLANE = {p: i for i, p in enumerate("PNBRQK")}
_UNDERPROMO = {"n": 0, "b": 1, "r": 2}
_UNDERPROMO_INV = "nbr"


def _flip(sq):
    """Mirror a square vertically (a1 <-> a8)."""
    return sq ^ 56


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
def encode_state(board):
    """Board -> float32 array of shape (18, 8, 8) in the side-to-move's view."""
    white = board.turn == "w"
    planes = np.zeros((NUM_PLANES, 64), dtype=np.float32)

    for sq, p in enumerate(board.squares):
        if p == ".":
            continue
        mine = p.isupper() == white
        idx = _PIECE_PLANE[p.upper()] + (0 if mine else 6)
        planes[idx, sq if white else _flip(sq)] = 1.0

    cr = board.castling
    my_k, my_q, th_k, th_q = ("K", "Q", "k", "q") if white else ("k", "q", "K", "Q")
    planes[12, :] = my_k in cr
    planes[13, :] = my_q in cr
    planes[14, :] = th_k in cr
    planes[15, :] = th_q in cr

    if board.ep != -1:
        planes[16, board.ep if white else _flip(board.ep)] = 1.0
    planes[17, :] = min(board.halfmove, 100) / 100.0
    return planes.reshape(NUM_PLANES, 8, 8)


def encode_state_flat(board):
    return encode_state(board).reshape(-1)


# ----------------------------------------------------------------------------
# Moves
# ----------------------------------------------------------------------------
def move_to_index(move, board):
    """(from, to, promo) -> policy index, in the side-to-move's view."""
    frm, to, promo = move
    if board.turn == "b":
        frm, to = _flip(frm), _flip(to)
    if promo and promo != "q":
        direction = (to % 8) - (frm % 8) + 1          # -1,0,+1  ->  0,1,2
        return 4096 + (_UNDERPROMO[promo] * 3 + direction) * 8 + (frm % 8)
    return frm * 64 + to


def index_to_move(index, board):
    """Policy index -> (from, to, promo). Does not check legality."""
    if index >= 4096:
        k = index - 4096
        col = k % 8
        piece, direction = divmod(k // 8, 3)
        frm = 1 * 8 + col                              # canonical row 1
        to = 0 * 8 + col + direction - 1               # canonical row 0
        promo = _UNDERPROMO_INV[piece]
    else:
        frm, to = divmod(index, 64)
        promo = ""
    if board.turn == "b":
        frm, to = _flip(frm), _flip(to)
    if not promo and board.squares[frm].upper() == "P" and to // 8 in (0, 7):
        promo = "q"                                    # plain index = queen promotion
    return (frm, to, promo)


def legal_move_indices(board):
    """List of policy indices for every legal move (same order as legal_moves())."""
    return [move_to_index(m, board) for m in board.legal_moves()]


def legal_move_mask(board):
    """Boolean array of length POLICY_SIZE, True where the move is legal."""
    mask = np.zeros(POLICY_SIZE, dtype=bool)
    mask[legal_move_indices(board)] = True
    return mask


# ----------------------------------------------------------------------------
# Policy helpers (used by the network and by MCTS / self-play)
# ----------------------------------------------------------------------------
def masked_softmax(logits, mask):
    """Softmax over legal moves only; illegal moves get probability exactly 0."""
    z = np.where(mask, logits, -np.inf)
    z = z - z.max()
    e = np.exp(z)                                     # exp(-inf) = 0
    return e / e.sum()


def visit_counts_to_policy(board, visit_counts):
    """
    visit_counts: dict {move: count} (or list of counts aligned with
    board.legal_moves()).  Returns a normalised length-POLICY_SIZE target vector.
    """
    target = np.zeros(POLICY_SIZE, dtype=np.float32)
    if isinstance(visit_counts, dict):
        items = visit_counts.items()
    else:
        items = zip(board.legal_moves(), visit_counts)
    for move, n in items:
        target[move_to_index(move, board)] = n
    return target / target.sum()


def value_for_player(result, board):
    """Game result string -> value target (+1 win / 0 draw / -1 loss) for the side to move."""
    if result == "1/2-1/2":
        return 0.0
    white_won = result == "1-0"
    return 1.0 if white_won == (board.turn == "w") else -1.0