"""
tests_encoding.py -- checks encoding.py.   Run:  python tests_encoding.py
"""
import random
import numpy as np
from chess_engine import Board, START_FEN, sq_name
from encoding import (encode_state, move_to_index, index_to_move, legal_move_mask,
                      legal_move_indices, masked_softmax, visit_counts_to_policy,
                      value_for_player, POLICY_SIZE, NUM_PLANES)


def mirror_fen(fen):
    """Colour-swapped, vertically flipped twin of a position."""
    board, turn, cr, ep, half, full = fen.split()
    rows = [r.swapcase() for r in reversed(board.split("/"))]
    cr = "".join(sorted(cr.swapcase(), key=lambda c: "KQkq".index(c))) if cr != "-" else "-"
    if ep != "-":
        ep = ep[0] + str(9 - int(ep[1]))
    return "%s %s %s %s %s %s" % ("/".join(rows), "b" if turn == "w" else "w", cr, ep, half, full)


def test_roundtrip(board):
    moves = board.legal_moves()
    idxs = legal_move_indices(board)
    assert len(set(idxs)) == len(moves), "index collision in " + board.fen()
    for m, i in zip(moves, idxs):
        assert 0 <= i < POLICY_SIZE
        assert index_to_move(i, board) == m, (board.fen(), m, i, index_to_move(i, board))


def test_mirror(fen):
    a, b = Board(fen), Board(mirror_fen(fen))
    assert np.array_equal(encode_state(a), encode_state(b)), "mirror mismatch: " + fen
    assert sorted(legal_move_indices(a)) == sorted(legal_move_indices(b)), "mirror moves: " + fen


def main():
    # 1. shape / start position sanity
    s = encode_state(Board())
    assert s.shape == (NUM_PLANES, 8, 8) and s.dtype == np.float32
    assert s[0].sum() == 8 and s[5].sum() == 1 and s[11].sum() == 1   # pawns, kings
    assert s[0, 6].sum() == 8, "my pawns should sit on canonical row 6"
    assert legal_move_mask(Board()).sum() == 20
    print("start position encoding OK")

    # 2. tricky positions: promotions (incl. under-promotion), castling, en passant
    fens = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",   # en passant
    ]
    for fen in fens:
        for f in (fen, mirror_fen(fen)):
            test_roundtrip(Board(f))
        test_mirror(fen)
    print("round-trip + colour-mirror symmetry OK on %d positions" % (2 * len(fens)))

    # 3. random games
    random.seed(1)
    n = 0
    for _ in range(100):
        b = Board()
        while not b.is_game_over() and b.ply < 150:
            test_roundtrip(b)
            n += 1
            b = b.push(random.choice(b.legal_moves()))
    print("round-trip OK on %d random-game positions" % n)

    # 4. masked softmax / policy target / value
    b = Board()
    mask = legal_move_mask(b)
    p = masked_softmax(np.random.randn(POLICY_SIZE), mask)
    assert abs(p.sum() - 1) < 1e-9 and p[~mask].sum() == 0
    t = visit_counts_to_policy(b, [i + 1 for i in range(len(b.legal_moves()))])
    assert abs(t.sum() - 1) < 1e-6 and (t > 0).sum() == 20
    assert value_for_player("1-0", Board()) == 1 and value_for_player("1-0", Board().push_uci("e2e4")) == -1
    assert value_for_player("1/2-1/2", Board()) == 0
    print("masked softmax / policy target / value OK")
    print("\nALL PASSED")


if __name__ == "__main__":
    main()