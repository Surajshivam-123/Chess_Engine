"""
Unit tests for the standard opening suite.
"""

import chess

from chess_rl.openings import STANDARD_OPENINGS, get_opening_suite


def test_standard_openings_validity():
    assert len(STANDARD_OPENINGS) >= 20

    for op in STANDARD_OPENINGS:
        board = op.to_board()
        assert isinstance(board, chess.Board)
        assert board.is_valid()
        assert not board.is_game_over()
        assert board.ply() >= 6  # standard opening depth


def test_get_opening_suite_subset():
    suite_5 = get_opening_suite(count=5)
    assert len(suite_5) == 5

    suite_10 = get_opening_suite(count=10)
    assert len(suite_10) == 10
