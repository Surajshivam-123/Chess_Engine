"""
Unit tests for Lc0Evaluator and UCI analysis parser.
"""

import chess

from chess_rl.lc0_evaluator import Lc0Analysis, Lc0Evaluator


def test_lc0_evaluator_initialization():
    evaluator = Lc0Evaluator(mock_if_missing=True)
    assert evaluator is not None


def test_lc0_mock_evaluate_starting_position():
    evaluator = Lc0Evaluator(binary_path="/nonexistent/lc0", mock_if_missing=True)
    board = chess.Board()
    analysis = evaluator.evaluate_sync(board, nodes=150)

    assert isinstance(analysis, Lc0Analysis)
    assert analysis.bestmove in [m.uci() for m in board.legal_moves]
    assert len(analysis.wdl) == 3
    assert abs(sum(analysis.wdl) - 1.0) < 1e-4
    assert analysis.nodes == 150
    assert len(analysis.candidate_moves) > 0


def test_lc0_mock_evaluate_checkmate_position():
    evaluator = Lc0Evaluator(binary_path="/nonexistent/lc0", mock_if_missing=True)
    # Scholar's mate checkmate position
    board = chess.Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    assert board.is_checkmate()

    analysis = evaluator.evaluate_sync(board, nodes=50)
    assert analysis.wdl[2] == 1.0 or analysis.score_cp <= -2000


def test_lc0_play_move_sync():
    evaluator = Lc0Evaluator(mock_if_missing=True)
    board = chess.Board()
    move_uci = evaluator.play_move_sync(board, nodes=20)
    assert isinstance(move_uci, str)
    assert chess.Move.from_uci(move_uci) in board.legal_moves
    evaluator.close_sync()
