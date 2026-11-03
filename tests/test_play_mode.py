"""
Unit and integration tests for the interactive 'Play vs Model' Streamlit frontend.
Tests live human vs. AlphaZero gameplay, SAN/UCI move parser, MCTS telemetry,
undo functionality, hint suggestions, side switching (White/Black), and PGN generation.
"""

from pathlib import Path
import chess
from streamlit.testing.v1 import AppTest
from chess_rl.game_helpers import parse_user_move, generate_game_pgn, get_move_history_df


def test_parse_user_move_san_and_uci():
    board = chess.Board()
    # SAN parsing
    assert parse_user_move(board, "e4") == chess.Move.from_uci("e2e4")
    assert parse_user_move(board, "Nf3") == chess.Move.from_uci("g1f3")
    assert parse_user_move(board, "d4") == chess.Move.from_uci("d2d4")

    # UCI parsing
    assert parse_user_move(board, "e2e4") == chess.Move.from_uci("e2e4")
    assert parse_user_move(board, "g1f3") == chess.Move.from_uci("g1f3")

    # Invalid moves
    assert parse_user_move(board, "e5") is None  # Illegal for White on move 1
    assert parse_user_move(board, "invalid_move") is None
    assert parse_user_move(board, "") is None


def test_generate_game_pgn_and_history():
    board = chess.Board()
    board.push_san("e4")
    board.push_san("c5")
    board.push_san("Nf3")
    board.push_san("d6")

    # Move history df
    df = get_move_history_df(board)
    assert len(df) == 2
    assert df.iloc[0]["Move"] == "1."
    assert df.iloc[0]["White"] == "e4"
    assert df.iloc[0]["Black"] == "c5"
    assert df.iloc[1]["Move"] == "2."
    assert df.iloc[1]["White"] == "Nf3"
    assert df.iloc[1]["Black"] == "d6"

    # PGN export
    pgn_str = generate_game_pgn(board, white_name="Human", black_name="model_iter_20.pt", result="*")
    assert "1. e4 c5 2. Nf3 d6" in pgn_str
    assert 'White "Human"' in pgn_str
    assert 'Black "model_iter_20.pt"' in pgn_str


def test_app_play_vs_model_initial_state():
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Verify default mode is Play vs Model
    assert at.session_state.app_view_mode == "⚔️ Play vs Model"
    assert at.session_state.play_board.fen() == chess.STARTING_FEN
    assert len(at.session_state.play_history) == 0
    assert at.session_state.play_human_color == "White"

    # Verify checkpoint selector exists and has models
    ckpt_box = next((s for s in at.selectbox if "Model Checkpoint" in s.label), None)
    assert ckpt_box is not None
    assert len(ckpt_box.options) >= 25


def test_app_play_vs_model_move_execution_and_undo():
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # User inputs 'e4'
    text_input = next((t for t in at.text_input if t.key == "txt_user_move"), None)
    assert text_input is not None
    text_input.input("e4")

    # Submit move
    play_btn = next((b for b in at.button if "Play Move" in b.label), None)
    assert play_btn is not None
    play_btn.click()
    at.run()
    assert len(at.exception) == 0

    # Check that human move + AI reply occurred
    board = at.session_state.play_board
    assert len(board.move_stack) == 2, f"Expected 2 plies, got {len(board.move_stack)}"
    assert board.move_stack[0] == chess.Move.from_uci("e2e4")
    assert at.session_state.play_last_ai_mcts is not None
    assert "df" in at.session_state.play_last_ai_mcts
    assert len(at.session_state.play_last_ai_mcts["df"]) > 0

    # Test Undo button
    undo_btn = next((b for b in at.button if b.key == "btn_undo_play"), None)
    assert undo_btn is not None
    undo_btn.click()
    at.run()
    assert len(at.exception) == 0

    # Both moves undone back to start
    assert len(at.session_state.play_board.move_stack) == 0
    assert at.session_state.play_board.fen() == chess.STARTING_FEN


def test_app_play_vs_model_hint_generation():
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Click Hint button
    hint_btn = next((b for b in at.button if b.key == "btn_hint_play"), None)
    assert hint_btn is not None
    hint_btn.click()
    at.run()
    assert len(at.exception) == 0

    # Verify hint is populated
    assert at.session_state.play_hint_move is not None
    assert "san" in at.session_state.play_hint_move
    assert "winrate" in at.session_state.play_hint_move


def test_app_play_vs_model_play_as_black():
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Switch side to Black
    side_radio = next((r for r in at.radio if r.key == "play_side_radio"), None)
    assert side_radio is not None
    side_radio.set_value("Black ⚫ (AI Moves First)")
    at.run()
    assert len(at.exception) == 0

    # AI should have made White's opening move!
    board = at.session_state.play_board
    assert len(board.move_stack) == 1
    assert board.turn == chess.BLACK  # Now Black's (Human's) turn!
    assert at.session_state.play_human_color == "Black"


def test_interactive_board_component_data_and_check():
    from chess_rl.board_component import render_interactive_chess_board, PIECE_SVGS
    import streamlit as st

    # Verify piece SVGs are populated
    for sym in ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]:
        assert sym in PIECE_SVGS
        assert "<svg" in PIECE_SVGS[sym]

    # Test starting board
    b = chess.Board()
    # Check move
    b_check = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert b_check.is_check()

    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Simulate drag-and-drop move 'e2e4' via session_state
    at.session_state["interactive_play_board"] = {"move": "e2e4"}
    at.run()
    assert len(at.exception) == 0

    # Human move e2e4 and AI response should both be played
    board = at.session_state.play_board
    assert len(board.move_stack) == 2
    assert board.move_stack[0] == chess.Move.from_uci("e2e4")
    assert at.session_state.play_last_move is not None


def test_deep_analysis_mode_removed_sample_games_and_radios():
    """Verify that the sample games section, radio buttons (Sample Match Library, Upload PGN, Custom FEN) are removed."""
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Ensure removed radio button and selectbox keys do not exist in Play mode
    assert not any(r.key == "analysis_input_mode_radio" for r in at.radio)
    assert not any(s.key == "sample_game_select" for s in at.selectbox)

    # Switch to Deep Analysis mode
    mode_ctrl = next((c for c in at.segmented_control if c.key == "app_view_mode_segmented"), None)
    assert mode_ctrl is not None
    mode_ctrl.set_value("🔍 MCTS Deep Analysis")
    at.run()
    assert len(at.exception) == 0

    # Verify that the 3-option radio button is removed
    assert not any(r.key == "analysis_input_mode_radio" for r in at.radio)
    assert not any("Sample Match Library" in getattr(r, "options", []) for r in at.radio)

    # Verify the sample games selectbox is removed
    assert not any(s.key == "sample_game_select" for s in at.selectbox)
    assert not any("Iconic Grandmaster" in getattr(s, "label", "") for s in at.selectbox)

    # Verify the custom FEN input and PGN uploader are removed
    assert not any(t.key == "analysis_fen_input" for t in at.text_input)
    assert not any(u.key == "analysis_pgn_uploader" for u in at.file_uploader)

    # Verify MCTS sliders and analytical overlays work cleanly
    sims_slider = next((s for s in at.slider if s.key == "analysis_sims_slider"), None)
    assert sims_slider is not None
    assert sims_slider.value == 400


