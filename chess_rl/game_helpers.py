"""
Game helpers for interactive AlphaZero chess play.
Provides SVG dark-theme board rendering, SAN/UCI move parsing,
PGN generation, and move history dataframe construction.
"""

import time
from typing import Optional, List, Any
import chess
import chess.pgn
import chess.svg
import pandas as pd


def render_dark_board_svg(
    board: chess.Board,
    flipped: bool = False,
    lastmove: Optional[chess.Move] = None,
    arrows: Optional[List[Any]] = None,
    size: int = 440
) -> str:
    """Renders a customized dark-themed SVG chess board."""
    dark_theme_colors = {
        'square light': '#2C3647',
        'square dark': '#1A212D',
        'square dark lastmove': '#1E3D35',
        'square light lastmove': '#2A5A4E',
        'margin': '#11141A',
        'coord': '#8B949E',
        'inner border': '#30363D',
        'outer border': '#30363D'
    }
    check_sq = board.king(board.turn) if board.is_check() else None
    return chess.svg.board(
        board=board,
        orientation=chess.BLACK if flipped else chess.WHITE,
        lastmove=lastmove,
        check=check_sq,
        arrows=arrows or [],
        colors=dark_theme_colors,
        size=size
    )


def parse_user_move(board: chess.Board, move_text: str) -> Optional[chess.Move]:
    """
    Parses a user input move string into a legal chess.Move.
    Accepts both SAN (e.g. 'e4', 'Nf3', 'O-O', 'e8=Q') and UCI (e.g. 'e2e4', 'e7e8q').
    Returns None if the move is invalid or illegal.
    """
    clean_str = move_text.strip().replace(" ", "")
    if not clean_str:
        return None
    try:
        return board.parse_san(clean_str)
    except Exception:
        pass
    try:
        move = chess.Move.from_uci(clean_str.lower())
        if move in board.legal_moves:
            return move
    except Exception:
        pass
    for m in board.legal_moves:
        if board.san(m).lower() == clean_str.lower():
            return m
        if m.uci().lower() == clean_str.lower():
            return m
        if board.san(m).rstrip("+#!?").lower() == clean_str.rstrip("+#!?").lower():
            return m
    return None


def generate_game_pgn(board: chess.Board, white_name: str, black_name: str, result: str = "*") -> str:
    """Generates standard PGN text from the current board move stack."""
    game = chess.pgn.Game()
    game.headers["Event"] = "AlphaZero Interactive Challenge"
    game.headers["Site"] = "Streamlit Frontend"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result

    node = game
    for move in board.move_stack:
        node = node.add_variation(move)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def get_move_history_df(board: chess.Board) -> pd.DataFrame:
    """Constructs a clean turn-by-turn move history dataframe (Move #, White, Black)."""
    rows = []
    temp_b = chess.Board()
    moves = list(board.move_stack)
    for i in range(0, len(moves), 2):
        move_num = i // 2 + 1
        w_move = temp_b.san(moves[i])
        temp_b.push(moves[i])
        b_move = ""
        if i + 1 < len(moves):
            b_move = temp_b.san(moves[i + 1])
            temp_b.push(moves[i + 1])
        rows.append({
            "Move": f"{move_num}.",
            "White": w_move,
            "Black": b_move
        })
    return pd.DataFrame(rows)
