"""
Tensor & Canonical State Representation Visualizer for AlphaZero Chess.
Renders the 18 planes of the input tensor with heatmaps and explains perspective inversion.
"""

import numpy as np
from chess_rl.encoder import encode_state, NUM_PLANES

PLANE_INFO = [
    {"index": 0, "name": "Current Player Pawns (P)", "type": "My Pieces", "desc": "1.0 where current mover has a pawn."},
    {"index": 1, "name": "Current Player Knights (N)", "type": "My Pieces", "desc": "1.0 where current mover has a knight."},
    {"index": 2, "name": "Current Player Bishops (B)", "type": "My Pieces", "desc": "1.0 where current mover has a bishop."},
    {"index": 3, "name": "Current Player Rooks (R)", "type": "My Pieces", "desc": "1.0 where current mover has a rook."},
    {"index": 4, "name": "Current Player Queens (Q)", "type": "My Pieces", "desc": "1.0 where current mover has a queen."},
    {"index": 5, "name": "Current Player King (K)", "type": "My Pieces", "desc": "1.0 at current mover's king square."},
    {"index": 6, "name": "Opponent Pawns (p)", "type": "Opponent Pieces", "desc": "1.0 where opponent has a pawn."},
    {"index": 7, "name": "Opponent Knights (n)", "type": "Opponent Pieces", "desc": "1.0 where opponent has a knight."},
    {"index": 8, "name": "Opponent Bishops (b)", "type": "Opponent Pieces", "desc": "1.0 where opponent has a bishop."},
    {"index": 9, "name": "Opponent Rooks (r)", "type": "Opponent Pieces", "desc": "1.0 where opponent has a rook."},
    {"index": 10, "name": "Opponent Queens (q)", "type": "Opponent Pieces", "desc": "1.0 where opponent has a queen."},
    {"index": 11, "name": "Opponent King (k)", "type": "Opponent Pieces", "desc": "1.0 at opponent's king square."},
    {"index": 12, "name": "My Kingside Castling (O-O)", "type": "Game State", "desc": "All 1.0 if current mover has Kingside castling right, else all 0.0."},
    {"index": 13, "name": "My Queenside Castling (O-O-O)", "type": "Game State", "desc": "All 1.0 if current mover has Queenside castling right, else all 0.0."},
    {"index": 14, "name": "Opponent Kingside Castling (O-O)", "type": "Game State", "desc": "All 1.0 if opponent has Kingside castling right, else all 0.0."},
    {"index": 15, "name": "Opponent Queenside Castling (O-O-O)", "type": "Game State", "desc": "All 1.0 if opponent has Queenside castling right, else all 0.0."},
    {"index": 16, "name": "En Passant Target Square", "type": "Game State", "desc": "1.0 at the en passant capture square, 0.0 elsewhere."},
    {"index": 17, "name": "50-Move Clock (Normalized)", "type": "Game State", "desc": "All cells filled with halfmove / 100.0 (progress to 50-move draw)."}
]

def render_tensor_html_grid(plane_matrix, plane_name):
    """
    Renders an 8x8 single plane matrix as an interactive HTML table with color intensity.
    Works independently of external charting libraries.
    """
    files = ["a", "b", "c", "d", "e", "f", "g", "h"]
    ranks = ["8", "7", "6", "5", "4", "3", "2", "1"]
    
    html = [
        '<div style="background:#1e1e24; padding:16px; border-radius:10px; border:1px solid #333; max-width:480px; margin:auto;">',
        f'<div style="color:#eee; font-weight:600; font-size:14px; margin-bottom:12px; text-align:center;">{plane_name}</div>',
        '<table style="border-collapse:collapse; margin:auto; text-align:center; font-family:monospace; font-size:11px;">',
        '<tr><td style="color:#888; padding:3px;"></td>'
    ]
    for f in files:
        html.append(f'<td style="color:#888; padding:3px 6px; font-weight:bold;">{f}</td>')
    html.append('</tr>')

    for r_idx in range(8):
        html.append(f'<tr><td style="color:#888; padding:3px 6px; font-weight:bold;">{ranks[r_idx]}</td>')
        for c_idx in range(8):
            val = float(plane_matrix[r_idx, c_idx])
            # Color interpolator
            if val > 0:
                bg = f"rgba(59, 130, 246, {min(1.0, 0.25 + 0.75 * val)})"
                text_col = "#ffffff"
                disp_val = f"{val:.1f}" if val != 1.0 else "1"
            else:
                bg = "#2a2a32" if (r_idx + c_idx) % 2 == 0 else "#22222a"
                text_col = "#555566"
                disp_val = "0"
            html.append(f'<td style="background:{bg}; color:{text_col}; width:38px; height:38px; border:1px solid #3a3a46; font-weight:600;">{disp_val}</td>')
        html.append(f'<td style="color:#888; padding:3px 6px; font-weight:bold;">{ranks[r_idx]}</td></tr>')

    html.append('<tr><td style="color:#888; padding:3px;"></td>')
    for f in files:
        html.append(f'<td style="color:#888; padding:3px 6px; font-weight:bold;">{f}</td>')
    html.append('</tr></table></div>')
    return "".join(html)
