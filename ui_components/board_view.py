"""
Chess Board SVG / HTML Renderer for Streamlit.
Provides responsive, high-resolution SVG chessboard visualization with move arrows,
square highlights, and interactive piece styling.
"""

from chess_rl.engine import sq_name, name_to_sq, move_to_uci

# SVG paths for standard cburnett / Wikimedia chess pieces
PIECE_SVGS = {
    # White Pawn
    'P': """<path d="m22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38-.97.74-1.6 1.9-1.6 3.22 0 1.25.57 2.36 1.47 3.1-.9.65-1.5 1.7-1.5 2.9 0 .86.31 1.65.83 2.27-2.18.66-3.8 2.65-3.8 5.03v.6h22.64v-.6c0-2.38-1.62-4.37-3.8-5.03.52-.62.83-1.41.83-2.27 0-1.2-.6-2.25-1.5-2.9.9-.74 1.47-1.85 1.47-3.1 0-1.32-.63-2.48-1.6-3.22.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#ffffff" stroke="#222" stroke-width="1.5" stroke-linejoin="round"/>""",
    # White Knight
    'N': """<path d="m22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.16-1.41-1.41-1.41-1.41l-.47-2.77c-.52-3.1 1.26-6.19 4.26-7.55 3.12-1.42 6.84-1.42 9.62-.27z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><circle cx="15" cy="18" r="1.5" fill="#222"/>""",
    # White Bishop
    'B': """<path d="m9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><circle cx="22.5" cy="8.5" r="2" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m17.5 18h10M22.5 13v10" fill="none" stroke="#222" stroke-width="1.5"/>""",
    # White Rook
    'R': """<path d="m9 39h27v-3h-27v3zm3-3v-4.5h21v4.5h-21zm2-4.5v-13.5h17v13.5h-17zm-3-13.5v-6h5v3h3v-3h5v3h3v-3h5v6h-21z" fill="#ffffff" stroke="#222" stroke-width="1.5" stroke-linejoin="round"/>""",
    # White Queen
    'Q': """<path d="m9 26c8.5-1.5 21-1.5 27 0l2-12-7 11-4-14-4.5 14-4.5-14-4 14-7-11 2 12z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m9 26c0 2 1.5 2 2.5 4 2.5 1 4.5 1 11 1s8.5 0 11-1c1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m11 38.5c0-1.5 1-2.5 2.5-2.5h18c1.5 0 2.5 1 2.5 2.5v1.5h-23v-1.5z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><circle cx="6" cy="12" r="2" fill="#fff" stroke="#222" stroke-width="1.2"/><circle cx="13" cy="9" r="2" fill="#fff" stroke="#222" stroke-width="1.2"/><circle cx="22.5" cy="7.5" r="2" fill="#fff" stroke="#222" stroke-width="1.2"/><circle cx="32" cy="9" r="2" fill="#fff" stroke="#222" stroke-width="1.2"/><circle cx="39" cy="12" r="2" fill="#fff" stroke="#222" stroke-width="1.2"/>""",
    # White King
    'K': """<path d="m22.5 11.5v9M18 16h9" fill="none" stroke="#222" stroke-width="1.5"/><path d="m11.5 37c5.5 3.5 15.5 3.5 21 0v-4c0-3-2-5-4-6.5-1.5-1-2.5-3-2.5-5 0-2 1-3.5 2-4.5-4-1-9-1-13 0 1 1 2 2.5 2 4.5 0 2-1 4-2.5 5-2 1.5-4 3.5-4 6.5v4z" fill="#ffffff" stroke="#222" stroke-width="1.5"/><path d="m11.5 37h21v3h-21v-3z" fill="#ffffff" stroke="#222" stroke-width="1.5"/>""",
    
    # Black Pawn
    'p': """<path d="m22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38-.97.74-1.6 1.9-1.6 3.22 0 1.25.57 2.36 1.47 3.1-.9.65-1.5 1.7-1.5 2.9 0 .86.31 1.65.83 2.27-2.18.66-3.8 2.65-3.8 5.03v.6h22.64v-.6c0-2.38-1.62-4.37-3.8-5.03.52-.62.83-1.41.83-2.27 0-1.2-.6-2.25-1.5-2.9.9-.74 1.47-1.85 1.47-3.1 0-1.32-.63-2.48-1.6-3.22.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#333333" stroke="#fff" stroke-width="1.2" stroke-linejoin="round"/>""",
    # Black Knight
    'n': """<path d="m22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.16-1.41-1.41-1.41-1.41l-.47-2.77c-.52-3.1 1.26-6.19 4.26-7.55 3.12-1.42 6.84-1.42 9.62-.27z" fill="#333333" stroke="#fff" stroke-width="1.2"/><circle cx="15" cy="18" r="1.5" fill="#fff"/>""",
    # Black Bishop
    'b': """<path d="m9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z" fill="#333333" stroke="#fff" stroke-width="1.2"/><circle cx="22.5" cy="8.5" r="2" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m17.5 18h10M22.5 13v10" fill="none" stroke="#fff" stroke-width="1.2"/>""",
    # Black Rook
    'r': """<path d="m9 39h27v-3h-27v3zm3-3v-4.5h21v4.5h-21zm2-4.5v-13.5h17v13.5h-17zm-3-13.5v-6h5v3h3v-3h5v3h3v-3h5v6h-21z" fill="#333333" stroke="#fff" stroke-width="1.2" stroke-linejoin="round"/>""",
    # Black Queen
    'q': """<path d="m9 26c8.5-1.5 21-1.5 27 0l2-12-7 11-4-14-4.5 14-4.5-14-4 14-7-11 2 12z" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m9 26c0 2 1.5 2 2.5 4 2.5 1 4.5 1 11 1s8.5 0 11-1c1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m11 38.5c0-1.5 1-2.5 2.5-2.5h18c1.5 0 2.5 1 2.5 2.5v1.5h-23v-1.5z" fill="#333333" stroke="#fff" stroke-width="1.2"/><circle cx="6" cy="12" r="2" fill="#333" stroke="#fff" stroke-width="1.2"/><circle cx="13" cy="9" r="2" fill="#333" stroke="#fff" stroke-width="1.2"/><circle cx="22.5" cy="7.5" r="2" fill="#fff" stroke="#fff" stroke-width="1.2"/><circle cx="32" cy="9" r="2" fill="#fff" stroke="#fff" stroke-width="1.2"/><circle cx="39" cy="12" r="2" fill="#fff" stroke="#fff" stroke-width="1.2"/>""",
    # Black King
    'k': """<path d="m22.5 11.5v9M18 16h9" fill="none" stroke="#fff" stroke-width="1.2"/><path d="m11.5 37c5.5 3.5 15.5 3.5 21 0v-4c0-3-2-5-4-6.5-1.5-1-2.5-3-2.5-5 0-2 1-3.5 2-4.5-4-1-9-1-13 0 1 1 2 2.5 2 4.5 0 2-1 4-2.5 5-2 1.5-4 3.5-4 6.5v4z" fill="#333333" stroke="#fff" stroke-width="1.2"/><path d="m11.5 37h21v3h-21v-3z" fill="#333333" stroke="#fff" stroke-width="1.2"/>"""
}

# Unicode fallback
PIECE_UNICODE = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚"
}

def render_board_svg(
    board,
    size=480,
    flipped=False,
    highlight_squares=None,
    last_move=None,
    arrows=None,
    selected_sq=None,
    legal_destinations=None,
    king_in_check=True
):
    """
    Renders the chess board as an SVG string.
    
    Args:
        board (Board): Chess board state.
        size (int): Width/height in pixels.
        flipped (bool): If True, view from Black's perspective (h1 at top left).
        highlight_squares (dict): Mapping sq -> color hex string.
        last_move (tuple): (from_sq, to_sq) to highlight.
        arrows (list): List of (from_sq, to_sq, color, opacity, stroke_width) tuples.
        selected_sq (int): Selected square index (highlighted with yellow outline).
        legal_destinations (list): Squares to show legal move dots on.
        king_in_check (bool): Highlight king in red if in check.
        
    Returns:
        str: SVG XML string ready for st.components.v1.html or st.markdown.
    """
    sq_size = 50
    margin = 24
    board_px = sq_size * 8
    total_size = board_px + 2 * margin
    
    highlight_squares = highlight_squares or {}
    arrows = arrows or []
    legal_destinations = legal_destinations or []

    # Check if King is in check
    check_sq = None
    if king_in_check and board.in_check():
        k_char = "K" if board.turn == "w" else "k"
        for s, p in enumerate(board.squares):
            if p == k_char:
                check_sq = s
                break

    # SVG header & defs for arrowhead markers
    svg = [
        f'<svg width="{size}" height="{size}" viewBox="0 0 {total_size} {total_size}" '
        f'xmlns="http://www.w3.org/2000/svg" style="border-radius:12px; box-shadow:0 8px 30px rgba(0,0,0,0.35); font-family:sans-serif;">',
        '<defs>',
        # Arrowhead markers with multiple colors
        '<marker id="arrow-green" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#22c55e"/></marker>',
        '<marker id="arrow-gold" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#eab308"/></marker>',
        '<marker id="arrow-blue" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#3b82f6"/></marker>',
        '<marker id="arrow-red" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444"/></marker>',
        '</defs>',
        # Board border background
        f'<rect x="0" y="0" width="{total_size}" height="{total_size}" fill="#262522" rx="10"/>'
    ]

    # Coordinate labels
    files = "hgfedcba" if flipped else "abcdefgh"
    ranks = "12345678" if flipped else "87654321"

    for i, f in enumerate(files):
        x = margin + i * sq_size + sq_size / 2
        # Bottom label
        svg.append(f'<text x="{x}" y="{total_size - 7}" font-size="12" fill="#c3c2bf" font-weight="600" text-anchor="middle">{f}</text>')
        # Top label
        svg.append(f'<text x="{x}" y="16" font-size="12" fill="#c3c2bf" font-weight="600" text-anchor="middle">{f}</text>')

    for i, r in enumerate(ranks):
        y = margin + i * sq_size + sq_size / 2 + 4
        # Left label
        svg.append(f'<text x="12" y="{y}" font-size="12" fill="#c3c2bf" font-weight="600" text-anchor="middle">{r}</text>')
        # Right label
        svg.append(f'<text x="{total_size - 12}" y="{y}" font-size="12" fill="#c3c2bf" font-weight="600" text-anchor="middle">{r}</text>')

    # Board squares
    light_sq_color = "#ebecd0"
    dark_sq_color = "#779556"

    for r in range(8):
        for c in range(8):
            sq = (7 - r) * 8 + (7 - c) if flipped else r * 8 + c
            x = margin + c * sq_size
            y = margin + r * sq_size

            is_light = (r + c) % 2 == 0
            base_color = light_sq_color if is_light else dark_sq_color
            sq_fill = base_color

            # Square highlight overrides
            if check_sq == sq:
                sq_fill = "rgba(239, 68, 68, 0.75)"  # Red for check
            elif selected_sq == sq:
                sq_fill = "#f6f669"  # Selected piece
            elif last_move and (sq == last_move[0] or sq == last_move[1]):
                sq_fill = "#baca44" if is_light else "#aaa23a"  # Last move highlight
            elif sq in highlight_squares:
                sq_fill = highlight_squares[sq]

            svg.append(f'<rect x="{x}" y="{y}" width="{sq_size}" height="{sq_size}" fill="{sq_fill}"/>')

            # Legal destination indicator dot
            if sq in legal_destinations:
                has_piece = board.squares[sq] != "."
                if has_piece:
                    # Capture ring
                    svg.append(f'<circle cx="{x + sq_size/2}" cy="{y + sq_size/2}" r="{sq_size*0.4}" fill="none" stroke="rgba(0,0,0,0.25)" stroke-width="5"/>')
                else:
                    # Move dot
                    svg.append(f'<circle cx="{x + sq_size/2}" cy="{y + sq_size/2}" r="{sq_size*0.16}" fill="rgba(0,0,0,0.25)"/>')

    # Pieces
    for r in range(8):
        for c in range(8):
            sq = (7 - r) * 8 + (7 - c) if flipped else r * 8 + c
            p = board.squares[sq]
            if p != "." and p in PIECE_SVGS:
                x = margin + c * sq_size
                y = margin + r * sq_size
                # Scale from 45x45 standard piece view to 46x46 in 50x50 sq
                svg.append(f'<g transform="translate({x + 2.5}, {y + 2.5}) scale({sq_size/48})">')
                svg.append(PIECE_SVGS[p])
                svg.append('</g>')

    # Arrows (e.g. for best moves / search candidates)
    for arrow_spec in arrows:
        if len(arrow_spec) == 2:
            frm, to = arrow_spec
            color, opacity, stroke_w = "#22c55e", 0.85, 5
        elif len(arrow_spec) == 3:
            frm, to, color = arrow_spec
            opacity, stroke_w = 0.85, 5
        else:
            frm, to, color, opacity, stroke_w = arrow_spec

        marker_id = "arrow-green"
        if "gold" in color or "eab308" in color or "yellow" in color:
            marker_id = "arrow-gold"
        elif "blue" in color or "3b82f6" in color:
            marker_id = "arrow-blue"
        elif "red" in color or "ef4444" in color:
            marker_id = "arrow-red"

        # Coordinates
        r1, c1 = frm // 8, frm % 8
        r2, to_c = to // 8, to % 8
        if flipped:
            r1, c1 = 7 - r1, 7 - c1
            r2, to_c = 7 - r2, 7 - to_c

        x1 = margin + c1 * sq_size + sq_size / 2
        y1 = margin + r1 * sq_size + sq_size / 2
        x2 = margin + to_c * sq_size + sq_size / 2
        y2 = margin + r2 * sq_size + sq_size / 2

        # Shorten arrow slightly so marker tip hits square center cleanly
        dx = x2 - x1
        dy = y2 - y1
        dist = (dx*dx + dy*dy) ** 0.5
        if dist > 0:
            x2_adj = x2 - (dx / dist) * 10
            y2_adj = y2 - (dy / dist) * 10
        else:
            x2_adj, y2_adj = x2, y2

        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2_adj}" y2="{y2_adj}" '
            f'stroke="{color}" stroke-width="{stroke_w}" stroke-linecap="round" '
            f'opacity="{opacity}" marker-end="url(#{marker_id})"/>'
        )

    svg.append('</svg>')
    return "".join(svg)
