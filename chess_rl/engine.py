# =============================================================================
# Cell 2: Chess Engine Implementation
# =============================================================================
# Purpose:
#   A complete, pure-Python chess engine with zero external binary dependencies.
#
# Key Design Features:
#   1. Flat 64-square array representation:
#      - Squares are indexed 0..63: 0 is 'a8' (top-left), 63 is 'h1' (bottom-right).
#      - Row r = sq // 8 (r=0 is rank 8, r=7 is rank 1).
#      - Col c = sq % 8  (c=0 is file a, c=7 is file h).
#   2. Precomputed lookup tables:
#      - Ray directions for sliding pieces (Rook, Bishop, Queen).
#      - Knight leap targets and King adjacent steps.
#   3. Immutable Copy-on-Write State:
#      - Board.push(move) returns a new Board instance without mutating the parent.
#      - Thread-safe and ideal for Monte Carlo Tree Search (no complex unmake logic).
#   4. Full Rule Support:
#      - Castling (kingside/queenside with attack-path validation).
#      - En passant captures and tracking.
#      - Pawn promotion (Queen, Rook, Bishop, Knight).
#      - Checkmate, stalemate, 50-move rule, threefold repetition, insufficient material.
# =============================================================================

# Standard FEN string representing the initial standard chess position
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Direction deltas (dr, dc) on the 8x8 grid:
#   - Indices 0..3: Orthogonal (Up, Down, Left, Right) -> used by Rooks and Queens
#   - Indices 4..7: Diagonal (NW, NE, SW, SE)          -> used by Bishops and Queens
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

# Knight move deltas: 8 possible 'L-shaped' leaps
KNIGHT_JUMPS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]

def _build_tables():
    """
    Precomputes geometric movement tables for every square (0..63) at startup.
    Precomputing eliminates bounds checks and repetitive math during MCTS search.
    
    Returns:
        rays:           List of 64 elements; each contains 8 directional ray lists.
        knight_targets: List of 64 elements; each contains legal jump square indices.
        king_targets:   List of 64 elements; each contains 1-step adjacent square indices.
    """
    rays, knight, king = [], [], []
    for sq in range(64):
        r, c = sq // 8, sq % 8
        sq_rays = []
        for dr, dc in DIRS:
            ray, rr, cc = [], r + dr, c + dc
            while 0 <= rr < 8 and 0 <= cc < 8:
                ray.append(rr * 8 + cc)
                rr += dr
                cc += dc
            sq_rays.append(ray)
        rays.append(sq_rays)
        knight.append([(r + dr) * 8 + (c + dc) for dr, dc in KNIGHT_JUMPS
                       if 0 <= r + dr < 8 and 0 <= c + dc < 8])
        king.append([(r + dr) * 8 + (c + dc) for dr, dc in DIRS
                     if 0 <= r + dr < 8 and 0 <= c + dc < 8])
    return rays, knight, king

# Generate global static lookup tables
RAYS, KNIGHT_TARGETS, KING_TARGETS = _build_tables()

# Castling rights lost when specific king or rook squares move or are captured
_RIGHTS_LOST = {
    60: "KQ",  # White king moves -> loses both White castling rights
    63: "K",   # White h1 rook moves or captured -> loses White kingside right
    56: "Q",   # White a1 rook moves or captured -> loses White queenside right
    4: "kq",   # Black king moves -> loses both Black castling rights
    7: "k",    # Black h8 rook moves or captured -> loses Black kingside right
    0: "q",    # Black a8 rook moves or captured -> loses Black queenside right
}

def sq_name(sq):
    """Converts a square index (0..63) to algebraic notation (e.g., 0 -> 'a8', 60 -> 'e1')."""
    return "abcdefgh"[sq % 8] + str(8 - sq // 8)

def name_to_sq(name):
    """Converts an algebraic square name to an integer index (e.g., 'e1' -> 60, 'a8' -> 0)."""
    return (8 - int(name[1])) * 8 + "abcdefgh".index(name[0])

def move_to_uci(move):
    """
    Formats an internal move tuple (frm, to, promo) into standard UCI notation.
    Example: (52, 36, '') -> 'e2e4', (12, 4, 'q') -> 'e7e8q'.
    """
    frm, to, promo = move
    return sq_name(frm) + sq_name(to) + promo

def uci_to_move(text):
    """
    Converts a UCI string (e.g., 'e2e4', 'e7e8q') into an internal move tuple (frm, to, promo).
    """
    text = text.strip().lower()
    return (name_to_sq(text[0:2]), name_to_sq(text[2:4]), text[4:5] if len(text) > 4 else "")


class Board:
    """
    Pure-Python chess board with immutable state transitions.
    
    Attributes:
        squares (list): 64 chars representing pieces ('P','N','B','R','Q','K' for White;
                        'p','n','b','r','q','k' for Black; '.' for empty).
        turn (str): 'w' if White to move, 'b' if Black to move.
        castling (str): Available castling rights, e.g. 'KQkq', or '' if none.
        ep (int): En passant target square index (0..63), or -1 if unavailable.
        halfmove (int): Halfmove clock for 50-move rule (resets on pawn push or capture).
        fullmove (int): Fullmove counter incremented after Black's move.
        parent (Board): Pointer to previous board position (used for threefold repetition).
        ply (int): Number of plies (half-moves) elapsed in the game.
    """
    def __init__(self, fen=START_FEN):
        self.parent = None
        self.ply = 0
        self._legal = None  # Cache for legal moves
        self._key = None    # Cache for hash key
        self.set_fen(fen)

    def set_fen(self, fen):
        """Initializes board state from a standard FEN (Forsyth-Edwards Notation) string."""
        parts = fen.split()
        rows = parts[0].split("/")
        squares = []
        for row in rows:
            for ch in row:
                if ch.isdigit():
                    squares.extend("." * int(ch))  # Expand empty count
                else:
                    squares.append(ch)
        assert len(squares) == 64, "invalid FEN board string: must contain 64 squares"
        self.squares = squares
        self.turn = parts[1] if len(parts) > 1 else "w"
        cr = parts[2] if len(parts) > 2 else "-"
        self.castling = "" if cr == "-" else cr
        ep = parts[3] if len(parts) > 3 else "-"
        self.ep = -1 if ep == "-" else name_to_sq(ep)
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1
        self.parent = None
        self.ply = 0
        self._legal = None
        self._key = None

    def fen(self):
        """Serializes the current board state back into standard FEN format."""
        rows = []
        for r in range(8):
            out, empty = "", 0
            for ch in self.squares[r * 8:(r + 1) * 8]:
                if ch == ".":
                    empty += 1
                else:
                    if empty:
                        out += str(empty)
                        empty = 0
                    out += ch
            if empty:
                out += str(empty)
            rows.append(out)
        ep = "-" if self.ep == -1 else sq_name(self.ep)
        return "%s %s %s %s %d %d" % ("/".join(rows), self.turn,
                                      self.castling or "-", ep,
                                      self.halfmove, self.fullmove)

    def __str__(self):
        """Returns a formatted 2D ASCII representation of the chessboard."""
        lines = []
        for r in range(8):
            lines.append(str(8 - r) + " " + " ".join(self.squares[r * 8:(r + 1) * 8]))
        lines.append("  a b c d e f g h")
        return "\n".join(lines)

    def _effective_ep(self):
        """Returns `self.ep` only if an en passant capture is legally possible, else -1."""
        if self.ep == -1:
            return -1
        white = self.turn == "w"
        pawn = "P" if white else "p"
        king = "K" if white else "k"
        attacker_row = 3 if white else 4
        ep_col = self.ep % 8
        for dc in (-1, 1):
            nc = ep_col + dc
            if 0 <= nc < 8:
                from_sq = attacker_row * 8 + nc
                if self.squares[from_sq] == pawn:
                    nb = self.push((from_sq, self.ep, ""))
                    if not nb.is_attacked(nb.squares.index(king), by_white=not white):
                        return self.ep
        return -1

    def key(self):
        """
        Returns a lightweight hashable tuple representing the state.
        Includes en passant only when a legal en passant capture exists
        for FIDE-accurate threefold repetition detection.
        """
        if self._key is None:
            self._key = ("".join(self.squares), self.turn, self.castling, self._effective_ep())
        return self._key

    def is_attacked(self, sq, by_white):
        """
        Checks whether square `sq` is under attack by the specified side.
        
        Args:
            sq (int): Square index (0..63) being checked.
            by_white (bool): True if checking attacks from White, False for Black.
            
        Returns:
            bool: True if `sq` is attacked by any opposing piece, False otherwise.
        """
        b = self.squares
        r, c = sq // 8, sq % 8

        # 1. Pawn Attacks (Pawns attack diagonally forward from their perspective)
        if by_white:
            # White pawn attacks come from row below (higher row index r+1)
            if r < 7:
                if c > 0 and b[sq + 7] == "P": return True
                if c < 7 and b[sq + 9] == "P": return True
            knight, king, rook, bishop, queen = "N", "K", "R", "B", "Q"
        else:
            # Black pawn attacks come from row above (lower row index r-1)
            if r > 0:
                if c > 0 and b[sq - 9] == "p": return True
                if c < 7 and b[sq - 7] == "p": return True
            knight, king, rook, bishop, queen = "n", "k", "r", "b", "q"

        # 2. Knight Attacks
        for t in KNIGHT_TARGETS[sq]:
            if b[t] == knight: return True

        # 3. King Attacks (adjacent squares)
        for t in KING_TARGETS[sq]:
            if b[t] == king: return True

        # 4. Sliding Piece Attacks (Rook, Bishop, Queen) along precomputed rays
        rays = RAYS[sq]
        for d in range(8):
            # First 4 directions are orthogonal (Rook/Queen); next 4 diagonal (Bishop/Queen)
            slider = rook if d < 4 else bishop
            for t in rays[d]:
                p = b[t]
                if p != ".":
                    if p == slider or p == queen: return True
                    break  # Line of sight is blocked by piece 'p'
        return False

    def in_check(self):
        """Returns True if the side currently to move is in check."""
        white = self.turn == "w"
        ksq = self.squares.index("K" if white else "k")
        return self.is_attacked(ksq, by_white=not white)

    def pseudo_legal_moves(self):
        """
        Generates all moves allowed by piece movement rules without checking
        whether the player's own king is left in check.
        
        Returns:
            list: Move tuples (frm, to, promo).
        """
        b = self.squares
        white = self.turn == "w"
        moves = []
        is_mine = str.isupper if white else str.islower
        is_enemy = str.islower if white else str.isupper

        for sq in range(64):
            p = b[sq]
            if p == "." or not is_mine(p):
                continue
            t = p.upper()

            # --- Pawn Moves ---
            if t == "P":
                step = -8 if white else 8          # Forward one rank
                start_row = 6 if white else 1      # Starting pawn rank
                last_row = 0 if white else 7       # Promotion rank
                r, c = divmod(sq, 8)

                def add(to):
                    """Appends pawn move, branching into 4 promotions if reaching last row."""
                    if to // 8 == last_row:
                        for pr in "qrbn": moves.append((sq, to, pr))
                    else:
                        moves.append((sq, to, ""))

                # Single push
                one = sq + step
                if b[one] == ".":
                    add(one)
                    # Double push from initial rank if path is clear
                    if r == start_row and b[one + step] == ".":
                        moves.append((sq, one + step, ""))

                # Diagonal captures & en passant
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 8:
                        to = one + dc
                        if b[to] != "." and is_enemy(b[to]):
                            add(to)
                        elif to == self.ep:  # En passant capture
                            moves.append((sq, to, ""))

            # --- Knight Moves ---
            elif t == "N":
                for to in KNIGHT_TARGETS[sq]:
                    if b[to] == "." or is_enemy(b[to]):
                        moves.append((sq, to, ""))

            # --- King Moves & Castling ---
            elif t == "K":
                for to in KING_TARGETS[sq]:
                    if b[to] == "." or is_enemy(b[to]):
                        moves.append((sq, to, ""))
                self._castling_moves(sq, white, moves)

            # --- Sliding Pieces (Bishop, Rook, Queen) ---
            else:
                dirs = range(0, 4) if t == "R" else range(4, 8) if t == "B" else range(8)
                for d in dirs:
                    for to in RAYS[sq][d]:
                        q = b[to]
                        if q == ".":
                            moves.append((sq, to, ""))
                        else:
                            if is_enemy(q):
                                moves.append((sq, to, ""))  # Capture enemy piece
                            break  # Hit piece, ray cannot continue
        return moves

    def _castling_moves(self, ksq, white, moves):
        """
        Validates castling conditions and adds legal castling moves.
        Conditions checked:
          1. Castling right flags are present.
          2. Squares between King and Rook are empty.
          3. King is not currently in check.
          4. Squares traversed by King are not attacked.
        """
        if not self.castling: return
        b = self.squares
        if white:
            if ksq != 60: return
            ks, qs, rook = "K" in self.castling, "Q" in self.castling, "R"
            home = 60
        else:
            if ksq != 4: return
            ks, qs, rook = "k" in self.castling, "q" in self.castling, "r"
            home = 4
        if not (ks or qs): return
        enemy_is_white = not white
        if self.is_attacked(home, enemy_is_white): return  # Cannot castle out of check

        # Kingside castling
        if ks and b[home + 3] == rook and b[home + 1] == "." and b[home + 2] == ".":
            if not self.is_attacked(home + 1, enemy_is_white) and not self.is_attacked(home + 2, enemy_is_white):
                moves.append((home, home + 2, ""))

        # Queenside castling
        if qs and b[home - 4] == rook and b[home - 1] == "." and b[home - 2] == "." and b[home - 3] == ".":
            if not self.is_attacked(home - 1, enemy_is_white) and not self.is_attacked(home - 2, enemy_is_white):
                moves.append((home, home - 2, ""))

    def legal_moves(self):
        """
        Filters pseudo-legal moves to return strictly legal moves.
        Ensures the player's king is not left in check after the move.
        Caches the result in `self._legal` for fast repeated access.
        """
        if self._legal is not None:
            return self._legal
        white = self.turn == "w"
        king = "K" if white else "k"
        legal = []
        for m in self.pseudo_legal_moves():
            nb = self.push(m)
            # A move is legal if the mover's king is NOT in check in the resulting board
            if not nb.is_attacked(nb.squares.index(king), by_white=not white):
                legal.append(m)
        self._legal = legal
        return legal

    def push(self, move):
        """
        Executes a move and returns a brand-new immutable Board instance.
        
        Handles:
          - En passant capture (removes captured pawn behind target square).
          - King castling (moves associated rook).
          - Pawn promotions.
          - Castling right invalidation.
          - 50-move clock reset / increment.
          - Halfmove and fullmove updates.
        """
        frm, to, promo = move
        b = self.squares[:]  # Shallow copy 64-square list
        piece = b[frm]
        white = piece.isupper()
        t = piece.upper()
        capture = b[to] != "."
        new_ep = -1

        # 1. En Passant Capture Handling
        if t == "P":
            if to == self.ep and not capture and frm % 8 != to % 8:
                b[to + 8 if white else to - 8] = "."  # Remove captured pawn
                capture = True
            # Double pawn push sets en passant target square behind it
            if abs(to - frm) == 16:
                new_ep = (frm + to) // 2
            # Pawn promotion
            if promo:
                piece = promo.upper() if white else promo

        # 2. Castling Rook Relocation Handling
        elif t == "K" and abs(to - frm) == 2:
            if to > frm:  # Kingside: Rook moves from h-file to f-file
                b[frm + 1], b[frm + 3] = b[frm + 3], "."
            else:         # Queenside: Rook moves from a-file to d-file
                b[frm - 1], b[frm - 4] = b[frm - 4], "."

        # Place piece on destination square and empty source square
        b[to] = piece
        b[frm] = "."

        # 3. Invalidate Castling Rights if King or Rook moved / was captured
        cr = self.castling
        if cr:
            for s in (frm, to):
                lost = _RIGHTS_LOST.get(s)
                if lost:
                    cr = "".join(ch for ch in cr if ch not in lost)

        # Construct and return child Board instance
        nb = Board.__new__(Board)
        nb.squares = b
        nb.turn = "b" if white else "w"
        nb.castling = cr
        nb.ep = new_ep
        nb.halfmove = 0 if (t == "P" or capture) else self.halfmove + 1
        nb.fullmove = self.fullmove + (0 if white else 1)
        nb.parent = self
        nb.ply = self.ply + 1
        nb._legal = None
        nb._key = None
        return nb

    def push_uci(self, text):
        """Converts a UCI string (e.g. 'e2e4') to a move tuple, validates legality, and pushes it."""
        move = uci_to_move(text)
        if move not in self.legal_moves():
            raise ValueError("illegal move: " + text)
        return self.push(move)

    def repetition_count(self):
        """Traverses the parent chain to count how many times current position has occurred."""
        k = self.key()
        n, node = 1, self.parent
        for _ in range(self.halfmove):
            if node is None: break
            if node.key() == k: n += 1
            node = node.parent
        return n

    def insufficient_material(self):
        """Detects if position has insufficient material to deliver checkmate (e.g., K vs K, K+N vs K, K+B vs K, K+B vs K+B same color)."""
        others = [(sq, p) for sq, p in enumerate(self.squares) if p not in ".kK"]
        if not others:
            return True
        if len(others) == 1 and others[0][1] in "nNbB":
            return True
        if len(others) == 2:
            (sq1, p1), (sq2, p2) = others
            if p1 in "bB" and p2 in "bB" and p1 != p2:
                if ((sq1 // 8 + sq1 % 8) & 1) == ((sq2 // 8 + sq2 % 8) & 1):
                    return True
        return False

    def result(self):
        """
        Determines whether the game has ended and returns the standard outcome:
          '1-0'     : White wins by checkmate
          '0-1'     : Black wins by checkmate
          '1/2-1/2' : Draw (stalemate, 50-move rule, 3-fold repetition, or insufficient material)
          None      : Game is ongoing
        """
        if not self.legal_moves():
            if self.in_check():
                return "0-1" if self.turn == "w" else "1-0"  # Checkmate
            return "1/2-1/2"  # Stalemate
        if self.halfmove >= 100: return "1/2-1/2"            # 50-move rule (100 plies)
        if self.insufficient_material(): return "1/2-1/2"    # Insufficient material
        if self.repetition_count() >= 3: return "1/2-1/2"    # Threefold repetition
        return None

    def is_game_over(self):
        """Returns True if the game has concluded (checkmate or draw)."""
        return self.result() is not None

if __name__ == "__main__":
    # Quick Engine Verification
    board = Board()
    print("Starting Position:")
    print(board)
    print(f"\nWhite Legal Moves Count: {len(board.legal_moves())} (Expected: 20)")
    print(f"Sample moves: {[move_to_uci(m) for m in board.legal_moves()[:6]]}")

