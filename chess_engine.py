"""
Board layout
------------
squares is a flat list of 64 characters. Index = row * 8 + col.
    row 0 = rank 8 (Black's back rank), row 7 = rank 1 (White's back rank)
    col 0 = file a, col 7 = file h
So a8 = 0, h8 = 7, a1 = 56, e1 = 60, h1 = 63.

Pieces: 'PNBRQK' = White, 'pnbrqk' = Black, '.' = empty.
P-Pawn N-Knight B-Bishop R-Rook Q-Queen K-King

A move is a tuple (from_sq, to_sq, promo) where promo is '' or one of 'qrbn'.

Board.push(move) returns a NEW Board (the old one is untouched). That makes
search code (MCTS) simple and bug-free: no undo logic needed.
"""

#FEN(Forsyth–Edwards Notation)
#            intial board                              turn Castling Rights '-':No en passant target square  0:No halfmoves have occurred since the last pawn move or capture. 
#1:This is fullmove number 1.
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# ----------------------------------------------------------------------------
# Precomputed tables
# ----------------------------------------------------------------------------
# First four are orthogonal (rook), last four are diagonal (bishop).
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
KNIGHT_JUMPS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]

#rays stores the squares visible from every square in each sliding-piece direction.
def _build_tables():
    rays, knight, king = [], [], []
    for sq in range(64):
        r, c = sq // 8, sq % 8
        sq_rays = []
        for dr, dc in DIRS:
            ray, rr, cc = [], r + dr, c + dc
            #ROOK for DIRS[0:4] and BISHOP for DIRS[4:8]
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


RAYS, KNIGHT_TARGETS, KING_TARGETS = _build_tables()

_RIGHTS_LOST = {
    60: "KQ",  # Moving the white king loses both rights
    63: "K",   # Moving or capturing the h1 rook loses kingside rights
    56: "Q",   # Moving or capturing the a1 rook loses queenside rights
    4: "kq",   # Moving the black king loses both rights
    7: "k",    # Moving or capturing the h8 rook
    0: "q",    # Moving or capturing the a8 rook
}

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def sq_name(sq):
    return "abcdefgh"[sq % 8] + str(8 - sq // 8)


def name_to_sq(name):
    return (8 - int(name[1])) * 8 + "abcdefgh".index(name[0])


#UCI Notation like e7e8q
def move_to_uci(move):
    frm, to, promo = move
    return sq_name(frm) + sq_name(to) + promo


# ----------------------------------------------------------------------------
# Board
# ----------------------------------------------------------------------------
class Board:
    def __init__(self, fen=START_FEN):
        self.parent = None          # previous Board (used for repetition checks)
        self.ply = 0                # half-moves played since this Board was created from FEN
        self._legal = None          # cache
        self._key = None            # cache
        self.set_fen(fen)

    # ---------------------------------------------------------------- FEN
    def set_fen(self, fen):
        parts = fen.split()
        rows = parts[0].split("/")
        squares = []
        for row in rows:
            for ch in row:
                if ch.isdigit():
                    squares.extend("." * int(ch))
                else:
                    squares.append(ch)
        assert len(squares) == 64, "bad FEN board"
        self.squares = squares
        self.turn = parts[1] if len(parts) > 1 else "w"
        cr = parts[2] if len(parts) > 2 else "-"
        self.castling = "" if cr == "-" else cr
        ep = parts[3] if len(parts) > 3 else "-"
        self.ep = -1 if ep == "-" else name_to_sq(ep)
        self.halfmove = int(parts[4]) if len(parts) > 4 else 0
        self.fullmove = int(parts[5]) if len(parts) > 5 else 1
        self.parent = None
        self._legal = None
        self._key = None

    def fen(self):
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
        lines = []
        for r in range(8):
            lines.append(str(8 - r) + " " + " ".join(self.squares[r * 8:(r + 1) * 8]))
        lines.append("  a b c d e f g h")
        return "\n".join(lines)

    def key(self):
        """Hashable position identity (for repetition detection)."""
        if self._key is None:
            self._key = ("".join(self.squares), self.turn, self.castling, self.ep)
        return self._key

    # ------------------------------------------------------- attack detection
    def is_attacked(self, sq, by_white):
        """Is `sq` attacked by any piece of the given colour?"""
        b = self.squares
        r, c = sq // 8 , sq % 8

        # Pawns (white pawns attack upward = toward row 0)
        if by_white:
            if r < 7:
                if c > 0 and b[sq + 7] == "P":
                    return True
                if c < 7 and b[sq + 9] == "P":
                    return True
            knight, king, rook, bishop, queen = "N", "K", "R", "B", "Q"
        else:
            if r > 0:
                if c > 0 and b[sq - 9] == "p":
                    return True
                if c < 7 and b[sq - 7] == "p":
                    return True
            knight, king, rook, bishop, queen = "n", "k", "r", "b", "q"

        for t in KNIGHT_TARGETS[sq]:
            if b[t] == knight:
                return True
        for t in KING_TARGETS[sq]:
            if b[t] == king:
                return True

        rays = RAYS[sq]
        for d in range(8):
            slider = rook if d < 4 else bishop
            for t in rays[d]:
                p = b[t]
                if p != ".":
                    if p == slider or p == queen:
                        return True
                    break
        return False

    def in_check(self):
        white = self.turn == "w"
        ksq = self.squares.index("K" if white else "k")
        return self.is_attacked(ksq, by_white=not white)

    # ------------------------------------------------------ move generation
    def pseudo_legal_moves(self):
        """All moves that obey piece movement rules (may leave own king in check)."""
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

            if t == "P":
                step = -8 if white else 8
                start_row = 6 if white else 1
                last_row = 0 if white else 7
                r, c = divmod(sq, 8)

                def add(to):
                    if to // 8 == last_row:
                        for pr in "qrbn":
                            moves.append((sq, to, pr))
                    else:
                        moves.append((sq, to, ""))

                one = sq + step
                if b[one] == ".":
                    add(one)
                    if r == start_row and b[one + step] == ".":
                        moves.append((sq, one + step, ""))
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 8:
                        to = one + dc
                        if b[to] != "." and is_enemy(b[to]):
                            add(to)
                        elif to == self.ep:
                            moves.append((sq, to, ""))

            elif t == "N":
                for to in KNIGHT_TARGETS[sq]:
                    if b[to] == "." or is_enemy(b[to]):
                        moves.append((sq, to, ""))

            elif t == "K":
                for to in KING_TARGETS[sq]:
                    if b[to] == "." or is_enemy(b[to]):
                        moves.append((sq, to, ""))
                self._castling_moves(sq, white, moves)

            else:  # B, R, Q
                dirs = range(0, 4) if t == "R" else range(4, 8) if t == "B" else range(8)
                for d in dirs:
                    for to in RAYS[sq][d]:
                        q = b[to]
                        if q == ".":
                            moves.append((sq, to, ""))
                        else:
                            if is_enemy(q):
                                moves.append((sq, to, ""))
                            break
        return moves

    def _castling_moves(self, ksq, white, moves):
        if not self.castling:
            return
        b = self.squares
        if white:
            if ksq != 60:
                return
            ks, qs, rook = "K" in self.castling, "Q" in self.castling, "R"
            home = 60
        else:
            if ksq != 4:
                return
            ks, qs, rook = "k" in self.castling, "q" in self.castling, "r"
            home = 4
        if not (ks or qs):
            return
        enemy_is_white = not white
        if self.is_attacked(home, enemy_is_white):   # can't castle out of check
            return
        if ks and b[home + 3] == rook and b[home + 1] == "." and b[home + 2] == ".":
            if not self.is_attacked(home + 1, enemy_is_white) and \
               not self.is_attacked(home + 2, enemy_is_white):
                moves.append((home, home + 2, ""))
        if qs and b[home - 4] == rook and b[home - 1] == "." and \
           b[home - 2] == "." and b[home - 3] == ".":
            if not self.is_attacked(home - 1, enemy_is_white) and \
               not self.is_attacked(home - 2, enemy_is_white):
                moves.append((home, home - 2, ""))

    def legal_moves(self):
        if self._legal is not None:
            return self._legal
        white = self.turn == "w"
        king = "K" if white else "k"
        legal = []
        for m in self.pseudo_legal_moves():
            nb = self.push(m)
            if not nb.is_attacked(nb.squares.index(king), by_white=not white):
                legal.append(m)
        self._legal = legal
        return legal

    # ------------------------------------------------------------ making moves
    def push(self, move):
        """Return a new Board with `move` played. Does not check legality."""
        frm, to, promo = move
        b = self.squares[:]
        piece = b[frm]
        white = piece.isupper()
        t = piece.upper()
        capture = b[to] != "."
        new_ep = -1

        if t == "P":
            # en passant capture: pawn moves diagonally onto empty ep square
            if to == self.ep and not capture and frm % 8 != to % 8:
                b[to + 8 if white else to - 8] = "."
                capture = True
            if abs(to - frm) == 16:
                new_ep = (frm + to) // 2
            if promo:
                piece = promo.upper() if white else promo
        elif t == "K" and abs(to - frm) == 2:          # castling: also move the rook
            if to > frm:
                b[frm + 1], b[frm + 3] = b[frm + 3], "."
            else:
                b[frm - 1], b[frm - 4] = b[frm - 4], "."

        b[to] = piece
        b[frm] = "."

        cr = self.castling
        if cr:
            for s in (frm, to):
                lost = _RIGHTS_LOST.get(s)
                if lost:
                    cr = "".join(ch for ch in cr if ch not in lost)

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
        """Play a move like 'e2e4' or 'e7e8q'. Raises ValueError if illegal."""
        move = (name_to_sq(text[0:2]), name_to_sq(text[2:4]), text[4:5])
        if move not in self.legal_moves():
            raise ValueError("illegal move: " + text)
        return self.push(move)

    # --------------------------------------------------------- game outcome
    def repetition_count(self):
        """How many times this position has occurred (including now)."""
        k = self.key()
        n, node = 1, self.parent
        for _ in range(self.halfmove):     # older positions can't repeat
            if node is None:
                break
            if node.key() == k:
                n += 1
            node = node.parent
        return n

    def insufficient_material(self):
        others = [p for p in self.squares if p not in ".kK"]
        if not others:
            return True                                   # K vs K
        if len(others) == 1 and others[0] in "nNbB":
            return True                                   # K+minor vs K
        return False

    def result(self):
        """None if game continues, else '1-0', '0-1' or '1/2-1/2'."""
        if not self.legal_moves():
            if self.in_check():
                return "0-1" if self.turn == "w" else "1-0"   # checkmate
            return "1/2-1/2"                                  # stalemate
        if self.halfmove >= 100:                              # 50-move rule
            return "1/2-1/2"
        if self.insufficient_material():
            return "1/2-1/2"
        if self.repetition_count() >= 3:
            return "1/2-1/2"
        return None

    def is_game_over(self):
        return self.result() is not None


# ----------------------------------------------------------------------------
# Perft: count leaf nodes of the move tree. Used to validate move generation.
# ----------------------------------------------------------------------------
def perft(board, depth):
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if depth == 1:
        return len(moves)
    return sum(perft(board.push(m), depth - 1) for m in moves)


if __name__ == "__main__":
    import random
    # Quick demo: one random-vs-random game.
    board = Board()
    while not board.is_game_over() and board.ply < 300:
        board = board.push(random.choice(board.legal_moves()))
    print(board)
    print("Result:", board.result() or "unfinished (move cap)", "| FEN:", board.fen())