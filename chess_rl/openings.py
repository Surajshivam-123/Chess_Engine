"""
Standard Opening Suite for Engine Tournaments and Checkpoint Benchmarking.
Contains 20 balanced, high-level opening positions across standard 8-ply (4-move) lines.
Enforces balanced color-reversal play (each opening played twice: once White, once Black).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List
import chess


@dataclass
class OpeningPosition:
    """Represents a standard tournament opening position."""
    eco: str
    name: str
    moves_san: str
    fen: str

    def to_board(self) -> chess.Board:
        return chess.Board(self.fen)


# Standard Balanced Tournament Openings (8 plies / 4 moves per side)
STANDARD_OPENINGS: List[OpeningPosition] = [
    OpeningPosition(
        eco="C65",
        name="Ruy Lopez: Berlin Defense",
        moves_san="1. e4 e5 2. Nf3 Nc6 3. Bb5 Nf6 4. O-O Nxe4",
        fen="r1bqkb1r/pppp1ppp/2n5/1B2p3/4n3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 0 5",
    ),
    OpeningPosition(
        eco="C88",
        name="Ruy Lopez: Closed Mainline",
        moves_san="1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6",
        fen="r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",
    ),
    OpeningPosition(
        eco="B90",
        name="Sicilian Defense: Najdorf Variation",
        moves_san="1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6",
        fen="rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    ),
    OpeningPosition(
        eco="B70",
        name="Sicilian Defense: Dragon Variation",
        moves_san="1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 g6",
        fen="rnbqkbnr/pp2pp1p/3p2p1/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="B22",
        name="Sicilian Defense: Alapin Variation",
        moves_san="1. e4 c5 2. c3 d5 3. exd5 Qxd5 4. d4 Nf6",
        fen="rnb1kb1r/pp2pppp/5n2/2pq4/3P4/2P5/PP3PPP/RNBQKBNR w KQkq - 1 5",
    ),
    OpeningPosition(
        eco="C11",
        name="French Defense: Classical",
        moves_san="1. e4 e6 2. d4 d5 3. Nc3 Nf6 4. Bg5 Be7",
        fen="rnbqk2r/ppp1bppp/4pn2/3p2B1/3PP3/2N5/PPP2PPP/R2QKBNR w KQkq - 4 5",
    ),
    OpeningPosition(
        eco="C18",
        name="French Defense: Winawer Advance",
        moves_san="1. e4 e6 2. d4 d5 3. Nc3 Bb4 4. e5 c5",
        fen="rnbqk1nr/pp3ppp/4p3/2ppP3/1b1P4/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="B12",
        name="Caro-Kann Defense: Advance Variation",
        moves_san="1. e4 c6 2. d4 d5 3. e5 Bf5 4. Nf3 e6",
        fen="rn1qkbnr/pp3ppp/2p1p3/3pPb2/3P4/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="D37",
        name="Queen's Gambit Declined: Traditional",
        moves_san="1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Nf3 Be7",
        fen="rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 4 5",
    ),
    OpeningPosition(
        eco="D20",
        name="Queen's Gambit Accepted",
        moves_san="1. d4 d5 2. c4 dxc4 3. e3 Nf6 4. Bxc4 e6",
        fen="rnbqkb1r/ppp2ppp/4pn2/8/2BP4/4P3/PP3PPP/RNBQK1NR w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="E97",
        name="King's Indian Defense: Mar del Plata",
        moves_san="1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6",
        fen="rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="E60",
        name="King's Indian Defense: Fianchetto",
        moves_san="1. d4 Nf6 2. c4 g6 3. g3 Bg7 4. Bg2 O-O",
        fen="rnbq1rk1/ppppppbp/5np1/8/2PP4/6P1/PP2PPBP/RNBQK1NR w KQ - 3 5",
    ),
    OpeningPosition(
        eco="E32",
        name="Nimzo-Indian Defense: Classical",
        moves_san="1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. Qc2 O-O",
        fen="rnbq1rk1/pppp1ppp/4pn2/8/1bPP4/2N5/PPQ1PPPP/R1B1KBNR w KQ - 4 5",
    ),
    OpeningPosition(
        eco="D85",
        name="Grünfeld Defense: Exchange",
        moves_san="1. d4 Nf6 2. c4 g6 3. Nc3 d5 4. cxd5 Nxd5",
        fen="rnbqkb1r/ppp1pp1p/6p1/3n4/3P4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="D15",
        name="Slav Defense: Three Knights",
        moves_san="1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 dxc4",
        fen="rnbqkb1r/pp2pppp/2p2n2/8/2pP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5",
    ),
    OpeningPosition(
        eco="A29",
        name="English Opening: Four Knights",
        moves_san="1. c4 e5 2. Nc3 Nf6 3. Nf3 Nc6 4. g3 Bb4",
        fen="r1bqk2r/pppp1ppp/2n2n2/4p3/1bP5/2N2NP1/PP1PPP1P/R1BQKB1R w KQkq - 1 5",
    ),
    OpeningPosition(
        eco="C50",
        name="Italian Game: Giuoco Piano",
        moves_san="1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6",
        fen="r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5",
    ),
    OpeningPosition(
        eco="C45",
        name="Scotch Game: Mieses Variation",
        moves_san="1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Nf6",
        fen="r1bqkb1r/pppp1ppp/2n2n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    ),
    OpeningPosition(
        eco="A07",
        name="King's Indian Attack",
        moves_san="1. Nf3 d5 2. g3 Nf6 3. Bg2 c6 4. O-O Bg4",
        fen="rn1qkb1r/pp2pppp/2p2n2/3p4/6b1/5NP1/PPPPPPBP/RNBQ1RK1 w kq - 2 5",
    ),
    OpeningPosition(
        eco="A46",
        name="Torre Attack",
        moves_san="1. d4 Nf6 2. Nf3 e6 3. Bg5 c5 4. e3 Qb6",
        fen="rnb1kb1r/pp1p1ppp/1q2pn2/2p3B1/3P4/4PN2/PPP2PPP/RN1QKB1R w KQkq - 1 5",
    ),
]


def get_opening_suite(count: int = 20) -> List[OpeningPosition]:
    """Returns a subset or full opening suite up to `count` openings."""
    if count <= len(STANDARD_OPENINGS):
        return STANDARD_OPENINGS[:count]
    return get_diverse_opening_suite(count=count, seed=42)


def _material_balance(board: chess.Board) -> int:
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    score = 0
    for pt, v in vals.items():
        score += v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
    return score


def get_diverse_opening_suite(count: int = 100, seed: int = 42) -> List[OpeningPosition]:
    """
    Deterministically builds `count` unique, balanced 8-to-10-ply opening positions
    (first 20 from STANDARD_OPENINGS, followed by balanced 1-2 ply continuations
    that keep |material_balance| <= 1 and avoid immediate game-over states).
    Suitable for running 100-to-200 non-duplicate color-reversed evaluation games.
    """
    import random

    suite: List[OpeningPosition] = list(STANDARD_OPENINGS)
    if count <= len(suite):
        return suite[:count]

    rng = random.Random(seed)
    seen_epds = {b.to_board().epd() for b in suite}
    attempts = 0
    max_attempts = count * 40

    while len(suite) < count and attempts < max_attempts:
        attempts += 1
        base = STANDARD_OPENINGS[attempts % len(STANDARD_OPENINGS)]
        b = base.to_board()
        n_extra = 2 if (attempts % 3 != 0) else 1
        extra_sans: List[str] = []
        valid = True
        for _ in range(n_extra):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over(claim_draw=True):
                valid = False
                break
            # Prefer non-checking / development / quiet moves so positions stay balanced
            quiet = [m for m in legal if not b.gives_check(m)]
            pool = quiet if quiet else legal
            mv = rng.choice(pool)
            extra_sans.append(b.san(mv))
            b.push(mv)
        if not valid or b.is_game_over(claim_draw=True):
            continue
        if abs(_material_balance(b)) > 1:
            continue
        epd = b.epd()
        if epd in seen_epds:
            continue
        seen_epds.add(epd)
        suite.append(
            OpeningPosition(
                eco=base.eco,
                name=f"{base.name} (Var {len(suite) + 1})",
                moves_san=f"{base.moves_san} + {' '.join(extra_sans)}",
                fen=b.fen(),
            )
        )

    return suite[:count]
