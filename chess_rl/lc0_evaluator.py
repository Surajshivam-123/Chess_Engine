"""
Leela Chess Zero (Lc0) UCI Protocol Interface and Asynchronous Engine Wrapper.
Provides UCI communication, weights management, WDL probabilities, centipawn scoring,
candidate move extraction, and an automated mock fallback when lc0 binary is unavailable.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import chess

logger = logging.getLogger(__name__)


@dataclass
class Lc0CandidateMove:
    """Statistics for an individual candidate move explored by Lc0 MCTS."""
    uci: str
    visits: int = 0
    q_value: float = 0.0
    prior: float = 0.0
    winrate: float = 0.0
    pv: str = ""


@dataclass
class Lc0Analysis:
    """Comprehensive analytical evaluation returned by Lc0 search."""
    bestmove: str
    wdl: Tuple[float, float, float] = (0.333, 0.334, 0.333)  # (Win, Draw, Loss) probabilities [0, 1]
    score_cp: Optional[int] = 0                              # Centipawn score from current turn
    score_mate: Optional[int] = None                         # Mate in plies if detected
    nodes: int = 0
    nps: int = 0
    depth: int = 0
    time_ms: int = 0
    candidate_moves: List[Lc0CandidateMove] = field(default_factory=list)
    is_mock: bool = False
    raw_info_lines: List[str] = field(default_factory=list)

    @property
    def win_pct(self) -> float:
        return self.wdl[0] * 100.0

    @property
    def draw_pct(self) -> float:
        return self.wdl[1] * 100.0

    @property
    def loss_pct(self) -> float:
        return self.wdl[2] * 100.0

    @property
    def expected_score(self) -> float:
        """Expected score in [0.0, 1.0] from Win + 0.5 * Draw."""
        return self.wdl[0] + 0.5 * self.wdl[1]


class Lc0Evaluator:
    """
    Asynchronous process wrapper for Leela Chess Zero (Lc0) engine via the standard UCI protocol.
    Loads neural network weights (.pb or .onnx), issues search commands, and parses WDL probabilities.
    """

    def __init__(
        self,
        binary_path: Optional[Union[str, Path]] = None,
        weights_path: Optional[Union[str, Path]] = None,
        backend: str = "auto",
        threads: int = 2,
        nn_cache_size: int = 200000,
        default_nodes: int = 200,
        mock_if_missing: bool = True,
    ):
        self.binary_path = Path(binary_path) if binary_path else self._find_lc0_binary()
        self.weights_path = Path(weights_path) if weights_path else self._find_weights_file()
        self.backend = backend
        self.threads = threads
        self.nn_cache_size = nn_cache_size
        self.default_nodes = default_nodes
        self.mock_if_missing = mock_if_missing

        self.process: Optional[asyncio.subprocess.Process] = None
        self.is_mock = False
        self._is_ready = False
        self._sync_lock = threading.Lock()
        self._sync_loop: Optional[asyncio.AbstractEventLoop] = None
        self._sync_thread: Optional[threading.Thread] = None

        if not self.binary_path or not self.binary_path.exists() or not os.access(self.binary_path, os.X_OK):
            if self.mock_if_missing:
                self.is_mock = True
                logger.info("Lc0 binary not found or not executable. Operating in Lc0 Mock / Emulator mode.")
            else:
                raise FileNotFoundError(f"Lc0 binary not found at '{self.binary_path}'.")

    @staticmethod
    def _find_lc0_binary() -> Optional[Path]:
        """Searches system PATH and standard locations for the lc0 executable."""
        candidates = ["lc0", "lc0.exe", "leela-chess-zero"]
        for c in candidates:
            path = shutil.which(c)
            if path:
                return Path(path)
        # Check current repo directories
        local_candidates = [
            Path("./lc0"),
            Path("./bin/lc0"),
            Path.home() / "lc0" / "build" / "release" / "lc0",
        ]
        for lc in local_candidates:
            if lc.exists() and os.access(lc, os.X_OK):
                return lc
        return None

    @staticmethod
    def _find_weights_file() -> Optional[Path]:
        """Searches standard local directories for an Lc0 weights file (.pb.gz, .pb, .onnx)."""
        search_dirs = [
            Path("."),
            Path("./weights"),
            Path("./checkpoints"),
            Path.home() / "lc0" / "build" / "release",
        ]
        for d in search_dirs:
            if d.is_dir():
                for ext in ("*.pb.gz", "*.pb", "*.onnx"):
                    matches = sorted(d.glob(ext))
                    if matches:
                        return matches[0]
        return None

    async def start(self) -> Lc0Evaluator:
        """Spawns the lc0 subprocess and initializes the UCI handshake."""
        if self.is_mock:
            self._is_ready = True
            return self

        if self.process is not None and self.process.returncode is None:
            return self

        try:
            self.process = await asyncio.create_subprocess_exec(
                str(self.binary_path),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            # UCI Handshake
            await self._send_command("uci")
            while True:
                line = await self._read_line()
                if not line or line.strip() == "uciok":
                    break

            # Configure weights and engine options
            await self._configure_options()
            await self.is_ready()
            self._is_ready = True
        except Exception as e:
            logger.warning(f"Failed to start Lc0 binary ({e}). Falling back to mock engine.")
            self.is_mock = True
            self._is_ready = True

        return self

    async def _send_command(self, cmd: str) -> None:
        """Sends a raw command string to the Lc0 stdin pipe."""
        if self.process and self.process.stdin:
            self.process.stdin.write(f"{cmd}\n".encode("utf-8"))
            await self.process.stdin.drain()

    async def _read_line(self) -> str:
        """Reads a single line from the Lc0 stdout pipe."""
        if self.process and self.process.stdout:
            raw = await self.process.stdout.readline()
            return raw.decode("utf-8", errors="replace")
        return ""

    async def _configure_options(self) -> None:
        """Configures Lc0 weights file and engine parameters via UCI setoption."""
        if self.weights_path and self.weights_path.exists():
            await self._send_command(f"setoption name WeightsFile value {self.weights_path}")
        if self.backend and self.backend.lower() != "auto":
            await self._send_command(f"setoption name Backend value {self.backend}")
        await self._send_command("setoption name UCI_ShowWDL value true")
        await self._send_command(f"setoption name Threads value {self.threads}")
        await self._send_command(f"setoption name NNCacheSize value {self.nn_cache_size}")

    async def is_ready(self) -> bool:
        """Sends 'isready' and waits for 'readyok'."""
        if self.is_mock:
            return True
        await self._send_command("isready")
        while True:
            line = await self._read_line()
            if not line or "readyok" in line:
                return True

    async def new_game(self) -> None:
        """Sends 'ucinewgame' and awaits readiness."""
        if self.is_mock:
            return
        await self._send_command("ucinewgame")
        await self.is_ready()

    async def set_position(self, board_or_fen: Union[chess.Board, str], moves: Optional[List[str]] = None) -> None:
        """Sets the current board position via 'position fen ...' or 'position startpos ...'."""
        if self.is_mock:
            return

        if isinstance(board_or_fen, chess.Board):
            fen = board_or_fen.fen()
        else:
            fen = board_or_fen

        if fen == chess.STARTING_FEN and not moves:
            cmd = "position startpos"
        else:
            cmd = f"position fen {fen}"

        if moves:
            cmd += f" moves {' '.join(moves)}"

        await self._send_command(cmd)

    async def evaluate(
        self,
        board_or_fen: Union[chess.Board, str],
        nodes: Optional[int] = None,
        movetime_ms: Optional[int] = None,
    ) -> Lc0Analysis:
        """
        Executes a search query on the given position and parses Lc0's outputs,
        returning an Lc0Analysis with WDL probabilities and candidate moves.
        """
        search_nodes = nodes or self.default_nodes

        if self.is_mock:
            return self._mock_evaluate(board_or_fen, nodes=search_nodes)

        board = board_or_fen if isinstance(board_or_fen, chess.Board) else chess.Board(board_or_fen)
        if board.is_game_over():
            res = board.result()
            if res == "1-0":
                wdl = (1.0, 0.0, 0.0) if board.turn == chess.WHITE else (0.0, 0.0, 1.0)
                cp = 3000 if board.turn == chess.WHITE else -3000
            elif res == "0-1":
                wdl = (0.0, 0.0, 1.0) if board.turn == chess.WHITE else (1.0, 0.0, 0.0)
                cp = -3000 if board.turn == chess.WHITE else 3000
            else:
                wdl = (0.0, 1.0, 0.0)
                cp = 0
            return Lc0Analysis(bestmove="", wdl=wdl, score_cp=cp, nodes=0, is_mock=False)

        if not self._is_ready:
            await self.start()

        await self.set_position(board)

        # Trigger search
        if movetime_ms is not None:
            await self._send_command(f"go movetime {movetime_ms}")
        else:
            await self._send_command(f"go nodes {search_nodes}")

        info_lines: List[str] = []
        bestmove = ""
        wdl = (0.333, 0.334, 0.333)
        score_cp = 0
        score_mate = None
        searched_nodes = search_nodes
        nps = 0
        depth = 0
        time_elapsed = 0
        candidate_map: dict[str, Lc0CandidateMove] = {}

        while True:
            line = await self._read_line()
            if not line:
                break
            line_str = line.strip()
            if not line_str:
                continue

            if line_str.startswith("info"):
                info_lines.append(line_str)
                # Parse WDL: info ... score cp <N> wdl <win> <draw> <loss> (or score wdl ...)
                wdl_match = re.search(r"\bwdl (\d+) (\d+) (\d+)", line_str)
                if wdl_match:
                    w, d, l = map(int, wdl_match.groups())
                    total = w + d + l
                    if total > 0:
                        wdl = (w / total, d / total, l / total)

                # Parse Centipawn score: info ... score cp (-?\d+)
                cp_match = re.search(r"score cp (-?\d+)", line_str)
                if cp_match:
                    score_cp = int(cp_match.group(1))

                # Parse Mate score: info ... score mate (-?\d+)
                mate_match = re.search(r"score mate (-?\d+)", line_str)
                if mate_match:
                    score_mate = int(mate_match.group(1))

                # Parse search stats: depth, nodes, nps, time
                nodes_m = re.search(r"\bnodes (\d+)", line_str)
                if nodes_m:
                    searched_nodes = int(nodes_m.group(1))
                nps_m = re.search(r"\bnps (\d+)", line_str)
                if nps_m:
                    nps = int(nps_m.group(1))
                depth_m = re.search(r"\bdepth (\d+)", line_str)
                if depth_m:
                    depth = int(depth_m.group(1))
                time_m = re.search(r"\btime (\d+)", line_str)
                if time_m:
                    time_elapsed = int(time_m.group(1))

                # Parse principal variation (PV) with word boundary so 'multipv' does not match
                pv_m = re.search(r"\bpv\s+([a-h][1-8][a-h][1-8][qrbn]?(?:\s+[a-h][1-8][a-h][1-8][qrbn]?)*)", line_str)
                if pv_m:
                    pv_tokens = pv_m.group(1).strip().split()
                    if pv_tokens:
                        move_uci = pv_tokens[0]
                        candidate_map[move_uci] = Lc0CandidateMove(
                            uci=move_uci,
                            visits=searched_nodes,
                            q_value=score_cp / 100.0 if score_cp is not None else 0.0,
                            winrate=wdl[0],
                            pv=" ".join(pv_tokens[:4]),
                        )

            elif line_str.startswith("bestmove"):
                tokens = line_str.split()
                if len(tokens) >= 2:
                    bestmove = tokens[1]
                break

        candidate_moves = list(candidate_map.values())
        if not bestmove and board.legal_moves:
            bestmove = next(iter(board.legal_moves)).uci()

        return Lc0Analysis(
            bestmove=bestmove,
            wdl=wdl,
            score_cp=score_cp,
            score_mate=score_mate,
            nodes=searched_nodes,
            nps=nps,
            depth=depth,
            time_ms=time_elapsed,
            candidate_moves=candidate_moves,
            is_mock=False,
            raw_info_lines=info_lines,
        )

    def _mock_evaluate(self, board_or_fen: Union[chess.Board, str], nodes: int = 200) -> Lc0Analysis:
        """
        Intelligent mock evaluator used when Lc0 binary is not present.
        Uses piece-square tables, mobility, and material heuristics to simulate Lc0 behavior.
        """
        board = board_or_fen if isinstance(board_or_fen, chess.Board) else chess.Board(board_or_fen)
        if board.is_game_over():
            res = board.result()
            if res == "1-0":
                wdl = (1.0, 0.0, 0.0) if board.turn == chess.WHITE else (0.0, 0.0, 1.0)
                cp = 3000 if board.turn == chess.WHITE else -3000
            elif res == "0-1":
                wdl = (0.0, 0.0, 1.0) if board.turn == chess.WHITE else (1.0, 0.0, 0.0)
                cp = -3000 if board.turn == chess.WHITE else 3000
            else:
                wdl = (0.0, 1.0, 0.0)
                cp = 0
            best = ""
            return Lc0Analysis(bestmove=best, wdl=wdl, score_cp=cp, nodes=nodes, is_mock=True)

        # Basic piece valuation
        vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
        w_mat = sum(len(board.pieces(pt, chess.WHITE)) * v for pt, v in vals.items())
        b_mat = sum(len(board.pieces(pt, chess.BLACK)) * v for pt, v in vals.items())
        mat_diff = w_mat - b_mat
        turn_mult = 1 if board.turn == chess.WHITE else -1
        score_cp = mat_diff * turn_mult

        # Logistic WDL model based on centipawn score
        # 400 cp ~= 75% win rate
        v_norm = score_cp / 400.0
        p_win = 1.0 / (1.0 + 10.0 ** (-v_norm))
        p_loss = 1.0 / (1.0 + 10.0 ** (v_norm))
        p_draw = max(0.05, 1.0 - (p_win + p_loss))
        total_p = p_win + p_draw + p_loss
        wdl = (p_win / total_p, p_draw / total_p, p_loss / total_p)

        # Pick best move: prioritize capture of highest value or central development
        best_score = -1e9
        best_move = None
        candidates = []
        for m in board.legal_moves:
            m_score = 0
            if board.is_capture(m):
                captured = board.piece_at(m.to_square)
                if captured:
                    m_score += vals.get(captured.piece_type, 100) * 10
            if m.to_square in [chess.D4, chess.E4, chess.D5, chess.E5]:
                m_score += 25
            if m.promotion:
                m_score += 800

            # Add minor pseudo-random variation based on hash
            m_score += (hash(m.uci()) % 17)
            candidates.append((m_score, m.uci()))
            if m_score > best_score:
                best_score = m_score
                best_move = m.uci()

        candidates.sort(key=lambda x: x[0], reverse=True)
        top_cand = [
            Lc0CandidateMove(
                uci=u,
                visits=int(nodes * (0.6 if i == 0 else 0.2 / (i + 1))),
                q_value=round(score_cp / 100.0, 2),
                prior=round(0.5 if i == 0 else 0.5 / (i + 1), 2),
                winrate=round(wdl[0], 3),
            )
            for i, (_, u) in enumerate(candidates[:5])
        ]

        return Lc0Analysis(
            bestmove=best_move or (next(iter(board.legal_moves)).uci() if board.legal_moves else ""),
            wdl=wdl,
            score_cp=score_cp,
            nodes=nodes,
            nps=12000,
            depth=12,
            time_ms=16,
            candidate_moves=top_cand,
            is_mock=True,
        )

    def _ensure_sync_loop(self) -> asyncio.AbstractEventLoop:
        """Lazily starts a persistent background event loop for synchronous calls."""
        if self._sync_loop is None or self._sync_loop.is_closed():
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _runner():
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            t = threading.Thread(target=_runner, daemon=True, name="lc0-sync-loop")
            t.start()
            ready.wait()
            self._sync_loop = loop
            self._sync_thread = t
        return self._sync_loop

    def evaluate_sync(
        self,
        board_or_fen: Union[chess.Board, str],
        nodes: Optional[int] = None,
        movetime_ms: Optional[int] = None,
    ) -> Lc0Analysis:
        """
        Thread-safe synchronous wrapper around async evaluate().
        Uses a persistent background event loop so the Lc0 subprocess remains
        reusable across multiple synchronous evaluations. Call `close_sync()` to shut down.
        """
        if self.is_mock:
            return self._mock_evaluate(board_or_fen, nodes=nodes or self.default_nodes)
        with self._sync_lock:
            loop = self._ensure_sync_loop()
            fut = asyncio.run_coroutine_threadsafe(
                self.evaluate(board_or_fen, nodes=nodes, movetime_ms=movetime_ms),
                loop,
            )
            return fut.result()

    async def play_move(self, board: chess.Board, nodes: Optional[int] = None) -> str:
        """Selects and returns Lc0's chosen move in UCI format."""
        analysis = await self.evaluate(board, nodes=nodes)
        return analysis.bestmove

    def play_move_sync(self, board: chess.Board, nodes: Optional[int] = None) -> str:
        """Synchronous version of play_move."""
        analysis = self.evaluate_sync(board, nodes=nodes)
        return analysis.bestmove

    async def close(self) -> None:
        """Closes the UCI engine process gracefully."""
        if self.process and self.process.returncode is None:
            try:
                await self._send_command("quit")
                await asyncio.wait_for(self.process.wait(), timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                if self.process:
                    self.process.kill()
            finally:
                self.process = None
        self._is_ready = False

    def close_sync(self) -> None:
        """Synchronously closes the engine process and background event loop."""
        with self._sync_lock:
            if self._sync_loop is not None and not self._sync_loop.is_closed():
                try:
                    fut = asyncio.run_coroutine_threadsafe(self.close(), self._sync_loop)
                    fut.result(timeout=3.0)
                except Exception:
                    pass
                self._sync_loop.call_soon_threadsafe(self._sync_loop.stop)
                if self._sync_thread is not None and self._sync_thread is not threading.current_thread():
                    self._sync_thread.join(timeout=2.0)
                try:
                    self._sync_loop.close()
                except Exception:
                    pass
                self._sync_loop = None
                self._sync_thread = None

    def __del__(self):
        if getattr(self, "_sync_loop", None) is not None and not self._sync_loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self.close(), self._sync_loop)
                fut.result(timeout=2.0)
            except Exception:
                pass
            try:
                self._sync_loop.call_soon_threadsafe(self._sync_loop.stop)
                if getattr(self, "_sync_thread", None) is not None and self._sync_thread is not threading.current_thread():
                    self._sync_thread.join(timeout=1.0)
                self._sync_loop.close()
            except Exception:
                pass
        elif getattr(self, "process", None) and self.process.returncode is None:
            try:
                self.process.kill()
            except Exception:
                pass
