"""
Automated Multi-Checkpoint Tournament Orchestrator and Performance Analytics.
Discovers saved training iterations, runs balanced opening tournaments against Lc0 baseline,
computes Elo trajectory with 95% confidence intervals, policy agreement rates, and exports structured JSON.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import chess
import numpy as np
import torch

from chess_rl.checkpoint_scanner import CheckpointInfo, ModelDirectoryScanner
from chess_rl.lc0_evaluator import Lc0Evaluator
from chess_rl.metrics import (
    CheckpointPerformanceMetrics,
    calculate_elo_from_wdl,
    calculate_mcts_entropy,
    calculate_policy_agreement_rate,
)
from chess_rl.model import ChessResNet, DEVICE
from chess_rl.openings import OpeningPosition, get_opening_suite

logger = logging.getLogger(__name__)


class AlphaZeroAgent:
    """Wrapper that wraps a loaded PyTorch model and executes MCTS moves."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: torch.device = DEVICE,
        sims: int = 30,
        temperature: float = 0.0,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.sims = sims
        self.temperature = temperature

        # Instantiate ResNet trunk and load checkpoint weights
        self.has_wdl_head = True
        self.model = ChessResNet().to(self.device)
        self.model.eval()
        self._load_weights()

        # Import MCTS and encoder lazily
        from chess_rl.encoder import encode_state, legal_move_indices, legal_move_mask
        from chess_rl.mcts import MCTS

        self.encode_state = encode_state
        self.legal_move_indices = legal_move_indices
        self.legal_move_mask = legal_move_mask
        self.mcts = MCTS(self, n_sims=self.sims)

    def _load_weights(self) -> None:
        """Loads state dict from .pt, .pth, or .npz weights."""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}")

        ext = self.checkpoint_path.suffix.lower()
        if ext in {".pt", ".pth"}:
            state = torch.load(self.checkpoint_path, map_location=self.device)
            # Support raw state_dict and checkpoint bundles
            if isinstance(state, dict):
                if "model_state_dict" in state:
                    state = state["model_state_dict"]
                elif "state_dict" in state:
                    state = state["state_dict"]

            # Infer architecture (channels, num_blocks, policy_head) if non-default checkpoint is loaded
            conv_w = state.get("conv_in.weight")
            detected_head = "conv" if "policy_q.weight" in state else "dense"
            if conv_w is not None and conv_w.ndim == 4:
                channels = int(conv_w.shape[0])
                block_ids = {
                    int(k.split(".")[1])
                    for k in state.keys()
                    if k.startswith("blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
                }
                num_blocks = (max(block_ids) + 1) if block_ids else self.model.num_blocks
                if channels != self.model.channels or num_blocks != self.model.num_blocks or detected_head != self.model.policy_head:
                    self.model = ChessResNet(
                        channels=channels,
                        num_blocks=num_blocks,
                        policy_head=detected_head,
                    ).to(self.device)
                    self.model.eval()

            model_dict = self.model.state_dict()
            filtered = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
            self.has_wdl_head = any("wdl_fc" in k for k in filtered)
            model_dict.update(filtered)
            self.model.load_state_dict(model_dict)
        elif ext == ".npz":
            npz = np.load(self.checkpoint_path)
            model_dict = self.model.state_dict()
            loaded = 0
            for k in npz.files:
                if k in model_dict and tuple(npz[k].shape) == tuple(model_dict[k].shape):
                    model_dict[k] = torch.from_numpy(npz[k]).to(self.device)
                    loaded += 1
            if loaded == 0:
                raise ValueError(f"No compatible ChessResNet parameters found in '{self.checkpoint_path}'.")
            self.has_wdl_head = any("wdl_fc" in k for k in npz.files)
            self.model.load_state_dict(model_dict)
            logger.info(f"Loaded {loaded} parameter tensors from .npz checkpoint.")

    def predict_board(self, board_custom) -> Tuple[np.ndarray, float]:
        """
        Evaluates custom Board representation from chess_rl.engine,
        returning policy prior distribution and value in [-1, +1].
        """
        self.model.eval()
        x = self.encode_state(board_custom)
        x_t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        idx = self.legal_move_indices(board_custom)

        with torch.no_grad():
            logits, val = self.model(x_t)
            if not idx:
                priors = np.zeros(0, dtype=np.float64)
            else:
                logits_sub = logits[0, idx].cpu().numpy().astype(np.float64)
                e = np.exp(logits_sub - logits_sub.max())
                sum_e = e.sum()
                priors = e / sum_e if sum_e > 0 else np.ones(len(idx), dtype=np.float64) / len(idx)
            v = float(val[0].cpu().item())
        return priors, v

    def predict_chess_board(self, board: chess.Board) -> Tuple[str, Dict[str, float], float]:
        """
        Directly evaluates a python-chess Board.
        Returns top move UCI, dict of legal move priors, and value head score.
        """
        from chess_rl.engine import Board as CustomBoard
        from chess_rl.engine import move_to_uci

        # Convert python-chess board to custom Board representation
        c_board = CustomBoard(fen=board.fen())
        legal_custom_moves = c_board.legal_moves()
        if not legal_custom_moves:
            return "", {}, 0.0

        priors, v = self.predict_board(c_board)
        move_prior_map = {move_to_uci(m): float(p) for m, p in zip(legal_custom_moves, priors)}

        # Pick argmax prior move
        top_uci = max(move_prior_map.items(), key=lambda item: item[1])[0]
        return top_uci, move_prior_map, v

    def select_move_mcts(self, board: chess.Board) -> Tuple[str, int, float, float]:
        """
        Executes MCTS search on the board.
        Returns (chosen_move_uci, nodes_expanded, elapsed_sec, visit_entropy).
        """
        from chess_rl.engine import Board as CustomBoard
        from chess_rl.engine import move_to_uci

        c_board = CustomBoard(fen=board.fen())
        legal_custom_moves = c_board.legal_moves()
        if not legal_custom_moves:
            return "", 0, 0.0, 0.0

        t0 = time.perf_counter()
        visits, q_vals = self.mcts.search(c_board, add_noise=False)
        elapsed = time.perf_counter() - t0

        probs = visits / visits.sum() if visits.sum() > 0 else np.ones(len(visits)) / len(visits)
        entropy = calculate_mcts_entropy(probs.tolist())
        best_idx = int(np.argmax(visits))
        chosen_uci = move_to_uci(legal_custom_moves[best_idx])
        nodes_count = int(visits.sum())

        return chosen_uci, nodes_count, elapsed, entropy


class MultiCheckpointEvaluator:
    """
    Automated tournament runner and benchmark evaluator.
    Discovers saved model iterations, plays balanced opening matches against Lc0,
    computes Elo trajectory with 95% confidence intervals, and exports results to JSON.
    """

    def __init__(
        self,
        checkpoints_dir: Union[str, Path] = "checkpoints",
        lc0_evaluator: Optional[Lc0Evaluator] = None,
        lc0_baseline_name: str = "T1-256x10.pb",
        lc0_baseline_elo: float = 2000.0,
        openings: Optional[List[OpeningPosition]] = None,
        az_mcts_sims: int = 25,
        lc0_nodes: int = 100,
        max_game_plies: int = 120,
    ):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.scanner = ModelDirectoryScanner(self.checkpoints_dir)
        self.lc0_evaluator = lc0_evaluator or Lc0Evaluator()
        self.lc0_baseline_name = lc0_baseline_name
        self.lc0_baseline_elo = lc0_baseline_elo
        self.openings = openings or get_opening_suite(count=10)
        self.az_mcts_sims = az_mcts_sims
        self.lc0_nodes = lc0_nodes
        self.max_game_plies = max_game_plies

    def play_single_game(
        self,
        az_agent: AlphaZeroAgent,
        opening: OpeningPosition,
        az_is_white: bool,
    ) -> Dict[str, Any]:
        """
        Plays a single game between AlphaZero and Lc0 from the specified opening.
        """
        board = opening.to_board()
        move_history: List[str] = []
        total_az_nodes = 0
        total_az_time = 0.0
        total_az_moves = 0
        entropy_sum = 0.0

        while not board.is_game_over(claim_draw=True) and board.ply() < self.max_game_plies:
            is_az_turn = (board.turn == chess.WHITE and az_is_white) or (
                board.turn == chess.BLACK and not az_is_white
            )

            if is_az_turn:
                m_uci, nodes, elapsed, entropy = az_agent.select_move_mcts(board)
                total_az_nodes += nodes
                total_az_time += elapsed
                total_az_moves += 1
                entropy_sum += entropy
            else:
                m_uci = self.lc0_evaluator.play_move_sync(board, nodes=self.lc0_nodes)

            # Fallback if engine returns invalid move
            try:
                move_obj = chess.Move.from_uci(m_uci)
                if move_obj not in board.legal_moves:
                    move_obj = next(iter(board.legal_moves))
            except Exception:
                move_obj = next(iter(board.legal_moves))

            board.push(move_obj)
            move_history.append(move_obj.uci())

        # Determine winner
        raw_res = board.result(claim_draw=True)
        result_str = "1/2-1/2" if raw_res == "*" else raw_res
        if result_str == "1-0":
            winner = "AlphaZero" if az_is_white else "Lc0"
        elif result_str == "0-1":
            winner = "Lc0" if az_is_white else "AlphaZero"
        else:
            winner = "Draw"

        return {
            "winner": winner,
            "az_is_white": az_is_white,
            "result_str": result_str,
            "opening_eco": opening.eco,
            "opening_name": opening.name,
            "plies": board.ply(),
            "az_nodes": total_az_nodes,
            "az_time": total_az_time,
            "az_moves": total_az_moves,
            "avg_entropy": entropy_sum / total_az_moves if total_az_moves > 0 else 0.0,
            "moves": move_history,
        }

    def evaluate_checkpoint(
        self,
        checkpoint_info: CheckpointInfo,
        openings_subset: Optional[List[OpeningPosition]] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> CheckpointPerformanceMetrics:
        """
        Runs balanced opening suite matches for a single checkpoint against Lc0.
        Evaluates policy agreement and MCTS efficiency metrics.
        """
        target_openings = openings_subset or self.openings
        logger.info(f"Evaluating Checkpoint Iteration {checkpoint_info.iteration} ({checkpoint_info.filename})...")

        # Instantiate AlphaZero Agent with checkpoint weights
        az_agent = AlphaZeroAgent(
            checkpoint_path=checkpoint_info.path,
            device=DEVICE,
            sims=self.az_mcts_sims,
        )

        wins = draws = losses = 0
        w_wins = w_draws = w_losses = 0
        b_wins = b_draws = b_losses = 0

        total_nodes = 0
        total_time = 0.0
        total_moves = 0
        total_plies = 0

        # Balanced 2-game match for every opening: 1 as White, 1 as Black
        for op in target_openings:
            # Game 1: AlphaZero White, Lc0 Black
            g1 = self.play_single_game(az_agent, op, az_is_white=True)
            total_nodes += g1["az_nodes"]
            total_time += g1["az_time"]
            total_moves += g1["az_moves"]
            total_plies += g1["plies"]

            if g1["winner"] == "AlphaZero":
                wins += 1
                w_wins += 1
            elif g1["winner"] == "Draw":
                draws += 1
                w_draws += 1
            else:
                losses += 1
                w_losses += 1

            # Game 2: AlphaZero Black, Lc0 White
            g2 = self.play_single_game(az_agent, op, az_is_white=False)
            total_nodes += g2["az_nodes"]
            total_time += g2["az_time"]
            total_moves += g2["az_moves"]
            total_plies += g2["plies"]

            if g2["winner"] == "AlphaZero":
                wins += 1
                b_wins += 1
            elif g2["winner"] == "Draw":
                draws += 1
                b_draws += 1
            else:
                losses += 1
                b_losses += 1

        # Evaluate Policy Prior vs Lc0 Agreement Rate across all opening positions
        az_preds: List[str] = []
        lc0_preds: List[str] = []
        for op in target_openings:
            b = op.to_board()
            az_top_uci, _, _ = az_agent.predict_chess_board(b)
            lc0_analysis = self.lc0_evaluator.evaluate_sync(b, nodes=self.lc0_nodes)
            az_preds.append(az_top_uci)
            lc0_preds.append(lc0_analysis.bestmove)

        agreement_rate = calculate_policy_agreement_rate(az_preds, lc0_preds)

        # Compute Elo rating & 95% confidence intervals
        elo_est = calculate_elo_from_wdl(wins, draws, losses, baseline_elo=self.lc0_baseline_elo)

        # Compute MCTS visit efficiency stats
        avg_nodes_per_move = round(total_nodes / total_moves, 1) if total_moves > 0 else 0.0
        avg_move_time_sec = round(total_time / total_moves, 4) if total_moves > 0 else 0.0
        nps = int(total_nodes / total_time) if total_time > 0 else 0

        mcts_efficiency = {
            "avg_nodes": avg_nodes_per_move,
            "avg_move_time_sec": avg_move_time_sec,
            "nodes_per_sec": nps,
            "total_nodes_expanded": total_nodes,
        }

        perf = CheckpointPerformanceMetrics(
            iteration=checkpoint_info.iteration,
            checkpoint_path=str(checkpoint_info.path),
            elo=elo_est.elo,
            elo_margin=elo_est.margin_95,
            score_pct=elo_est.score * 100.0,
            wdl={"wins": wins, "draws": draws, "losses": losses},
            white_perf={"wins": w_wins, "draws": w_draws, "losses": w_losses},
            black_perf={"wins": b_wins, "draws": b_draws, "losses": b_losses},
            policy_agreement_rate=agreement_rate,
            mcts_efficiency=mcts_efficiency,
            total_plies=total_plies,
        )

        if callback:
            callback(perf.to_dict())

        return perf

    def evaluate_all(
        self,
        min_iter: Optional[int] = None,
        max_iter: Optional[int] = None,
        stride: int = 1,
        openings_count: int = 5,
        max_workers: int = 1,
        output_file: Optional[Union[str, Path]] = "iteration_analysis_results.json",
        progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates all discovered checkpoints within range against Lc0 baseline.
        Exports results to structured JSON matching the required schema.
        """
        # Discover and filter checkpoints (.pt files preferred), deduplicating iterations before stride
        raw_ckpts = self.scanner.filter_by_range(min_iter=min_iter, max_iter=max_iter, stride=1)
        seen_iters = set()
        ckpts: List[CheckpointInfo] = []
        for c in raw_ckpts:
            if c.iteration not in seen_iters and c.iteration < 999999999:
                ckpts.append(c)
                seen_iters.add(c.iteration)

        ckpts.sort(key=lambda c: c.iteration)
        if stride > 1:
            ckpts = ckpts[::stride]
        target_openings = self.openings[:openings_count]

        logger.info(f"Starting Multi-Checkpoint Evaluation on {len(ckpts)} model iterations...")
        results: List[Dict[str, Any]] = []

        if max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self.evaluate_checkpoint, ckpt, target_openings): ckpt
                    for ckpt in ckpts
                }
                for i, fut in enumerate(concurrent.futures.as_completed(futures)):
                    perf = fut.result()
                    results.append(perf.to_dict())
                    if progress_callback:
                        progress_callback(i + 1, len(ckpts), perf.to_dict())
        else:
            for i, ckpt in enumerate(ckpts):
                perf = self.evaluate_checkpoint(ckpt, openings_subset=target_openings)
                results.append(perf.to_dict())
                if progress_callback:
                    progress_callback(i + 1, len(ckpts), perf.to_dict())

        # Ensure sorted by iteration ascending
        results.sort(key=lambda r: r["iteration"])

        final_data = {
            "lc0_baseline": self.lc0_baseline_name,
            "baseline_elo": self.lc0_baseline_elo,
            "total_openings_tested": len(target_openings),
            "games_per_checkpoint": len(target_openings) * 2,
            "az_mcts_sims": self.az_mcts_sims,
            "timestamp": time.time(),
            "checkpoints": results,
        }

        if output_file:
            out_p = Path(output_file)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(final_data, f, indent=2)
            logger.info(f"Exported benchmark analysis to '{out_p}'.")

        return final_data
