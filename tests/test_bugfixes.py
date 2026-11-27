"""
Regression tests covering chess engine, encoder, MCTS/MCGS, self-play,
Lc0 evaluator, opening suite, and checkpoint evaluation bug fixes.
"""

import io
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from chess_rl.encoder import legal_move_mask, masked_softmax, visit_counts_to_policy
from chess_rl.engine import Board
from chess_rl.lc0_evaluator import Lc0Evaluator
from chess_rl.mcts import MCTS
from chess_rl.model import TorchPolicyValueNet
from chess_rl.multi_checkpoint_evaluator import AlphaZeroAgent, MultiCheckpointEvaluator
from chess_rl.openings import STANDARD_OPENINGS
from chess_rl.selfplay import compute_threat_map


def test_compute_threat_map_startpos_and_tactical():
    # Starting position: neither side attacks any piece of the opponent
    b_start = Board()
    assert compute_threat_map(b_start).sum() == 0.0

    # Black to move with White queen on h5 attacking f7, h7, and e5 (3 black pawns)
    b_atk = Board("rnbqkbnr/pppp1ppp/8/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2")
    t_map = compute_threat_map(b_atk)
    assert t_map[6, 5] == 1.0  # f7 pawn attacked
    assert t_map[6, 7] == 1.0  # h7 pawn attacked
    assert t_map[4, 4] == 1.0  # e5 pawn attacked
    assert t_map.sum() == 3.0


def test_engine_threefold_repetition_after_pseudo_ep():
    b = Board()
    for uci in ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1"]:
        b = b.push_uci(uci)
    assert b.repetition_count() == 3
    assert b.result() == "1/2-1/2"


def test_engine_insufficient_material_same_color_bishops():
    same_color = Board("4k3/8/8/8/8/2b5/8/4K1B1 w - - 0 1")
    opp_color = Board("4k3/8/8/8/8/2b5/8/4KB2 w - - 0 1")
    assert same_color.insufficient_material() is True
    assert opp_color.insufficient_material() is False


def test_engine_set_fen_resets_ply_and_push_uci_case_insensitive():
    b = Board().push_uci("e2e4").push_uci("e7e5")
    assert b.ply == 2
    b.set_fen(chess.STARTING_FEN)
    assert b.ply == 0

    b_promo = Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    nb = b_promo.push_uci(" a7a8Q ")
    assert nb.squares[0] == "Q"


def test_terminal_zero_legal_moves_safety():
    b_mate = Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    mask = legal_move_mask(b_mate)
    sm = masked_softmax(np.zeros(len(mask)), mask)
    assert not np.isnan(sm).any()
    assert sm.sum() == 0.0

    pol = visit_counts_to_policy(b_mate, [])
    assert not np.isnan(pol).any()

    net = TorchPolicyValueNet(channels=16, num_blocks=1)
    priors, v, wdl = net.predict_board(b_mate, return_wdl=True)
    assert len(priors) == 0
    assert -1.0 <= v <= 1.0
    assert abs(sum(wdl.values()) - 1.0) < 1e-4


def test_mcts_terminal_draw_with_legal_moves_and_max_depth():
    net = TorchPolicyValueNet(channels=16, num_blocks=1)
    b_draw = Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    mcts = MCTS(net, n_sims=10)
    visits, root_val = mcts.search(b_draw)
    assert visits.sum() == 0
    assert root_val == 0.0

    # max_depth=1 revisit should not crash or default to 0 if evaluated
    mcts_d1 = MCTS(net, n_sims=10, max_depth=1)
    visits_d1, rv_d1 = mcts_d1.search(Board())
    assert visits_d1.sum() == 10
    assert -1.0 <= rv_d1 <= 1.0


def test_mcgs_does_not_alias_threefold_repetition_states():
    # Position with K+R vs K+R where repeating moves can reach the same board at the same depth
    # with different repetition counts (1 vs 3)
    net = TorchPolicyValueNet(channels=16, num_blocks=1)
    b = Board("4k2r/8/8/8/8/8/8/4K2R w - - 0 1")
    # Play Rh2 Rh7 Rh1 Rh8 -> position has occurred 2 times
    b = b.push_uci("h1h2").push_uci("h8h7").push_uci("h2h1").push_uci("h7h8")
    assert b.repetition_count() == 2
    mcgs = MCTS(net, n_sims=40, use_graph=True)
    visits, rv = mcgs.search(b)
    assert visits.sum() == 40
    assert -1.0 <= rv <= 1.0


def test_openings_fens_match_san_moves():
    for op in STANDARD_OPENINGS:
        pgn = chess.pgn.read_game(io.StringIO(op.moves_san))
        b = pgn.board()
        for m in pgn.mainline_moves():
            b.push(m)
        assert b.fen() == op.fen, f"FEN mismatch for {op.eco} {op.name}"


def test_lc0_evaluator_sync_multiple_calls_and_multipv_regex():
    script = """#!/usr/bin/env python3
import sys
for line in sys.stdin:
    line = line.strip()
    if line == "uci":
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("go"):
        print("info depth 5 seldepth 8 multipv 1 score cp 25 score wdl 400 450 150 nodes 120 pv e2e4 e7e5", flush=True)
        print("bestmove e2e4", flush=True)
    elif line == "quit":
        break
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        fake_bin = f.name

    try:
        os.chmod(fake_bin, os.stat(fake_bin).st_mode | stat.S_IEXEC)
        ev = Lc0Evaluator(binary_path=fake_bin, mock_if_missing=False)
        a1 = ev.evaluate_sync(chess.Board())
        a2 = ev.evaluate_sync(chess.Board())
        assert a1.bestmove == "e2e4"
        assert a2.bestmove == "e2e4"
        assert len(a1.candidate_moves) == 1
        assert a1.candidate_moves[0].uci == "e2e4"
        ev.close_sync()
    finally:
        if os.path.exists(fake_bin):
            os.unlink(fake_bin)


def test_lc0_mock_checkmate_score_cp_sign():
    ev = Lc0Evaluator(binary_path="/nonexistent/lc0", mock_if_missing=True)
    # White wins (Black is checkmated, Black to move)
    b_black_mated = chess.Board("r1bqkb1r/pppp1Qpp/2n5/4p3/2B1n3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4")
    a = ev.evaluate_sync(b_black_mated, nodes=10)
    assert a.wdl == (0.0, 0.0, 1.0)
    assert a.score_cp == -3000


def test_multi_checkpoint_stride_after_dedup_and_nondefault_arch(tmp_path):
    # Create paired _new/_old checkpoints for iters 10, 20, 30, 40 with non-default arch
    net = TorchPolicyValueNet(channels=16, num_blocks=2)
    state = net.model.state_dict()
    for it in (10, 20, 30, 40):
        torch.save(state, tmp_path / f"model_iter_{it}_new.pt")
        torch.save(state, tmp_path / f"model_iter_{it}_old.pt")

    # Verify AlphaZeroAgent infers channels=16, num_blocks=2
    agent = AlphaZeroAgent(tmp_path / "model_iter_10_new.pt")
    assert agent.model.channels == 16
    assert agent.model.num_blocks == 2

    ev = MultiCheckpointEvaluator(
        checkpoints_dir=str(tmp_path),
        lc0_evaluator=Lc0Evaluator(mock_if_missing=True),
        az_mcts_sims=2,
        lc0_nodes=10,
        max_game_plies=6,
    )
    res = ev.evaluate_all(stride=2, openings_count=1, output_file=None)
    iters = [c["iteration"] for c in res["checkpoints"]]
    assert iters == [10, 30]


def test_python_m_trainer_no_runpy_runtime_warning():
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-m", "chess_rl.trainer", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
    # Ensure package-level lazy exports remain intact
    import chess_rl
    assert hasattr(chess_rl, "Board")
    assert hasattr(chess_rl, "train_alphazero")


def test_train_py_cli_and_smoke_run(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-W", "error", "train.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    from chess_rl.model import TorchPolicyValueNet
    from chess_rl.trainer import find_latest_checkpoint, train_alphazero

    net = TorchPolicyValueNet(channels=16, num_blocks=1)
    ckpt_dir = str(tmp_path / "ckpts")
    train_alphazero(
        net=net,
        iters=1,
        games_per_iter=1,
        n_sims=2,
        steps_per_iter=1,
        batch_size=4,
        eval_every=1,
        resume=False,
        checkpoint_dir=ckpt_dir,
        reseeding_prob=0.0,
        tag="new",
    )
    ckpt_path, latest_iter = find_latest_checkpoint(ckpt_dir, tag="new")
    assert latest_iter == 1
    assert ckpt_path is not None and os.path.exists(ckpt_path)


def test_conv_policy_head_batched_mcts_and_reload(tmp_path):
    from chess_rl.probes import run_detailed_concept_probes

    net = TorchPolicyValueNet(channels=32, num_blocks=2, policy_head="conv")
    b = Board()
    priors, v, wdl = net.predict_board(b, return_wdl=True)
    assert len(priors) == len(b.legal_moves())
    assert abs(priors.sum() - 1.0) < 1e-5
    assert -1.0 <= v <= 1.0

    # Batched MCTS with virtual loss
    mcts = MCTS(net, n_sims=24, use_graph=True, eval_batch_size=8, contempt=-0.2)
    visits, rv = mcts.search(b)
    assert visits.sum() == 24
    assert -1.0 <= rv <= 1.0

    # Save and reload into default-initialized TorchPolicyValueNet and AlphaZeroAgent
    ckpt = tmp_path / "conv_test.pt"
    net.save(str(ckpt))
    reloaded = TorchPolicyValueNet()
    reloaded.load(str(ckpt))
    assert reloaded.policy_head == "conv"
    assert reloaded.model.channels == 32
    assert reloaded.model.num_blocks == 2

    agent = AlphaZeroAgent(ckpt)
    assert agent.model.policy_head == "conv"
    assert agent.model.channels == 32

    probe_summary = run_detailed_concept_probes(net, n_samples=40, seeds=(0, 1))
    assert probe_summary["n_samples"] == 40
    assert "material_balance" in probe_summary["concepts"]


def test_ablation_runner_puzzles_and_ci():
    from chess_rl.ablation_runner import TACTICAL_PUZZLES_20, score_ci_95

    assert len(TACTICAL_PUZZLES_20) == 20
    for name, fen, targets, cat in TACTICAL_PUZZLES_20:
        b = chess.Board(fen)
        assert b.is_valid(), name
        for u in targets:
            assert chess.Move.from_uci(u) in b.legal_moves

    ci = score_ci_95(30, 5, 5)
    assert ci["games"] == 40
    assert ci["score_pct"] == 81.25
    assert ci["margin_95_pct"] > 0.0


def test_alphabeta_diverse_openings_and_stats():
    import numpy as np
    from chess_rl.evaluator import alphabeta_player, greedy_player, evaluate
    from chess_rl.openings import get_diverse_opening_suite
    from chess_rl.ablation_runner import compare_variants_stats

    suite = get_diverse_opening_suite(count=100, seed=42)
    assert len(suite) == 100
    assert len({op.to_board().epd() for op in suite}) == 100

    # AlphaBeta depth-2 should decisively beat Greedy over 6 diverse games
    ab = alphabeta_player(depth=2, rng=np.random.RandomState(42))
    gr = greedy_player(np.random.RandomState(42))
    w, d, l = evaluate(ab, gr, games=6, max_plies=100, openings=suite[:3])
    assert w >= 5 and l == 0

    sig = compare_variants_stats(
        base_scores=[80.0, 82.0, 78.0, 81.0, 79.0],
        var_scores=[60.0, 62.0, 58.0, 61.0, 59.0],
        base_wdl=(160, 0, 40),
        var_wdl=(120, 0, 80),
    )
    assert sig["mean_diff_pct"] == -20.0
    assert sig["paired_p"] < 0.001
    assert sig["pooled_p"] < 0.001
    assert sig["significant_p05"] is True
