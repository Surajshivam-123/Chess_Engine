"""
Unit tests for MultiCheckpointEvaluator and structured JSON output.
"""

import json
import tempfile
from pathlib import Path

from chess_rl.checkpoint_scanner import ModelDirectoryScanner
from chess_rl.lc0_evaluator import Lc0Evaluator
from chess_rl.multi_checkpoint_evaluator import MultiCheckpointEvaluator
from chess_rl.openings import get_opening_suite


def test_evaluate_single_checkpoint():
    scanner = ModelDirectoryScanner("checkpoints")
    latest = scanner.get_latest()
    assert latest is not None

    lc0 = Lc0Evaluator(mock_if_missing=True)
    openings = get_opening_suite(count=1)  # 1 opening = 2 games (1 White, 1 Black)

    evaluator = MultiCheckpointEvaluator(
        checkpoints_dir="checkpoints",
        lc0_evaluator=lc0,
        openings=openings,
        az_mcts_sims=5,
        lc0_nodes=20,
        max_game_plies=20,
    )

    metrics = evaluator.evaluate_checkpoint(latest, openings_subset=openings)
    assert metrics.iteration == latest.iteration
    assert metrics.wdl["wins"] + metrics.wdl["draws"] + metrics.wdl["losses"] == 2
    assert 0.0 <= metrics.policy_agreement_rate <= 1.0
    assert metrics.elo > 0.0
    assert "avg_nodes" in metrics.mcts_efficiency


def test_evaluate_all_and_json_schema():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        ckpts_dir = tmp_path / "ckpts"
        ckpts_dir.mkdir()
        out_json = tmp_path / "test_results.json"

        # Create dummy weights for iter 1 and 2
        import torch
        from chess_rl.model import ChessResNet
        net = ChessResNet()
        state = net.state_dict()
        torch.save(state, ckpts_dir / "model_iter_1.pt")
        torch.save(state, ckpts_dir / "model_iter_2.pt")

        lc0 = Lc0Evaluator(mock_if_missing=True)
        openings = get_opening_suite(count=1)

        evaluator = MultiCheckpointEvaluator(
            checkpoints_dir=str(ckpts_dir),
            lc0_evaluator=lc0,
            openings=openings,
            az_mcts_sims=5,
            lc0_nodes=20,
            max_game_plies=15,
        )

        data = evaluator.evaluate_all(
            min_iter=1,
            max_iter=2,
            openings_count=1,
            output_file=out_json,
        )


        assert out_json.exists()
        with open(out_json, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        # Validate schema requested by user
        assert "lc0_baseline" in loaded
        assert "checkpoints" in loaded
        assert len(loaded["checkpoints"]) > 0

        first_ckpt = loaded["checkpoints"][0]
        assert "iteration" in first_ckpt
        assert "checkpoint_path" in first_ckpt
        assert "elo" in first_ckpt
        assert "elo_margin" in first_ckpt
        assert "wdl" in first_ckpt
        assert "wins" in first_ckpt["wdl"]
        assert "draws" in first_ckpt["wdl"]
        assert "losses" in first_ckpt["wdl"]
        assert "policy_agreement_rate" in first_ckpt
