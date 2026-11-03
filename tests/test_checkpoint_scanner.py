"""
Unit tests for ModelDirectoryScanner and CheckpointInfo.
"""

import tempfile
from pathlib import Path

from chess_rl.checkpoint_scanner import ModelDirectoryScanner, CheckpointInfo


def test_scanner_with_real_checkpoints():
    scanner = ModelDirectoryScanner("checkpoints")
    ckpts = scanner.scan()
    assert len(ckpts) > 0

    # Ensure natural sorting
    iters = [c.iteration for c in ckpts if c.iteration < 999999999]
    assert iters == sorted(iters)
    assert iters[0] == 1
    assert iters[-1] >= 30


def test_scanner_pattern_matching():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        test_files = [
            "model_step_1000.pt",
            "model_step_5000.pt",
            "checkpoint_epoch_20.pth",
            "model_iter_3.pt",
            "ckpt_42.pt",
            "invalid_notes.txt",
        ]
        for tf in test_files:
            (tmp_path / tf).write_bytes(b"dummy_weights_content")

        scanner = ModelDirectoryScanner(tmp_path)
        ckpts = scanner.scan()

        # Should match the 5 model files and ignore .txt
        assert len(ckpts) == 5
        iters = [c.iteration for c in ckpts]
        assert iters == [3, 20, 42, 1000, 5000]


def test_filter_by_range_and_stride():
    scanner = ModelDirectoryScanner("checkpoints")
    filtered = scanner.filter_by_range(min_iter=10, max_iter=20, stride=2)
    iters = [c.iteration for c in filtered]
    assert len(iters) > 0
    assert all(10 <= it <= 20 for it in iters)


def test_scanner_summary():
    scanner = ModelDirectoryScanner("checkpoints")
    summary = scanner.summary()
    assert summary["total_checkpoints"] >= 25
    assert summary["min_iteration"] == 1
    assert summary["max_iteration"] >= 30
    assert summary["total_size_mb"] > 100.0


def test_get_latest_checkpoint():
    scanner = ModelDirectoryScanner("checkpoints")
    latest = scanner.get_latest()
    assert latest is not None
    assert latest.iteration >= 30


def test_unindexed_checkpoint_discovery_and_display_name():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "custom_weights.pt").write_bytes(b"dummy_weights")
        (tmp_path / "model_iter_5.pt").write_bytes(b"dummy_weights")
        (tmp_path / "latest.pt").write_bytes(b"dummy_weights")

        scanner = ModelDirectoryScanner(tmp_path)
        ckpts = scanner.scan()
        assert len(ckpts) == 3

        name_map = {c.filename: c for c in ckpts}
        assert name_map["custom_weights.pt"].iteration == 0
        assert "Unindexed" in name_map["custom_weights.pt"].display_name
        assert "Iter 5" in name_map["model_iter_5.pt"].display_name
        assert "Latest" in name_map["latest.pt"].display_name
