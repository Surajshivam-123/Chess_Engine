"""
Unit and integration tests for dynamic checkpoint discovery and selection in AlphaZero dashboard.
"""

from pathlib import Path
from streamlit.testing.v1 import AppTest
from chess_rl.checkpoint_scanner import ModelDirectoryScanner


def test_checkpoint_scanner_finds_all_models():
    scanner = ModelDirectoryScanner("checkpoints")
    ckpts = scanner.scan()
    assert len(ckpts) >= 1
    filenames = {c.filename for c in ckpts}
    assert "latest.pt" in filenames


def test_app_checkpoint_selection_ui():
    app_path = Path(__file__).parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0

    # Locate checkpoint selector
    ckpt_box = next((s for s in at.selectbox if "Model Checkpoint" in s.label), None)
    assert ckpt_box is not None
    assert len(ckpt_box.options) >= 1

    # Switch to the first option
    target_opt = ckpt_box.options[0]
    ckpt_box.select(target_opt)
    at.run()
    assert len(at.exception) == 0

