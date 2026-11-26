"""
AlphaZero Chess Reinforcement Learning Package.
Provides chess engine, canonical tensor encoding, dual-head ResNet (PyTorch/GPU),
Monte Carlo Tree Search (MCTS), self-play generation, training pipeline,
and Leela Chess Zero (Lc0) multi-checkpoint benchmark analytics.
"""

import importlib

_EXPORT_MAP = {
    "Board": "chess_rl.engine",
    "sq_name": "chess_rl.engine",
    "move_to_uci": "chess_rl.engine",
    "uci_to_move": "chess_rl.engine",
    "START_FEN": "chess_rl.engine",
    "NUM_PLANES": "chess_rl.encoder",
    "INPUT_SIZE": "chess_rl.encoder",
    "POLICY_SIZE": "chess_rl.encoder",
    "encode_state": "chess_rl.encoder",
    "legal_move_indices": "chess_rl.encoder",
    "legal_move_mask": "chess_rl.encoder",
    "move_to_index": "chess_rl.encoder",
    "index_to_move": "chess_rl.encoder",
    "visit_counts_to_policy": "chess_rl.encoder",
    "value_for_player": "chess_rl.encoder",
    "TorchPolicyValueNet": "chess_rl.model",
    "ChessResNet": "chess_rl.model",
    "DEVICE": "chess_rl.model",
    "Node": "chess_rl.mcts",
    "MCTS": "chess_rl.mcts",
    "play_game": "chess_rl.selfplay",
    "make_batch": "chess_rl.selfplay",
    "material": "chess_rl.selfplay",
    "random_player": "chess_rl.evaluator",
    "greedy_player": "chess_rl.evaluator",
    "net_player": "chess_rl.evaluator",
    "play_match": "chess_rl.evaluator",
    "evaluate": "chess_rl.evaluator",
    "train_alphazero": "chess_rl.trainer",
    "find_latest_checkpoint": "chess_rl.trainer",
    "ModelDirectoryScanner": "chess_rl.checkpoint_scanner",
    "CheckpointInfo": "chess_rl.checkpoint_scanner",
    "Lc0Evaluator": "chess_rl.lc0_evaluator",
    "Lc0Analysis": "chess_rl.lc0_evaluator",
    "Lc0CandidateMove": "chess_rl.lc0_evaluator",
    "calculate_elo_from_wdl": "chess_rl.metrics",
    "calculate_policy_agreement_rate": "chess_rl.metrics",
    "EloEstimate": "chess_rl.metrics",
    "OpeningPosition": "chess_rl.openings",
    "get_opening_suite": "chess_rl.openings",
    "STANDARD_OPENINGS": "chess_rl.openings",
    "MultiCheckpointEvaluator": "chess_rl.multi_checkpoint_evaluator",
    "create_elo_trajectory_figure": "chess_rl.visualization",
    "create_comprehensive_dashboard_figure": "chess_rl.visualization",
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name):
    mod_name = _EXPORT_MAP.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
