"""
AlphaZero Chess Reinforcement Learning Package.
Provides chess engine, canonical tensor encoding, dual-head ResNet (PyTorch/GPU),
Monte Carlo Tree Search (MCTS), self-play generation, baseline bots, and training pipeline.
"""

from chess_rl.engine import Board, sq_name, move_to_uci, uci_to_move, START_FEN
from chess_rl.encoder import (
    NUM_PLANES,
    INPUT_SIZE,
    POLICY_SIZE,
    encode_state,
    legal_move_indices,
    legal_move_mask,
    move_to_index,
    index_to_move,
    visit_counts_to_policy,
    value_for_player
)
from chess_rl.model import TorchPolicyValueNet, ChessResNet, DEVICE
from chess_rl.mcts import Node, MCTS
from chess_rl.selfplay import play_game, make_batch, material
from chess_rl.evaluator import random_player, greedy_player, net_player, play_match, evaluate
from chess_rl.trainer import train_alphazero

__all__ = [
    "Board",
    "sq_name",
    "move_to_uci",
    "uci_to_move",
    "START_FEN",
    "NUM_PLANES",
    "INPUT_SIZE",
    "POLICY_SIZE",
    "encode_state",
    "legal_move_indices",
    "legal_move_mask",
    "move_to_index",
    "index_to_move",
    "visit_counts_to_policy",
    "value_for_player",
    "TorchPolicyValueNet",
    "ChessResNet",
    "DEVICE",
    "Node",
    "MCTS",
    "play_game",
    "make_batch",
    "material",
    "random_player",
    "greedy_player",
    "net_player",
    "play_match",
    "evaluate",
    "train_alphazero",
]
