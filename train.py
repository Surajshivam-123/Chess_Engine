"""
Top-level CLI entry point for AlphaZero Chess reinforcement learning training.

Usage:
    python train.py --iters 10 --games-per-iter 4 --sims 25
    python -m chess_rl.trainer --iters 10 --games-per-iter 4 --sims 25
"""

from chess_rl.trainer import find_latest_checkpoint, main, parse_args, train_alphazero

__all__ = ["train_alphazero", "find_latest_checkpoint", "parse_args", "main"]

if __name__ == "__main__":
    main()
