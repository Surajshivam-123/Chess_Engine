"""
Command-Line Interface (CLI) Benchmark Runner for Multi-Checkpoint AlphaZero Evaluation.
Usage:
    python -m chess_rl.benchmark_runner --checkpoints-dir checkpoints/ --output iteration_analysis_results.json
"""

from __future__ import annotations

import argparse
import logging

from chess_rl.lc0_evaluator import Lc0Evaluator
from chess_rl.multi_checkpoint_evaluator import MultiCheckpointEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("BenchmarkRunner")


def main():
    parser = argparse.ArgumentParser(
        description="Automated Multi-Checkpoint Analysis System vs Leela Chess Zero (Lc0)"
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints",
        help="Path to directory containing saved model checkpoints (*.pt, *.pth, *.npz)",
    )
    parser.add_argument(
        "--lc0-binary",
        type=str,
        default=None,
        help="Path to lc0 engine binary (if omitted, searches PATH or operates in mock mode)",
    )
    parser.add_argument(
        "--lc0-weights",
        type=str,
        default=None,
        help="Path to baseline Lc0 weights file (*.pb or *.onnx)",
    )
    parser.add_argument(
        "--lc0-baseline-name",
        type=str,
        default="T1-256x10.pb",
        help="Identifier of the Lc0 baseline network (default: T1-256x10.pb)",
    )
    parser.add_argument(
        "--baseline-elo",
        type=float,
        default=2000.0,
        help="Nominal baseline Elo of the reference Lc0 model (default: 2000.0)",
    )
    parser.add_argument(
        "--openings",
        "--games-per-opening",
        dest="openings",
        type=int,
        default=5,
        help="Number of balanced tournament opening lines to evaluate (each played twice, alternating colors)",
    )
    parser.add_argument(
        "--sims",
        type=int,
        default=20,
        help="AlphaZero MCTS simulations per decision",
    )
    parser.add_argument(
        "--lc0-nodes",
        type=int,
        default=100,
        help="Lc0 search nodes per move",
    )
    parser.add_argument(
        "--min-iter",
        type=int,
        default=None,
        help="Minimum iteration index to evaluate",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Maximum iteration index to evaluate",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Checkpoint sampling stride (e.g. 2 evaluates every second checkpoint)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="iteration_analysis_results.json",
        help="Path to output structured results JSON",
    )
    parser.add_argument(
        "--plot-output",
        type=str,
        default=None,
        help="Optional path to export trajectory visualization HTML/PNG",
    )

    args = parser.parse_args()

    logger.info("Initializing Leela Chess Zero (Lc0) Evaluator...")
    lc0 = Lc0Evaluator(
        binary_path=args.lc0_binary,
        weights_path=args.lc0_weights,
        default_nodes=args.lc0_nodes,
        mock_if_missing=True,
    )

    evaluator = MultiCheckpointEvaluator(
        checkpoints_dir=args.checkpoints_dir,
        lc0_evaluator=lc0,
        lc0_baseline_name=args.lc0_baseline_name,
        lc0_baseline_elo=args.baseline_elo,
        az_mcts_sims=args.sims,
        lc0_nodes=args.lc0_nodes,
    )

    def on_progress(done_count: int, total_count: int, perf_data: dict):
        it = perf_data["iteration"]
        elo = perf_data["elo"]
        margin = perf_data["elo_margin"]
        wdl = perf_data["wdl"]
        agr = perf_data["policy_agreement_rate"] * 100.0
        print(
            f"[{done_count}/{total_count}] Iteration {it:4d}: "
            f"Elo {elo:.1f} ± {margin:.1f} | "
            f"+{wdl['wins']} ={wdl['draws']} -{wdl['losses']} | "
            f"Policy Agreement: {agr:.1f}%"
        )

    print("\n" + "=" * 78)
    print(" ♟️  ALPHAZERO MULTI-CHECKPOINT BENCHMARK EVALUATION (VS LC0 BASELINE) ")
    print("=" * 78)
    print(f"Directory:         {args.checkpoints_dir}")
    print(f"Lc0 Reference:     {args.lc0_baseline_name} (Nominal Elo: {args.baseline_elo:.0f})")
    print(f"Openings per Ckpt: {args.openings} ({args.openings * 2} games, 50% White / 50% Black)")
    print(f"AlphaZero MCTS:    {args.sims} simulations")
    print(f"Output File:       {args.output}")
    print("=" * 78 + "\n")

    results = evaluator.evaluate_all(
        min_iter=args.min_iter,
        max_iter=args.max_iter,
        stride=args.stride,
        openings_count=args.openings,
        max_workers=args.workers,
        output_file=args.output,
        progress_callback=on_progress,
    )

    print("\n" + "=" * 78)
    print(f"✓ Evaluation Complete! Processed {len(results['checkpoints'])} model checkpoints.")
    print(f"✓ Results saved to '{args.output}'")
    print("=" * 78 + "\n")

    if args.plot_output:
        from chess_rl.visualization import export_benchmark_html_report
        export_benchmark_html_report(results, output_path=args.plot_output)
        print(f"✓ Interactive HTML visualization saved to '{args.plot_output}'")


if __name__ == "__main__":
    main()
