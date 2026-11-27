# =============================================================================
# Cell 8: The Full AlphaZero Training Loop
# =============================================================================
# Purpose:
#   Orchestrates the complete AlphaZero reinforcement learning loop:
#     1. Self-Play: Generates games with MCTS and collects transitions into a replay buffer.
#     2. Minibatch Optimization: Samples minibatches from buffer and updates network on GPU.
#     3. Periodic Evaluation: Measures win-rate against Random and Greedy bots.
#     4. Checkpointing: Persists trained model weights to disk.
# =============================================================================

import argparse
import os
import re
import time
import numpy as np
from chess_rl.model import DEVICE
from chess_rl.selfplay import play_game, make_batch, CriticalStateArchive, HAS_TORCH
from chess_rl.evaluator import random_player, greedy_player, net_player, evaluate


def find_latest_checkpoint(checkpoint_dir="checkpoints", tag=None):
    """
    Scans the checkpoint directory for existing checkpoint files and returns:
        (latest_checkpoint_path, latest_iteration_number)
    If no checkpoint exists, returns (None, 0).
    """
    if not os.path.exists(checkpoint_dir):
        return None, 0

    files = [f for f in os.listdir(checkpoint_dir) if f.endswith((".pt", ".npz"))]

    # If a tag is specified (e.g. 'new'), prioritize matching that tag
    if tag:
        tag_files = [f for f in files if f"_{tag}" in f]
        best_file, best_iter = _find_best_in_files(tag_files)
        if best_file is not None:
            return os.path.join(checkpoint_dir, best_file), best_iter
        latest_tag_name = f"latest_{tag}.pt"
        if latest_tag_name in files:
            return os.path.join(checkpoint_dir, latest_tag_name), 0

    best_file, best_iter = _find_best_in_files(files)
    if best_file is not None:
        return os.path.join(checkpoint_dir, best_file), best_iter

    # Fallback to unnumbered latest checkpoint if present
    for latest_name in ["latest_new.pt", "latest.pt", "latest_old.pt", "latest.npz"]:
        latest_path = os.path.join(checkpoint_dir, latest_name)
        if os.path.exists(latest_path):
            return latest_path, 0

    return None, 0


def _find_best_in_files(files):
    best_file = None
    best_iter = 0
    for f in files:
        m = re.search(r"model_iter_(\d+)", f)
        if m:
            it = int(m.group(1))
            if it > best_iter:
                best_iter = it
                best_file = f
            elif it == best_iter and f.endswith(".pt"):
                if "_new" in f:
                    best_file = f
                elif best_file and "_old" in best_file and "_new" not in f:
                    best_file = f
    return best_file, best_iter


def train_alphazero(
    net,
    iters=3,
    games_per_iter=4,
    n_sims=25,
    steps_per_iter=40,
    batch_size=32,
    lr=1e-3,
    buffer_size=10000,
    eval_every=1,
    seed=42,
    resume=True,
    start_iter=None,
    checkpoint_path=None,
    checkpoint_dir="checkpoints",
    reseeding_prob=0.3,
    playout_cap_prob=0.0,
    use_graph=True,
    use_aux=True,
    save_freq=1,
    tag="new",
    max_plies=120,
    contempt=0.0,
    eval_batch_size=1,
):
    """
    Executes the AlphaZero self-play reinforcement learning loop with research gap enhancements.

    Args:
        net: Policy-value neural network to train.
        iters (int): Total training iterations to execute in this run.
        games_per_iter (int): Self-play games to generate per iteration.
        n_sims (int): MCTS simulations per move during self-play.
        steps_per_iter (int): Gradient descent steps per iteration.
        batch_size (int): Minibatch size for gradient updates.
        lr (float): Learning rate for Adam optimizer.
        buffer_size (int): Maximum capacity of experience replay buffer.
        eval_every (int): Frequency of baseline benchmark matches.
        seed (int): Random seed for reproducibility.
        resume (bool): If True, continues training from previous iteration/checkpoint.
        start_iter (int, optional): Explicit iteration number to start from.
        checkpoint_path (str, optional): Specific checkpoint file to load before training.
        checkpoint_dir (str): Directory where checkpoints are stored and loaded.
        reseeding_prob (float): Probability of starting from Go-Exploit critical state archive.
        playout_cap_prob (float): Probability of running fast rollout vs full search.
        use_graph (bool): If True, uses Monte Carlo Graph Search (MCGS) transposition merging.
        use_aux (bool): If True, computes dense auxiliary multi-task losses (material & threat).
        save_freq (int): Save full numbered model checkpoint every N iterations (default: 1).
        tag (str): Tag suffix for saved checkpoint files (default: 'new').
    """
    rng = np.random.RandomState(seed)
    os.makedirs(checkpoint_dir, exist_ok=True)
    buffer = []
    archive = CriticalStateArchive() if reseeding_prob > 0.0 else None

    # -------------------------------------------------------------------------
    # Checkpoint Resumption: Continue from previous iteration rather than 0/1
    # -------------------------------------------------------------------------
    loaded_iter = 0
    if checkpoint_path is not None:
        if os.path.exists(checkpoint_path):
            net.load(checkpoint_path)
            print(f"Loaded weights from specified checkpoint: {checkpoint_path}")
            m = re.search(r"model_iter_(\d+)", os.path.basename(checkpoint_path))
            if m:
                loaded_iter = int(m.group(1))
        else:
            print(f"Warning: Checkpoint path '{checkpoint_path}' not found.")
    elif resume:
        latest_file, latest_num = find_latest_checkpoint(checkpoint_dir, tag=tag)
        if latest_file is not None:
            try:
                net.load(latest_file)
                loaded_iter = latest_num
                if latest_num > 0:
                    print(f"Resumed weights from latest checkpoint: {latest_file} (Iteration {latest_num})")
                else:
                    print(f"Resumed weights from latest checkpoint: {latest_file}")
            except Exception as e:
                print(f"Warning: Failed to load checkpoint {latest_file}: {e}")

    if start_iter is None:
        start_iter = (loaded_iter + 1) if (resume and loaded_iter > 0) else 1

    end_iter = start_iter + iters - 1

    if start_iter > 1:
        print(f"Continuing AlphaZero Training on {DEVICE}: Iterations {start_iter} to {end_iter} (Previous iteration: {loaded_iter})...")
    else:
        print(f"Starting AlphaZero Training from Scratch on {DEVICE}: Iterations 1 to {iters}...")

    print(f"Iterations: {iters} | Games/Iter: {games_per_iter} | MCTS Sims: {n_sims} | Batch: {batch_size}")
    print("-" * 80)

    ext = ".pt" if HAS_TORCH else ".npz"
    tag_suffix = f"_{tag}" if tag else ""
    history_log = []
    t_run_start = time.time()

    for it in range(start_iter, end_iter + 1):
        t0 = time.time()
        outcomes = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "cap": 0}
        plies = 0

        # ---------------------------------------------------------------------
        # 1. Self-Play Data Collection via MCTS / MCGS + Go-Exploit Archive
        # ---------------------------------------------------------------------
        for _ in range(games_per_iter):
            samples, info = play_game(
                net,
                n_sims=n_sims,
                max_plies=max_plies,
                rng=rng,
                archive=archive,
                reseeding_prob=reseeding_prob,
                playout_cap_prob=playout_cap_prob,
                use_graph=use_graph,
                contempt=contempt,
                collect_aux=use_aux,
                eval_batch_size=eval_batch_size,
            )
            buffer.extend(samples)
            outcomes[info["result"]] += 1
            plies += info["plies"]

        # Maintain sliding window replay buffer
        buffer = buffer[-buffer_size:]
        t_selfplay = time.time() - t0

        # ---------------------------------------------------------------------
        # 2. Minibatch Optimization on GPU with Multi-Task Loss
        # ---------------------------------------------------------------------
        pl = vl = 0.0
        steps = steps_per_iter if len(buffer) >= batch_size else 0
        for _ in range(steps):
            pick = rng.choice(len(buffer), batch_size, replace=False)
            batch_items = [buffer[i] for i in pick]
            if use_aux:
                x_b, mask_b, pi_b, z_b, wdl_b, mat_b, threat_b = make_batch(batch_items, return_aux=True)
                _, p_loss, v_loss = net.train_step(
                    x_b,
                    mask_b,
                    pi_b,
                    z_b,
                    lr=lr,
                    wdl_batch=wdl_b,
                    mat_batch=mat_b,
                    threat_batch=threat_b,
                )
            else:
                x_b, mask_b, pi_b, z_b = make_batch(batch_items, return_aux=False)
                _, p_loss, v_loss = net.train_step(x_b, mask_b, pi_b, z_b, lr=lr)

            pl += p_loss / steps
            vl += v_loss / steps

        t_total = time.time() - t0
        print(
            f"Iter {it:2d} | Games W/B/D/Cap {outcomes['1-0']}/{outcomes['0-1']}/{outcomes['1/2-1/2']}/{outcomes['cap']} "
            f"| Buffer: {len(buffer):4d} | Policy Loss: {pl:.3f} | Value Loss: {vl:.3f} | Time: {t_total:.1f}s"
        )

        # ---------------------------------------------------------------------
        # 3. Periodic Evaluation vs Baseline Bots
        # ---------------------------------------------------------------------
        eval_record = None
        if it % eval_every == 0 or it == end_iter:
            me = net_player(net, n_sims=n_sims, rng=rng, use_graph=use_graph, contempt=contempt, eval_batch_size=eval_batch_size)
            rw, rd, rl = evaluate(me, random_player(rng), games=2, max_plies=max_plies)
            gw, gd, gl = evaluate(me, greedy_player(rng), games=2, max_plies=max_plies)
            eval_record = {"random": [rw, rd, rl], "greedy": [gw, gd, gl]}
            print(f"   --> Eval vs Random: +{rw} ={rd} -{rl} | vs Greedy: +{gw} ={gd} -{gl}")

        history_log.append({
            "iteration": it,
            "outcomes": dict(outcomes),
            "avg_plies": plies / max(1, games_per_iter),
            "buffer_size": len(buffer),
            "policy_loss": float(pl),
            "value_loss": float(vl),
            "selfplay_sec": round(t_selfplay, 3),
            "iter_sec": round(t_total, 3),
            "eval": eval_record,
        })

        # ---------------------------------------------------------------------
        # 4. Checkpoint Model Weights
        # ---------------------------------------------------------------------
        latest_ckpt = os.path.join(checkpoint_dir, f"latest{tag_suffix}{ext}")
        try:
            net.save(latest_ckpt)
            if tag_suffix:
                net.save(os.path.join(checkpoint_dir, f"latest{ext}"))
        except Exception as e:
            print(f"   [Warning] Failed to save latest checkpoint: {e}")

        if it % save_freq == 0 or it == end_iter:
            ckpt_path = os.path.join(checkpoint_dir, f"model_iter_{it}{tag_suffix}{ext}")
            net.save(ckpt_path)
            print(f"   [Checkpoint] Saved iteration {it} checkpoint to {ckpt_path}")

    print("-" * 80)
    print(f"Training Complete! Latest model saved to {checkpoint_dir}/model_iter_{end_iter}{tag_suffix}{ext}")
    return {
        "start_iter": start_iter,
        "end_iter": end_iter,
        "total_wall_sec": round(time.time() - t_run_start, 3),
        "history": history_log,
    }


def parse_args():
    """Parses CLI arguments for the AlphaZero self-play and training pipeline."""
    parser = argparse.ArgumentParser(
        description="AlphaZero Chess Reinforcement Learning Self-Play & Training Loop"
    )
    parser.add_argument("--iters", type=int, default=3, help="Number of training iterations to run (default: 3)")
    parser.add_argument("--games-per-iter", type=int, default=4, help="Self-play games per iteration (default: 4)")
    parser.add_argument("--sims", type=int, default=25, help="MCTS simulations per move during self-play (default: 25)")
    parser.add_argument("--steps-per-iter", type=int, default=40, help="Optimization gradient steps per iteration (default: 40)")
    parser.add_argument("--batch-size", type=int, default=32, help="Minibatch size for gradient updates (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for Adam optimizer (default: 0.001)")
    parser.add_argument("--buffer-size", type=int, default=10000, help="Replay buffer capacity (default: 10000)")
    parser.add_argument("--eval-every", type=int, default=1, help="Evaluate vs baseline bots every N iterations (default: 1)")
    parser.add_argument("--save-freq", type=int, default=1, help="Save model checkpoint every N iterations (default: 1)")
    parser.add_argument("--tag", type=str, default="new", help="Tag suffix for saved checkpoint files (default: 'new')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for saving/loading model weights (default: checkpoints)")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Explicit checkpoint file to load before training")
    parser.add_argument("--start-iter", type=int, default=None, help="Explicit iteration index to start from")
    parser.add_argument("--no-resume", action="store_true", help="Start training from scratch instead of resuming latest checkpoint")
    parser.add_argument("--reseeding-prob", type=float, default=0.3, help="Probability of reseeding from Critical State Archive (default: 0.3)")
    parser.add_argument("--playout-cap-prob", type=float, default=0.0, help="Probability of fast rollouts vs full MCTS (default: 0.0)")
    parser.add_argument("--no-graph", action="store_true", help="Disable Monte Carlo Graph Search (MCGS) transposition merging")
    parser.add_argument("--no-aux", action="store_true", help="Disable dense auxiliary multi-task heads (material & threat)")
    parser.add_argument("--channels", type=int, default=64, help="ResNet feature trunk channels (default: 64)")
    parser.add_argument("--num-blocks", type=int, default=4, help="Number of Residual Blocks in ResNet trunk (default: 4)")
    parser.add_argument("--policy-head", type=str, default="dense", choices=["dense", "conv"], help="Policy head architecture: 'dense' or spatial 'conv' (default: dense)")
    parser.add_argument("--max-plies", type=int, default=120, help="Maximum plies per self-play game before adjudication (default: 120)")
    parser.add_argument("--contempt", type=float, default=0.0, help="Zero-sum draw contempt factor during MCTS (default: 0.0)")
    parser.add_argument("--eval-batch-size", type=int, default=1, help="MCTS leaf evaluation batch size (default: 1)")
    return parser.parse_args()


def main():
    """CLI entry point for launching AlphaZero training."""
    from chess_rl.model import TorchPolicyValueNet

    args = parse_args()
    net = TorchPolicyValueNet(
        channels=args.channels,
        num_blocks=args.num_blocks,
        lr=args.lr,
        device=DEVICE,
        policy_head=args.policy_head,
    )
    train_alphazero(
        net=net,
        iters=args.iters,
        games_per_iter=args.games_per_iter,
        n_sims=args.sims,
        steps_per_iter=args.steps_per_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        buffer_size=args.buffer_size,
        eval_every=args.eval_every,
        seed=args.seed,
        resume=not args.no_resume,
        start_iter=args.start_iter,
        checkpoint_path=args.checkpoint_path,
        checkpoint_dir=args.checkpoint_dir,
        reseeding_prob=args.reseeding_prob,
        playout_cap_prob=args.playout_cap_prob,
        use_graph=not args.no_graph,
        use_aux=not args.no_aux,
        save_freq=args.save_freq,
        tag=args.tag,
        max_plies=args.max_plies,
        contempt=args.contempt,
        eval_batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()
