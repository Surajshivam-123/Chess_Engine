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

import os
import time
import numpy as np
from chess_rl.model import DEVICE
from chess_rl.selfplay import play_game, make_batch, HAS_TORCH
from chess_rl.evaluator import random_player, greedy_player, net_player, evaluate

def train_alphazero(net, iters=3, games_per_iter=4, n_sims=25, steps_per_iter=40,
                    batch_size=32, lr=1e-3, buffer_size=10000, eval_every=1, seed=42):
    """
    Executes the AlphaZero self-play reinforcement learning loop.
    
    Args:
        net: Policy-value neural network to train.
        iters (int): Total training iterations.
        games_per_iter (int): Self-play games to generate per iteration.
        n_sims (int): MCTS simulations per move during self-play.
        steps_per_iter (int): Gradient descent steps per iteration.
        batch_size (int): Minibatch size for gradient updates.
        lr (float): Learning rate for Adam optimizer.
        buffer_size (int): Maximum capacity of experience replay buffer.
        eval_every (int): Frequency of baseline benchmark matches.
        seed (int): Random seed for reproducibility.
    """
    rng = np.random.RandomState(seed)
    os.makedirs("checkpoints", exist_ok=True)
    buffer = []

    print(f"Starting AlphaZero Training on {DEVICE}...")
    print(f"Iterations: {iters} | Games/Iter: {games_per_iter} | MCTS Sims: {n_sims} | Batch: {batch_size}")
    print("-" * 80)

    for it in range(1, iters + 1):
        t0 = time.time()
        outcomes = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "cap": 0}
        plies = 0

        # ---------------------------------------------------------------------
        # 1. Self-Play Data Collection via MCTS
        # ---------------------------------------------------------------------
        for _ in range(games_per_iter):
            samples, info = play_game(net, n_sims=n_sims, max_plies=120, rng=rng)
            buffer.extend(samples)
            outcomes[info["result"]] += 1
            plies += info["plies"]
            
        # Maintain sliding window replay buffer
        buffer = buffer[-buffer_size:]
        t_selfplay = time.time() - t0

        # ---------------------------------------------------------------------
        # 2. Minibatch Optimization on GPU
        # ---------------------------------------------------------------------
        pl = vl = 0.0
        steps = steps_per_iter if len(buffer) >= batch_size else 0
        for _ in range(steps):
            pick = rng.choice(len(buffer), batch_size, replace=False)
            x_b, mask_b, pi_b, z_b = make_batch([buffer[i] for i in pick])
            _, p_loss, v_loss = net.train_step(x_b, mask_b, pi_b, z_b, lr=lr)
            pl += p_loss / steps
            vl += v_loss / steps

        t_total = time.time() - t0
        print(f"Iter {it:2d} | Games W/B/D/Cap {outcomes['1-0']}/{outcomes['0-1']}/{outcomes['1/2-1/2']}/{outcomes['cap']} "
              f"| Buffer: {len(buffer):4d} | Policy Loss: {pl:.3f} | Value Loss: {vl:.3f} | Time: {t_total:.1f}s")

        # ---------------------------------------------------------------------
        # 3. Periodic Evaluation vs Baseline Bots
        # ---------------------------------------------------------------------
        if it % eval_every == 0 or it == iters:
            me = net_player(net, n_sims=n_sims, rng=rng)
            rw, rd, rl = evaluate(me, random_player(rng), games=2)
            gw, gd, gl = evaluate(me, greedy_player(rng), games=2)
            print(f"   --> Eval vs Random: +{rw} ={rd} -{rl} | vs Greedy: +{gw} ={gd} -{gl}")

        # ---------------------------------------------------------------------
        # 4. Checkpoint Model Weights
        # ---------------------------------------------------------------------
        ckpt_path = os.path.join("checkpoints", f"model_iter_{it}.pt" if HAS_TORCH else f"model_iter_{it}.npz")
        net.save(ckpt_path)

    print("-" * 80)
    print("Training Complete! Latest model saved to checkpoints/ directory.")

if __name__ == "__main__":
    from chess_rl.model import TorchPolicyValueNet
    net = TorchPolicyValueNet(device=DEVICE)
    # Run demonstration training loop (3 iterations)
    train_alphazero(net, iters=3, games_per_iter=2, n_sims=15, steps_per_iter=20, batch_size=16)

