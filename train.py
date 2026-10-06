"""
train.py -- the full AlphaZero-style loop:

    repeat:
        1. self-play    N games with MCTS -> samples into a replay buffer
        2. train        random minibatches from the buffer -> Adam updates
        3. evaluate     (every few iterations) play vs random and vs greedy-material bot
        4. checkpoint

Example:
    python train.py                                   # small defaults
    python train.py --iters 50 --games 10 --sims 40 --hidden 128
    python train.py --resume checkpoints/latest.npz   # continue a run
"""
import argparse
import os
import time
import numpy as np
from network import PolicyValueNet
from selfplay import play_game, make_batch
from players import evaluate, random_player, greedy_player, net_player


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--games", type=int, default=6, help="self-play games per iteration")
    ap.add_argument("--sims", type=int, default=30, help="MCTS simulations per move")
    ap.add_argument("--max-plies", type=int, default=150)
    ap.add_argument("--steps", type=int, default=100, help="training steps per iteration")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=20000, help="max samples kept")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    os.makedirs(args.out, exist_ok=True)
    net = PolicyValueNet(hidden=args.hidden, seed=args.seed)
    if args.resume:
        net.load(args.resume)
        print("resumed from", args.resume)

    buffer = []
    for it in range(1, args.iters + 1):
        t0 = time.time()

        # 1. self-play
        outcomes = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "cap": 0}
        plies = 0
        for _ in range(args.games):
            samples, info = play_game(net, args.sims, args.max_plies, rng=rng)
            buffer.extend(samples)
            outcomes[info["result"]] += 1
            plies += info["plies"]
        buffer = buffer[-args.buffer:]
        t_play = time.time() - t0

        # 2. train
        pl = vl = 0.0
        steps = args.steps if len(buffer) >= args.batch else 0
        for _ in range(steps):
            pick = rng.choice(len(buffer), args.batch, replace=False)
            x, mask, pi, z = make_batch([buffer[i] for i in pick])
            _, p_loss, v_loss = net.train_step(x, mask, pi, z, lr=args.lr)
            pl += p_loss / steps
            vl += v_loss / steps

        print("iter %3d | games W/B/D/cap %d/%d/%d/%d | avg plies %.0f | buffer %5d | "
              "policy loss %.3f value loss %.3f | selfplay %.0fs total %.0fs"
              % (it, outcomes["1-0"], outcomes["0-1"], outcomes["1/2-1/2"], outcomes["cap"],
                 plies / args.games, len(buffer), pl, vl, t_play, time.time() - t0), flush=True)

        # 3. evaluate
        if it % args.eval_every == 0 or it == args.iters:
            me = net_player(net, args.sims, rng)
            for name, opp in (("random", random_player(rng)), ("greedy", greedy_player(rng))):
                w, d, l = evaluate(me, opp, args.eval_games, args.max_plies)
                print("   eval vs %-6s: +%d =%d -%d" % (name, w, d, l), flush=True)

        # 4. checkpoint
        net.save(os.path.join(args.out, "latest.npz"))
        if it % args.eval_every == 0:
            net.save(os.path.join(args.out, "iter%03d.npz" % it))


if __name__ == "__main__":
    main()