"""
tests_network.py -- verifies network.py.   Run:  python tests_network.py
The gradient check is the important one: it compares the hand-written backward
pass against numerical derivatives. If it passes, backprop is correct.
"""
import os
import random
import tempfile
import numpy as np
from chess_engine import Board
from encoding import (encode_state_flat, legal_move_mask, visit_counts_to_policy,
                      INPUT_SIZE, POLICY_SIZE)
from network import PolicyValueNet


def random_batch(B, in_size, pol_size, rng):
    x = rng.randn(B, in_size)
    mask = rng.rand(B, pol_size) < 0.3
    mask[:, 0] = True                                   # at least one legal move per row
    pi = rng.rand(B, pol_size) * mask
    pi /= pi.sum(axis=1, keepdims=True)
    z = rng.choice([-1.0, 0.0, 1.0], size=B)
    return x, mask, pi, z


def gradient_check():
    rng = np.random.RandomState(0)
    net = PolicyValueNet(input_size=12, hidden=10, policy_size=30, value_hidden=6,
                         dtype=np.float64, seed=1)
    x, mask, pi, z = random_batch(7, 12, 30, rng)
    vw, l2 = 0.7, 0.01
    _, _, _, grads = net.gradients(x, mask, pi, z, vw, l2)

    worst = 0.0
    eps = 1e-6
    for name, g in grads.items():
        flat_p, flat_g = net.p[name].reshape(-1), g.reshape(-1)
        for i in rng.choice(flat_p.size, size=min(12, flat_p.size), replace=False):
            old = flat_p[i]
            flat_p[i] = old + eps
            up = net.loss(x, mask, pi, z, vw, l2)
            flat_p[i] = old - eps
            down = net.loss(x, mask, pi, z, vw, l2)
            flat_p[i] = old
            num = (up - down) / (2 * eps)
            rel = abs(num - flat_g[i]) / max(1e-8, abs(num) + abs(flat_g[i]))
            worst = max(worst, rel if abs(num) + abs(flat_g[i]) > 1e-7 else 0.0)
    print("gradient check: worst relative error = %.2e" % worst)
    assert worst < 1e-5, "backprop disagrees with numerical gradient"


def overfit_test():
    """Net must be able to memorise a small fixed set of positions."""
    random.seed(3)
    rng = np.random.RandomState(3)
    boards = []
    b = Board()
    while len(boards) < 32 and not b.is_game_over():
        boards.append(b)
        b = b.push(random.choice(b.legal_moves()))
    x = np.stack([encode_state_flat(b) for b in boards])
    mask = np.stack([legal_move_mask(b) for b in boards])
    pi = np.stack([visit_counts_to_policy(b, rng.rand(len(b.legal_moves()))) for b in boards])
    z = rng.choice([-1.0, 0.0, 1.0], size=len(boards))

    entropy = -(pi * np.log(np.where(pi > 0, pi, 1.0))).sum(axis=1).mean()  # CE floor
    net = PolicyValueNet(hidden=64, seed=0)
    first = last = None
    for step in range(300):
        total, pl, vl = net.train_step(x, mask, pi, z, lr=2e-3, l2=0.0)
        if step == 0:
            first = (total, pl, vl)
        last = (total, pl, vl)
    print("overfit: policy KL %.3f -> %.3f   value loss %.3f -> %.4f"
          % (first[1] - entropy, last[1] - entropy, first[2], last[2]))
    assert last[1] - entropy < 0.3 * (first[1] - entropy), "policy failed to learn"
    assert last[2] < 0.05 * first[2], "value failed to learn"


def mask_and_io_test():
    net = PolicyValueNet(hidden=32)
    b = Board()
    priors, v = net.predict_board(b)
    assert len(priors) == 20 and abs(priors.sum() - 1) < 1e-6 and -1 <= v <= 1
    # illegal moves get exactly zero probability in the batch softmax
    from network import masked_softmax_batch
    x = encode_state_flat(b)[None, :]
    logits, _ = net.forward(x)
    probs = masked_softmax_batch(logits, legal_move_mask(b)[None, :])
    assert probs[0][~legal_move_mask(b)].sum() == 0
    print("predict_board / masking OK (initial value %.3f)" % v)


def save_load_test():
    net = PolicyValueNet(hidden=16, seed=5)
    path = os.path.join(tempfile.mkdtemp(), "net.npz")
    net.save(path)
    other = PolicyValueNet(hidden=16, seed=99)
    other.load(path)
    x = np.random.randn(2, INPUT_SIZE)
    assert np.allclose(net.forward(x)[0], other.forward(x)[0])
    print("save / load OK")


if __name__ == "__main__":
    gradient_check()
    mask_and_io_test()
    save_load_test()
    overfit_test()
    print("\nALL PASSED")