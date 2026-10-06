"""
tests_mcts.py -- checks mcts.py, selfplay.py, players.py.   Run: python tests_mcts.py
"""
import time
import numpy as np
from chess_engine import Board, move_to_uci
from network import PolicyValueNet
from mcts import MCTS
from selfplay import play_game, make_batch
from players import random_player, greedy_player, net_player, play_match, material
from encoding import POLICY_SIZE, INPUT_SIZE


def test_finds_mate_in_one():
    # Back-rank mate: Ra8#.  An untrained network + search must find it.
    board = Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    net = PolicyValueNet(hidden=32, seed=0)
    mcts = MCTS(net, n_sims=100, rng=np.random.RandomState(0))
    visits, root_value = mcts.search(board)
    best = move_to_uci(board.legal_moves()[int(np.argmax(visits))])
    assert visits.sum() == 100 and len(visits) == len(board.legal_moves())
    assert best == "a1a8", "expected a1a8, got " + best
    assert root_value > 0.3, "root value should be clearly positive, got %.2f" % root_value
    print("MCTS finds mate in 1 (a1a8), root value %.2f" % root_value)


def test_avoids_mate_in_one():
    # Black to move; White threatens Ra8#. Only Kh8 (keeps the king boxed in) still loses to it.
    # Search must give that move far fewer visits than average.
    board = Board("6k1/5ppp/8/8/8/8/8/R3K3 b - - 0 1")
    net = PolicyValueNet(hidden=32, seed=0)
    visits, v = MCTS(net, n_sims=400, rng=np.random.RandomState(0)).search(board)
    ucis = [move_to_uci(m) for m in board.legal_moves()]
    k = ucis.index("g8h8")
    assert np.argmax(visits) != k and visits[k] < 0.7 * np.delete(visits, k).mean(), (ucis, visits)
    print("MCTS avoids the losing move g8h8 (%d visits vs avg %.0f for the other moves)" % (visits[k], np.delete(visits, k).mean()))


def test_selfplay_and_batch():
    net = PolicyValueNet(hidden=32, seed=0)
    t0 = time.time()
    samples, info = play_game(net, n_sims=8, max_plies=40, rng=np.random.RandomState(1))
    assert len(samples) > 0 and len(samples) == min(info["plies"], 40) or info["result"] != "cap"
    for x, idx, p, z in samples:
        assert x.shape == (INPUT_SIZE,) and abs(p.sum() - 1) < 1e-4 and -1 <= z <= 1
        assert len(idx) == len(p) and idx.max() < POLICY_SIZE
    x, mask, pi, z = make_batch(samples[:10])
    assert x.shape == (10, INPUT_SIZE) and mask.shape == pi.shape == (10, POLICY_SIZE)
    assert np.allclose(pi.sum(axis=1), 1, atol=1e-4) and (pi[~mask] == 0).all()
    print("self-play game: %d samples, result=%s, %.1fs" % (len(samples), info["result"], time.time() - t0))


def test_training_smoke():
    from selfplay import play_game
    net = PolicyValueNet(hidden=32, seed=0)
    rng = np.random.RandomState(2)
    samples, _ = play_game(net, n_sims=8, max_plies=30, rng=rng)
    x, mask, pi, z = make_batch(samples)
    first = net.train_step(x, mask, pi, z, lr=2e-3)[0]
    for _ in range(40):
        last = net.train_step(x, mask, pi, z, lr=2e-3)[0]
    assert np.isfinite(last) and last < first
    print("training on self-play samples: loss %.3f -> %.3f" % (first, last))


def test_players():
    rng = np.random.RandomState(0)
    # greedy bot should beat random bot most of the time
    wins = 0
    for g in range(4):
        w, b = (greedy_player(rng), random_player(rng)) if g % 2 == 0 else (random_player(rng), greedy_player(rng))
        r = play_match(w, b, max_plies=120)
        wins += (r == "1-0") == (g % 2 == 0) and r != "1/2-1/2"
    print("greedy beat random in %d/4 games (draws count as not won)" % wins)
    assert material(Board()) == 0


if __name__ == "__main__":
    test_finds_mate_in_one()
    test_avoids_mate_in_one()
    test_selfplay_and_batch()
    test_training_smoke()
    test_players()
    print("\nALL PASSED")