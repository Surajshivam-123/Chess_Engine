import numpy as np
import pytest
from chess_rl.engine import Board
from chess_rl.model import TorchPolicyValueNet, DEVICE
from chess_rl.mcts import MCTS
from chess_rl.selfplay import play_game, make_batch, CriticalStateArchive, compute_threat_map, normalized_material
from chess_rl.probes import generate_probe_dataset, run_concept_probes, fit_linear_probe

@pytest.fixture
def test_net():
    return TorchPolicyValueNet(channels=32, num_blocks=2, device=DEVICE)

def test_wdl_head_output_and_contempt(test_net):
    board = Board()
    priors, v, wdl = test_net.predict_board(board, return_wdl=True)

    assert len(priors) == len(board.legal_moves())
    assert -1.0 <= v <= 1.0
    assert "win" in wdl and "draw" in wdl and "loss" in wdl
    total_p = wdl["win"] + wdl["draw"] + wdl["loss"]
    assert pytest.approx(total_p, rel=1e-3) == 1.0

def test_mcgs_transposition_graph_merging(test_net):
    # Transposing position test: 1. d4 Nf6 2. c4 e6 vs 1. c4 Nf6 2. d4 e6
    b1 = Board()
    b1 = b1.push_uci("d2d4").push_uci("g8f6").push_uci("c2c4").push_uci("e7e6")
    
    b2 = Board()
    b2 = b2.push_uci("c2c4").push_uci("g8f6").push_uci("d2d4").push_uci("e7e6")

    assert b1.key() == b2.key()

    # MCGS search from starting position with sufficient simulations
    mcgs = MCTS(test_net, n_sims=50, use_graph=True, contempt=-0.2)
    visits, root_val = mcgs.search(Board())
    stats = mcgs.last_stats

    assert "transposition_hits" in stats
    assert stats["simulations"] == 50


def test_mcgs_no_cycle_infinite_loop(test_net):
    # Regression test: cyclic positions (pieces oscillating) must not get stuck in infinite loops
    cyclic_board = Board("3k4/5R2/2P5/8/3PP1P1/P2P1P2/6QP/1N2KBNR b K - 8 26")
    mcgs = MCTS(test_net, n_sims=60, use_graph=True)
    visits, root_val = mcgs.search(cyclic_board, add_noise=False)

    assert visits.sum() == 60
    assert len(visits) == len(cyclic_board.legal_moves())
    assert -1.0 <= root_val <= 1.0

def test_auxiliary_dense_targets_and_batching(test_net):
    board = Board()
    threat = compute_threat_map(board)
    assert threat.shape == (8, 8)
    mat = normalized_material(board)
    assert isinstance(mat, float)

    # Test play_game with auxiliary targets and playout cap
    archive = CriticalStateArchive(capacity=10)
    samples, info = play_game(
        test_net, n_sims=10, max_plies=6,
        archive=archive, reseeding_prob=0.5,
        playout_cap_prob=0.5, fast_sims=4
    )
    assert len(samples) > 0
    assert "result" in info

    # Test make_batch
    x, mask, pi, z, wdl, mat_b, threat_b = make_batch(samples, return_aux=True)
    assert x.shape[0] == len(samples)
    assert wdl.shape == (len(samples), 3)
    assert mat_b.shape == (len(samples),)
    assert threat_b.shape == (len(samples), 8, 8)

    # Test train_step with auxiliary targets
    total_loss, pol_loss, val_loss = test_net.train_step(
        x, mask, pi, z, wdl_batch=wdl, mat_batch=mat_b, threat_batch=threat_b
    )
    assert isinstance(total_loss, float)
    assert total_loss > 0.0

def test_concept_probes(test_net):
    boards = generate_probe_dataset(n_samples=20, seed=123)
    assert len(boards) == 20
    results = run_concept_probes(test_net, boards=boards)

    assert "material_balance" in results
    assert "in_check" in results
    assert "trunk_in" in results["material_balance"]
    assert "block_1" in results["material_balance"]
