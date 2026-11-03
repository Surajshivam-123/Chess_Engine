"""
Unit tests for Elo calculations, policy agreement rates, and search efficiency metrics.
"""

import math

from chess_rl.metrics import (
    calculate_elo_from_wdl,
    calculate_mcts_entropy,
    calculate_policy_agreement_rate,
)


def test_elo_calculation_even_score():
    # 5 wins, 10 draws, 5 losses -> Score = 0.5 -> Delta Elo = 0
    est = calculate_elo_from_wdl(wins=5, draws=10, losses=5, baseline_elo=2000.0)
    assert abs(est.elo - 2000.0) < 1.0
    assert est.score == 0.5
    assert est.margin_95 > 0.0


def test_elo_calculation_winning_score():
    # 15 wins, 5 draws, 0 losses -> Winning score -> Elo > baseline
    est = calculate_elo_from_wdl(wins=15, draws=5, losses=0, baseline_elo=2000.0)
    assert est.elo > 2000.0
    assert est.score > 0.75
    assert est.margin_95 > 0.0


def test_elo_calculation_losing_score():
    # 0 wins, 4 draws, 16 losses -> Losing score -> Elo < baseline
    est = calculate_elo_from_wdl(wins=0, draws=4, losses=16, baseline_elo=2000.0)
    assert est.elo < 2000.0
    assert est.score < 0.25


def test_policy_agreement_rate():
    # 100% agreement
    assert calculate_policy_agreement_rate(["e2e4", "d2d4"], ["e2e4", "d2d4"]) == 1.0

    # 50% agreement
    assert calculate_policy_agreement_rate(["e2e4", "c2c4"], ["e2e4", "d2d4"]) == 0.5

    # 0% agreement
    assert calculate_policy_agreement_rate(["c2c4", "g1f3"], ["e2e4", "d2d4"]) == 0.0

    # Empty
    assert calculate_policy_agreement_rate([], []) == 0.0


def test_mcts_entropy():
    # Deterministic distribution -> Entropy = 0
    assert calculate_mcts_entropy([1.0, 0.0, 0.0]) == 0.0

    # Uniform distribution over 2 items -> ln(2)
    assert abs(calculate_mcts_entropy([0.5, 0.5]) - math.log(2.0)) < 1e-4
