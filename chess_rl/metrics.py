"""
Statistical Metrics, Elo Calculation, and Search Efficiency Analytics for AlphaZero Benchmarking.
Implements the Bradley-Terry Elo estimation with 95% confidence intervals,
policy agreement rates, and MCTS visit entropy metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class EloEstimate:
    """Estimated Elo rating and 95% confidence interval margin."""
    elo: float
    margin_95: float
    score: float
    games: int
    variance: float

    @property
    def lower_bound(self) -> float:
        return self.elo - self.margin_95

    @property
    def upper_bound(self) -> float:
        return self.elo + self.margin_95

    def to_dict(self) -> Dict[str, Any]:
        return {
            "elo": round(self.elo, 1),
            "elo_margin": round(self.margin_95, 1),
            "score_pct": round(self.score * 100.0, 2),
            "games": self.games,
            "ci_95": [round(self.lower_bound, 1), round(self.upper_bound, 1)],
        }


def calculate_elo_from_wdl(
    wins: int,
    draws: int,
    losses: int,
    baseline_elo: float = 2000.0,
) -> EloEstimate:
    """
    Calculates estimated Elo rating and 95% Confidence Interval margin
    relative to a fixed baseline opponent (e.g. Lc0) using the logistic Bradley-Terry model.
    
    Score S = (Wins + 0.5 * Draws) / Total
    Delta Elo = -400 * log10(1 / S - 1)
    Elo = baseline_elo + Delta Elo
    """
    total = wins + draws + losses
    if total == 0:
        return EloEstimate(elo=baseline_elo, margin_95=0.0, score=0.5, games=0, variance=0.0)

    raw_score = (wins + 0.5 * draws) / total

    # Clamp extreme scores to prevent math domain error with log10(0)
    eps = 0.5 / total
    score = min(max(raw_score, eps), 1.0 - eps)

    # Relative Elo formula: Delta = -400 * log10(1/S - 1)
    delta_elo = -400.0 * math.log10((1.0 / score) - 1.0)
    estimated_elo = baseline_elo + delta_elo

    # Standard error of the empirical score:
    # Var(S) = sum((outcome - S)^2) / (N * (N - 1))
    var_numerator = (
        wins * ((1.0 - raw_score) ** 2)
        + draws * ((0.5 - raw_score) ** 2)
        + losses * ((0.0 - raw_score) ** 2)
    )
    denom = total * (total - 1) if total > 1 else 1.0
    var_score = var_numerator / denom
    std_err_score = math.sqrt(max(0.0, var_score))

    # Error propagation through the non-linear transformation:
    # d(Delta Elo)/dS = 400 / (ln(10) * S * (1 - S))
    factor = 400.0 / (math.log(10.0) * score * (1.0 - score))
    std_err_elo = std_err_score * factor

    # 95% confidence interval factor (Z = 1.96)
    margin_95 = 1.95996 * std_err_elo

    return EloEstimate(
        elo=estimated_elo,
        margin_95=margin_95,
        score=raw_score,
        games=total,
        variance=var_score,
    )


def calculate_policy_agreement_rate(
    az_predictions: List[str],
    lc0_choices: List[str],
) -> float:
    """
    Calculates the top-choice move agreement rate between AlphaZero policy
    and Leela Chess Zero (Lc0).
    """
    if not az_predictions or not lc0_choices:
        return 0.0

    matches = sum(1 for az, lc in zip(az_predictions, lc0_choices) if az.strip() == lc.strip())
    return matches / min(len(az_predictions), len(lc0_choices))


def calculate_mcts_entropy(probabilities: List[float]) -> float:
    """
    Computes Shannon entropy H(P) = -sum(p * ln(p)) of policy / MCTS visit distributions.
    Lower entropy indicates sharp, confident decision-making.
    """
    entropy = 0.0
    for p in probabilities:
        if p > 1e-9:
            entropy -= p * math.log(p)
    return float(entropy)


@dataclass
class CheckpointPerformanceMetrics:
    """Complete aggregated benchmark report for a single model checkpoint."""
    iteration: int
    checkpoint_path: str
    elo: float
    elo_margin: float
    score_pct: float
    wdl: Dict[str, int]
    white_perf: Dict[str, int]
    black_perf: Dict[str, int]
    policy_agreement_rate: float
    mcts_efficiency: Dict[str, Any]
    total_plies: int = 0
    raw_details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes to schema requested in specification."""
        return {
            "iteration": self.iteration,
            "checkpoint_path": str(self.checkpoint_path),
            "elo": round(self.elo, 1),
            "elo_margin": round(self.elo_margin, 1),
            "score_pct": round(self.score_pct, 2),
            "wdl": self.wdl,
            "white_perf": self.white_perf,
            "black_perf": self.black_perf,
            "policy_agreement_rate": round(self.policy_agreement_rate, 4),
            "mcts_efficiency": self.mcts_efficiency,
            "total_plies": self.total_plies,
        }
