"""
Visualization and Charting Pipeline for Multi-Checkpoint AlphaZero Benchmark Analytics.
Generates interactive Plotly figures and standalone HTML reports displaying Elo trajectories,
95% confidence intervals, policy agreement rates, and search efficiency over training iterations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_elo_trajectory_figure(results_data: Dict[str, Any]) -> go.Figure:
    """
    Creates an interactive Plotly figure displaying the Elo rating progression
    over training iterations with shaded 95% confidence intervals and baseline reference.
    """
    ckpts = results_data.get("checkpoints", [])
    if not ckpts:
        fig = go.Figure()
        fig.add_annotation(text="No checkpoint benchmark data available", showarrow=False)
        return fig

    iterations = [c["iteration"] for c in ckpts]
    elos = [c["elo"] for c in ckpts]
    margins = [c.get("elo_margin", 0.0) for c in ckpts]
    upper_bounds = [e + m for e, m in zip(elos, margins)]
    lower_bounds = [e - m for e, m in zip(elos, margins)]
    baseline_elo = results_data.get("baseline_elo", 2000.0)
    baseline_name = results_data.get("lc0_baseline", "Lc0 Baseline")

    fig = go.Figure()

    # Shaded 95% Confidence Interval Band
    fig.add_trace(
        go.Scatter(
            x=iterations + iterations[::-1],
            y=upper_bounds + lower_bounds[::-1],
            fill="toself",
            fillcolor="rgba(0, 229, 255, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=True,
            name="95% Confidence Interval",
        )
    )

    # Main Elo Trajectory Line
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=elos,
            mode="lines+markers",
            name="AlphaZero Elo",
            line=dict(color="#00E5FF", width=3),
            marker=dict(size=8, color="#00E5FF", symbol="circle", line=dict(color="#11141A", width=1.5)),
            customdata=[[m, c["wdl"]["wins"], c["wdl"]["draws"], c["wdl"]["losses"]] for m, c in zip(margins, ckpts)],
            hovertemplate=(
                "<b>Iteration %{x}</b><br>"
                "Estimated Elo: %{y:.1f} ± %{customdata[0]:.1f}<br>"
                "W/D/L: +%{customdata[1]} =%{customdata[2]} -%{customdata[3]}<br>"
                "<extra></extra>"
            ),
        )
    )

    # Reference Baseline (Lc0) Line
    fig.add_trace(
        go.Scatter(
            x=[min(iterations), max(iterations)],
            y=[baseline_elo, baseline_elo],
            mode="lines",
            name=f"{baseline_name} ({baseline_elo:.0f})",
            line=dict(color="#FFD600", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title=dict(text="<b>AlphaZero Elo Progression vs. Lc0 Baseline</b>", font=dict(size=18, color="#F0F6FC")),
        xaxis=dict(title="Training Iteration", gridcolor="#21262D", zerolinecolor="#30363D", color="#8B949E"),
        yaxis=dict(title="Elo Rating (Bradley-Terry)", gridcolor="#21262D", zerolinecolor="#30363D", color="#8B949E"),
        paper_bgcolor="#11141A",
        plot_bgcolor="#161B22",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#E0E6ED"),
        ),
        margin=dict(l=50, r=40, t=60, b=50),
    )

    return fig


def create_comprehensive_dashboard_figure(results_data: Dict[str, Any]) -> go.Figure:
    """
    Creates a 2x2 multi-panel analytical dashboard:
      1. Elo Trajectory with 95% Confidence Bounds
      2. Policy Prior Agreement Rate vs Lc0
      3. Stacked Win / Draw / Loss Distribution
      4. MCTS Nodes Expanded & Search Efficiency
    """
    ckpts = results_data.get("checkpoints", [])
    if not ckpts:
        fig = go.Figure()
        fig.add_annotation(text="No benchmark data available", showarrow=False)
        return fig

    iterations = [c["iteration"] for c in ckpts]
    elos = [c["elo"] for c in ckpts]
    margins = [c.get("elo_margin", 0.0) for c in ckpts]
    upper = [e + m for e, m in zip(elos, margins)]
    lower = [e - m for e, m in zip(elos, margins)]

    agreements = [c.get("policy_agreement_rate", 0.0) * 100.0 for c in ckpts]
    wins = [c["wdl"]["wins"] for c in ckpts]
    draws = [c["wdl"]["draws"] for c in ckpts]
    losses = [c["wdl"]["losses"] for c in ckpts]

    avg_nodes = [c.get("mcts_efficiency", {}).get("avg_nodes", 0.0) for c in ckpts]
    nps = [c.get("mcts_efficiency", {}).get("nodes_per_sec", 0) for c in ckpts]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "1. Elo Progression (95% CI vs Lc0)",
            "2. Policy Intuition Agreement Rate (%)",
            "3. Win / Draw / Loss Distribution",
            "4. MCTS Search Efficiency (Nodes / Move)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
    )

    # 1. Elo Trajectory
    fig.add_trace(
        go.Scatter(
            x=iterations + iterations[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(0, 229, 255, 0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=elos,
            mode="lines+markers",
            name="Elo Rating",
            line=dict(color="#00E5FF", width=2.5),
            marker=dict(size=6, color="#00E5FF"),
        ),
        row=1,
        col=1,
    )

    # 2. Policy Agreement Rate
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=agreements,
            mode="lines+markers",
            name="Policy Agreement %",
            line=dict(color="#00E676", width=2.5),
            marker=dict(size=6, color="#00E676"),
        ),
        row=1,
        col=2,
    )

    # 3. Stacked WDL Bars
    fig.add_trace(
        go.Bar(x=iterations, y=wins, name="Wins", marker_color="#00E676"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=iterations, y=draws, name="Draws", marker_color="#64748B"),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=iterations, y=losses, name="Losses", marker_color="#FF5252"),
        row=2,
        col=1,
    )

    # 4. Search Nodes & Efficiency
    fig.add_trace(
        go.Scatter(
            x=iterations,
            y=avg_nodes,
            mode="lines+markers",
            name="Avg Nodes / Move",
            line=dict(color="#FFD600", width=2.5),
            marker=dict(size=6, color="#FFD600"),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        barmode="stack",
        paper_bgcolor="#11141A",
        plot_bgcolor="#161B22",
        font=dict(color="#E0E6ED"),
        height=750,
        showlegend=True,
        legend=dict(orientation="h", y=-0.12, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=60, b=80),
    )

    fig.update_xaxes(gridcolor="#21262D", color="#8B949E")
    fig.update_yaxes(gridcolor="#21262D", color="#8B949E")

    return fig


def export_benchmark_html_report(results_data: Dict[str, Any], output_path: Union[str, Path] = "benchmark_report.html") -> str:
    """Exports interactive HTML report to disk."""
    fig = create_comprehensive_dashboard_figure(results_data)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_p), include_plotlyjs="cdn")
    return str(out_p)
