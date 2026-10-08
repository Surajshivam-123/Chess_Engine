"""
Arena UI components for Gemini vs AlphaZero matches and benchmark tournaments.
Zero external heavy dependencies; renders responsive HTML/SVG cards.
"""

def render_gemini_thought_box(analysis: str, model_name: str = "gemini-2.5-flash", last_move_uci: str = None, is_mock: bool = False) -> str:
    """
    Renders Google Gemini's reasoning, tactical evaluation, and move decision.
    """
    mode_badge = (
        '<span style="background: rgba(234, 179, 8, 0.18); color: #facc15; border: 1px solid #ca8a04; padding: 2px 8px; border-radius: 9999px; font-size: 11px; font-weight: 600;">⚡ Mock Grandmaster</span>'
        if is_mock else
        f'<span style="background: rgba(59, 130, 246, 0.18); color: #60a5fa; border: 1px solid #2563eb; padding: 2px 8px; border-radius: 9999px; font-size: 11px; font-weight: 600;">✨ {model_name}</span>'
    )
    
    move_pill = (
        f'<span style="background: #27272a; color: #38bdf8; padding: 3px 10px; border-radius: 6px; font-family: monospace; font-size: 13px; font-weight: 700; border: 1px solid #38bdf8;">Move: {last_move_uci}</span>'
        if last_move_uci else
        '<span style="color: #71717a; font-size: 12px;">Awaiting turn...</span>'
    )

    clean_analysis = analysis if analysis else "Awaiting game initiation..."

    html = f"""
    <div style="background: #18181b; border: 1px solid #3b82f6; border-radius: 10px; padding: 16px; margin-bottom: 14px; box-shadow: 0 4px 20px rgba(59, 130, 246, 0.08);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #27272a; padding-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 18px;">🤖</span>
                <span style="color: #f4f4f5; font-size: 15px; font-weight: 700;">Gemini LLM Mind</span>
                {mode_badge}
            </div>
            <div>{move_pill}</div>
        </div>
        <div style="background: #09090b; border: 1px solid #27272a; border-radius: 8px; padding: 12px 14px;">
            <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; font-weight: 600;">Grandmaster Reasoning & Analysis:</div>
            <div style="color: #e2e8f0; font-size: 13px; line-height: 1.5; font-style: italic;">
                "{clean_analysis}"
            </div>
        </div>
    </div>
    """
    return html

def render_az_evaluation_card(root_v: float, top_moves: list, is_az_white: bool = True) -> str:
    """
    Renders AlphaZero's neural network value estimate v(s) and top MCTS search actions.
    root_v is in [-1, 1] relative to the current player.
    """
    # Convert root_v to win probability from current player's perspective
    win_pct = ((root_v + 1.0) / 2.0) * 100.0
    win_pct = max(0.0, min(100.0, win_pct))

    if root_v > 0.15:
        eval_label = f"Winning (+{win_pct:.1f}%)"
        gauge_color = "#10b981"
    elif root_v < -0.15:
        eval_label = f"Defensive / Losing ({win_pct:.1f}%)"
        gauge_color = "#ef4444"
    else:
        eval_label = f"Balanced ({win_pct:.1f}%)"
        gauge_color = "#eab308"

    moves_html = []
    if top_moves:
        for m_info in top_moves:
            m_uci = m_info["uci"]
            m_vis = m_info["visits"]
            m_pct = m_info["prob"] * 100.0
            moves_html.append(f"""
            <div style="margin-bottom: 7px;">
                <div style="display: flex; justify-content: space-between; font-size: 12px; font-family: monospace; margin-bottom: 3px;">
                    <span style="color: #f1f5f9; font-weight: 600;">{m_uci}</span>
                    <span style="color: #94a3b8;">{m_vis} visits ({m_pct:.1f}%)</span>
                </div>
                <div style="background: #27272a; border-radius: 3px; height: 7px; width: 100%; overflow: hidden;">
                    <div style="background: #10b981; width: {m_pct}%; height: 100%; border-radius: 3px;"></div>
                </div>
            </div>
            """)
    else:
        moves_html.append('<div style="color: #71717a; font-size: 12px;">No MCTS search performed yet.</div>')

    moves_section = "".join(moves_html)

    html = f"""
    <div style="background: #18181b; border: 1px solid #10b981; border-radius: 10px; padding: 16px; margin-bottom: 14px; box-shadow: 0 4px 20px rgba(16, 185, 129, 0.08);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #27272a; padding-bottom: 10px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 18px;">🧠</span>
                <span style="color: #f4f4f5; font-size: 15px; font-weight: 700;">AlphaZero GPU Mind</span>
                <span style="background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid #059669; padding: 2px 8px; border-radius: 9999px; font-size: 11px; font-weight: 600;">RTX 5050 ResNet</span>
            </div>
            <div>
                <span style="background: #27272a; color: {gauge_color}; padding: 3px 10px; border-radius: 6px; font-family: monospace; font-size: 13px; font-weight: 700; border: 1px solid {gauge_color};">v(s): {root_v:+.2f}</span>
            </div>
        </div>

        <div style="margin-bottom: 14px;">
            <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px;">
                <span style="color: #94a3b8; font-weight: 600;">Neural Position Value ($v$):</span>
                <span style="color: {gauge_color}; font-weight: 600;">{eval_label}</span>
            </div>
            <div style="background: #27272a; border-radius: 4px; height: 10px; width: 100%; overflow: hidden;">
                <div style="background: {gauge_color}; width: {win_pct}%; height: 100%; border-radius: 4px; transition: width 0.3s ease;"></div>
            </div>
        </div>

        <div>
            <div style="color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; font-weight: 600;">Top MCTS Tree Search Actions:</div>
            {moves_section}
        </div>
    </div>
    """
    return html

def render_scoreboard_banner(az_wins: int, gemini_wins: int, draws: int) -> str:
    """
    Renders an arena scoreboard banner showing head-to-head match outcomes.
    """
    total = az_wins + gemini_wins + draws
    if total > 0:
        az_pct = ((az_wins + 0.5 * draws) / total) * 100.0
    else:
        az_pct = 0.0

    return f"""
    <div style="background: #18181b; border: 1px solid #3f3f46; border-radius: 12px; padding: 18px 24px; margin-bottom: 16px;">
        <div style="display: flex; justify-content: space-around; align-items: center; text-align: center;">
            <div>
                <div style="color: #10b981; font-size: 32px; font-weight: 800; line-height: 1;">{az_wins}</div>
                <div style="color: #e2e8f0; font-size: 13px; font-weight: 700; margin-top: 4px;">AlphaZero Wins</div>
                <div style="color: #71717a; font-size: 11px;">MCTS + ResNet</div>
            </div>
            <div style="padding: 0 16px; border-left: 1px solid #27272a; border-right: 1px solid #27272a;">
                <div style="color: #a1a1aa; font-size: 32px; font-weight: 800; line-height: 1;">{draws}</div>
                <div style="color: #e2e8f0; font-size: 13px; font-weight: 700; margin-top: 4px;">Draws</div>
                <div style="color: #71717a; font-size: 11px;">Stalemate / Repetition</div>
            </div>
            <div>
                <div style="color: #3b82f6; font-size: 32px; font-weight: 800; line-height: 1;">{gemini_wins}</div>
                <div style="color: #e2e8f0; font-size: 13px; font-weight: 700; margin-top: 4px;">Gemini Wins</div>
                <div style="color: #71717a; font-size: 11px;">Google LLM</div>
            </div>
            <div style="padding-left: 20px; border-left: 1px solid #27272a; text-align: right;">
                <div style="color: #facc15; font-size: 28px; font-weight: 800; line-height: 1;">{az_pct:.1f}%</div>
                <div style="color: #e2e8f0; font-size: 12px; font-weight: 700; margin-top: 4px;">AlphaZero Score</div>
                <div style="color: #71717a; font-size: 11px;">(W + 0.5D) / {total} Games</div>
            </div>
        </div>
    </div>
    """
