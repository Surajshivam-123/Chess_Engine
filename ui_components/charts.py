"""
Lightweight, Zero-Dependency HTML/SVG Chart Components for Streamlit.
Provides beautiful, responsive bar charts, comparison charts, and loss curves
without requiring external heavy dependencies like pyarrow or plotly.
"""

def render_horizontal_bars(items, title="Action Probabilities"):
    """
    Renders horizontal bars with probability percentages and labels.
    items: list of (label, value_between_0_and_1, color_hex)
    """
    html = [
        '<div style="background:#18181b; padding:16px; border-radius:10px; border:1px solid #27272a; margin-bottom:14px;">',
        f'<div style="color:#f4f4f5; font-size:14px; font-weight:700; margin-bottom:12px;">{title}</div>'
    ]
    for label, val, color in items:
        pct = max(0.0, min(100.0, val * 100.0))
        html.append(f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:4px; font-family:monospace;">
                <span style="color:#e4e4e7; font-weight:600;">{label}</span>
                <span style="color:#a1a1aa;">{pct:.1f}%</span>
            </div>
            <div style="background:#27272a; border-radius:4px; height:12px; width:100%; overflow:hidden;">
                <div style="background:{color}; width:{pct}%; height:100%; border-radius:4px; transition:width 0.4s ease;"></div>
            </div>
        </div>
        """)
    html.append('</div>')
    return "".join(html)

def render_comparison_bars(items, name_a="Prior P(s, a)", name_b="MCTS π(a)", title="Prior vs Search Policy"):
    """
    Renders dual side-by-side comparison bars for Neural Prior vs MCTS Policy.
    items: list of (label, val_a, val_b)
    """
    html = [
        '<div style="background:#18181b; padding:16px; border-radius:10px; border:1px solid #27272a; margin-bottom:14px;">',
        f'<div style="color:#f4f4f5; font-size:14px; font-weight:700; margin-bottom:6px;">{title}</div>',
        '<div style="display:flex; gap:16px; font-size:11px; margin-bottom:12px;">',
        f'<div><span style="display:inline-block; width:10px; height:10px; background:#3b82f6; border-radius:2px; margin-right:4px;"></span><span style="color:#93c5fd;">{name_a}</span></div>',
        f'<div><span style="display:inline-block; width:10px; height:10px; background:#eab308; border-radius:2px; margin-right:4px;"></span><span style="color:#fef08a;">{name_b}</span></div>',
        '</div>'
    ]
    for label, val_a, val_b in items:
        pct_a = max(0.0, min(100.0, val_a * 100.0))
        pct_b = max(0.0, min(100.0, val_b * 100.0))
        html.append(f"""
        <div style="margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; font-size:12px; font-family:monospace; margin-bottom:3px;">
                <span style="color:#f4f4f5; font-weight:600;">{label}</span>
                <span style="color:#93c5fd;">{pct_a:.1f}% <span style="color:#71717a;">vs</span> <span style="color:#fef08a;">{pct_b:.1f}%</span></span>
            </div>
            <div style="display:flex; flex-direction:column; gap:3px;">
                <div style="background:#27272a; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#3b82f6; width:{pct_a}%; height:100%; border-radius:3px;"></div>
                </div>
                <div style="background:#27272a; border-radius:3px; height:8px; width:100%;">
                    <div style="background:#eab308; width:{pct_b}%; height:100%; border-radius:3px;"></div>
                </div>
            </div>
        </div>
        """)
    html.append('</div>')
    return "".join(html)

def render_loss_chart_svg(iterations, policy_loss, value_loss, total_loss, width=540, height=240):
    """
    Renders an SVG multi-line loss convergence plot.
    """
    if not iterations:
        return ""
    padding = 45
    w = width - 2 * padding
    h = height - 2 * padding

    max_x = max(iterations) if max(iterations) > 1 else 2
    min_x = min(iterations)
    max_y = max(max(total_loss), max(policy_loss), max(value_loss)) * 1.15
    max_y = max(1.0, max_y)

    def to_coords(it_list, val_list):
        pts = []
        for x_val, y_val in zip(it_list, val_list):
            if max_x == min_x:
                px = padding + w / 2
            else:
                px = padding + (x_val - min_x) / (max_x - min_x) * w
            py = padding + h - (y_val / max_y) * h
            pts.append((px, py))
        return pts

    pts_tot = to_coords(iterations, total_loss)
    pts_pol = to_coords(iterations, policy_loss)
    pts_val = to_coords(iterations, value_loss)

    svg = [
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        'style="background:#18181b; border-radius:10px; border:1px solid #27272a; font-family:sans-serif;">',
        # Gridlines
        f'<line x1="{padding}" y1="{padding}" x2="{padding}" y2="{padding + h}" stroke="#3f3f46" stroke-width="1"/>',
        f'<line x1="{padding}" y1="{padding + h}" x2="{padding + w}" y2="{padding + h}" stroke="#3f3f46" stroke-width="1"/>',
    ]

    # Horizontal grid lines
    for div in [0.25, 0.5, 0.75, 1.0]:
        y_pos = padding + h - div * h
        svg.append(f'<line x1="{padding}" y1="{y_pos}" x2="{padding + w}" y2="{y_pos}" stroke="#27272a" stroke-dasharray="4"/>')
        svg.append(f'<text x="{padding - 8}" y="{y_pos + 4}" font-size="10" fill="#71717a" text-anchor="end">{div * max_y:.1f}</text>')

    # Draw lines
    def poly_pts(pts):
        return " ".join([f"{x:.1f},{y:.1f}" for x, y in pts])

    # Total loss (Purple)
    svg.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="2.5" points="{poly_pts(pts_tot)}"/>')
    # Policy loss (Blue)
    svg.append(f'<polyline fill="none" stroke="#3b82f6" stroke-width="2" points="{poly_pts(pts_pol)}"/>')
    # Value loss (Emerald)
    svg.append(f'<polyline fill="none" stroke="#10b981" stroke-width="2" points="{poly_pts(pts_val)}"/>')

    # Data points
    for px, py in pts_tot:
        svg.append(f'<circle cx="{px}" cy="{py}" r="3.5" fill="#a855f7"/>')
    for px, py in pts_pol:
        svg.append(f'<circle cx="{px}" cy="{py}" r="3" fill="#3b82f6"/>')
    for px, py in pts_val:
        svg.append(f'<circle cx="{px}" cy="{py}" r="3" fill="#10b981"/>')

    # X-axis ticks
    for it_val in iterations:
        px = padding + (it_val - min_x) / max(1, max_x - min_x) * w
        svg.append(f'<text x="{px}" y="{padding + h + 16}" font-size="10" fill="#a1a1aa" text-anchor="middle">Iter {it_val}</text>')

    # Legend
    svg.append(f"""
    <g transform="translate({padding + 10}, 16)">
        <circle cx="0" cy="0" r="4" fill="#a855f7"/><text x="8" y="3" font-size="11" fill="#d8b4fe">Total Loss</text>
        <circle cx="85" cy="0" r="4" fill="#3b82f6"/><text x="93" y="3" font-size="11" fill="#93c5fd">Policy Loss</text>
        <circle cx="175" cy="0" r="4" fill="#10b981"/><text x="183" y="3" font-size="11" fill="#6ee7b7">Value Loss</text>
    </g>
    """)

    svg.append('</svg>')
    return "".join(svg)

def render_table_html(headers, rows):
    """
    Renders an HTML data table cleanly without pandas or pyarrow dependencies.
    """
    html = [
        '<div style="overflow-x:auto; background:#18181b; border-radius:8px; border:1px solid #27272a; margin-bottom:12px;">',
        '<table style="width:100%; border-collapse:collapse; font-family:sans-serif; font-size:12px; text-align:left;">',
        '<thead style="background:#27272a; color:#f4f4f5;"><tr>'
    ]
    for h in headers:
        html.append(f'<th style="padding:8px 12px; font-weight:600; border-bottom:1px solid #3f3f46;">{h}</th>')
    html.append('</tr></thead><tbody>')

    for r_idx, row in enumerate(rows):
        bg = "#18181b" if r_idx % 2 == 0 else "#202024"
        html.append(f'<tr style="background:{bg}; color:#e4e4e7;">')
        for c in row:
            html.append(f'<td style="padding:7px 12px; border-bottom:1px solid #27272a; font-family:monospace;">{c}</td>')
        html.append('</tr>')

    html.append('</tbody></table></div>')
    return "".join(html)
