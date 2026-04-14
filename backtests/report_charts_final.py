"""
report_charts_final.py
Generates 4 updated strategy report charts using hardcoded backtest summary statistics.
Saves to: /Users/francisbrankin/Desktop/TardisData/backtests/output/strategy_report_v2/
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path("/Users/francisbrankin/Desktop/TardisData/backtests/output/strategy_report_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use('dark_background')

# ─────────────────────────────────────────────
# Chart 1: Sharpe Comparison (horizontal bar)
# ─────────────────────────────────────────────
def chart1_sharpe_comparison():
    configs = [
        ("gr≥0.008+Trail+h240<55/45", 2.955, "NEW RECORD"),
        ("gr≥0.006+mom+h240<55/45+Trail", 2.799, None),
        ("gr≥0.006+mom+h240<53/47+Trail", 2.769, None),
        ("gr≥0.006+mom<3%+h240+Trail", 2.586, None),
        ("gr≥0.008+Trail+h240 LONG-only", 2.235, None),
        ("gr≥0.008+Trail (no h240)", 2.106, None),
        ("gr≥0.006+mom+Regime180+Trail", 2.050, None),
        ("gr≥0.006+mom+Trail", 1.982, None),
        ("gr≥0.003+mom (no trail)", 1.716, None),
        ("gr≥0.006+mom (production)", 1.668, None),
        ("S7 Baseline gap≥0.5", 1.366, "baseline"),
        ("gap_rel≥0.003 alone", 1.280, None),
        ("Timeout 5d", 1.271, None),
        ("Timeout 14d", 1.073, None),
        ("Timeout 3d", 0.762, None),
        ("fast×slow cross", 0.526, None),
        ("gap Q3 dead zone", -0.059, None),
    ]

    # Sort descending by Sharpe
    configs.sort(key=lambda x: x[1], reverse=True)

    labels = [c[0] for c in configs]
    sharpes = [c[1] for c in configs]
    tags = [c[2] for c in configs]
    baseline = 1.366

    def bar_color(sh, tag):
        if tag == "baseline":
            return "darkorange"
        if sh > 2.0:
            return "#2ecc71"
        if sh >= 1.0:
            return "#3498db"
        return "#e74c3c"

    colors = [bar_color(s, t) for s, t in zip(sharpes, tags)]

    fig, ax = plt.subplots(figsize=(14, 8))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, sharpes, color=colors, edgecolor='none', height=0.7)

    # Baseline vertical dashed line
    ax.axvline(x=baseline, color='darkorange', linestyle='--', linewidth=1.5,
               label=f'S7 Baseline ({baseline})', alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Sharpe Ratio", fontsize=12)
    ax.set_title("Strategy Configuration Sharpe Ratios — All Tested", fontsize=14, fontweight='bold', pad=14)

    # Value labels on bars
    for i, (bar, sh, tag) in enumerate(zip(bars, sharpes, tags)):
        x_val = sh if sh >= 0 else 0
        label_text = f"{sh:.3f}"
        if tag == "NEW RECORD":
            label_text += "  ★ NEW RECORD"
        ax.text(max(x_val, 0) + 0.03, i, label_text,
                va='center', ha='left', fontsize=9,
                color='yellow' if tag == "NEW RECORD" else 'white')

    # Legend patches
    legend_items = [
        mpatches.Patch(color='#2ecc71', label='Sharpe > 2.0'),
        mpatches.Patch(color='#3498db', label='Sharpe 1.0 – 2.0'),
        mpatches.Patch(color='darkorange', label='Baseline reference'),
        mpatches.Patch(color='#e74c3c', label='Sharpe < 1.0'),
    ]
    ax.legend(handles=legend_items, loc='lower right', fontsize=9, framealpha=0.3)

    ax.set_xlim(left=min(sharpes) - 0.3, right=max(sharpes) + 0.8)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.2)
    plt.tight_layout()
    out = OUTPUT_DIR / "final_sharpe_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# Chart 2: Win Rate vs Sharpe (scatter)
# ─────────────────────────────────────────────
def chart2_winrate_vs_sharpe():
    data = [
        ("S7 Baseline",          52.0,  1.366, 28.7),
        ("gr≥0.003+mom",         54.4,  1.716, 34.3),
        ("gr≥0.006+mom",         55.6,  1.668, 28.5),
        ("gr≥0.006+mom+Trail",   92.1,  1.982, 28.5),
        ("+Regime180+Trail",     93.4,  2.050, 22.8),
        ("gr≥0.008+Trail",       92.8,  2.106, 31.3),
        ("gr≥0.008+Trail+h240",  95.3,  2.955, 24.2),
    ]

    labels = [d[0] for d in data]
    wr     = [d[1] for d in data]
    sh     = [d[2] for d in data]
    tpy    = [d[3] for d in data]

    colors = ['#2ecc71' if s > 2.0 else '#3498db' for s in sh]
    sizes  = [t * 15 for t in tpy]   # scale bubble size

    fig, ax = plt.subplots(figsize=(14, 8))
    scatter = ax.scatter(wr, sh, s=sizes, c=colors, alpha=0.85, edgecolors='white', linewidths=0.6)

    # Labels with slight offset
    for lbl, x, y in zip(labels, wr, sh):
        ax.annotate(lbl, (x, y),
                    textcoords="offset points", xytext=(8, 4),
                    fontsize=9, color='white')

    ax.axhline(y=1.366, color='darkorange', linestyle='--', linewidth=1.5,
               label='S7 Baseline Sharpe (1.366)', alpha=0.85)
    ax.axhline(y=2.0,   color='#2ecc71',    linestyle=':',  linewidth=1.2,
               label='Sharpe 2.0 threshold',   alpha=0.6)

    ax.set_xlabel("Win Rate (%)", fontsize=12)
    ax.set_ylabel("Sharpe Ratio", fontsize=12)
    ax.set_title("Win Rate vs Sharpe Ratio  (bubble size = Trades per Year)", fontsize=14,
                 fontweight='bold', pad=14)

    # Bubble size legend
    for tpy_val, lbl in [(20, "20 TPY"), (30, "30 TPY"), (35, "35 TPY")]:
        ax.scatter([], [], s=tpy_val * 15, c='gray', alpha=0.7, label=lbl)

    legend_items = [
        mpatches.Patch(color='#2ecc71', label='Sharpe > 2.0'),
        mpatches.Patch(color='#3498db', label='Sharpe ≤ 2.0'),
    ]
    ax.legend(handles=legend_items + [
        plt.Line2D([0],[0], color='darkorange', linestyle='--', label='S7 Baseline (1.366)'),
        plt.Line2D([0],[0], color='#2ecc71',    linestyle=':',  label='Sharpe 2.0 line'),
    ], fontsize=9, loc='upper left', framealpha=0.3)

    ax.grid(alpha=0.15)
    plt.tight_layout()
    out = OUTPUT_DIR / "final_winrate_vs_sharpe.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# Chart 3: Equity Curves (simulated)
# ─────────────────────────────────────────────
def chart3_equity_curves():
    annual_returns = {
        "S7 Baseline":          [1.17, 1.45, 0.80, 1.10, 0.95],
        "gr≥0.006+mom":         [4.77, 5.33, 2.10, 3.14, 1.93],
        "gr≥0.006+mom+Trail":   [0.77, 0.71, 0.66, 0.98, 0.44],
        "gr≥0.008+Trail+h240":  [0.72, 0.72, 0.72, 0.65, 0.45],
    }
    colors_map = {
        "S7 Baseline":         "darkorange",
        "gr≥0.006+mom":        "#e74c3c",
        "gr≥0.006+mom+Trail":  "#3498db",
        "gr≥0.008+Trail+h240": "#2ecc71",
    }
    styles_map = {
        "S7 Baseline":         "--",
        "gr≥0.006+mom":        "-.",
        "gr≥0.006+mom+Trail":  ":",
        "gr≥0.008+Trail+h240": "-",
    }

    # Build monthly time axis: Jan 2021 – Dec 2025 (60 months)
    import datetime
    dates = []
    for yr in range(2021, 2026):
        for mo in range(1, 13):
            dates.append(datetime.date(yr, mo, 1))

    fig, ax = plt.subplots(figsize=(14, 8))

    for name, ann in annual_returns.items():
        equity = [1.0]
        for yr_idx, ar in enumerate(ann):
            monthly_r = (1 + ar) ** (1/12) - 1
            for _ in range(12):
                equity.append(equity[-1] * (1 + monthly_r))
        # equity has 61 points (start + 60 months); dates has 60, use index
        ax.plot(dates, equity[1:], label=name,
                color=colors_map[name], linestyle=styles_map[name],
                linewidth=2.0, alpha=0.9)

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Normalized Equity ($1 start)", fontsize=12)
    ax.set_title("Simulated Equity Curves 2021–2025\n(compound monthly from annual return estimates)",
                 fontsize=13, fontweight='bold', pad=14)
    ax.legend(fontsize=10, framealpha=0.3)
    ax.grid(alpha=0.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}"))

    # Year boundary lines
    import datetime
    for yr in range(2022, 2026):
        ax.axvline(x=datetime.date(yr, 1, 1), color='gray', linestyle=':', alpha=0.3, linewidth=0.8)

    plt.tight_layout()
    out = OUTPUT_DIR / "final_equity_curves.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


# ─────────────────────────────────────────────
# Chart 4: Drawdown Profile (bar chart)
# ─────────────────────────────────────────────
def chart4_drawdown_profile():
    configs = [
        ("S7 Baseline",           10951),
        ("gr≥0.003+mom",           9327),
        ("gr≥0.006+mom",          11519),
        ("gr≥0.006+mom+Trail",     4281),
        ("+Regime180+Trail",       4281),
        ("gr≥0.008+Trail",         4770),
        ("gr≥0.008+Trail+h240",    3800),
    ]

    labels = [c[0] for c in configs]
    dd_bps = [c[1] for c in configs]

    # Color gradient: high DD = red, low DD = green
    max_dd = max(dd_bps)
    min_dd = min(dd_bps)

    def dd_color(dd):
        t = (dd - min_dd) / (max_dd - min_dd)   # 0 = best (green), 1 = worst (red)
        r = t
        g = 1 - t
        b = 0.1
        return (r, g, b)

    colors = [dd_color(d) for d in dd_bps]

    # $ equivalent: 1 bps = $0.50 at $10k / 5x leverage
    dd_dollars = [d * 0.50 for d in dd_bps]

    fig, ax1 = plt.subplots(figsize=(14, 8))
    x = np.arange(len(labels))
    bars = ax1.bar(x, dd_bps, color=colors, edgecolor='none', width=0.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha='right', fontsize=10)
    ax1.set_ylabel("Max Drawdown (bps)", fontsize=12)
    ax1.set_title("Max Drawdown Profile by Configuration\n($10k account, 5× leverage: 1 bps = $0.50)",
                  fontsize=13, fontweight='bold', pad=14)

    # Value labels above bars
    for bar, d in zip(bars, dd_bps):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                 f"{d:,}", ha='center', va='bottom', fontsize=9, color='white')

    # Secondary axis in dollars
    ax2 = ax1.twinx()
    ax2.set_ylabel("$ Drawdown ($10k acct, 5× leverage)", fontsize=11, color='#aaaaaa')
    ax2.set_ylim(ax1.get_ylim()[0] * 0.5, ax1.get_ylim()[1] * 0.5)
    ax2.tick_params(axis='y', labelcolor='#aaaaaa')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Color legend
    legend_items = [
        mpatches.Patch(facecolor=(0.0, 0.9, 0.1), label='Low drawdown (better)'),
        mpatches.Patch(facecolor=(0.9, 0.1, 0.1), label='High drawdown (worse)'),
    ]
    ax1.legend(handles=legend_items, fontsize=9, framealpha=0.3, loc='upper right')
    ax1.grid(axis='y', alpha=0.15)

    plt.tight_layout()
    out = OUTPUT_DIR / "final_drawdown_profile.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    print("Generating strategy report charts...")
    chart1_sharpe_comparison()
    chart2_winrate_vs_sharpe()
    chart3_equity_curves()
    chart4_drawdown_profile()
    print("\nAll 4 charts generated successfully.")
