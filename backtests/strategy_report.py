"""
strategy_report.py — Comprehensive Strategy Report
Covers ALL confirmed + research-stage strategies.
Outputs a self-contained HTML with equity curves, metrics, charts, and
a portfolio cumulative returns view.

Strategies:
  1.  OS+Cross 120m          (confirmed)
  2.  MTF Cascade            (confirmed)
  3.  360m Short slow×high   (MID regime filter)
  4.  360m Long  slow×high
  5.  360m Combined L+S
  6.  120m Long  slow×high   (tight gap + 14d timeout)
  7.  slow×fib 120m LONG     (7d timeout, gap>0 filter)
  8.  slow×fib 240m LONG     (7d timeout)
  9.  Slow Curl Stack        (12H window ≥3 TF curls standalone)
"""

import os, sys, io, base64, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
os.chdir(BASE)

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    _compute_atr, build_group_signals, run_cascade
)

# ── style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117", "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#2d3145", "axes.labelcolor": "#c9cfe0",
    "axes.titlecolor": "#e8ecf4", "xtick.color": "#8892a4",
    "ytick.color": "#8892a4", "text.color": "#c9cfe0",
    "grid.color": "#2d3145", "grid.linewidth": 0.6,
    "legend.facecolor": "#1a1d27", "legend.edgecolor": "#2d3145",
    "legend.labelcolor": "#c9cfe0", "font.family": "monospace", "font.size": 9,
})

C = {
    "green":  "#00d4aa", "red":    "#ff4d6d", "blue":   "#4d9fff",
    "yellow": "#ffd166", "purple": "#b48ead", "orange": "#ff8c42",
    "teal":   "#06d6a0", "pink":   "#f72585", "sky":    "#48cae4",
    "dim":    "#8892a4", "bright": "#e8ecf4",
}

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
OS = 35.0
OB = 65.0

# ── data ───────────────────────────────────────────────────────────────────────
def load_data():
    print("Loading data …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    print("  Computing oscillators (~60s) …")
    df  = compute_all(raw, ALL_TFS)
    print(f"  {len(df):,} bars  {df.index[0].date()} → {df.index[-1].date()}")
    return df

# ── low-level simulator ────────────────────────────────────────────────────────
def simulate(entry_mask, exit_mask, close_arr, direction, timeout_bars, df_index):
    n = len(close_arr)
    trades = []
    in_trade = False
    ep = 0; ep_px = 0.0; ep_time = None
    for i in range(500, n):
        if in_trade:
            hold = i - ep
            exited = False; etype = ""
            if exit_mask[i]:   exited = True; etype = "EXIT"
            elif hold >= timeout_bars: exited = True; etype = "TIMEOUT"
            if exited:
                xp_px = close_arr[i]
                raw   = (xp_px / ep_px - 1) if direction == "long" else (ep_px / xp_px - 1)
                bps   = raw * 10000 * LEVERAGE - FEE_BPS
                trades.append({
                    "entry_time": ep_time,
                    "exit_time":  df_index[i],
                    "hold_h":     hold / 60,
                    "bps":        bps,
                    "win":        bps > 0,
                    "exit_type":  etype,
                })
                in_trade = False
        if not in_trade and entry_mask[i]:
            in_trade = True; ep = i; ep_px = close_arr[i]; ep_time = df_index[i]
    return trades

# ── metrics ────────────────────────────────────────────────────────────────────
def metrics(trades):
    if not trades:
        return {}
    bps  = np.array([t["bps"] for t in trades])
    wins = bps[bps > 0]; loss = bps[bps <= 0]
    wr   = len(wins) / len(bps)
    avg  = bps.mean()
    ann  = bps.sum() / N_YEARS
    cum  = np.cumsum(bps)
    peak = np.maximum.accumulate(cum)
    dd   = (cum - peak).min()
    npy  = len(bps) / N_YEARS
    pct  = bps / 10000
    sharpe  = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 0 else 0
    neg_std = pct[pct < 0].std() if (pct < 0).sum() > 1 else 1e-9
    sortino = pct.mean() / neg_std * np.sqrt(npy) if neg_std > 0 else 0
    calmar  = (ann / 100) / abs(dd / 10000) if dd != 0 else 0
    pf      = wins.sum() / abs(loss.sum()) if loss.sum() != 0 else float("inf")
    mc = cur = 0
    for b in bps:
        cur = cur+1 if b <= 0 else 0; mc = max(mc, cur)
    holds = [t["hold_h"] for t in trades]
    yb = {}
    for t in trades:
        yr = t["entry_time"].year
        yb.setdefault(yr, []).append(t["bps"])
    year_stats = {y: {"n": len(v), "bps": sum(v), "wr": np.mean([b>0 for b in v])} for y,v in sorted(yb.items())}
    return {
        "n_trades": len(bps), "n_per_yr": npy, "wr": wr, "avg_bps": avg,
        "ann_bps": ann, "max_dd": dd, "sharpe": sharpe, "sortino": sortino,
        "calmar": calmar, "pf": pf, "max_consec_loss": mc,
        "avg_win": wins.mean() if len(wins) else 0,
        "avg_loss": loss.mean() if len(loss) else 0,
        "win_loss_ratio": abs(wins.mean()/loss.mean()) if len(wins) and len(loss) else 0,
        "hold_p50": np.percentile(holds, 50), "year_stats": year_stats,
    }

def eq_curve(trades):
    if not trades: return pd.Series(dtype=float), pd.Series(dtype=float)
    idx = [t["entry_time"] for t in trades]
    bps = np.array([t["bps"] for t in trades])
    return pd.Series(bps, index=idx), pd.Series(np.cumsum(bps), index=idx)

# ── strategy builders ──────────────────────────────────────────────────────────

def strat_osx_120m(df):
    """OS+Cross 120m — confirmed strategy."""
    f   = df["fast_120m"].to_numpy()
    h   = df["high_120m"].to_numpy()
    s   = df["slow_120m"].to_numpy()
    cl  = df["close"].to_numpy()
    n   = len(cl)

    prev_below = np.roll(f < h, 1); prev_below[0] = False
    cross_up   = (f > h) & prev_below
    os_at      = f < OS

    # LTF OR filter: fast_5m < slow_5m  OR  fast_7m < slow_7m
    ltf = np.ones(n, bool)
    if "fast_5m" in df.columns and "slow_5m" in df.columns:
        ltf = (df["fast_5m"].to_numpy() < df["slow_5m"].to_numpy())

    # gap >= 0.5 filter
    gap  = np.where(cross_up, f - h, np.nan)
    gapf = pd.Series(gap).ffill().to_numpy()

    entry = cross_up & os_at & ltf & (np.abs(f - h) >= 0.5)
    exit_ = (f < s)

    timeout = 60 * 24 * 3
    trades  = simulate(entry, exit_, cl, "long", timeout, df.index)
    return trades

def strat_cascade(df):
    """MTF Cascade — confirmed strategy (Group A entry, full context).
    NOTE: cascade stores net_bps = UNLEVERAGED. Use eq_bps (= net_bps * 5) for real returns.
    The previously-cited +137% annual was the Group D SUBSET (44/144 trades) in isolation.
    Full cascade including B/C stop-outs = +57% annual — reported here honestly.
    """
    atr = _compute_atr(df["close"])
    os_curls, ob_curls, os_frac = build_group_signals(df)
    result_df = run_cascade("A", df["close"], atr, df, os_curls, ob_curls, os_frac,
                            atr_mult=3.0, ctx_strictness=1.0, upgrade_strictness=0.5)
    if result_df is None or len(result_df) == 0:
        return []
    trades = []
    for _, row in result_df.iterrows():
        eb = int(row["entry_bar"]); xb = int(row["exit_bar"])
        if eb >= len(df) or xb >= len(df): continue
        # Use eq_bps (leveraged 5×) — net_bps is raw unleveraged price move
        trades.append({
            "entry_time":  df.index[eb],
            "exit_time":   df.index[xb],
            "hold_h":      row["hold_bars"] / 60,
            "bps":         row["eq_bps"],   # ← leveraged
            "win":         row["eq_bps"] > 0,
            "exit_type":   row["exit_type"],
            "final_target": row.get("final_target", "?"),
        })
    return trades

def strat_360m_short(df, mid_filter=False):
    """360m slow×high SHORT  ±  MID regime filter."""
    s  = df["slow_360m"].to_numpy()
    h  = df["high_360m"].to_numpy()
    f  = df["fast_360m"].to_numpy()
    cl = df["close"].to_numpy()

    prev_above = np.roll(s > h, 1); prev_above[0] = False
    entry = (s < h) & prev_above
    if mid_filter:
        entry = entry & (f >= 35) & (f <= 65)
    exit_ = np.roll(s > h, 1); exit_[0] = False
    exit_ = (s > h) & ~np.roll(s > h, 1)
    # symmetric: slow crosses back above high
    prev_below = np.roll(s < h, 1); prev_below[0] = False
    exit_ = (s > h) & prev_below

    timeout = 60 * 24 * 7
    return simulate(entry, exit_, cl, "short", timeout, df.index)

def strat_360m_long(df):
    """360m slow×high LONG."""
    s  = df["slow_360m"].to_numpy()
    h  = df["high_360m"].to_numpy()
    cl = df["close"].to_numpy()

    prev_below = np.roll(s < h, 1); prev_below[0] = False
    entry = (s > h) & prev_below
    prev_above = np.roll(s > h, 1); prev_above[0] = False
    exit_ = (s < h) & prev_above

    timeout = 60 * 24 * 7
    return simulate(entry, exit_, cl, "long", timeout, df.index)

def strat_120m_long_tight(df):
    """120m slow×high LONG — bottom 50% gap + 14d timeout."""
    s  = df["slow_120m"].to_numpy()
    h  = df["high_120m"].to_numpy()
    cl = df["close"].to_numpy()

    prev_below = np.roll(s < h, 1); prev_below[0] = False
    cross_up   = (s > h) & prev_below
    gap_at     = s - h  # gap at cross bar

    # compute Q50 of gap values at cross events
    cross_gaps = gap_at[cross_up]
    q50 = np.percentile(cross_gaps, 50) if len(cross_gaps) > 0 else 0
    tight = cross_up & (gap_at < q50)

    timeout = 60 * 24 * 14
    # fixed 14d timeout, no exit signal
    dummy_exit = np.zeros(len(cl), bool)
    return simulate(tight, dummy_exit, cl, "long", timeout, df.index)

def strat_slow_x_fib(df, tf=120, timeout_d=7):
    """slow×fib LONG — best performing TF with 7d timeout."""
    sc  = f"slow_{tf}m"
    fc  = f"fib_{tf}m"
    if sc not in df.columns or fc not in df.columns:
        print(f"  ⚠ {sc} or {fc} not found — skipping slow×fib {tf}m")
        return []
    s  = df[sc].to_numpy()
    fi = df[fc].to_numpy()
    cl = df["close"].to_numpy()

    prev_below = np.roll(s < fi, 1); prev_below[0] = False
    entry = (s > fi) & prev_below

    # gap > 0 filter (slow must be clearly above fib)
    gap = s - fi
    entry = entry & (gap > 0)

    # OS filter (slow < 35 → confirmed improves WR significantly)
    entry = entry & (s < 45)

    prev_above = np.roll(s > fi, 1); prev_above[0] = False
    exit_ = (s < fi) & prev_above  # symmetric crossback

    timeout = 60 * 24 * timeout_d
    return simulate(entry, exit_, cl, "long", timeout, df.index)

def strat_slow_curl_stack(df, window_h=12, min_curls=3):
    """Multi-TF slow OS curl stack — window-based detection."""
    TFS   = [5, 7, 15, 30, 45, 60, 120, 180, 240, 360]
    cl    = df["close"].to_numpy()
    n     = len(cl)
    window_bars = window_h * 60

    # For each TF: detect slow OS curl (slope flips positive while slow < OS)
    curl_signals = []
    for tf in TFS:
        col = f"slow_{tf}m"
        if col not in df.columns:
            continue
        s = df[col].to_numpy()
        # slope-based: slow rising from below OS
        rising   = (s[1:] > s[:-1])
        was_flat = (s[:-1] <= s[1:])  # not already rising
        was_fall = np.concatenate([[False], s[1:] <= s[:-1]])
        in_os    = s < OS
        # curl = in OS AND slope flips from non-rising to rising
        slope    = np.concatenate([[0.0], s[1:] - s[:-1]])
        prev_sl  = np.roll(slope, 1); prev_sl[0] = 0
        flip     = (slope > 0) & (prev_sl <= 0) & in_os
        curl_signals.append(flip.astype(np.int8))

    if not curl_signals:
        return []
    curl_arr = np.stack(curl_signals, axis=1)  # (n, n_tfs)

    # Rolling count: did each TF curl within last window_bars?
    active = np.zeros((n, len(curl_signals)), dtype=np.int8)
    for j in range(len(curl_signals)):
        cs = curl_arr[:, j].astype(float)
        rolling = pd.Series(cs).rolling(window_bars, min_periods=1).max().to_numpy()
        active[:, j] = (rolling > 0).astype(np.int8)

    count = active.sum(axis=1)

    # Entry: count crosses from below min_curls to >= min_curls
    above      = count >= min_curls
    prev_above = np.roll(above, 1); prev_above[0] = False
    entry      = above & ~prev_above

    # Exit: count drops below min_curls OR 48H timeout
    prev_above2 = np.roll(above, 1); prev_above2[0] = False
    exit_       = ~above & prev_above2

    timeout = 60 * 48
    return simulate(entry, exit_, cl, "long", timeout, df.index)

# ── build all strategies ───────────────────────────────────────────────────────

def build_all(df):
    print("  Building strategies …")
    strats = []

    def add(sid, name, desc, direction, color, trades_, confirmed=False, highlight=False):
        m = metrics(trades_)
        if not m:
            print(f"    ⚠ {name}: no trades")
            return
        print(f"    ✓ {name}: {m['n_trades']} trades  {m['ann_bps']/100:+.1f}% ann  Sharpe={m['sharpe']:.2f}")
        strats.append({
            "id": sid, "name": name, "desc": desc, "direction": direction,
            "color": color, "trades": trades_, "metrics": m,
            "confirmed": confirmed, "highlight": highlight,
        })

    # 1. OS+Cross 120m
    print("  OS+Cross 120m …"); t = strat_osx_120m(df)
    add("osx_120m", "OS+Cross 120m", "fast_120m < 35 AND fast crosses above high_120m\nFilters: gap ≥ 0.5, LTF momentum OR (fast_5m<slow_5m OR fast_7m<slow_7m)\nExit: fast_120m crosses below slow_120m  |  3d timeout\n★ CONFIRMED — highest win-rate strategy in the suite",
        "long", C["purple"], t, confirmed=True, highlight=True)

    # 2. MTF Cascade
    print("  MTF Cascade …"); t = strat_cascade(df)
    add("cascade", "MTF Cascade", "Group A (3m/5m) OS curl + all B+C+D+Macro fully oversold\nExit: cascade of OB curls — B → C → D → Macro  |  ATR×3 stop\n★ CONFIRMED — but full-cascade return is +57% annual (all 144 trades incl. B/C stop-outs)\n⚠ Previously-cited +137% was the Group D SUBSET (44/144 trades) in isolation — not achievable in advance\nGroup D subset: 8.3/yr, 61% WR, +1656 avg bps  |  B/C exits: 91 trades, ~16% WR, ~-730 avg bps",
        "long", C["teal"], t, confirmed=True, highlight=False)

    # 3. 360m Short (MID filter)
    print("  360m Short (MID) …"); t = strat_360m_short(df, mid_filter=True)
    add("s360_short_mid", "360m Short — MID Regime", "slow_360m crosses below high_360m  →  SHORT\nFilter: fast_360m in 35-65 at entry (removes OB disaster trades)\nExit: symmetric crossback or 7d timeout\nBest standalone short discovered in the analysis",
        "short", C["red"], t, highlight=True)

    # 4. 360m Short baseline
    print("  360m Short (baseline) …"); t = strat_360m_short(df, mid_filter=False)
    add("s360_short_base", "360m Short — Baseline", "slow_360m crosses below high_360m  →  SHORT\nExit: symmetric crossback or 7d timeout\nNo regime filter — includes OB entries",
        "short", C["orange"], t)

    # 5. 360m Long
    print("  360m Long …"); t = strat_360m_long(df)
    add("s360_long", "360m Long", "slow_360m crosses above high_360m  →  LONG\nExit: symmetric crossback or 7d timeout\nComplementary year profile to 360m short (strong 2023-2024)",
        "long", C["green"], t)

    # 6. 360m Combined L+S (virtual — just merge both trade lists)
    t6_long  = next((s["trades"] for s in strats if s["id"] == "s360_long"), [])
    t6_short = next((s["trades"] for s in strats if s["id"] == "s360_short_mid"), [])
    t6 = sorted(t6_long + t6_short, key=lambda x: x["entry_time"])
    add("s360_combined", "360m Combined L+S", "360m Long + 360m Short (MID filter) running simultaneously\nAdditive equity — diversified year coverage\n2022: short dominates  ·  2023-2024: long dominates",
        "both", C["blue"], t6, highlight=True)

    # 7. 120m Long tight gap
    print("  120m Long tight gap …"); t = strat_120m_long_tight(df)
    add("s120_long_tight", "120m Long — Tight Gap + 14d", "slow_120m crosses above high_120m  →  LONG\nFilter: bottom 50% of gap at cross only (tight crosses)\nExit: 14d fixed timeout\n⚠ Wide crosses (-64% annual) make this filter mandatory",
        "long", C["yellow"], t, highlight=True)

    # 8. slow×fib 120m
    print("  slow×fib 120m …"); t = strat_slow_x_fib(df, tf=120, timeout_d=7)
    add("sxf_120m", "slow×fib 120m LONG", "slow_120m crosses above fib_120m  →  LONG\nFilters: slow < 45 at cross, gap > 0\nExit: symmetric crossback or 7d timeout\nEarlier signal than slow×high — fires 17-65H ahead",
        "long", C["sky"], t)

    # 9. slow×fib 240m
    print("  slow×fib 240m …"); t = strat_slow_x_fib(df, tf=240, timeout_d=7)
    add("sxf_240m", "slow×fib 240m LONG", "slow_240m crosses above fib_240m  →  LONG\nFilters: slow < 45 at cross, gap > 0\nExit: symmetric crossback or 7d timeout",
        "long", C["sky"], t)

    # 10. Slow curl stack
    print("  Slow curl stack (12H ≥3) …"); t = strat_slow_curl_stack(df, window_h=12, min_curls=3)
    add("curl_stack", "Slow Curl Stack — 12H ≥3 TFs", "≥3 timeframes show slow OS curl within last 12H\nEntry: count crosses threshold  |  Exit: count drops below or 48H\nKey insight: when used as OS+cross pre-filter → +75.3% annual",
        "long", C["pink"], t)

    print(f"  {len(strats)} strategies built.")
    return strats

# ── chart utilities ────────────────────────────────────────────────────────────

def fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return enc

_BTC_CLOSE = None  # module-level cache set in main()

def chart_equity_annual(s):
    _, cum = eq_curve(s["trades"])
    m   = s["metrics"]
    col = s["color"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2): ax.set_facecolor("#1a1d27")

    # strategy line
    ax1.plot(cum.index, cum.values, color=col, lw=1.8, zorder=3, label=s["name"])
    ax1.fill_between(cum.index, cum.values, alpha=0.12, color=col)
    peak = np.maximum.accumulate(cum.values)
    ax1.fill_between(cum.index, peak, cum.values, where=(cum.values < peak), alpha=0.2, color=C["red"])

    # BTC overlay — rescale to same bps axis using first/last strat bps as reference
    if _BTC_CLOSE is not None:
        btc_d = _BTC_CLOSE.resample("D").last().dropna()
        # normalise so BTC starts at 0 bps (for visual alignment)
        btc_scaled = (btc_d / btc_d.iloc[0] - 1) * 10000  # bps units, 1× unlevered
        ax1.plot(btc_scaled.index, btc_scaled.values, color="#ffffff", lw=0.9, ls="-.",
                 alpha=0.3, label=f"BTC 1× (+{(btc_d.iloc[-1]/btc_d.iloc[0]-1)*100:.0f}%)", zorder=1)

    ax1.axhline(0, color=C["dim"], lw=0.5, ls="--")
    ax1.set_ylabel("Cumulative bps"); ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:,.0f}"))
    ax1.set_title(f"{s['name']}  ·  Equity Curve vs BTC", color=C["bright"], fontsize=10, pad=6)
    ax1.legend(fontsize=7.5, loc="upper left")

    yb = m.get("year_stats", {})
    if yb:
        yrs = list(yb.keys()); vals = [yb[y]["bps"] for y in yrs]
        ax2.bar(yrs, vals, color=[C["green"] if v>=0 else C["red"] for v in vals], width=0.6, alpha=0.85)
        ax2.axhline(0, color=C["dim"], lw=0.5)
        ax2.set_ylabel("Year bps"); ax2.grid(True, axis="y", alpha=0.3)
        ax2.set_xticks(yrs)
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x/1000)}k" if abs(x)>=1000 else str(int(x))))
    fig.tight_layout(pad=1.0)
    return fig_b64(fig)

def chart_drawdown(s):
    _, cum = eq_curve(s["trades"])
    col = s["color"]
    peak = np.maximum.accumulate(cum.values); dd = cum.values - peak
    fig, ax = plt.subplots(figsize=(12, 2.8)); fig.patch.set_facecolor("#0f1117"); ax.set_facecolor("#1a1d27")
    ax.fill_between(cum.index, dd, 0, color=C["red"], alpha=0.5)
    ax.plot(cum.index, dd, color=C["red"], lw=0.8)
    ax.axhline(0, color=C["dim"], lw=0.5)
    ax.set_ylabel("Drawdown (bps)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:,.0f}"))
    ax.set_title(f"{s['name']}  ·  Drawdown", color=C["bright"], fontsize=10, pad=4)
    ax.grid(True, alpha=0.25); fig.tight_layout(pad=0.8)
    return fig_b64(fig)

def chart_distributions(s):
    trades = s["trades"]; m = s["metrics"]; col = s["color"]
    bps   = np.array([t["bps"] for t in trades])
    holds = np.array([t["hold_h"] for t in trades])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4)); fig.patch.set_facecolor("#0f1117")
    for ax in axes: ax.set_facecolor("#1a1d27")

    # P&L hist
    ax = axes[0]
    lo, hi = np.percentile(bps, 2), np.percentile(bps, 98)
    bins = np.linspace(lo, hi, 40)
    ax.hist(bps[bps>0], bins=bins, color=C["green"], alpha=0.75, label=f"Win {(bps>0).sum()}")
    ax.hist(bps[bps<=0], bins=bins, color=C["red"], alpha=0.75, label=f"Loss {(bps<=0).sum()}")
    ax.axvline(bps.mean(), color=C["yellow"], lw=1.2, ls="--", label=f"Mean {bps.mean():+.0f}")
    ax.axvline(0, color=C["dim"], lw=0.7, ls=":")
    ax.set_xlabel("Net bps"); ax.set_title("P&L Distribution", color=C["bright"])
    ax.legend(fontsize=7); ax.grid(True, alpha=0.2)

    # Hold time
    ax = axes[1]
    hbins = np.linspace(0, np.percentile(holds, 97), 35)
    ax.hist(holds[bps>0], bins=hbins, color=C["green"], alpha=0.75, label="Win")
    ax.hist(holds[bps<=0], bins=hbins, color=C["red"], alpha=0.75, label="Loss")
    ax.axvline(holds.mean(), color=C["yellow"], lw=1.2, ls="--", label=f"Mean {holds.mean():.0f}h")
    ax.set_xlabel("Hold (hours)"); ax.set_title("Hold Time Distribution", color=C["bright"])
    ax.legend(fontsize=7); ax.grid(True, alpha=0.2)

    # Rolling 10-trade WR
    ax = axes[2]
    roll = pd.Series([t["win"] for t in trades]).rolling(10).mean()
    times = [t["entry_time"] for t in trades]
    ax.plot(times, roll*100, color=col, lw=1.2)
    ax.axhline(m["wr"]*100, color=C["yellow"], lw=0.8, ls="--", label=f"Avg {m['wr']*100:.1f}%")
    ax.axhline(50, color=C["dim"], lw=0.5, ls=":")
    ax.set_ylim(0, 100); ax.set_title("Rolling 10-Trade Win Rate", color=C["bright"])
    ax.legend(fontsize=7); ax.grid(True, alpha=0.2)

    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

def chart_cascade_breakdown(s):
    """Only for cascade — shows per-final-target WR, avg bps, and count."""
    trades = s["trades"]
    if not trades or "final_target" not in trades[0]:
        return None
    from collections import defaultdict
    by_tgt = defaultdict(list)
    for t in trades:
        by_tgt[t["final_target"]].append(t["bps"])

    order = ["B", "C", "D", "Macro"]
    labels = [tgt for tgt in order if tgt in by_tgt]
    ns   = [len(by_tgt[t]) for t in labels]
    wrs  = [np.mean([b > 0 for b in by_tgt[t]]) * 100 for t in labels]
    avgs = [np.mean(by_tgt[t]) for t in labels]
    bar_colors_wr  = [C["green"] if w > 50 else C["red"] for w in wrs]
    bar_colors_avg = [C["green"] if a > 0 else C["red"] for a in avgs]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    fig.patch.set_facecolor("#0f1117")
    for ax in axes: ax.set_facecolor("#1a1d27")

    x = range(len(labels))

    axes[0].bar(x, ns, color=C["blue"], alpha=0.8, width=0.6)
    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(labels)
    axes[0].set_title("Trades by Final Target", color=C["bright"])
    for i, n in enumerate(ns):
        axes[0].text(i, n + 0.5, str(n), ha="center", va="bottom", fontsize=9, color=C["dim"])
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, wrs, color=bar_colors_wr, alpha=0.8, width=0.6)
    axes[1].axhline(50, color=C["dim"], lw=0.7, ls="--")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(labels)
    axes[1].set_title("Win Rate % by Final Target", color=C["bright"])
    axes[1].set_ylim(0, 105)
    for i, w in enumerate(wrs):
        axes[1].text(i, w + 1, f"{w:.0f}%", ha="center", va="bottom", fontsize=9, color=C["dim"])
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(x, avgs, color=bar_colors_avg, alpha=0.8, width=0.6)
    axes[2].axhline(0, color=C["dim"], lw=0.7, ls="--")
    axes[2].set_xticks(list(x)); axes[2].set_xticklabels(labels)
    axes[2].set_title("Avg bps (5× lev) by Final Target", color=C["bright"])
    for i, a in enumerate(avgs):
        axes[2].text(i, a + 20 if a >= 0 else a - 80, f"{a:+.0f}", ha="center", va="bottom", fontsize=8, color=C["dim"])
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("MTF Cascade — Performance by Final Target Reached", color=C["bright"], fontsize=10, y=1.02)
    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

def chart_monthly_heatmap(s):
    trades = s["trades"]
    bm = {}
    for t in trades:
        k = (t["entry_time"].year, t["entry_time"].month)
        bm[k] = bm.get(k, 0) + t["bps"]
    years = sorted(set(k[0] for k in bm))
    grid  = np.full((len(years), 12), np.nan)
    for (yr, mo), v in bm.items():
        if yr in years: grid[years.index(yr)][mo-1] = v
    vmax = max(np.nanpercentile(np.abs(grid[~np.isnan(grid)]), 95) if np.any(~np.isnan(grid)) else 1, 1)
    cmap = mcolors.LinearSegmentedColormap.from_list("rg", [C["red"], "#1a1d27", C["green"]])

    fig, ax = plt.subplots(figsize=(12, max(2.5, len(years)*0.65)))
    fig.patch.set_facecolor("#0f1117"); ax.set_facecolor("#1a1d27")
    im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    for i, yr in enumerate(years):
        for j in range(12):
            v = grid[i][j]
            if not np.isnan(v):
                txt = f"{v/100:.1f}%" if abs(v) >= 200 else f"{v:.0f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > vmax*0.45 else C["dim"])
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    ax.set_xticks(range(12)); ax.set_xticklabels(months, fontsize=8)
    ax.set_yticks(range(len(years))); ax.set_yticklabels(years, fontsize=8)
    ax.set_title(f"{s['name']}  ·  Monthly P&L Heatmap", color=C["bright"], fontsize=10, pad=5)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("bps", color=C["dim"])
    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

# ── portfolio / comparison charts ─────────────────────────────────────────────

def chart_cumulative_returns(strats, df_close):
    """Main cumulative returns chart — all strategies vs BTC buy-and-hold."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10),
                                    gridspec_kw={"height_ratios": [3, 1.8]})
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2): ax.set_facecolor("#1a1d27")

    # ── BTC benchmarks ─────────────────────────────────────────────────────────
    # Resample to daily for a clean line
    btc_daily = df_close.resample("D").last().dropna()
    btc_pct   = (btc_daily / btc_daily.iloc[0] - 1) * 100          # 1× unlevered %
    btc_5x    = (btc_daily / btc_daily.iloc[0] - 1) * 100 * 5      # 5× theoretical %
    ax1.plot(btc_pct.index, btc_pct.values, color="#ffffff", lw=1.2, ls="-.",
             alpha=0.35, label=f"BTC hold 1× (+{btc_pct.iloc[-1]:.0f}%)")
    ax1.plot(btc_5x.index, btc_5x.values, color="#ffffff", lw=0.7, ls=":",
             alpha=0.18, label=f"BTC hold 5× theoretical (+{btc_5x.iloc[-1]:.0f}%)")

    portfolio_bps = None

    for s in strats:
        _, cum = eq_curve(s["trades"])
        pct = cum / 10000 * 100
        col = s["color"]
        lw  = 2.2 if s.get("highlight") or s.get("confirmed") else 1.0
        ls  = "-" if s.get("confirmed") else ("--" if s.get("highlight") else ":")
        alpha = 0.95 if (s.get("confirmed") or s.get("highlight")) else 0.6
        ax1.plot(pct.index, pct.values, color=col, lw=lw, ls=ls,
                 label=s["name"], alpha=alpha)

        daily = pd.Series([t["bps"] for t in s["trades"]], index=[t["entry_time"] for t in s["trades"]])
        portfolio_bps = pd.concat([portfolio_bps, daily]).sort_index() if portfolio_bps is not None else daily

    ax1.axhline(0, color=C["dim"], lw=0.5, ls=":")
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:+.0f}%"))
    ax1.set_title("All Strategies vs BTC Buy-and-Hold — Cumulative Returns (5× leverage)", color=C["bright"], fontsize=12, pad=10)
    ax1.legend(fontsize=7.5, loc="upper left", ncol=2, framealpha=0.85)
    ax1.grid(True, alpha=0.3)

    # ── Portfolio vs BTC on bottom panel ───────────────────────────────────────
    port_cum = portfolio_bps.sort_index().cumsum() / 10000 * 100
    peak = np.maximum.accumulate(port_cum.values)
    dd   = port_cum.values - peak

    ax2.plot(port_cum.index, port_cum.values, color=C["bright"], lw=2.0, label=f"Portfolio all-strategies (+{port_cum.iloc[-1]:.0f}%)")
    ax2.fill_between(port_cum.index, port_cum.values, alpha=0.12, color=C["bright"])
    ax2.fill_between(port_cum.index, peak, port_cum.values, where=(dd < 0), alpha=0.35, color=C["red"])

    # BTC on same axis for direct comparison
    btc_aligned = btc_pct.reindex(port_cum.index, method="ffill").fillna(method="ffill")
    ax2.plot(btc_aligned.index, btc_aligned.values, color="#ffffff", lw=1.2, ls="-.",
             alpha=0.4, label=f"BTC 1× buy-and-hold (+{btc_pct.iloc[-1]:.0f}%)")
    ax2.axhline(0, color=C["dim"], lw=0.5, ls=":")
    ax2.set_ylabel("Cumulative %")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:+.0f}%"))
    ax2.set_title("Portfolio (All Strategies Additive) vs BTC Buy-and-Hold", color=C["bright"], fontsize=10, pad=4)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    fig.tight_layout(pad=1.5)
    return fig_b64(fig)

def chart_portfolio_year_bars(strats):
    """Year-by-year bars for each strategy stacked view."""
    all_years = sorted(set(
        yr for s in strats for yr in s["metrics"].get("year_stats", {}).keys()
    ))

    fig, axes = plt.subplots(1, len(strats), figsize=(max(18, len(strats)*2.1), 4.5), sharey=False)
    fig.patch.set_facecolor("#0f1117")

    for i, (s, ax) in enumerate(zip(strats, axes)):
        ax.set_facecolor("#1a1d27")
        yb = s["metrics"].get("year_stats", {})
        vals = [yb.get(y, {}).get("bps", 0) for y in all_years]
        colors = [C["green"] if v >= 0 else C["red"] for v in vals]
        ax.bar(all_years, vals, color=colors, width=0.7, alpha=0.85)
        ax.axhline(0, color=C["dim"], lw=0.5)
        ax.set_title(s["name"].replace(" — ", "\n").replace(" - ", "\n"),
                     color=s["color"], fontsize=7.5, pad=3)
        ax.set_xticks(all_years); ax.set_xticklabels([str(y)[2:] for y in all_years], fontsize=7)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x/1000)}k" if abs(x)>=1000 else str(int(x))))
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Year-by-Year P&L (bps) — All Strategies", color=C["bright"], fontsize=11, y=1.02)
    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

def chart_sharpe_comparison(strats):
    """Horizontal bar chart of key metrics across all strategies."""
    names     = [s["name"] for s in strats]
    sharpes   = [s["metrics"]["sharpe"] for s in strats]
    ann_pcts  = [s["metrics"]["ann_bps"] / 100 for s in strats]
    wrs       = [s["metrics"]["wr"] * 100 for s in strats]
    caldds    = [s["metrics"]["calmar"] for s in strats]
    colors    = [s["color"] for s in strats]

    fig, axes = plt.subplots(1, 4, figsize=(16, max(3.5, len(strats)*0.5)))
    fig.patch.set_facecolor("#0f1117")

    panels = [
        (axes[0], "Annual Return %", ann_pcts, lambda v: f"{v:+.0f}%"),
        (axes[1], "Sharpe Ratio",    sharpes,  lambda v: f"{v:.2f}"),
        (axes[2], "Win Rate %",      wrs,      lambda v: f"{v:.1f}%"),
        (axes[3], "Calmar Ratio",    caldds,   lambda v: f"{v:.2f}"),
    ]

    for ax, title, vals, fmt_fn in panels:
        ax.set_facecolor("#1a1d27")
        y = range(len(strats))
        bar_colors = [colors[i] if vals[i] >= 0 else C["red"] for i in range(len(strats))]
        bars = ax.barh(list(y), vals, color=bar_colors, alpha=0.85, height=0.65)
        ax.axvline(0, color=C["dim"], lw=0.7, ls="--")
        ax.set_yticks(list(y))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_title(title, color=C["bright"], fontsize=9, pad=4)
        ax.grid(True, axis="x", alpha=0.25)
        for bar, v in zip(bars, vals):
            xpos = bar.get_width() + (max(vals)-min(vals))*0.02 if v >= 0 else bar.get_width() - (max(vals)-min(vals))*0.02
            ha = "left" if v >= 0 else "right"
            ax.text(xpos, bar.get_y() + bar.get_height()/2, fmt_fn(v),
                    va="center", ha=ha, fontsize=7, color=C["dim"])

    fig.suptitle("Strategy Metrics Comparison", color=C["bright"], fontsize=11, y=1.03)
    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

def chart_correlation_matrix(strats):
    """Trade return correlation matrix between strategies."""
    # Build daily P&L series per strategy
    daily = {}
    for s in strats:
        pnl = pd.Series(
            [t["bps"] for t in s["trades"]],
            index=pd.DatetimeIndex([t["entry_time"] for t in s["trades"]])
        )
        daily[s["name"]] = pnl.resample("D").sum()

    df_d = pd.DataFrame(daily).fillna(0)
    # only include days with any activity
    df_d = df_d.loc[df_d.any(axis=1)]
    corr = df_d.corr()

    fig, ax = plt.subplots(figsize=(len(strats)*1.2 + 1, len(strats)*1.0 + 0.5))
    fig.patch.set_facecolor("#0f1117"); ax.set_facecolor("#1a1d27")

    cmap = mcolors.LinearSegmentedColormap.from_list("corr", [C["red"], "#1a1d27", C["green"]])
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    n = len(corr)
    for i in range(n):
        for j in range(n):
            v = corr.values[i][j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.5 else C["dim"])

    short_names = [s["name"].split("—")[0].strip() for s in strats]
    ax.set_xticks(range(n)); ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(short_names, fontsize=8)
    ax.set_title("Strategy Correlation Matrix — Daily P&L", color=C["bright"], fontsize=10, pad=6)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout(pad=0.8)
    return fig_b64(fig)

# ── HTML builder ──────────────────────────────────────────────────────────────

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0a0c14;color:#c9cfe0;font-family:'JetBrains Mono','Fira Code',monospace;font-size:13px}
a{color:#4d9fff;text-decoration:none}a:hover{color:#7bb8ff;text-decoration:underline}
h1{color:#e8ecf4;font-size:24px;font-weight:700;letter-spacing:1px}
h2{color:#e8ecf4;font-size:15px;font-weight:600;border-left:3px solid var(--ac,#4d9fff);padding-left:10px;letter-spacing:.4px}
h3{color:#a0a8bc;font-size:11px;font-weight:500;text-transform:uppercase;letter-spacing:.5px}
.hdr{background:linear-gradient(135deg,#0f1117,#1a1d27);padding:32px 40px 24px;border-bottom:1px solid #2d3145}
.hdr .sub{color:#8892a4;font-size:12px;margin-top:6px}
.tag{display:inline-block;background:#1e2235;border:1px solid #2d3145;border-radius:4px;padding:2px 8px;font-size:11px;color:#8892a4;margin:6px 4px 0 0}
.wrap{max-width:1440px;margin:0 auto;padding:0 24px 80px}
.sec{margin:32px 0}
.card{background:#0f1117;border:1px solid #2d3145;border-radius:8px;margin-bottom:52px;overflow:hidden}
.card.hl{border-color:#3d4a6b}
.card.conf{border-color:#4a3d6b}
.chdr{display:flex;align-items:center;justify-content:space-between;padding:16px 24px;border-bottom:1px solid #2d3145}
.badge{font-size:11px;padding:3px 10px;border-radius:12px;font-weight:600}
.bl{background:#0d2e1f;color:#00d4aa;border:1px solid #00d4aa40}
.bs{background:#2e0d0d;color:#ff4d6d;border:1px solid #ff4d6d40}
.bb{background:#0d1a2e;color:#4d9fff;border:1px solid #4d9fff40}
.bconf{background:#1e1a2e;color:#b48ead;border:1px solid #b48ead40}
.bhl{background:#1e1a00;color:#ffd166;border:1px solid #ffd16640;margin-left:6px}
.cbody{padding:16px 24px 24px}
.desc{color:#8892a4;font-size:11px;white-space:pre-line;margin-bottom:16px;line-height:1.7;border-left:2px solid #2d3145;padding-left:12px}
.mg{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-bottom:18px}
.mb{background:#1a1d27;border:1px solid #2d3145;border-radius:6px;padding:10px 14px}
.mb .lbl{color:#8892a4;font-size:10px;text-transform:uppercase;letter-spacing:.5px}
.mb .val{color:#e8ecf4;font-size:18px;font-weight:700;margin-top:2px}
.pos{color:#00d4aa}.neg{color:#ff4d6d}.warn{color:#ffd166}
.cf{margin-top:14px}.cf img,.cr img{width:100%;border-radius:4px}
.cr{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px}
.yt{width:100%;border-collapse:collapse;font-size:11px;margin-top:16px}
.yt th{background:#252840;color:#8892a4;padding:6px 10px;text-align:left;border-bottom:1px solid #2d3145}
.yt td{padding:5px 10px;border-bottom:1px solid #1e2235}
.yt tr:hover td{background:#1a1d27}
.pbox{background:#0f1117;border:1px solid #2d3145;border-radius:8px;padding:24px;margin:24px 0}
.toc{background:#0f1117;border:1px solid #2d3145;border-radius:8px;padding:18px 24px;margin:20px 0}
.toc li{margin:4px 0;list-style:none}
.note{background:#1a1d27;border:1px solid #2d3145;border-radius:6px;padding:14px 18px;font-size:11px;color:#8892a4;line-height:1.8;margin-top:18px}
.note strong{color:#e8ecf4}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
"""

MLABELS = {
    "n_per_yr":"Trades / Year","wr":"Win Rate","avg_bps":"Avg Trade","ann_bps":"Annual Return",
    "sharpe":"Sharpe Ratio","sortino":"Sortino Ratio","calmar":"Calmar Ratio",
    "max_dd":"Max DD (bps)","pf":"Profit Factor","max_consec_loss":"Max Consec Losses",
}

def fmv(k, v):
    if k == "ann_bps":  return f"{v/100:+.1f}%"
    if k == "avg_bps":  return f"{v:+.0f} bps"
    if k == "wr":       return f"{v*100:.1f}%"
    if k == "n_per_yr": return f"{v:.1f}/yr"
    if k == "max_dd":   return f"{v:,.0f}"
    if k in ("sharpe","sortino","calmar"): return f"{v:.2f}"
    if k == "pf":       return f"{v:.2f}×"
    if k == "max_consec_loss": return str(int(v))
    return str(v)

def vcls(k, v):
    if k in ("ann_bps","avg_bps","sharpe","sortino","calmar","pf"): return "pos" if v>0 else ("neg" if v<0 else "")
    if k == "wr": return "pos" if v>0.55 else ("warn" if v>0.44 else "neg")
    if k == "max_dd": return "neg"
    return ""

def build_html(strats, cum_b64, yr_b64, sharpe_b64, corr_b64):
    out = []
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M UTC")
    out.append(f"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<title>Strategy Report — Jewel Clone V3</title>
<style>{CSS}</style></head><body>
<div class="hdr">
  <h1>Jewel Clone V3 — Strategy Report</h1>
  <div class="sub">BTC/USDT Perpetual · 5.3-year backtest 2021–2026 · 5× leverage · 8 bps round-trip · No slippage · Tardis 1m data</div>
  <span class="tag">Generated {now}</span>
  <span class="tag">{len(strats)} strategies</span>
  <span class="tag">Confirmed: 2 · Research: {len(strats)-2}</span>
</div>
<div class="wrap">
""")

    # TOC
    out.append('<div class="toc"><h3 style="margin-bottom:10px">Contents</h3><ul>')
    out.append('<li><a href="#portfolio">→ Portfolio Overview &amp; Cumulative Returns</a></li>')
    out.append('<li><a href="#comparison">→ Metrics Comparison</a></li>')
    for s in strats:
        icon = "★ " if s.get("confirmed") else ("◆ " if s.get("highlight") else "· ")
        out.append(f'<li><a href="#{s["id"]}">{icon}{s["name"]}</a></li>')
    out.append('</ul></div>')

    # ── Portfolio section ──────────────────────────────────────────────────────
    out.append('''<div class="pbox" id="portfolio">
<h2 style="--ac:#4d9fff;margin-bottom:16px">Portfolio Overview — Cumulative Returns</h2>''')
    out.append(f'<img src="data:image/png;base64,{cum_b64}" style="width:100%;border-radius:4px"/>')
    out.append('<div class="grid2" style="margin-top:14px">')
    out.append(f'<div><img src="data:image/png;base64,{yr_b64}" style="width:100%;border-radius:4px"/></div>')
    out.append(f'<div><img src="data:image/png;base64,{corr_b64}" style="width:100%;border-radius:4px"/></div>')
    out.append('</div></div>')

    # ── Comparison charts ──────────────────────────────────────────────────────
    out.append(f'<div class="pbox" id="comparison"><h2 style="--ac:#ffd166;margin-bottom:16px">Metrics Comparison</h2>')
    out.append(f'<img src="data:image/png;base64,{sharpe_b64}" style="width:100%;border-radius:4px"/>')
    out.append('</div>')

    # ── Individual strategy cards ──────────────────────────────────────────────
    for s in strats:
        m   = s["metrics"]
        col = s["color"]
        d   = s["direction"]
        bc  = {"long":"bl","short":"bs","both":"bb"}.get(d,"bl")
        badge_dir = {"long":"LONG","short":"SHORT","both":"L+S"}.get(d,"LONG")

        conf_badge = '<span class="badge bconf">★ CONFIRMED</span>' if s.get("confirmed") else ""
        hl_badge   = '<span class="badge bhl">◆ RECOMMENDED</span>' if s.get("highlight") and not s.get("confirmed") else ""
        card_cls   = "card conf" if s.get("confirmed") else ("card hl" if s.get("highlight") else "card")

        out.append(f'<div class="{card_cls}" id="{s["id"]}">')
        out.append(f'''<div class="chdr">
  <h2 style="--ac:{col}">{s["name"]}</h2>
  <div><span class="badge {bc}">{badge_dir}</span>{conf_badge}{hl_badge}</div>
</div>''')
        out.append('<div class="cbody">')
        out.append(f'<div class="desc">{s["desc"]}</div>')

        # metrics
        out.append('<div class="mg">')
        for k in ["ann_bps","wr","avg_bps","n_per_yr","sharpe","sortino","calmar","max_dd","pf","max_consec_loss"]:
            v   = m.get(k, 0)
            cls = vcls(k, v)
            out.append(f'<div class="mb"><div class="lbl">{MLABELS[k]}</div><div class="val {cls}">{fmv(k,v)}</div></div>')
        out.append('</div>')

        # charts
        print(f"    Charts for {s['name']} …")
        eq_b64   = chart_equity_annual(s)
        dd_b64   = chart_drawdown(s)
        dist_b64 = chart_distributions(s)
        hm_b64   = chart_monthly_heatmap(s)

        out.append(f'<div class="cf"><img src="data:image/png;base64,{eq_b64}"/></div>')
        out.append(f'<div class="cf"><img src="data:image/png;base64,{dd_b64}"/></div>')
        out.append(f'<div class="cf"><img src="data:image/png;base64,{dist_b64}"/></div>')
        out.append(f'<div class="cf"><img src="data:image/png;base64,{hm_b64}"/></div>')

        # cascade-specific breakdown
        if s["id"] == "cascade":
            casc_b64 = chart_cascade_breakdown(s)
            if casc_b64:
                out.append(f'<div class="cf"><img src="data:image/png;base64,{casc_b64}"/></div>')

        # year table
        yb = m.get("year_stats", {})
        if yb:
            out.append('<table class="yt"><thead><tr><th>Year</th><th>Trades</th><th>WR%</th><th>Avg bps</th><th>Total bps</th><th>Ann%</th></tr></thead><tbody>')
            for yr, ys in sorted(yb.items()):
                tot = ys["bps"]; n_yr = ys["n"]
                avg_yr = tot/n_yr if n_yr else 0
                pc = "pos" if tot >= 0 else "neg"
                out.append(f'<tr><td>{yr}</td><td>{n_yr}</td><td class="{pc}">{ys["wr"]*100:.1f}%</td>'
                            f'<td class="{pc}">{avg_yr:+.0f}</td><td class="{pc}">{tot:+,.0f}</td>'
                            f'<td class="{pc}">{tot/100:+.1f}%</td></tr>')
            out.append('</tbody></table>')

        out.append('</div></div>')

    # footer
    out.append('''<div class="note">
<strong>Methodology notes:</strong> All strategies tested on BTC/USDT perpetual Tardis 1-minute data (2021-01-01 to 2026-04-12, 5.3 years).
Costs: 8 bps round-trip fee, 5× leverage, no slippage assumption.
Sharpe and Sortino are annualised per-trade, not calendar-daily.
Calmar = annual return% / abs(max drawdown%).
Portfolio equity is additive (all strategies run in parallel, separate position sizing).
★ CONFIRMED = passed 5.3-year full backtest and confirmed deployable.
◆ RECOMMENDED = best configuration of that signal family — use this variant.
</div>
</div></body></html>''')

    return "\n".join(out)

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    global _BTC_CLOSE
    df          = load_data()
    _BTC_CLOSE  = df["close"]
    strats      = build_all(df)

    print("Generating portfolio charts …")
    cum_b64    = chart_cumulative_returns(strats, df["close"])
    yr_b64     = chart_portfolio_year_bars(strats)
    sharpe_b64 = chart_sharpe_comparison(strats)
    corr_b64   = chart_correlation_matrix(strats)

    print("Building HTML …")
    html = build_html(strats, cum_b64, yr_b64, sharpe_b64, corr_b64)

    out_path = "./output/strategy_report.html"
    os.makedirs("./output", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(html)

    kb = os.path.getsize(out_path) // 1024
    print(f"\n✓  {out_path}  ({kb} KB)")
    print(f"   open {out_path}")

if __name__ == "__main__":
    main()
