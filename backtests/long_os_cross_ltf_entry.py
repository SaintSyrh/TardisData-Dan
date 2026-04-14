"""
long_os_cross_ltf_entry.py — Lower-timeframe entry timing for OS+cross_high_120m signal

Problem: 76.9% stop rate on the original signal because entry is late —
by the time fast_120m crosses above high_120m the oscillator has already moved
and price has bounced; the ATR stop gets tagged on retracements.

Approach: Use fast_120m < 35 (OS episode) as CONTEXT ONLY.
Find earlier, better-timed entries on lower timeframes within that episode.

Tests:
  A — Original signal (baseline)
  B — 60m entry within 120m OS episode
  C — 30m entry within 120m OS episode
  D — 15m entry within 120m OS episode
  E — Depth entry: enter at max oscillator depth (fast_120m < 20, first upbar)
  F — Multi-TF: 60m + 30m both cross within 6H window inside 120m episode
  G — Best LTF + gap filter (gap > 2.0)
  H — Best LTF + depth filter (fast_120m < 20 at entry)
  I — Episode analysis: what % of 120m OS episodes resolve upward?

Each entry config keeps:
  - Same stop: ATR(14, Wilder, 15m OHLC) × 2.0 below entry
  - Same exit: slow_120m cross OR 3-day timeout
  - At most ONE trade per 120m OS episode (earliest trigger wins)
  - Fees: 8 bps, Leverage: 5x

BTC/USDT 2021-2026, 2.77M 1m bars
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────

ALL_TFS       = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS       = 8.0
LEVERAGE      = 5.0
N_YEARS       = 5.3
ATR_MULT      = 2.0
OS_LEVEL      = 35.0
OB_LEVEL      = 65.0
BARS_3D       = 4320   # 3-day timeout in 1m bars
BARS_6H       = 360    # 6-hour confluence window

OUT_DIR = "./output/long_os_ltf_entry"
os.makedirs(OUT_DIR, exist_ok=True)

plt.style.use("dark_background")

def ann(total_bps, n_trades):
    """Annualised return (compound) from total bps and trade count."""
    if n_trades == 0:
        return 0.0
    avg = total_bps / n_trades
    trades_yr = n_trades / N_YEARS
    return ((1 + avg / 10000.0) ** trades_yr - 1.0) * 100.0

def summarise(trades_list, label):
    if not trades_list:
        print(f"  {label}: 0 trades")
        return None
    df = pd.DataFrame(trades_list)
    df = df[df["net_bps"].notna()]
    n = len(df)
    wr = (df["net_bps"] > 0).mean() * 100
    avg = df["net_bps"].mean()
    total = df["net_bps"].sum()
    annual = ann(total, n)
    tyr = n / N_YEARS
    print(f"  {label:40s}  N={n:4d}  /yr={tyr:5.1f}  WR={wr:5.1f}%  avg={avg:+8.1f} bps  annual={annual:+7.1f}%")
    return df

# ─────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading trade data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators (all TFs — this takes a minute)...")
osc = compute_all(raw, ALL_TFS)
close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
n = len(close_arr)
print(f"  Total bars: {n:,}")

# ─────────────────────────────────────────────────────
# EXTRACT ALL NEEDED ARRAYS
# ─────────────────────────────────────────────────────

def get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

fast120 = get("fast_120m");  slow120 = get("slow_120m");  high120 = get("high_120m")
fast60  = get("fast_60m");   slow60  = get("slow_60m");   high60  = get("high_60m")
fast30  = get("fast_30m");   slow30  = get("slow_30m");   high30  = get("high_30m")
fast15  = get("fast_15m");   slow15  = get("slow_15m");   high15  = get("high_15m")
fast240 = get("fast_240m");  high240 = get("high_240m")
fast360 = get("fast_360m");  high360 = get("high_360m")
os_count   = get("osCount")
ema_lc     = get("emaLongCount")
ema200 = osc["close"].ewm(span=200, adjust=False).mean().to_numpy(dtype=float)

# Pre-compute crossover arrays
def cross_above(fast, high):
    """True at bar i where fast[i] > high[i] and fast[i-1] <= high[i-1]."""
    out = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not (np.isnan(fast[i]) or np.isnan(high[i]) or
                np.isnan(fast[i-1]) or np.isnan(high[i-1])):
            out[i] = (fast[i-1] <= high[i-1]) and (fast[i] > high[i])
    return out

print("Pre-computing crossovers...")
cross120 = cross_above(fast120, high120)  # original 120m cross
cross60  = cross_above(fast60,  high60)
cross30  = cross_above(fast30,  high30)
cross15  = cross_above(fast15,  high15)

# ─────────────────────────────────────────────────────
# EPISODE DETECTION
# ─────────────────────────────────────────────────────
# A "120m OS episode" is a continuous block of bars where fast_120m < 35.
# We assign each bar an episode ID (-1 = not in episode).

print("Detecting 120m OS episodes...")
episode_id = np.full(n, -1, dtype=int)
ep = 0
in_ep = False
for i in range(n):
    if np.isnan(fast120[i]):
        if in_ep:
            in_ep = False
            ep += 1
        continue
    if fast120[i] < OS_LEVEL:
        if not in_ep:
            in_ep = True
        episode_id[i] = ep
    else:
        if in_ep:
            in_ep = False
            ep += 1

n_episodes = ep + (1 if in_ep else 0)
print(f"  Total 120m OS episodes: {n_episodes}")

# ─────────────────────────────────────────────────────
# SHARED EXIT LOGIC
# Exit: slow_120m drops below fast_120m (fast > slow → fast < slow)
# OR 3-day timeout
# ─────────────────────────────────────────────────────

def simulate_exit(entry_bar_i, entry_px, stop_px):
    """
    Returns (exit_bar, exit_px, net_bps, exit_type).
    Checks stop, then slow_120m cross, then timeout.
    """
    for j in range(entry_bar_i + 1, min(entry_bar_i + BARS_3D + 1, n)):
        cur = close_arr[j]
        hold = j - entry_bar_i

        # Stop
        if cur <= stop_px:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            return j, cur, pnl, "STOP"

        # slow_120m cross exit: fast crosses back below slow
        f0, f1 = fast120[j - 1], fast120[j]
        s0, s1 = slow120[j - 1], slow120[j]
        if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                return j, cur, pnl, "EXIT"

        # Timeout
        if hold >= BARS_3D:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            return j, cur, pnl, "TIMEOUT"

    return None, None, None, None

def context_at(i):
    return {
        "fast120"     : fast120[i],
        "high120"     : high120[i],
        "gap_120"     : fast120[i] - high120[i],
        "depth_os"    : OS_LEVEL - fast120[i],
        "fast240"     : fast240[i],
        "fast360"     : fast360[i],
        "osCount"     : os_count[i],
        "emaLongCount": ema_lc[i],
        "bull_regime" : bool(close_arr[i] > ema200[i]),
        "atr_bps"     : (atr_arr[i] / close_arr[i]) * 10000.0 if close_arr[i] > 0 else np.nan,
    }

# ─────────────────────────────────────────────────────
# A — BASELINE: Original 120m signal
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("A — BASELINE: OS + cross_high_120m (original)")
print("="*60)

def sim_original():
    trades = []
    in_trade = False
    ep_last = -1
    entry_bar_i = 0
    entry_px = stop_px = 0.0

    for i in range(1, n):
        if in_trade:
            j, xp, pnl, xt = None, None, None, None
            cur = close_arr[i]
            if cur <= stop_px:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                j, xp, xt = i, cur, "STOP"
            else:
                f0, f1 = fast120[i-1], fast120[i]
                s0, s1 = slow120[i-1], slow120[i]
                if not (np.isnan(f0) or np.isnan(f1) or np.isnan(s0) or np.isnan(s1)):
                    if f0 >= s0 and f1 < s1:
                        pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                        j, xp, xt = i, cur, "EXIT"
                if j is None and (i - entry_bar_i) >= BARS_3D:
                    pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                    j, xp, xt = i, cur, "TIMEOUT"
            if j is not None:
                trades[-1].update({"exit_bar": j, "exit_px": xp, "net_bps": pnl, "exit_type": xt, "hold_bars": j - entry_bar_i})
                in_trade = False
            continue

        # Entry: fast120 < 35, cross above high120, one per episode
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last:
            continue
        if not cross120[i]:
            continue
        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            continue

        in_trade = True
        ep_last = ep_i
        entry_bar_i = i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT

        ctx = context_at(i)
        trades.append({"entry_bar": i, "entry_px": entry_px, **ctx,
                        "net_bps": None, "exit_type": None, "hold_bars": None})

    return [t for t in trades if t["net_bps"] is not None]

orig_trades = sim_original()
df_orig = summarise(orig_trades, "A — Original (120m cross)")

# ─────────────────────────────────────────────────────
# HELPER: simulate LTF entry within 120m OS episode
# ─────────────────────────────────────────────────────

def sim_ltf(cross_arr, fast_arr, tf_label,
            os_filter=True, gap_min=None, depth_min=None,
            require_bullish_360=False):
    """
    Entry: within a 120m OS episode, take the FIRST bar where cross_arr[i] is True.
    Optional filters: fast_arr[i] < 35, fast120[i] < (35 - depth_min), gap > gap_min
    One trade per episode.
    """
    trades = []
    ep_last = -1

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last:
            continue
        if not cross_arr[i]:
            continue
        if os_filter and fast_arr[i] >= OS_LEVEL:
            continue
        if gap_min is not None:
            g = fast_arr[i] - (high120[i] if tf_label == "120m" else
                               high60[i]  if tf_label == "60m" else
                               high30[i]  if tf_label == "30m" else high15[i])
            # gap relative to 120m high line is the meaningful one
        if depth_min is not None:
            if fast120[i] > (OS_LEVEL - depth_min):
                continue  # fast_120m not deep enough in OS
        if require_bullish_360:
            if fast360[i] > high360[i]:
                continue  # skip if 360m is already above its high line

        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            continue

        ep_last = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT

        xj, xp, pnl, xt = simulate_exit(i, entry_px, stop_px)
        if xj is None:
            continue

        ctx = context_at(i)
        trades.append({
            "entry_bar": i, "entry_px": entry_px, "exit_bar": xj,
            "net_bps": pnl, "exit_type": xt, "hold_bars": xj - i,
            **ctx,
        })

    return trades

# ─────────────────────────────────────────────────────
# B — 60m cross within 120m OS episode
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("B — 60m cross within 120m OS episode")
print("="*60)

b_trades = sim_ltf(cross60, fast60, "60m")
df_b = summarise(b_trades, "B — 60m cross (OS filter)")

# ─────────────────────────────────────────────────────
# C — 30m cross within 120m OS episode
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("C — 30m cross within 120m OS episode")
print("="*60)

c_trades = sim_ltf(cross30, fast30, "30m")
df_c = summarise(c_trades, "C — 30m cross (OS filter)")

# ─────────────────────────────────────────────────────
# D — 15m cross within 120m OS episode
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("D — 15m cross within 120m OS episode")
print("="*60)

d_trades = sim_ltf(cross15, fast15, "15m")
df_d = summarise(d_trades, "D — 15m cross (OS filter)")

# ─────────────────────────────────────────────────────
# E — Depth entry: fast_120m < 20, first upbar
# Enter when the 120m oscillator is maximally depressed (< 20)
# and starts rising — before any cross fires
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("E — Depth entry (fast_120m < 20, first rising bar)")
print("="*60)

def sim_depth(depth_threshold=20.0):
    trades = []
    ep_last = -1

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last:
            continue
        fi   = fast120[i]
        fprev= fast120[i - 1]
        if np.isnan(fi) or np.isnan(fprev):
            continue
        # Trigger: fast_120m < depth_threshold AND now rising (first upbar from a trough)
        if fi >= depth_threshold:
            continue
        if fi <= fprev:  # not yet rising
            continue

        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            continue

        ep_last = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT

        xj, xp, pnl, xt = simulate_exit(i, entry_px, stop_px)
        if xj is None:
            continue

        ctx = context_at(i)
        trades.append({
            "entry_bar": i, "entry_px": entry_px, "exit_bar": xj,
            "net_bps": pnl, "exit_type": xt, "hold_bars": xj - i,
            **ctx,
        })

    return trades

e_trades = sim_depth(20.0)
df_e = summarise(e_trades, "E — Depth entry (fast_120m < 20, first upbar)")

e2_trades = sim_depth(15.0)
summarise(e2_trades, "E2 — Depth entry (fast_120m < 15)")

e3_trades = sim_depth(25.0)
summarise(e3_trades, "E3 — Depth entry (fast_120m < 25)")

# ─────────────────────────────────────────────────────
# F — Multi-TF confluence: 60m AND 30m cross within 6H
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("F — Multi-TF confluence: 60m + 30m cross within 6H of each other")
print("="*60)

def sim_confluence():
    """
    Within each 120m OS episode:
    Enter on the LATER of (60m cross, 30m cross) when both fire within 6H (360 bars).
    """
    trades = []
    ep_last = -1
    last_cross60_bar = {}  # ep_id -> bar index
    last_cross30_bar = {}

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0:
            continue

        # Track first 60m and 30m crosses per episode
        if cross60[i] and fast60[i] < OS_LEVEL and ep_i not in last_cross60_bar:
            last_cross60_bar[ep_i] = i
        if cross30[i] and fast30[i] < OS_LEVEL and ep_i not in last_cross30_bar:
            last_cross30_bar[ep_i] = i

        # Check if both have fired and are within 6H
        if ep_i in last_cross60_bar and ep_i in last_cross30_bar:
            b60 = last_cross60_bar[ep_i]
            b30 = last_cross30_bar[ep_i]
            if abs(b60 - b30) <= BARS_6H and ep_i != ep_last:
                # Enter at the later cross
                entry_i = max(b60, b30)
                # Only trigger at exactly entry_i
                if i != entry_i:
                    continue

                at = atr_arr[i]
                if np.isnan(at) or at <= 0:
                    ep_last = ep_i
                    continue

                ep_last = ep_i
                entry_px = close_arr[i]
                stop_px  = entry_px - at * ATR_MULT

                xj, xp, pnl, xt = simulate_exit(i, entry_px, stop_px)
                if xj is None:
                    continue

                ctx = context_at(i)
                trades.append({
                    "entry_bar": i, "entry_px": entry_px, "exit_bar": xj,
                    "net_bps": pnl, "exit_type": xt, "hold_bars": xj - i,
                    "bars_between_crosses": abs(b60 - b30),
                    **ctx,
                })

    return trades

f_trades = sim_confluence()
df_f = summarise(f_trades, "F — 60m + 30m confluence (within 6H)")

# ─────────────────────────────────────────────────────
# G — Best LTF entry + depth filter (fast_120m < 20)
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("G — Best LTF entry variants + depth filter (fast_120m < 20 at entry)")
print("="*60)

g_60_trades = sim_ltf(cross60, fast60, "60m", depth_min=15)
summarise(g_60_trades, "G1 — 60m cross + 120m depth < 20")

g_30_trades = sim_ltf(cross30, fast30, "30m", depth_min=15)
summarise(g_30_trades, "G2 — 30m cross + 120m depth < 20")

g_15_trades = sim_ltf(cross15, fast15, "15m", depth_min=15)
summarise(g_15_trades, "G3 — 15m cross + 120m depth < 20")

# ─────────────────────────────────────────────────────
# H — Best LTF + 360m bearish macro (fast_360m < high_360m)
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("H — Best LTF + 360m bearish macro context")
print("="*60)

h_60_trades = sim_ltf(cross60, fast60, "60m", require_bullish_360=False)
# require_bullish_360=False means we DON'T require it, so let's just filter manually
def sim_ltf_bear360(cross_arr, fast_arr):
    trades = []
    ep_last = -1
    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last:
            continue
        if not cross_arr[i]:
            continue
        if fast_arr[i] >= OS_LEVEL:
            continue
        # Bear 360m context: fast_360m < high_360m
        if fast360[i] >= high360[i]:
            continue
        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            continue
        ep_last = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT
        xj, xp, pnl, xt = simulate_exit(i, entry_px, stop_px)
        if xj is None:
            continue
        ctx = context_at(i)
        trades.append({"entry_bar": i, "entry_px": entry_px, "exit_bar": xj,
                        "net_bps": pnl, "exit_type": xt, "hold_bars": xj - i, **ctx})
    return trades

h_60_trades = sim_ltf_bear360(cross60, fast60)
summarise(h_60_trades, "H1 — 60m cross + fast_360m bearish")

h_30_trades = sim_ltf_bear360(cross30, fast30)
summarise(h_30_trades, "H2 — 30m cross + fast_360m bearish")

h_15_trades = sim_ltf_bear360(cross15, fast15)
summarise(h_15_trades, "H3 — 15m cross + fast_360m bearish")

# ─────────────────────────────────────────────────────
# I — EPISODE ANALYSIS
# What % of 120m OS episodes resolve profitably regardless of entry timing?
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("I — Episode analysis: outcome distribution")
print("="*60)

# For each episode: record start bar, min fast120 (depth), duration,
# max close gain from episode start to 3 days after episode end
episodes_info = []
cur_ep = -1
ep_start = 0
ep_min_fast = 100.0
ep_bars = 0
for i in range(n):
    eid = episode_id[i]
    if eid < 0:
        if cur_ep >= 0:
            # Episode ended at i-1
            fwd_end = min(ep_start + BARS_3D, n - 1)
            ep_close_start = close_arr[ep_start]
            fwd_prices = close_arr[ep_start: fwd_end + 1]
            max_gain_bps = (fwd_prices.max() / ep_close_start - 1.0) * 10000.0 if len(fwd_prices) > 1 else 0
            episodes_info.append({
                "ep_id"       : cur_ep,
                "start_bar"   : ep_start,
                "duration_bars": ep_bars,
                "min_fast120" : ep_min_fast,
                "max_gain_3d_bps": max_gain_bps,
            })
            cur_ep = -1
    else:
        if cur_ep != eid:
            cur_ep   = eid
            ep_start = i
            ep_min_fast = fast120[i] if not np.isnan(fast120[i]) else 35.0
            ep_bars  = 1
        else:
            if not np.isnan(fast120[i]):
                ep_min_fast = min(ep_min_fast, fast120[i])
            ep_bars += 1

ep_df = pd.DataFrame(episodes_info)
print(f"  Episodes analysed: {len(ep_df)}")
if len(ep_df) > 0:
    profitable = (ep_df["max_gain_3d_bps"] > 0).mean() * 100
    print(f"  % episodes with any positive close within 3 days: {profitable:.1f}%")
    print(f"  Median min fast_120m depth: {ep_df['min_fast120'].median():.1f}")
    print(f"  Median episode duration: {ep_df['duration_bars'].median() / 60:.1f} hours")
    print(f"\n  Max gain by depth bucket (within 3 days after episode start):")
    ep_df["depth_bucket"] = pd.cut(ep_df["min_fast120"],
                                    bins=[0, 10, 15, 20, 25, 30, 35],
                                    labels=["<10","10-15","15-20","20-25","25-30","30-35"])
    g = ep_df.groupby("depth_bucket", observed=True)["max_gain_3d_bps"]
    for bkt, row in g.agg(["count","mean","median"]).iterrows():
        print(f"    depth {bkt}: N={int(row['count']):3d}  mean={row['mean']:+7.0f} bps  median={row['median']:+7.0f} bps")

# ─────────────────────────────────────────────────────
# J — EXIT TYPE BREAKDOWN COMPARISON
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("J — Exit type breakdown: original vs best LTF entries")
print("="*60)

def exit_breakdown(df, label):
    if df is None or len(df) == 0:
        return
    print(f"\n  {label}")
    for xt in ["STOP","EXIT","TIMEOUT"]:
        sub = df[df["exit_type"] == xt]
        if len(sub) == 0:
            continue
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        pct = len(sub) / len(df) * 100
        print(f"    {xt:8s}: {len(sub):3d} ({pct:4.1f}%)  WR={wr:5.1f}%  avg={avg:+7.0f} bps")

exit_breakdown(df_orig, "A — Original 120m cross")

for df_, lbl in [(df_b, "B — 60m cross"),
                 (df_c, "C — 30m cross"),
                 (df_d, "D — 15m cross"),
                 (df_e, "E — Depth < 20")]:
    exit_breakdown(df_, lbl)

# Also show confluence and best depth filters
if f_trades:
    df_f2 = pd.DataFrame(f_trades)
    exit_breakdown(df_f2, "F — 60m+30m confluence")

if h_60_trades:
    df_h60 = pd.DataFrame(h_60_trades)
    exit_breakdown(df_h60, "H1 — 60m + bear 360m")

if h_30_trades:
    df_h30 = pd.DataFrame(h_30_trades)
    exit_breakdown(df_h30, "H2 — 30m + bear 360m")

# ─────────────────────────────────────────────────────
# K — STOP DISTANCE ANALYSIS
# Compare: how far was entry from eventual stop trigger?
# Earlier entry = closer to the true bottom = tighter stop should still hold
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("K — Stop distance analysis (how far does price fall after entry?)")
print("="*60)

def stop_dist_stats(trades_list, label):
    if not trades_list:
        return
    stops = [t for t in trades_list if t.get("exit_type") == "STOP"]
    if not stops:
        print(f"  {label}: no stops")
        return
    # MAE at stop = atr_mult * atr_bps (by construction)
    # But we want: median ATR at entry for stopped trades
    atrs = [t["atr_bps"] for t in stops if not np.isnan(t.get("atr_bps", np.nan))]
    if atrs:
        med_atr = np.median(atrs)
        stop_dist = med_atr * ATR_MULT
        print(f"  {label:40s}  stops={len(stops):3d}  median_ATR_at_entry={med_atr:.0f} bps  stop_dist={stop_dist:.0f} bps")

stop_dist_stats(orig_trades, "A — Original")
stop_dist_stats(b_trades,    "B — 60m cross")
stop_dist_stats(c_trades,    "C — 30m cross")
stop_dist_stats(d_trades,    "D — 15m cross")
stop_dist_stats(e_trades,    "E — Depth < 20")

# ─────────────────────────────────────────────────────
# L — YEAR-BY-YEAR: original vs best LTF
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("L — Year-by-year: Original vs 60m vs 30m cross")
print("="*60)

def year_breakdown(trades_list, label):
    if not trades_list:
        return
    df_ = pd.DataFrame(trades_list)
    if "entry_bar" not in df_.columns:
        return
    ts = pd.to_datetime(
        osc.index[df_["entry_bar"].astype(int).clip(0, len(osc)-1)],
        utc=True
    )
    df_["year"] = ts.year.values
    print(f"\n  {label}")
    for yr in sorted(df_["year"].unique()):
        sub = df_[df_["year"] == yr]
        wr  = (sub["net_bps"] > 0).mean() * 100
        avg = sub["net_bps"].mean()
        print(f"    {yr}: N={len(sub):3d}  WR={wr:5.1f}%  avg={avg:+7.0f} bps")

year_breakdown(orig_trades, "A — Original 120m cross")
year_breakdown(b_trades,    "B — 60m cross")
year_breakdown(c_trades,    "C — 30m cross")
year_breakdown(h_30_trades, "H2 — 30m + bear 360m")

# ─────────────────────────────────────────────────────
# PLOT: Stop rate and WR comparison across configs
# ─────────────────────────────────────────────────────

print("\nGenerating comparison plot...")

configs = [
    ("A\nOriginal\n120m", orig_trades),
    ("B\n60m\ncross",     b_trades),
    ("C\n30m\ncross",     c_trades),
    ("D\n15m\ncross",     d_trades),
    ("E\nDepth\n<20",     e_trades),
    ("F\n60+30m\nconfluence", f_trades),
    ("H1\n60m+\nbear360", h_60_trades),
    ("H2\n30m+\nbear360", h_30_trades),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes:
    ax.set_facecolor("#1a1a1a")

labels     = [c[0] for c in configs]
stop_rates = []
win_rates  = []
annuals    = []

for lbl, tl in configs:
    if not tl:
        stop_rates.append(0); win_rates.append(0); annuals.append(0)
        continue
    df_ = pd.DataFrame(tl)
    df_ = df_[df_["net_bps"].notna()]
    sr  = (df_["exit_type"] == "STOP").mean() * 100
    wr  = (df_["net_bps"] > 0).mean() * 100
    tot = df_["net_bps"].sum()
    an  = ann(tot, len(df_))
    stop_rates.append(sr); win_rates.append(wr); annuals.append(an)

colors_sr = ["#ff4444" if s > 60 else "#ffaa00" if s > 40 else "#44ff88" for s in stop_rates]
colors_an = ["#ff4444" if a < 0 else "#44ff88" if a > 80 else "#ffaa00" for a in annuals]

axes[0].bar(labels, stop_rates, color=colors_sr, alpha=0.85, width=0.6)
axes[0].axhline(76.9, color="#ff4444", linestyle="--", lw=1.2, label="Original 76.9%")
axes[0].set_title("Stop Rate %", color="white", fontsize=12, pad=10)
axes[0].set_ylim(0, 100)
axes[0].legend(fontsize=8)
for i, v in enumerate(stop_rates):
    axes[0].text(i, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", color="white", fontsize=8)

axes[1].bar(labels, win_rates, color="#44aaff", alpha=0.85, width=0.6)
axes[1].axhline((df_orig["net_bps"] > 0).mean() * 100 if df_orig is not None else 23,
                color="#44aaff", linestyle="--", lw=1.2, label="Original WR")
axes[1].set_title("Win Rate %", color="white", fontsize=12, pad=10)
axes[1].set_ylim(0, 100)
axes[1].legend(fontsize=8)
for i, v in enumerate(win_rates):
    axes[1].text(i, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", color="white", fontsize=8)

axes[2].bar(labels, annuals, color=colors_an, alpha=0.85, width=0.6)
axes[2].axhline(0, color="white", linestyle="-", lw=0.5)
axes[2].set_title("Annual Return %", color="white", fontsize=12, pad=10)
for i, v in enumerate(annuals):
    ypos = v + 2 if v >= 0 else v - 5
    axes[2].text(i, ypos, f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top",
                 color="white", fontsize=8)

for ax in axes:
    ax.tick_params(colors="white", labelsize=8)
    ax.xaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

fig.suptitle("OS+cross_120m — Entry Timing Comparison\n(120m OS episode context, same exit logic)",
             color="white", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/entry_timing_comparison.png", dpi=150, bbox_inches="tight",
            facecolor="#0d0d0d")
plt.close()
print(f"  Saved: {OUT_DIR}/entry_timing_comparison.png")

# ─────────────────────────────────────────────────────
# PLOT: Price paths for best config (winner vs loser)
# ─────────────────────────────────────────────────────

print("Generating path plots...")

def plot_paths(trades_list, label, filename):
    if not trades_list:
        return
    df_ = pd.DataFrame(trades_list)
    df_ = df_[df_["net_bps"].notna()].head(200)  # cap for speed
    winners = df_[df_["net_bps"] > 0]
    losers  = df_[df_["net_bps"] <= 0]

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#1a1a1a")

    MAX_BARS = BARS_3D
    STEP = 5

    def plot_group(sub, color, alpha):
        paths = []
        for _, row in sub.iterrows():
            eb  = int(row["entry_bar"])
            xb  = int(row.get("exit_bar", eb + MAX_BARS))
            ep  = row["entry_px"]
            seg = close_arr[eb: min(xb + 1, eb + MAX_BARS + 1)]
            if len(seg) < 2:
                continue
            xs  = np.arange(len(seg))[::STEP]
            ys  = ((seg[::STEP] / ep) - 1.0) * 100.0
            ax.plot(xs, ys, color=color, alpha=alpha, lw=0.5)
            paths.append(ys)
        if paths:
            max_len = max(len(p) for p in paths)
            grid = np.full((len(paths), max_len), np.nan)
            for k, p in enumerate(paths):
                grid[k, :len(p)] = p
            med = np.nanmedian(grid, axis=0)
            ax.plot(np.arange(max_len), med, color=color, lw=2.0, alpha=0.9,
                    label=f"{'Winners' if color=='#44ff88' else 'Losers'} median (N={len(paths)})")

    plot_group(winners, "#44ff88", 0.08)
    plot_group(losers,  "#ff4444", 0.08)

    ax.axhline(0, color="white", lw=0.8, alpha=0.5)
    ax.set_xlabel("Bars after entry (1m)", color="white")
    ax.set_ylabel("Price change %", color="white")
    ax.set_title(f"{label}\nPrice paths from entry (3-day window)", color="white", fontsize=11)
    ax.legend(fontsize=9)
    ax.tick_params(colors="white")
    for sp in ax.spines.values():
        sp.set_edgecolor("#333333")

    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{filename}", dpi=120, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close()
    print(f"  Saved: {OUT_DIR}/{filename}")

plot_paths(orig_trades, "A — Original 120m cross", "paths_original.png")
plot_paths(b_trades,    "B — 60m cross within 120m OS", "paths_60m.png")
plot_paths(c_trades,    "C — 30m cross within 120m OS", "paths_30m.png")
plot_paths(e_trades,    "E — Depth entry (fast_120m < 20)", "paths_depth.png")
plot_paths(h_30_trades, "H2 — 30m cross + bear 360m", "paths_30m_bear360.png")

# ─────────────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────────────

print("\n" + "="*60)
print("SUMMARY — All configs")
print("="*60)
print(f"{'Config':45s}  {'N':>4}  {'/yr':>5}  {'WR%':>6}  {'avg bps':>8}  {'stop%':>6}  {'annual%':>8}")
print("-"*90)

all_configs = [
    ("A — Original 120m cross",          orig_trades),
    ("B — 60m cross (OS filter)",         b_trades),
    ("C — 30m cross (OS filter)",         c_trades),
    ("D — 15m cross (OS filter)",         d_trades),
    ("E — Depth entry (fast_120m < 20)",  e_trades),
    ("E2— Depth entry (fast_120m < 15)",  e2_trades),
    ("E3— Depth entry (fast_120m < 25)",  e3_trades),
    ("F — 60m+30m confluence (6H)",       f_trades),
    ("G1— 60m cross + depth < 20",        g_60_trades),
    ("G2— 30m cross + depth < 20",        g_30_trades),
    ("G3— 15m cross + depth < 20",        g_15_trades),
    ("H1— 60m cross + bear 360m",         h_60_trades),
    ("H2— 30m cross + bear 360m",         h_30_trades),
    ("H3— 15m cross + bear 360m",         h_15_trades),
]

for lbl, tl in all_configs:
    if not tl:
        print(f"  {lbl:43s}  {'0':>4}")
        continue
    df_ = pd.DataFrame(tl)
    df_ = df_[df_["net_bps"].notna()]
    nn  = len(df_)
    wr  = (df_["net_bps"] > 0).mean() * 100
    avg = df_["net_bps"].mean()
    sr  = (df_["exit_type"] == "STOP").mean() * 100
    an  = ann(df_["net_bps"].sum(), nn)
    tyr = nn / N_YEARS
    print(f"  {lbl:43s}  {nn:4d}  {tyr:5.1f}  {wr:6.1f}%  {avg:+8.1f}  {sr:6.1f}%  {an:+8.1f}%")

print("\nDone. Outputs in:", OUT_DIR)
