"""
All-Pairs Divergence Cascade Backtest
======================================
Tests every cascade divergence pair + stacked divergence combinations.

Sections:
  1. Adjacent + skip-level pairs  (HTF div + LTF OS curl)
  2. Stacked divergence           (two HTF div levels + LTF OS curl)
  3. Same-group                   (div + OS curl on same group)

Exit standard: same-group OB curl + timeout=1440 bars (1-day).
Also tests LTF vs HTF OB curl exit for Section 1.

Fees: 8 bps round-trip  |  Leverage: 5x  |  Sharpe annualised over ~5.3 years
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── Constants ──────────────────────────────────────────────────────────────────
ALL_TFS       = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS       = 8.0
LEVERAGE      = 5.0
N_YEARS       = 5.3
YEARS         = [2021, 2022, 2023, 2024, 2025]
OSC_OS        = 35.0
OSC_OB        = 65.0
TIMEOUT_BARS  = 1440

# ── Data Load ──────────────────────────────────────────────────────────────────
print("Loading trade data …")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")

print("Computing indicators (all timeframes) …")
df        = compute_all(raw, ALL_TFS)
close_arr = df["close"].values.astype(float)
n         = len(close_arr)
print(f"Bars loaded: {n:,}   ({df.index[0]} → {df.index[-1]})\n")

# ── Groups ─────────────────────────────────────────────────────────────────────
GROUPS = {
    "A":     [3, 5],
    "B":     [7, 10, 15],
    "C":     [30, 45, 60],
    "D":     [120, 180, 240],
    "Macro": [360],
}
GROUP_ORDER = ["A", "B", "C", "D", "Macro"]

# ── Signal Helpers ─────────────────────────────────────────────────────────────
def detect_curl_arr(fast_arr, direction, slope_n=2):
    n_loc = len(fast_arr)
    slp   = np.full(n_loc, np.nan)
    slp[slope_n:] = fast_arr[slope_n:] - fast_arr[:-slope_n]
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    if direction == "up":
        in_zone = fast_arr < OSC_OS
        turning = (slp > 0) & (slp_prev <= 0)
    else:
        in_zone = fast_arr > OSC_OB
        turning = (slp < 0) & (slp_prev >= 0)
    curl   = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    result = np.zeros(n_loc, dtype=bool)
    prev   = False
    for i in range(n_loc):
        if curl[i] and not prev:
            result[i] = True
        prev = curl[i]
    return result


def group_os_curl(group_name):
    arr = np.zeros(n, dtype=bool)
    for tf in GROUPS[group_name]:
        arr |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "up")
    return arr


def group_ob_curl(group_name):
    arr = np.zeros(n, dtype=bool)
    for tf in GROUPS[group_name]:
        arr |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "down")
    return arr


def group_bull_div(group_name):
    arr = np.zeros(n, dtype=bool)
    for tf in GROUPS[group_name]:
        col = f"bull_div_{tf}m"
        if col in df.columns:
            arr |= (df[col].values > 0)
    return arr


# ── Precompute all group signals once ─────────────────────────────────────────
print("Precomputing group signals …")
os_curl  = {g: group_os_curl(g)  for g in GROUP_ORDER}
ob_curl  = {g: group_ob_curl(g)  for g in GROUP_ORDER}
bull_div = {g: group_bull_div(g) for g in GROUP_ORDER}
print("Signals ready.\n")

# ── Statistics ─────────────────────────────────────────────────────────────────
def sharpe(series, n_years=N_YEARS):
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    if sd == 0:
        return np.nan
    return (mn / sd) * np.sqrt(len(s) / n_years)


def yearly_sharpe(trades_df):
    scores = []
    for yr in YEARS:
        sub = trades_df[trades_df["entry_year"] == yr]["net_bps"]
        scores.append(sharpe(sub.values) if len(sub) >= 3 else np.nan)
    pos = sum(1 for s in scores if s is not None and not np.isnan(s) and s > 0)
    return scores, pos


# ── Backtest Engine ────────────────────────────────────────────────────────────
def run_bt(entry_signal, exit_ob, timeout_bars, label):
    trades    = []
    in_trade  = False
    entry_bar = -1
    entry_px  = 0.0

    for i in range(1000, n):
        if in_trade:
            hold = i - entry_bar
            cur  = close_arr[i]
            if exit_ob[i] or hold >= timeout_bars:
                pnl = (cur / entry_px - 1) * 10_000 - FEE_BPS
                trades.append({
                    "entry_bar":  entry_bar,
                    "exit_bar":   i,
                    "hold_bars":  hold,
                    "net_bps":    pnl,
                    "exit_type":  "OB" if exit_ob[i] else "TIMEOUT",
                    "entry_year": df.index[entry_bar].year,
                })
                in_trade = False
        if not in_trade and entry_signal[i]:
            in_trade  = True
            entry_bar = i
            entry_px  = close_arr[i]

    if not trades:
        return None
    t          = pd.DataFrame(trades)
    t["win"]   = t["net_bps"] > 0
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    return t


# ── Print Helpers ──────────────────────────────────────────────────────────────
HDR = f"{'Label':<50} {'N':>5}  {'t/yr':>5}  {'WR%':>5}  {'Sharpe':>7}  {'mean bps':>9}  {'Ann%':>7}  {'yr+':>4}"

def print_row(label, t, n_years=N_YEARS):
    if t is None or len(t) == 0:
        print(f"  {label:<50}  --- no trades ---")
        return None
    total_n   = len(t)
    tpy       = total_n / n_years
    wr        = t["win"].mean() * 100
    sh        = sharpe(t["net_bps"].values)
    mean_bps  = t["net_bps"].mean()
    ann_pct   = mean_bps * tpy * LEVERAGE / 100
    yr_scores, yr_pos = yearly_sharpe(t)
    sh_str    = f"{sh:7.2f}" if not np.isnan(sh) else "    nan"
    print(f"  {label:<50} {total_n:>5}  {tpy:>5.1f}  {wr:>5.1f}  {sh_str}  {mean_bps:>9.1f}  {ann_pct:>7.1f}  {yr_pos:>4}")
    return {"label": label, "N": total_n, "tpy": tpy, "WR": wr,
            "sharpe": sh, "mean_bps": mean_bps, "ann_pct": ann_pct,
            "trades": t}


results = []

def record(label, t):
    r = print_row(label, t)
    if r is not None:
        results.append(r)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Single-level pairs (HTF div + LTF OS curl)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 80)
print("SECTION 1: Single-level pairs  (HTF div + LTF OS curl)")
print("=" * 80)
print(HDR)
print("-" * 80)

# Adjacent pairs: HTF→LTF order is Macro→D, D→C, C→B, B→A
# Skip-level pairs: Macro→C, D→B, C→A
pairs = [
    # (htf_group, ltf_group, label_tag)
    ("Macro", "D", "Macro_div + D_os_curl"),
    ("D",     "C", "D_div + C_os_curl"),
    ("C",     "B", "C_div + B_os_curl"),
    ("B",     "A", "B_div + A_os_curl"),
    ("Macro", "C", "Macro_div + C_os_curl  [skip]"),
    ("D",     "B", "D_div + B_os_curl  [skip]"),
    ("C",     "A", "C_div + A_os_curl  [skip]"),
]

for htf, ltf, tag in pairs:
    entry = bull_div[htf] & os_curl[ltf]

    # Exit A: LTF OB curl + TO=1440
    label_a = f"{tag}  | exit={ltf}_OB+TO"
    t_a = run_bt(entry, ob_curl[ltf], TIMEOUT_BARS, label_a)
    record(label_a, t_a)

    # Exit B: HTF OB curl + TO=1440
    label_b = f"{tag}  | exit={htf}_OB+TO"
    t_b = run_bt(entry, ob_curl[htf], TIMEOUT_BARS, label_b)
    record(label_b, t_b)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Stacked divergence (two HTF div levels required)
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 80)
print("SECTION 2: Stacked divergence  (two HTF div levels + LTF OS curl)")
print("=" * 80)
print(HDR)
print("-" * 80)

stacked_configs = [
    # (htf1, htf2, ltf, exit_group, label)
    ("Macro", "D", "C", "C",  "Macro_div + D_div + C_os_curl  | exit=C_OB+TO"),
    ("D",     "C", "B", "B",  "D_div + C_div + B_os_curl  | exit=B_OB+TO"),
    ("C",     "B", "A", "B",  "C_div + B_div + A_os_curl  | exit=B_OB+TO"),
]

for h1, h2, ltf, exit_g, label in stacked_configs:
    entry = bull_div[h1] & bull_div[h2] & os_curl[ltf]
    t     = run_bt(entry, ob_curl[exit_g], TIMEOUT_BARS, label)
    record(label, t)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Same-group divergence + OS curl
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 80)
print("SECTION 3: Same-group  (div + OS curl on same group)")
print("=" * 80)
print(HDR)
print("-" * 80)

same_group_configs = [
    # (group, label)
    ("B", "B_div + B_os_curl  | exit=B_OB+TO"),
    ("C", "C_div + C_os_curl  | exit=C_OB+TO"),
    ("D", "D_div + D_os_curl  | exit=D_OB+TO"),
]

for grp, label in same_group_configs:
    entry = bull_div[grp] & os_curl[grp]
    t     = run_bt(entry, ob_curl[grp], TIMEOUT_BARS, label)
    record(label, t)

# ══════════════════════════════════════════════════════════════════════════════
# LEADERBOARD  (N/yr >= 5, sorted by Sharpe)
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 80)
print("LEADERBOARD  (N/yr >= 5, sorted by Sharpe descending)")
print("=" * 80)
print(HDR)
print("-" * 80)

qualified = [r for r in results if r["tpy"] >= 5 and not np.isnan(r["sharpe"])]
qualified.sort(key=lambda x: x["sharpe"], reverse=True)

for r in qualified:
    sh_str = f"{r['sharpe']:7.2f}"
    print(f"  {r['label']:<50} {r['N']:>5}  {r['tpy']:>5.1f}  {r['WR']:>5.1f}  {sh_str}  "
          f"{r['mean_bps']:>9.1f}  {r['ann_pct']:>7.1f}")

# ══════════════════════════════════════════════════════════════════════════════
# PER-YEAR SHARPE for configs with overall Sharpe >= 1.5
# ══════════════════════════════════════════════════════════════════════════════
high_sharpe = [r for r in results if not np.isnan(r["sharpe"]) and r["sharpe"] >= 1.5]
if high_sharpe:
    print()
    print("=" * 80)
    print("PER-YEAR SHARPE  (configs with overall Sharpe >= 1.5)")
    print("=" * 80)
    yr_hdr = f"{'Label':<50}  {'2021':>6}  {'2022':>6}  {'2023':>6}  {'2024':>6}  {'2025':>6}  {'yr+':>4}"
    print(yr_hdr)
    print("-" * 80)
    for r in sorted(high_sharpe, key=lambda x: x["sharpe"], reverse=True):
        scores, pos = yearly_sharpe(r["trades"])
        row = f"  {r['label']:<50}"
        for s in scores:
            row += f"  {s:6.2f}" if (s is not None and not np.isnan(s)) else f"  {'nan':>6}"
        row += f"  {pos:>4}"
        print(row)
else:
    print("\n(No configs reached Sharpe >= 1.5)")

print("\nDone.")
