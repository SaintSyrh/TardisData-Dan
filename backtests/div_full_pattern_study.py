"""
div_full_pattern_study.py
=========================
Full divergence signature study at every OS curl entry.

For EVERY cascade entry group (A, B, C, D, Macro/360m) collect the full
divergence signature at each OS curl entry — which timeframe pairs show
active price divergence AND fast-line divergence — across ALL timeframes
including 720m and 1440m.  Find patterns: which combinations lead to the
best forward outcomes.
"""

import os, sys, warnings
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

# ── Config ──────────────────────────────────────────────────────────────────
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360, 720, 1440]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
YEARS     = [2021, 2022, 2023, 2024, 2025]

OSC_OS = 35.0
OSC_OB = 65.0

GROUPS = {
    "A":    [3, 5],
    "B":    [7, 10, 15],
    "C":    [30, 45, 60],
    "D":    [120, 180, 240],
    "M360": [360],
    "M720": [720],
    "M1440":[1440],
}
ENTRY_GROUPS = ["A", "B", "C", "D", "M360"]

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading trades …")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
print("Computing MTF indicators …")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)
print(f"Data loaded: {n:,} bars  ({df.index[0]} → {df.index[-1]})\n")

# ── Helpers ──────────────────────────────────────────────────────────────────
def detect_curl_arr(fast_arr, direction, slope_n=2):
    result = np.zeros(n, dtype=bool)
    slp = np.full(n, np.nan)
    slp[slope_n:] = fast_arr[slope_n:] - fast_arr[:-slope_n]
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    if direction == "up":
        in_zone = fast_arr < OSC_OS
        turning = (slp > 0) & (slp_prev <= 0)
    else:
        in_zone = fast_arr > OSC_OB
        turning = (slp < 0) & (slp_prev >= 0)
    curl = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    prev = False
    for i in range(n):
        if curl[i] and not prev:
            result[i] = True
        prev = curl[i]
    return result


def group_os_curl(tfs):
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        col = f"fast_{tf}m"
        if col in df.columns:
            arr |= detect_curl_arr(df[col].values.astype(float), "up")
    return arr


def calc_fast_cross_div(fast_short_arr, fast_long_arr, pivot_n=5, lookback_pivots=3):
    """Real-time (no look-ahead) fast-line cross-TF bullish divergence."""
    result = np.zeros(n, dtype=bool)
    pivot_lows = []
    for i in range(pivot_n, n - pivot_n):
        fs = fast_short_arr[i]
        if np.isnan(fs) or fs > 45:
            continue
        left  = fast_short_arr[i - pivot_n: i + 1]
        right = fast_short_arr[i + 1: i + pivot_n + 1]
        if np.any(np.isnan(left)) or np.any(np.isnan(right)):
            continue
        if fs == left.min() and np.all(right > fs):
            fl = fast_long_arr[i]
            if not np.isnan(fl):
                pivot_lows.append((i, i + pivot_n, fs, fl))
    for k, (i, sig, fs_i, fl_i) in enumerate(pivot_lows):
        if k == 0:
            continue
        for j, _, fs_j, fl_j in pivot_lows[max(0, k - lookback_pivots): k]:
            if fs_i < fs_j and fl_i > fl_j and sig < n:
                result[sig] = True
                break
    # Forward-fill 10 bars so signal stays active near the event
    filled = np.zeros(n, dtype=bool)
    active_until = -1
    for i in range(n):
        if result[i]:
            active_until = i + 10
        filled[i] = i <= active_until
    return filled


# ── Price divergence (per TF, from fast_mtf) ─────────────────────────────────
price_div = {}
for tf in ALL_TFS:
    col = f"bull_div_{tf}m"
    if col in df.columns:
        price_div[tf] = df[col].values > 0
    else:
        price_div[tf] = np.zeros(n, dtype=bool)

# Group-level price divergence (any TF in group active)
p_div_group = {}
for gname, tfs in GROUPS.items():
    arr = np.zeros(n, dtype=bool)
    for tf in tfs:
        arr |= price_div[tf]
    p_div_group[gname] = arr

# ── Fast-line cross-TF divergence pairs ──────────────────────────────────────
FAST_DIV_PAIRS = [
    # Entry group C (30-60m) vs higher groups
    (30,  120, "f30→f120"),
    (60,  120, "f60→f120"),
    (30,  240, "f30→f240"),
    (60,  240, "f60→f240"),
    (30,  360, "f30→f360"),
    (60,  360, "f60→f360"),
    (30,  720, "f30→f720"),
    (60,  720, "f60→f720"),
    (30, 1440, "f30→f1440"),
    (60, 1440, "f60→f1440"),
    # Entry group B (7-15m) vs higher groups
    (15,   60, "f15→f60"),
    (15,  120, "f15→f120"),
    (15,  360, "f15→f360"),
    (15,  720, "f15→f720"),
    (15, 1440, "f15→f1440"),
    # Entry group A (3-5m) vs higher groups
    (5,    30, "f5→f30"),
    (5,    60, "f5→f60"),
    (5,   120, "f5→f120"),
    (5,   360, "f5→f360"),
    (5,   720, "f5→f720"),
    (5,  1440, "f5→f1440"),
    # Entry group D (120-240m) vs higher groups
    (120,  360, "f120→f360"),
    (120,  720, "f120→f720"),
    (120, 1440, "f120→f1440"),
    (240,  720, "f240→f720"),
    (240, 1440, "f240→f1440"),
    # M360 vs longer
    (360,  720, "f360→f720"),
    (360, 1440, "f360→f1440"),
    (720, 1440, "f720→f1440"),
]

print("Computing fast cross-TF divergence pairs …")
fast_div = {}
for stf, ltf, lbl in FAST_DIV_PAIRS:
    scol = f"fast_{stf}m"
    lcol = f"fast_{ltf}m"
    if scol in df.columns and lcol in df.columns:
        fast_div[lbl] = calc_fast_cross_div(
            df[scol].values.astype(float),
            df[lcol].values.astype(float),
            pivot_n=5
        )
        print(f"  {lbl}: {fast_div[lbl].sum()} active bars")
    else:
        fast_div[lbl] = np.zeros(n, dtype=bool)
        print(f"  {lbl}: MISSING columns (skipped)")

# ── Per-entry analysis ────────────────────────────────────────────────────────
def forward_ret(i, h):
    if i + h >= n:
        return np.nan
    return (close_arr[i + h] / close_arr[i] - 1) * 10000


def analyse_group(gname, tfs):
    print(f"\n{'='*70}")
    print(f"  ENTRY GROUP {gname} — TFs: {tfs}")
    print(f"{'='*70}")

    entry_arr  = group_os_curl(tfs)
    entry_bars = np.where(entry_arr & (np.arange(n) > 1000))[0]
    print(f"  Total OS curls: {len(entry_bars)} ({len(entry_bars)/N_YEARS:.1f}/yr)")

    if len(entry_bars) < 10:
        print("  Too few entries — skipping")
        return None

    # Build feature rows
    all_flags = [f"p_{g}" for g in GROUPS] + [f"fd_{lbl}" for lbl in fast_div]

    rows = []
    for i in entry_bars:
        row = {"bar": i, "year": df.index[i].year}
        for g in GROUPS:
            row[f"p_{g}"] = bool(p_div_group[g][i])
        for lbl in fast_div:
            row[f"fd_{lbl}"] = bool(fast_div[lbl][i])
        row["ret_60"]   = forward_ret(i, 60)
        row["ret_240"]  = forward_ret(i, 240)
        row["ret_1440"] = forward_ret(i, 1440)
        rows.append(row)

    feat = pd.DataFrame(rows).dropna(subset=["ret_240"])
    if len(feat) < 10:
        print("  Too few rows after dropna — skipping")
        return None

    baseline_mean = feat["ret_240"].mean()
    baseline_wr   = (feat["ret_240"] > 0).mean() * 100

    # ── Single-flag correlation ──────────────────────────────────────────────
    print(f"\n  Single-flag effect on 240-bar return")
    print(f"  Baseline mean={baseline_mean:+.1f}bps  WR={baseline_wr:.1f}%  N={len(feat)}")
    print(f"\n  {'Flag':<26} {'N_yes':>5} {'mean_yes':>9} {'WR_yes':>7} {'Delta':>9}")
    print(f"  {'-'*26} {'-'*5} {'-'*9} {'-'*7} {'-'*9}")

    interesting = []
    for flag in all_flags:
        if flag not in feat.columns:
            continue
        yes = feat[feat[flag] == True]["ret_240"]
        no  = feat[feat[flag] == False]["ret_240"]
        if len(yes) < 5:
            continue
        delta = yes.mean() - no.mean()
        interesting.append((flag, len(yes), yes.mean(), (yes > 0).mean() * 100, delta))

    interesting.sort(key=lambda x: x[4], reverse=True)
    best_flag_info = interesting[0] if interesting else None

    for flag, ny, my, wy, d in interesting[:15]:
        marker = " ◄" if d > 20 else ""
        print(f"  {flag:<26} {ny:>5} {my:>+9.1f} {wy:>6.1f}%  {d:>+9.1f}{marker}")

    if len(interesting) > 15:
        print(f"  ... ({len(interesting)-15} more flags not shown)")

    # ── Divergence stack depth ───────────────────────────────────────────────
    print(f"\n  Divergence count → 240-bar return:")
    feat["div_count"] = feat[all_flags].sum(axis=1)
    for cnt in sorted(feat["div_count"].unique()):
        sub = feat[feat["div_count"] == cnt]["ret_240"]
        if len(sub) < 3:
            continue
        print(f"  count={cnt:>2}  N={len(sub):>5}  mean={sub.mean():>+8.1f}bps  WR={(sub>0).mean()*100:>5.1f}%")

    # ── Best price-div group combos ──────────────────────────────────────────
    groups_above = [g for g in GROUPS if g != gname]
    print(f"\n  Price divergence in groups above {gname} → 240-bar return (top combos, N≥10):")
    combos = []
    for g in groups_above:
        flag = f"p_{g}"
        if flag not in feat.columns:
            continue
        yes = feat[feat[flag] == True]["ret_240"]
        no  = feat[feat[flag] == False]["ret_240"]
        if len(yes) >= 10:
            combos.append((flag, len(yes), yes.mean(), (yes > 0).mean() * 100, yes.mean() - no.mean()))
    combos.sort(key=lambda x: x[4], reverse=True)
    if combos:
        for flag, ny, my, wy, d in combos[:8]:
            print(f"  {flag:<26} N_yes={ny:>5}  mean={my:>+8.1f}bps  WR={wy:>5.1f}%  Δ={d:>+8.1f}bps")
    else:
        print("  (none with N≥10)")

    # ── Best fast-div pairs for this entry group ─────────────────────────────
    relevant_fast = [(lbl, arr) for lbl, arr in fast_div.items()
                     if any(f"f{tf}\u2192" in lbl for tf in tfs)]
    if relevant_fast:
        print(f"\n  Fast-line cross-div pairs relevant to group {gname} → 240-bar return (N≥5):")
        fast_combos = []
        for lbl, arr in relevant_fast:
            flag = f"fd_{lbl}"
            if flag not in feat.columns:
                continue
            yes = feat[feat[flag] == True]["ret_240"]
            no  = feat[feat[flag] == False]["ret_240"]
            if len(yes) < 5:
                continue
            fast_combos.append((lbl, len(yes), yes.mean(), (yes > 0).mean() * 100, yes.mean() - no.mean()))
        fast_combos.sort(key=lambda x: x[4], reverse=True)
        if fast_combos:
            for lbl, ny, my, wy, d in fast_combos[:8]:
                print(f"  {lbl:<26} N_yes={ny:>5}  mean={my:>+8.1f}bps  WR={wy:>5.1f}%  Δ={d:>+8.1f}bps")
        else:
            print("  (none with N≥5)")
    else:
        fast_combos = []

    # ── Top stacked combos ───────────────────────────────────────────────────
    if combos and relevant_fast:
        best_p = combos[0][0]
        print(f"\n  Top stacks (best price-div={best_p} + fast-div flag, N≥5) → 240-bar return:")
        stacks = []
        for lbl, arr in relevant_fast:
            flag = f"fd_{lbl}"
            if flag not in feat.columns:
                continue
            sub = feat[(feat[best_p] == True) & (feat[flag] == True)]["ret_240"]
            if len(sub) >= 5:
                stacks.append((f"{best_p}+{lbl}", len(sub), sub.mean(), (sub > 0).mean() * 100))
        stacks.sort(key=lambda x: x[2], reverse=True)
        if stacks:
            for lbl, ny, my, wy in stacks[:5]:
                print(f"  {lbl:<44} N={ny:>4}  mean={my:>+8.1f}bps  WR={wy:>5.1f}%")
        else:
            print("  (none with N≥5)")

    # ── Also show multi-horizon view for best flag ───────────────────────────
    if best_flag_info:
        bf = best_flag_info[0]
        sub_yes = feat[feat[bf] == True]
        sub_no  = feat[feat[bf] == False]
        print(f"\n  Multi-horizon view for best flag [{bf}]:")
        print(f"  {'Horizon':<10} {'N_yes':>6} {'mean_yes':>9} {'WR_yes':>7}  {'N_no':>6} {'mean_no':>9} {'WR_no':>7}  {'Delta':>9}")
        for col, h_label in [("ret_60", "60-bar"), ("ret_240", "240-bar"), ("ret_1440", "1440-bar")]:
            y_vals = sub_yes[col].dropna()
            n_vals = sub_no[col].dropna()
            if len(y_vals) < 3:
                continue
            print(f"  {h_label:<10} {len(y_vals):>6} {y_vals.mean():>+9.1f} {(y_vals>0).mean()*100:>6.1f}%"
                  f"  {len(n_vals):>6} {n_vals.mean():>+9.1f} {(n_vals>0).mean()*100:>6.1f}%"
                  f"  {y_vals.mean()-n_vals.mean():>+9.1f}")

    return best_flag_info


# ── Run for all entry groups ─────────────────────────────────────────────────
summary = {}
for gname in ENTRY_GROUPS:
    best = analyse_group(gname, GROUPS[gname])
    if best:
        summary[gname] = best

# ── Cross-group summary ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  CROSS-GROUP SUMMARY — Best single divergence flag per entry group")
print("=" * 70)
print(f"  {'Entry Group':<12} {'Best Flag':<30} {'Δ bps':>9} {'WR_yes':>7} {'N_yes':>6}")
print(f"  {'-'*12} {'-'*30} {'-'*9} {'-'*7} {'-'*6}")
for gname in ENTRY_GROUPS:
    if gname in summary and summary[gname]:
        flag, ny, my, wy, d = summary[gname]
        print(f"  {gname:<12} {flag:<30} {d:>+9.1f} {wy:>6.1f}% {ny:>6}")
    else:
        print(f"  {gname:<12} {'(no result)':<30} {'':>9} {'':>7} {'':>6}")

print("\nDone.")
