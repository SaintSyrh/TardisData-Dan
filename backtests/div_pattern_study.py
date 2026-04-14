import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
YEARS = [2021, 2022, 2023, 2024, 2025]

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)

print(f"Loaded {n:,} bars. Date range: {df.index[0]} → {df.index[-1]}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Cross-TF fast-line divergence
# ─────────────────────────────────────────────────────────────────────────────

def calc_fast_cross_div(fast_short_arr, fast_long_arr, pivot_n=5, lookback_pivots=3):
    """
    Bullish cross-TF fast divergence:
    - fast_short makes a lower low at an OS pivot (fast_short <= 45)
    - fast_long at the same pivot bar is HIGHER than it was at the prior comparable pivot
    - Pivot confirmed real-time at i+pivot_n (no look-ahead)
    Returns bool array, True at the signal bar (i+pivot_n).
    """
    result = np.zeros(n, dtype=bool)
    pivot_lows = []  # (pivot_bar, signal_bar, fs_val, fl_val)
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
            if np.isnan(fl):
                continue
            sig = i + pivot_n
            pivot_lows.append((i, sig, fs, fl))
    for k, (i, sig, fs_i, fl_i) in enumerate(pivot_lows):
        if k == 0:
            continue
        prior = pivot_lows[max(0, k - lookback_pivots): k]
        for j, _, fs_j, fl_j in prior:
            if fs_i < fs_j and fl_i > fl_j:  # short lower low, long higher low
                if sig < n:
                    result[sig] = True
                break
    return result


DIV_PAIRS_FAST = {
    # (short_tf, long_tf): label
    (30,  120): "f30→f120",
    (30,  240): "f30→f240",
    (30,  360): "f30→f360",
    (60,  120): "f60→f120",
    (60,  240): "f60→f240",
    (60,  360): "f60→f360",
    (15,   60): "f15→f60",
    (15,  120): "f15→f120",
    (120, 360): "f120→f360",
}

print("\nComputing cross-TF fast divergence signals...")
fast_div_arrs = {}
for (stf, ltf), lbl in DIV_PAIRS_FAST.items():
    raw_arr = calc_fast_cross_div(
        df[f"fast_{stf}m"].values.astype(float),
        df[f"fast_{ltf}m"].values.astype(float),
        pivot_n=5
    )
    # forward-fill for 10 bars so signal stays active
    filled = np.zeros(n, dtype=bool)
    active_until = -1
    for i in range(n):
        if raw_arr[i]:
            active_until = i + 10  # keep active 10 bars after firing
        filled[i] = i <= active_until
    fast_div_arrs[lbl] = filled
    print(f"  {lbl:<15}  raw_fires={raw_arr.sum():>5}  filled_bars={filled.sum():>7}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Price divergence signals
# ─────────────────────────────────────────────────────────────────────────────

# Safe column accessor — some TFs may not have a div column
def get_div_col(tf):
    col = f"bull_div_{tf}m"
    if col in df.columns:
        return df[col].values > 0
    else:
        print(f"  WARNING: column {col} not found, using zeros")
        return np.zeros(n, dtype=bool)

DIV_PAIRS_PRICE = {
    "p_div_30m":  get_div_col(30),
    "p_div_45m":  get_div_col(45),
    "p_div_60m":  get_div_col(60),
    "p_div_120m": get_div_col(120),
    "p_div_180m": get_div_col(180),
    "p_div_240m": get_div_col(240),
    "p_div_360m": get_div_col(360),
}

p_div_C = (DIV_PAIRS_PRICE["p_div_30m"] | DIV_PAIRS_PRICE["p_div_45m"]  | DIV_PAIRS_PRICE["p_div_60m"])
p_div_D = (DIV_PAIRS_PRICE["p_div_120m"] | DIV_PAIRS_PRICE["p_div_180m"] | DIV_PAIRS_PRICE["p_div_240m"])
p_div_M = DIV_PAIRS_PRICE["p_div_360m"]

print(f"\nPrice div bars — p_div_C: {p_div_C.sum():,}  p_div_D: {p_div_D.sum():,}  p_div_M: {p_div_M.sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Group C OS curl entries
# ─────────────────────────────────────────────────────────────────────────────

OSC_OS = 35.0

def detect_curl_arr(fast_arr, direction, slope_n=2):
    result = np.zeros(n, dtype=bool)
    slp = np.full(n, np.nan)
    slp[slope_n:] = fast_arr[slope_n:] - fast_arr[:-slope_n]
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    in_zone = (fast_arr < OSC_OS) if direction == "up" else (fast_arr > 65)
    turning = (slp > 0) & (slp_prev <= 0) if direction == "up" else (slp < 0) & (slp_prev >= 0)
    curl = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    prev = False
    for i in range(n):
        if curl[i] and not prev:
            result[i] = True
        prev = curl[i]
    return result

c_os_curl = np.zeros(n, dtype=bool)
for tf in [30, 45, 60]:
    c_os_curl |= detect_curl_arr(df[f"fast_{tf}m"].values.astype(float), "up")

entry_bars = np.where(c_os_curl & (np.arange(n) > 1000))[0]
print(f"\nGroup C OS curl entry bars found: {len(entry_bars):,}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Build feature matrix
# ─────────────────────────────────────────────────────────────────────────────

def forward_ret(i, h):
    if i + h >= n:
        return np.nan
    return (close_arr[i + h] / close_arr[i] - 1) * 10000

rows = []
for i in entry_bars:
    row = {
        "bar":     i,
        "year":    df.index[i].year,
        "p_div_C": bool(p_div_C[i]),
        "p_div_D": bool(p_div_D[i]),
        "p_div_M": bool(p_div_M[i]),
    }
    for lbl, arr in fast_div_arrs.items():
        row[f"fd_{lbl}"] = bool(arr[i])
    row["ret_60"]   = forward_ret(i, 60)
    row["ret_240"]  = forward_ret(i, 240)
    row["ret_1440"] = forward_ret(i, 1440)
    rows.append(row)

feat_df = pd.DataFrame(rows).dropna(subset=["ret_240"])
print(f"Total C OS curl entries (with valid 240-bar fwd ret): {len(feat_df):,}")
print(f"Year distribution:\n{feat_df['year'].value_counts().sort_index()}")

all_flags = ["p_div_C", "p_div_D", "p_div_M"] + [f"fd_{lbl}" for lbl in fast_div_arrs]
fd_flags  = [f"fd_{lbl}" for lbl in fast_div_arrs]

# ─────────────────────────────────────────────────────────────────────────────
# Step 5A: Single-flag effect
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Single-flag effect on 240-bar return ===")
print(f"{'Flag':<22} {'N_yes':>6} {'mean_yes':>9} {'WR_yes':>7} {'N_no':>6} {'mean_no':>9} {'WR_no':>7} {'Delta':>8}")
for flag in all_flags:
    yes = feat_df[feat_df[flag] == True]["ret_240"]
    no  = feat_df[feat_df[flag] == False]["ret_240"]
    if len(yes) < 3:
        continue
    print(f"  {flag:<20} {len(yes):>6} {yes.mean():>+9.1f} {(yes>0).mean()*100:>6.1f}% "
          f"{len(no):>6} {no.mean():>+9.1f} {(no>0).mean()*100:>6.1f}%  {yes.mean()-no.mean():>+8.1f}")

# Also show 60-bar and 1440-bar for context
print("\n=== Single-flag effect on 60-bar return ===")
print(f"{'Flag':<22} {'N_yes':>6} {'mean_yes':>9} {'WR_yes':>7} {'N_no':>6} {'mean_no':>9} {'WR_no':>7} {'Delta':>8}")
feat_df2 = pd.DataFrame(rows).dropna(subset=["ret_60"])
for flag in all_flags:
    yes = feat_df2[feat_df2[flag] == True]["ret_60"]
    no  = feat_df2[feat_df2[flag] == False]["ret_60"]
    if len(yes) < 3:
        continue
    print(f"  {flag:<20} {len(yes):>6} {yes.mean():>+9.1f} {(yes>0).mean()*100:>6.1f}% "
          f"{len(no):>6} {no.mean():>+9.1f} {(no>0).mean()*100:>6.1f}%  {yes.mean()-no.mean():>+8.1f}")

print("\n=== Single-flag effect on 1440-bar return ===")
print(f"{'Flag':<22} {'N_yes':>6} {'mean_yes':>9} {'WR_yes':>7} {'N_no':>6} {'mean_no':>9} {'WR_no':>7} {'Delta':>8}")
feat_df3 = pd.DataFrame(rows).dropna(subset=["ret_1440"])
for flag in all_flags:
    yes = feat_df3[feat_df3[flag] == True]["ret_1440"]
    no  = feat_df3[feat_df3[flag] == False]["ret_1440"]
    if len(yes) < 3:
        continue
    print(f"  {flag:<20} {len(yes):>6} {yes.mean():>+9.1f} {(yes>0).mean()*100:>6.1f}% "
          f"{len(no):>6} {no.mean():>+9.1f} {(no>0).mean()*100:>6.1f}%  {yes.mean()-no.mean():>+8.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5B: Divergence stack depth
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Divergence stack depth (how many signals active) → 240-bar return ===")
feat_df["div_count"] = feat_df[all_flags].sum(axis=1)
for cnt in range(0, int(feat_df["div_count"].max()) + 1):
    sub = feat_df[feat_df["div_count"] == cnt]["ret_240"]
    if len(sub) < 3:
        continue
    print(f"  div_count={cnt:>2}  N={len(sub):>5}  mean={sub.mean():>+8.1f}bps  WR={(sub>0).mean()*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5C: Price-div group combinations
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Price divergence group combinations → 240-bar return ===")
for p_c in [False, True]:
    for p_d in [False, True]:
        for p_m in [False, True]:
            mask = (feat_df["p_div_C"]==p_c) & (feat_df["p_div_D"]==p_d) & (feat_df["p_div_M"]==p_m)
            sub = feat_df[mask]["ret_240"]
            if len(sub) < 5:
                continue
            tag = f"C={'Y' if p_c else 'N'} D={'Y' if p_d else 'N'} M={'Y' if p_m else 'N'}"
            print(f"  {tag}  N={len(sub):>5}  mean={sub.mean():>+8.1f}bps  WR={(sub>0).mean()*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5D: Fast-div pairs WITH p_div_D
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Fast-div pair WITH p_div_D: which fast pairs enhance the D-price-div signal? ===")
base_D = feat_df[feat_df["p_div_D"] == True]
print(f"  (Base p_div_D pool: N={len(base_D)}  mean={base_D['ret_240'].mean():>+8.1f}  WR={(base_D['ret_240']>0).mean()*100:>5.1f}%)")
for lbl in fast_div_arrs:
    flag = f"fd_{lbl}"
    yes = base_D[base_D[flag] == True]["ret_240"]
    no  = base_D[base_D[flag] == False]["ret_240"]
    if len(yes) < 3:
        continue
    print(f"  p_div_D + {lbl:<15}  N_yes={len(yes):>4}  mean={yes.mean():>+8.1f}  WR={(yes>0).mean()*100:>5.1f}%  "
          f"vs no-fd: mean={no.mean():>+8.1f}  WR={(no>0).mean()*100:>5.1f}%  Δ={yes.mean()-no.mean():>+8.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5E: Top combos by 240-bar mean return
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Top combos (p_div_D + fast-div flag) by 240-bar mean return (N>=10) ===")
combos = []
# Test p_div_D + each fast-div flag
for fd in fd_flags:
    sub = feat_df[(feat_df["p_div_D"]==True) & (feat_df[fd]==True)]["ret_240"]
    if len(sub) >= 10:
        combos.append(("p_div_D + " + fd, len(sub), sub.mean(), (sub>0).mean()*100))
# Test p_div_D + p_div_M + each fast-div flag
for fd in fd_flags:
    sub = feat_df[(feat_df["p_div_D"]==True) & (feat_df["p_div_M"]==True) & (feat_df[fd]==True)]["ret_240"]
    if len(sub) >= 10:
        combos.append(("p_div_D+M + " + fd, len(sub), sub.mean(), (sub>0).mean()*100))
# Also test p_div_C + p_div_D + each fast-div flag
for fd in fd_flags:
    sub = feat_df[(feat_df["p_div_C"]==True) & (feat_df["p_div_D"]==True) & (feat_df[fd]==True)]["ret_240"]
    if len(sub) >= 10:
        combos.append(("p_div_C+D + " + fd, len(sub), sub.mean(), (sub>0).mean()*100))
# Sort by mean return
combos.sort(key=lambda x: x[2], reverse=True)
for lbl, cnt, mn, wr in combos[:15]:
    print(f"  {lbl:<45}  N={cnt:>4}  mean={mn:>+8.1f}bps  WR={wr:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Step 5F: Year consistency for top 3 combinations
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Year-by-year consistency for top 3 combinations ===")

# Identify top 3 from combos list
top3 = combos[:3]

def parse_combo_mask(lbl_str, fd_flag):
    """Build boolean mask from combo label string."""
    mask = pd.Series([True] * len(feat_df), index=feat_df.index)
    if "p_div_C" in lbl_str:
        mask = mask & (feat_df["p_div_C"] == True)
    if "p_div_D" in lbl_str:
        mask = mask & (feat_df["p_div_D"] == True)
    if "p_div_M" in lbl_str:
        mask = mask & (feat_df["p_div_M"] == True)
    mask = mask & (feat_df[fd_flag] == True)
    return mask

for lbl, cnt, mn, wr in top3:
    # Extract fd_flag from label
    fd_flag = None
    for fd in fd_flags:
        if fd in lbl:
            fd_flag = fd
            break
    if fd_flag is None:
        continue
    mask = parse_combo_mask(lbl, fd_flag)
    sub_all = feat_df[mask]
    print(f"\n  {lbl}  (overall N={cnt}  mean={mn:>+.1f}bps  WR={wr:.1f}%)")
    print(f"  {'Year':<6} {'N':>5} {'mean':>9} {'WR':>7}")
    for yr in sorted(feat_df["year"].unique()):
        sub_yr = sub_all[sub_all["year"] == yr]["ret_240"]
        if len(sub_yr) < 2:
            continue
        print(f"    {yr}  {len(sub_yr):>5}  {sub_yr.mean():>+8.1f}bps  {(sub_yr>0).mean()*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Also show year-by-year for baseline (all C OS curls) and p_div_D
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== Year-by-year baseline: ALL C OS curl entries (ret_240) ===")
print(f"  {'Year':<6} {'N':>5} {'mean':>9} {'WR':>7}")
for yr in sorted(feat_df["year"].unique()):
    sub = feat_df[feat_df["year"] == yr]["ret_240"]
    if len(sub) < 2:
        continue
    print(f"    {yr}  {len(sub):>5}  {sub.mean():>+8.1f}bps  {(sub>0).mean()*100:>5.1f}%")

print("\n=== Year-by-year: p_div_D filter only ===")
sub_D = feat_df[feat_df["p_div_D"] == True]
print(f"  {'Year':<6} {'N':>5} {'mean':>9} {'WR':>7}")
for yr in sorted(feat_df["year"].unique()):
    sub = sub_D[sub_D["year"] == yr]["ret_240"]
    if len(sub) < 2:
        continue
    print(f"    {yr}  {len(sub):>5}  {sub.mean():>+8.1f}bps  {(sub>0).mean()*100:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Extra: two-fast-div flag combinations WITH p_div_D
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== p_div_D + TWO fast-div flags: top combos (N>=8) ===")
two_combos = []
for fd1, fd2 in combinations(fd_flags, 2):
    sub = feat_df[(feat_df["p_div_D"]==True) & (feat_df[fd1]==True) & (feat_df[fd2]==True)]["ret_240"]
    if len(sub) >= 8:
        two_combos.append((f"p_div_D + {fd1} + {fd2}", len(sub), sub.mean(), (sub>0).mean()*100))
two_combos.sort(key=lambda x: x[2], reverse=True)
for lbl, cnt, mn, wr in two_combos[:12]:
    print(f"  {lbl:<65}  N={cnt:>4}  mean={mn:>+8.1f}bps  WR={wr:>5.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*80)
print("SUMMARY")
print("="*80)

baseline_mean = feat_df["ret_240"].mean()
baseline_wr   = (feat_df["ret_240"] > 0).mean() * 100
print(f"\nBaseline (all C OS curls): mean={baseline_mean:>+.1f}bps  WR={baseline_wr:.1f}%  N={len(feat_df)}")

print("\nIndependently useful flags (positive delta vs baseline, N_yes >= 20):")
useful = []
for flag in all_flags:
    yes = feat_df[feat_df[flag] == True]["ret_240"]
    if len(yes) < 20:
        continue
    delta = yes.mean() - baseline_mean
    wr_delta = (yes>0).mean()*100 - baseline_wr
    if delta > 0:
        useful.append((flag, len(yes), yes.mean(), (yes>0).mean()*100, delta))
useful.sort(key=lambda x: x[4], reverse=True)
for flag, cnt, mn, wr, delta in useful:
    print(f"  {flag:<22}  N={cnt:>5}  mean={mn:>+8.1f}bps  WR={wr:>5.1f}%  Δ_mean={delta:>+7.1f}bps")

print("\nBest single-layer stack (p_div_D alone):")
sub_pd = feat_df[feat_df["p_div_D"]==True]["ret_240"]
print(f"  p_div_D  N={len(sub_pd)}  mean={sub_pd.mean():>+.1f}bps  WR={(sub_pd>0).mean()*100:.1f}%  Δ={sub_pd.mean()-baseline_mean:>+.1f}bps")

if combos:
    print("\nBest multi-signal stack:")
    lbl, cnt, mn, wr = combos[0]
    print(f"  {lbl}  N={cnt}  mean={mn:>+.1f}bps  WR={wr:.1f}%  Δ_over_baseline={mn-baseline_mean:>+.1f}bps")
    if len(combos) > 1:
        lbl2, cnt2, mn2, wr2 = combos[1]
        print(f"  {lbl2}  N={cnt2}  mean={mn2:>+.1f}bps  WR={wr2:.1f}%  Δ_over_baseline={mn2-baseline_mean:>+.1f}bps")
    if len(combos) > 2:
        lbl3, cnt3, mn3, wr3 = combos[2]
        print(f"  {lbl3}  N={cnt3}  mean={mn3:>+.1f}bps  WR={wr3:.1f}%  Δ_over_baseline={mn3-baseline_mean:>+.1f}bps")

print("\nDone.")
