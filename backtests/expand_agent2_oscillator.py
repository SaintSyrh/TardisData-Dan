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

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
TIMEOUT_7D = 10080
WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
OUT = Path("./backtests/output/expand_agent2")
OUT.mkdir(parents=True, exist_ok=True)

print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars | {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr = df.index
n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high), "slow_above": slow > high}
    lb = 12 * 60
    sl = np.full(n, np.nan)
    sl[lb:] = fast[lb:] - fast[:-lb]
    osc[tf]["slope_12h"] = sl

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

crosses_sh = {}  # slow×high crosses
crosses_fs = {}  # fast×slow crosses
for tf in [60, 120, 180, 240, 360]:
    s, h, g, f = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"], osc[tf]["fast"]
    crosses_sh[tf] = {"bull": cross_above(s, h), "bear": cross_below(s, h), "gap": g}
    crosses_fs[tf] = {"bull": cross_above(f, s), "bear": cross_below(f, s)}

def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined_simulate(le, lx, se, sx, timeout=TIMEOUT_7D):
    tl = simulate(le, lx, "long", timeout)
    ts = simulate(se, sx, "short", timeout)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0, "avg": 0, "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy = len(df_t) / N_YEARS
    wr = (df_t["net_bps"] > 0).mean() * 100
    avg = df_t["net_bps"].mean()
    ann = avg / 10000 * tpy * 100
    std = df_t["net_bps"].std()
    sh = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"]>0).mean()*100, "ann": g_avg/10000*len(g)*100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sh,3), "by_year": by_yr}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m):
    if m["n"] == 0: return
    py = pos_years(m)
    star = " ★" if m["sharpe"] > 1.0 else ""
    print(f"  {m['label']:<65} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  [{py}/5]{star}")

base_long_exit = crosses_sh[360]["bear"]
base_short_exit = crosses_sh[360]["bull"]
high_360_midrange = (osc[360]["high"] >= 38) & (osc[360]["high"] <= 55)

# ─────────────────────────────────────────────────────────────────────────────
# BASELINE S7 (360m slow×high, gap≥0.5, 7D timeout)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("BASELINE S7 — 360m slow×high cross, gap≥0.5, 7D timeout")
print("="*80)

gap_360 = osc[360]["gap"]
b_long_entry  = crosses_sh[360]["bull"] & (gap_360 >= 0.5)
b_short_entry = crosses_sh[360]["bear"] & (gap_360 >= 0.5)
b_trades = combined_simulate(b_long_entry, base_long_exit, b_short_entry, base_short_exit)
bm = metrics(b_trades, "S7 Baseline [long+short]")
prow(bm)
b_long_trades  = [t for t in b_trades if t["direction"] == "long"]
b_short_trades = [t for t in b_trades if t["direction"] == "short"]
prow(metrics(b_long_trades,  "  → LONG only"))
prow(metrics(b_short_trades, "  → SHORT only"))

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 1: FAST×SLOW MOMENTUM CROSS (HIGHER TFs)
# Fire when fast oscillator crosses slow oscillator (momentum shift within band)
# vs slow×high cross on baseline
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("STRATEGY 1 — Fast×Slow momentum cross (higher TFs: 60,120,180,240,360m)")
print("  Logic: fast crosses slow upward = bullish momentum, downward = bearish")
print("  Exit: opposite fast×slow cross on same TF")
print("="*80)

for tf in [60, 120, 180, 240, 360]:
    f_cross_bull = crosses_fs[tf]["bull"]
    f_cross_bear = crosses_fs[tf]["bear"]
    f  = osc[tf]["fast"]
    sl = osc[tf]["slow"]

    # Raw cross
    tl = simulate(f_cross_bull, f_cross_bear, "long")
    ts = simulate(f_cross_bear, f_cross_bull, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_trades = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_trades, f"1a. f×s cross {tf}m [long+short]"))
    prow(metrics(tl, f"     → LONG (f crosses above s on {tf}m)"))
    prow(metrics(ts, f"     → SHORT (f crosses below s on {tf}m)"))

    # With gap filter: |fast-slow| >= 1.0 (meaningful separation before cross)
    gap_fs = np.abs(f - sl)
    bull_gap = f_cross_bull & (np.roll(gap_fs, 1) >= 1.0)
    bear_gap = f_cross_bear & (np.roll(gap_fs, 1) >= 1.0)
    tl2 = simulate(bull_gap, f_cross_bear, "long")
    ts2 = simulate(bear_gap, f_cross_bull, "short")
    for t in tl2: t["direction"] = "long"
    for t in ts2: t["direction"] = "short"
    all2 = sorted(tl2 + ts2, key=lambda x: x["entry_bar"])
    prow(metrics(all2, f"1b. f×s cross {tf}m + prev gap≥1.0 [long+short]"))

    # Combined: fast×slow cross AND slow×high aligned (slow > high for bull)
    sh_aligned_bull = crosses_sh[360]["bull"] if tf != 360 else f_cross_bull
    sh_aligned_bear = crosses_sh[360]["bear"] if tf != 360 else f_cross_bear
    if tf != 360:
        combined_bull = f_cross_bull & (osc[360]["slow"] > osc[360]["high"])
        combined_bear = f_cross_bear & (osc[360]["slow"] < osc[360]["high"])
        tl3 = simulate(combined_bull, f_cross_bear, "long")
        ts3 = simulate(combined_bear, f_cross_bull, "short")
        for t in tl3: t["direction"] = "long"
        for t in ts3: t["direction"] = "short"
        all3 = sorted(tl3 + ts3, key=lambda x: x["entry_bar"])
        prow(metrics(all3, f"1c. f×s cross {tf}m + 360m slow>high aligned [long+short]"))
    print()

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 2: GROUP OS/OB STATE FILTERS
# Group B TFs {7m,10m,15m}: os_frac_B = fraction with fast<35 (significant for SHORT r=+0.23)
# Group C TFs {30m,45m,60m}: os_frac_C = fraction with fast<35
# Apply as additional filters on S7 baseline 360m cross
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("STRATEGY 2 — Group OS/OB state filters on S7 baseline")
print("  Group B {7m,10m,15m}: os_frac_B = fraction with fast<35")
print("  Group C {30m,45m,60m}: os_frac_C = fraction with fast<35")
print("  Group D {120m,180m,240m}: os_frac_D = fraction with fast<35")
print("  LONG filter: Group C mostly NOT oversold (os_frac_C < 0.5)")
print("  SHORT filter: Group B mostly oversold (os_frac_B > 0.5)")
print("="*80)

GROUP_B = [7, 10, 15]
GROUP_C = [30, 45, 60]
GROUP_D = [120, 180, 240]

# Compute group OS fractions
def os_frac(tfs, threshold=35):
    arr = np.stack([osc[tf]["fast"] for tf in tfs], axis=1)
    return (arr < threshold).mean(axis=1)

def ob_frac(tfs, threshold=65):
    arr = np.stack([osc[tf]["fast"] for tf in tfs], axis=1)
    return (arr > threshold).mean(axis=1)

os_frac_B = os_frac(GROUP_B)
os_frac_C = os_frac(GROUP_C)
os_frac_D = os_frac(GROUP_D)
ob_frac_B = ob_frac(GROUP_B)
ob_frac_C = ob_frac(GROUP_C)

# Baseline entries (S7)
base_bull = crosses_sh[360]["bull"] & (gap_360 >= 0.5)
base_bear = crosses_sh[360]["bear"] & (gap_360 >= 0.5)

print("\n--- 2a: LONG filter os_frac_C, SHORT filter os_frac_B ---")
for lthresh in [0.34, 0.5, 0.67]:
    for sthresh in [0.34, 0.5, 0.67]:
        l_entry = base_bull & (os_frac_C < lthresh)
        s_entry = base_bear & (os_frac_B > sthresh)
        tl = simulate(l_entry, base_long_exit, "long")
        ts = simulate(s_entry, base_short_exit, "short")
        for t in tl: t["direction"] = "long"
        for t in ts: t["direction"] = "short"
        all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
        label = f"2a. S7 + C_os<{lthresh:.2f}(L) B_os>{sthresh:.2f}(S)"
        prow(metrics(all_t, label))

print("\n--- 2b: SHORT only — Group B oversold filter ---")
for sthresh in [0.34, 0.5, 0.67, 1.0]:
    s_entry = base_bear & (os_frac_B > sthresh) if sthresh < 1.0 else base_bear & (os_frac_B >= 1.0)
    ts = simulate(s_entry, base_short_exit, "short")
    prow(metrics(ts, f"2b. S7 SHORT + B_os>{sthresh:.2f} [n={len(ts)}]"))

print("\n--- 2c: LONG only — Group C NOT oversold ---")
for lthresh in [0.34, 0.5, 0.67]:
    l_entry = base_bull & (os_frac_C < lthresh)
    tl = simulate(l_entry, base_long_exit, "long")
    prow(metrics(tl, f"2c. S7 LONG + C_os<{lthresh:.2f}"))

print("\n--- 2d: Group D (120-240m) OS/OB state filters ---")
for sthresh in [0.34, 0.5, 0.67]:
    # SHORT: Group D also in OS territory (slow macro oversold = short squeeze potential?)
    s_entry = base_bear & (os_frac_D > sthresh)
    ts = simulate(s_entry, base_short_exit, "short")
    prow(metrics(ts, f"2d. S7 SHORT + D_os>{sthresh:.2f}"))
    # LONG: Group D NOT oversold
    l_entry = base_bull & (os_frac_D < sthresh)
    tl = simulate(l_entry, base_long_exit, "long")
    prow(metrics(tl, f"2d. S7 LONG + D_os<{sthresh:.2f}"))

print("\n--- 2e: OB filter for SHORT (Group B overbought at S7 bear cross) ---")
for sthresh in [0.34, 0.5, 0.67]:
    s_entry = base_bear & (ob_frac_B > sthresh)
    ts = simulate(s_entry, base_short_exit, "short")
    prow(metrics(ts, f"2e. S7 SHORT + B_ob>{sthresh:.2f}"))
# Baseline SHORT for reference
prow(metrics(b_short_trades, "2e. S7 SHORT baseline (no group filter)"))

print("\n--- 2f: Combined LONG + SHORT with best filters ---")
l_entry_best = base_bull & (os_frac_C < 0.5)
s_entry_best = base_bear & (os_frac_B > 0.5)
tl = simulate(l_entry_best, base_long_exit, "long")
ts = simulate(s_entry_best, base_short_exit, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_best2 = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_best2, "2f. S7 + C_os<0.5(L) + B_os>0.5(S) [combined]"))
prow(metrics(tl, "   → LONG leg"))
prow(metrics(ts, "   → SHORT leg"))

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 3: VOLATILITY-ADJUSTED GAP (gap_relative = gap / fast_value)
# Normalizes the gap signal: gap=0.5 when fast=62 vs fast=30 are very different
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("STRATEGY 3 — Volatility-adjusted gap: gap_relative = |slow - high| / fast")
print("  Rationale: gap=0.5 when fast=62 is weaker signal than gap=0.5 when fast=30")
print("  Test thresholds: 0.006, 0.008, 0.012, 0.015, 0.020")
print("="*80)

fast_360 = osc[360]["fast"]
slow_360 = osc[360]["slow"]
high_360 = osc[360]["high"]
gap_abs   = np.abs(slow_360 - high_360)
# Avoid division by zero
fast_safe = np.where(fast_360 > 0, fast_360, 1.0)
gap_rel   = gap_abs / fast_safe

# Also try gap / (fast * (1 - fast/100)) — variance-normalized (beta-like denominator)
fast_var_norm = fast_360 * (1 - fast_360 / 100)
fast_var_safe = np.where(fast_var_norm > 0.1, fast_var_norm, 0.1)
gap_var_rel   = gap_abs / fast_var_safe

print("\n--- 3a: gap_relative = |slow-high|/fast, thresholds ---")
for thresh in [0.004, 0.006, 0.008, 0.012, 0.015, 0.020]:
    bull = cross_above(slow_360, high_360) & (gap_rel >= thresh)
    bear = cross_below(slow_360, high_360) & (gap_rel >= thresh)
    tl = simulate(bull, base_long_exit, "long")
    ts = simulate(bear, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_t, f"3a. gap_rel≥{thresh:.3f} [long+short]"))
    prow(metrics(tl, f"     → LONG"))
    prow(metrics(ts, f"     → SHORT"))

print("\n--- 3b: gap_var_relative = |slow-high|/(fast*(1-fast/100)) ---")
for thresh in [0.01, 0.02, 0.04, 0.06, 0.10]:
    bull = cross_above(slow_360, high_360) & (gap_var_rel >= thresh)
    bear = cross_below(slow_360, high_360) & (gap_var_rel >= thresh)
    tl = simulate(bull, base_long_exit, "long")
    ts = simulate(bear, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_t, f"3b. gap_var_rel≥{thresh:.3f} [long+short]"))

print("\n--- 3c: gap_relative combined with Group B/C filters (best of S2+S3) ---")
for g_thresh in [0.006, 0.008, 0.012]:
    bull = cross_above(slow_360, high_360) & (gap_rel >= g_thresh) & (os_frac_C < 0.5)
    bear = cross_below(slow_360, high_360) & (gap_rel >= g_thresh) & (os_frac_B > 0.5)
    tl = simulate(bull, base_long_exit, "long")
    ts = simulate(bear, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_t, f"3c. gap_rel≥{g_thresh:.3f}+C_os<0.5(L)+B_os>0.5(S)"))

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 4: FAST OSCILLATOR CROSS FROM EXTREME (EXHAUSTION REVERSAL)
# LONG: fast_360m crosses from below 30 (OS) back above 35 (recovery)
# SHORT: fast_360m crosses from above 70 (OB) back below 65 (rejection)
# "Exhaustion reversal" — catching the turn after extreme move
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("STRATEGY 4 — Exhaustion reversal: fast_360m exits extreme zone")
print("  LONG:  fast crosses from OS (<30) back above 35 — recovery signal")
print("  SHORT: fast crosses from OB (>70) back below 65 — rejection signal")
print("="*80)

f360 = osc[360]["fast"]
f360_prev = np.roll(f360, 1)

# Long reversal: was in OS (<30 at t-1), now rises above 35
long_rev_base = (f360_prev < 30) & (f360 >= 35)
# Short reversal: was in OB (>70 at t-1), now falls below 65
short_rev_base = (f360_prev > 70) & (f360 <= 65)

# Also try look-back window variants (was in OS in last N bars)
def was_in_zone_recently(arr, threshold, above, lookback):
    """True if arr was above/below threshold in the past `lookback` bars."""
    result = np.zeros(n, dtype=bool)
    for k in range(1, lookback + 1):
        shifted = np.roll(arr, k)
        if above:
            result |= (shifted > threshold)
        else:
            result |= (shifted < threshold)
    return result

print("\n--- 4a: Pure exhaustion reversal (fast exits extreme zone, 1-bar lookback) ---")
# Exit: opposite reversal signal
tl = simulate(long_rev_base, short_rev_base, "long")
ts = simulate(short_rev_base, long_rev_base, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_t, "4a. Exhaust reversal 360m [long+short] exit=opp reversal"))
prow(metrics(tl, "     → LONG (f crosses OS<30 → ≥35)"))
prow(metrics(ts, "     → SHORT (f crosses OB>70 → ≤65)"))

# Use 7D timeout exit instead of opposite signal
tl2 = simulate(long_rev_base, base_long_exit, "long")
ts2 = simulate(short_rev_base, base_short_exit, "short")
for t in tl2: t["direction"] = "long"
for t in ts2: t["direction"] = "short"
all_t2 = sorted(tl2 + ts2, key=lambda x: x["entry_bar"])
prow(metrics(all_t2, "4a. Exhaust reversal + 7D timeout + sh360 exit [long+short]"))
prow(metrics(tl2, "     → LONG"))
prow(metrics(ts2, "     → SHORT"))

print("\n--- 4b: Wider OS/OB zones ---")
for os_enter, os_exit, ob_enter, ob_exit in [(25,30,75,70), (20,30,80,70), (30,38,62,55)]:
    l_rev = (f360_prev < os_enter) & (f360 >= os_exit)
    s_rev = (f360_prev > ob_enter) & (f360 <= ob_exit)
    tl = simulate(l_rev, base_long_exit, "long")
    ts = simulate(s_rev, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_t, f"4b. f<{os_enter}→≥{os_exit}(L) f>{ob_enter}→≤{ob_exit}(S) +7D exit"))
    prow(metrics(tl, f"     → LONG (f<{os_enter}→≥{os_exit})"))
    prow(metrics(ts, f"     → SHORT (f>{ob_enter}→≤{ob_exit})"))

print("\n--- 4c: Exhaustion reversal + slow×high alignment ---")
# LONG: fast exits OS AND slow > high (bull structure confirmed)
slow_above_high = slow_360 > high_360
slow_below_high = slow_360 < high_360
l_rev_aligned = long_rev_base & slow_above_high
s_rev_aligned = short_rev_base & slow_below_high
tl = simulate(l_rev_aligned, base_long_exit, "long")
ts = simulate(s_rev_aligned, base_short_exit, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_t, "4c. Exhaust rev + slow>high aligned [long+short]"))
prow(metrics(tl, "     → LONG (f exits OS + slow above high)"))
prow(metrics(ts, "     → SHORT (f exits OB + slow below high)"))

# Without alignment
l_rev_noalign = long_rev_base & slow_below_high  # reversal AGAINST structure
s_rev_noalign = short_rev_base & slow_above_high
tl2 = simulate(l_rev_noalign, base_long_exit, "long")
ts2 = simulate(s_rev_noalign, base_short_exit, "short")
for t in tl2: t["direction"] = "long"
for t in ts2: t["direction"] = "short"
all_t2 = sorted(tl2 + ts2, key=lambda x: x["entry_bar"])
prow(metrics(all_t2, "4c. Exhaust rev COUNTER-structure [long+short]"))

print("\n--- 4d: Multi-bar lookback — was in OS/OB in last N bars ---")
for lb in [3, 6, 12, 24]:
    was_os = was_in_zone_recently(f360, 30, above=False, lookback=lb)
    was_ob = was_in_zone_recently(f360, 70, above=True,  lookback=lb)
    # Now fast has recovered / rejected
    l_lb = was_os & (f360 >= 35) & (f360_prev < 35)   # crosses 35 from below
    s_lb = was_ob & (f360 <= 65) & (f360_prev > 65)   # crosses 65 from above
    tl = simulate(l_lb, base_long_exit, "long")
    ts = simulate(s_lb, base_short_exit, "short")
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
    prow(metrics(all_t, f"4d. Was OS/OB within last {lb}h, now exits zone [long+short]"))

print("\n--- 4e: Reversal + Group filter combination ---")
# LONG: fast exits OS + Group C not oversold
# SHORT: fast exits OB + Group B oversold
l_rev_grp = long_rev_base & (os_frac_C < 0.5)
s_rev_grp = short_rev_base & (os_frac_B > 0.5)
tl = simulate(l_rev_grp, base_long_exit, "long")
ts = simulate(s_rev_grp, base_short_exit, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_t, "4e. Exhaust rev + C_os<0.5(L) + B_os>0.5(S)"))
prow(metrics(tl, "     → LONG"))
prow(metrics(ts, "     → SHORT"))

# ─────────────────────────────────────────────────────────────────────────────
# STRATEGY 5: COMBINED BEST — Exhaustion reversal OR S7 baseline with group filters
# Trying to get a higher-frequency combined signal
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*80)
print("STRATEGY 5 — Combined best signals (union of reversal + S7 with group filters)")
print("="*80)

# S7 with group filters
s7_long_filt  = base_bull & (os_frac_C < 0.5)
s7_short_filt = base_bear & (os_frac_B > 0.5)

# S7 with gap_rel filter
s7_long_rel  = base_bull & (gap_rel >= 0.008)
s7_short_rel = base_bear & (gap_rel >= 0.008)

# Reversal alone
l_rev = long_rev_base
s_rev = short_rev_base

# Union: S7 + reversal
l_union = s7_long_filt | l_rev
s_union = s7_short_filt | s_rev
tl = simulate(l_union, base_long_exit, "long")
ts = simulate(s_union, base_short_exit, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_t, "5a. Union: S7+grp_filter OR exhaust_rev [long+short]"))
prow(metrics(tl, "     → LONG"))
prow(metrics(ts, "     → SHORT"))

# Triple combination: S7 baseline + gap_rel + group filters
l_triple = base_bull & (gap_rel >= 0.008) & (os_frac_C < 0.5)
s_triple = base_bear & (gap_rel >= 0.008) & (os_frac_B > 0.5)
tl = simulate(l_triple, base_long_exit, "long")
ts = simulate(s_triple, base_short_exit, "short")
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
all_t = sorted(tl + ts, key=lambda x: x["entry_bar"])
prow(metrics(all_t, "5b. Triple: S7 + gap_rel≥0.008 + group_filters"))
prow(metrics(tl, "     → LONG"))
prow(metrics(ts, "     → SHORT"))

# Best S7 short + reversal long
tl_rev_only = simulate(l_rev, base_long_exit, "long")
ts_s7_filt  = simulate(s7_short_filt, base_short_exit, "short")
for t in tl_rev_only: t["direction"] = "long"
for t in ts_s7_filt:  t["direction"] = "short"
all_hybrid = sorted(tl_rev_only + ts_s7_filt, key=lambda x: x["entry_bar"])
prow(metrics(all_hybrid, "5c. Hybrid: LONG=reversal, SHORT=S7+grp_filter"))
prow(metrics(tl_rev_only, "     → LONG (reversal)"))
prow(metrics(ts_s7_filt,  "     → SHORT (S7+grp)"))

print("\n" + "="*80)
print("RUN COMPLETE")
print("="*80)
