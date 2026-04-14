"""
reversal_chain_study.py — Sequential propagation of fast oscillator reversals across timeframes.

Hypothesis: After a Group A (3m/5m) OS curl fires in full cascade alignment (B+C+D+Macro all OS),
the reversal propagates upward through the timeframe chain. Tracking this propagation reveals
whether entering at Group A and riding to Group C/D outperforms single-TF entry.

Parts:
  1. Chain propagation success rates (conditional probabilities)
  2. Failed cascade analysis — what distinguishes abort vs propagation
  3. Mid-chain entry (wait for Group B confirmation)
  4. TF-by-TF recovery speed and sequence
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
from backtests.cascade_backtest import build_group_signals, build_entry_mask, GROUP_ORDER, CONTEXT_FOR_UPGRADE

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS = 5.3
WARMUP = 1000

OSC_OB = 65.0
OSC_OS = 35.0

GROUPS = {
    "A"    : [3, 5],
    "B"    : [7, 10, 15],
    "C"    : [30, 45, 60],
    "D"    : [120, 180, 240],
    "Macro": [360],
}

# Timeout windows in bars (1 bar = 1 minute)
T_B    = 360    # 6H
T_C    = 1440   # 24H
T_D    = 4320   # 72H
T_Macro= 10080  # 7 days

print("=" * 70)
print("REVERSAL CHAIN STUDY — Loading data...")
print("=" * 70)

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n   = len(close_arr)
ts  = df.index
print(f"  Loaded {n:,} bars  ({ts[0]} → {ts[-1]})")

# ─────────────────────────────────────────────
# Build signals
# ─────────────────────────────────────────────
print("\nBuilding group signals...")
os_curls, ob_curls, os_frac = build_group_signals(df)

# Full alignment mask: B+C+D+Macro all OS (fraction = 1.0)
full_ctx_mask = build_entry_mask(os_frac, ["B", "C", "D", "Macro"], strictness=1.0).values
entry_curl_A  = os_curls["A"].values

# Convert to numpy arrays for speed
ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

# Individual TF fast values for feature extraction
fast_cols = {}
for g, tfs in GROUPS.items():
    for tf in tfs:
        col = f"fast_{tf}m"
        if col in df.columns:
            fast_cols[col] = df[col].values

# ATR for context
# Approximate ATR using 15m high/low from 1m close
close_series = df["close"]
df15 = close_series.resample("15min", label="right", closed="right").agg(
    high="max", low="min", close="last"
).dropna()
prev_ = df15["close"].shift(1)
tr_   = pd.concat([
    df15["high"] - df15["low"],
    (df15["high"] - prev_).abs(),
    (df15["low"]  - prev_).abs(),
], axis=1).max(axis=1)
atr15 = tr_.ewm(span=14, adjust=False).mean()
atr_arr = atr15.reindex(df.index, method="ffill").values

print("  Signals built.")

# ─────────────────────────────────────────────
# Collect all Group A curl events in full alignment
# ─────────────────────────────────────────────
print("\nCollecting Group A curl events in full cascade alignment...")

events = []  # list of dict per event

for i in range(WARMUP, n - T_Macro - 1):
    if not entry_curl_A[i]:
        continue
    if not full_ctx_mask[i]:
        continue

    ep = close_arr[i]
    at = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0

    # Entry features
    fast_a_val  = np.nanmean([fast_cols[f"fast_{tf}m"][i] for tf in GROUPS["A"] if f"fast_{tf}m" in fast_cols])
    fast_b_val  = np.nanmean([fast_cols[f"fast_{tf}m"][i] for tf in GROUPS["B"] if f"fast_{tf}m" in fast_cols])
    fast_360_val= fast_cols.get("fast_360m", np.full(n, np.nan))[i]
    b_os_frac   = os_frac_arr["B"][i]

    # Group B os_frac trend: declining? (compare t vs t-30)
    prev30 = max(0, i - 30)
    b_os_frac_30ago = os_frac_arr["B"][prev30]
    b_frac_declining = (b_os_frac < b_os_frac_30ago)

    # Look-forward window
    window = min(T_Macro, n - i - 1)
    future_ob_B    = ob_curl_arr["B"][i+1 : i+1+min(T_B, window)]
    future_ob_C    = ob_curl_arr["C"][i+1 : i+1+min(T_C, window)]
    future_ob_D    = ob_curl_arr["D"][i+1 : i+1+min(T_D, window)]
    future_ob_Macro= ob_curl_arr["Macro"][i+1 : i+1+min(T_Macro, window)]

    reached_B    = bool(future_ob_B.any())
    reached_C    = bool(future_ob_C.any())
    reached_D    = bool(future_ob_D.any())
    reached_Macro= bool(future_ob_Macro.any())

    # Bar offset at which each group first reached OB curl
    b_bar_offset = int(np.argmax(future_ob_B))     if reached_B     else None
    c_bar_offset = int(np.argmax(future_ob_C))     if reached_C     else None
    d_bar_offset = int(np.argmax(future_ob_D))     if reached_D     else None
    m_bar_offset = int(np.argmax(future_ob_Macro)) if reached_Macro else None

    # fast_360m at entry and look-forward min (deterioration check)
    if "fast_360m" in fast_cols:
        f360_future  = fast_cols["fast_360m"][i : i + min(T_B, window)]
        f360_min_6h  = float(np.nanmin(f360_future))
        f360_entry   = float(fast_360_val)
        f360_depth   = f360_entry - f360_min_6h   # positive = deteriorated further
    else:
        f360_entry = f360_min_6h = f360_depth = np.nan

    # Momentum at entry: price change over last 30 bars
    p30 = close_arr[max(0, i-30)]
    momentum_30 = (ep / p30 - 1) * 10000 if p30 > 0 else 0.0

    # Group A recovery speed: bars until fast_3m OR fast_5m > 35
    a_recovery_bar = None
    for j in range(1, min(60, window)):  # check within 1H
        a_fast_vals = [fast_cols[f"fast_{tf}m"][i+j] for tf in GROUPS["A"] if f"fast_{tf}m" in fast_cols]
        if any(v > OSC_OS for v in a_fast_vals if not np.isnan(v)):
            a_recovery_bar = j
            break

    events.append({
        "bar_i"             : i,
        "entry_price"       : ep,
        "atr"               : at,
        "fast_a_val"        : fast_a_val,
        "fast_b_val"        : fast_b_val,
        "fast_360m"         : f360_entry,
        "f360_depth"        : f360_depth,
        "b_os_frac"         : b_os_frac,
        "b_frac_declining"  : b_frac_declining,
        "momentum_30"       : momentum_30,
        "reached_B"         : reached_B,
        "reached_C"         : reached_C,
        "reached_D"         : reached_D,
        "reached_Macro"     : reached_Macro,
        "b_bar_offset"      : b_bar_offset,
        "c_bar_offset"      : c_bar_offset,
        "d_bar_offset"      : d_bar_offset,
        "m_bar_offset"      : m_bar_offset,
        "a_recovery_bar"    : a_recovery_bar,
    })

ev = pd.DataFrame(events)
print(f"  Total Group A curl events in full alignment: {len(ev)}")

if ev.empty:
    print("  No events found — exiting.")
    sys.exit(0)

# ─────────────────────────────────────────────
# PART 1 — Chain propagation success rates
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 1 — Chain Propagation Success Rates")
print("=" * 70)

N = len(ev)
n_B     = ev["reached_B"].sum()
n_C     = ev["reached_C"].sum()
n_D     = ev["reached_D"].sum()
n_Macro = ev["reached_Macro"].sum()

# Sequential conditional probabilities
p_B_given_A     = n_B / N
# P(C | B reached)
ev_B = ev[ev["reached_B"]]
p_C_given_B     = ev_B["reached_C"].mean() if len(ev_B) > 0 else 0
ev_BC = ev_B[ev_B["reached_C"]]
p_D_given_C     = ev_BC["reached_D"].mean() if len(ev_BC) > 0 else 0
ev_BCD = ev_BC[ev_BC["reached_D"]]
p_Macro_given_D = ev_BCD["reached_Macro"].mean() if len(ev_BCD) > 0 else 0

# Full chain (all 4 reached)
n_full_chain = ev[ev["reached_B"] & ev["reached_C"] & ev["reached_D"] & ev["reached_Macro"]].shape[0]

print(f"\n  Total events (Group A curl, full B+C+D+Macro alignment): {N}")
print(f"\n  Chain propagation rates:")
print(f"    P(B OB curl within 6H  | A curl)   : {p_B_given_A*100:.1f}%  ({n_B}/{N})")
print(f"    P(C OB curl within 24H | B reached) : {p_C_given_B*100:.1f}%  ({ev_B['reached_C'].sum()}/{len(ev_B)})")
print(f"    P(D OB curl within 72H | C reached) : {p_D_given_C*100:.1f}%  ({ev_BC['reached_D'].sum()}/{len(ev_BC)})")
print(f"    P(Macro OB curl w/in 7d| D reached) : {p_Macro_given_D*100:.1f}%  ({ev_BCD['reached_Macro'].sum()}/{len(ev_BCD)})")
print(f"\n  Full A→B→C→D→Macro chain: {n_full_chain}/{N} = {n_full_chain/N*100:.1f}%")
print(f"\n  Cumulative chain reach rates (from A curl):")
print(f"    Reach B     : {n_B/N*100:.1f}%")
print(f"    Reach C     : {n_C/N*100:.1f}%")
print(f"    Reach D     : {n_D/N*100:.1f}%")
print(f"    Reach Macro : {n_Macro/N*100:.1f}%")

# Average time to reach each group (given reached)
def mean_hours(col):
    vals = ev[col].dropna()
    return vals.mean() / 60 if len(vals) > 0 else np.nan

print(f"\n  Avg time to reach (given reached):")
if n_B > 0:
    print(f"    Reach B     : {ev[ev['reached_B']]['b_bar_offset'].mean()/60:.1f}H")
if n_C > 0:
    print(f"    Reach C     : {ev[ev['reached_C']]['c_bar_offset'].mean()/60:.1f}H")
if n_D > 0:
    print(f"    Reach D     : {ev[ev['reached_D']]['d_bar_offset'].mean()/60:.1f}H")
if n_Macro > 0:
    print(f"    Reach Macro : {ev[ev['reached_Macro']]['m_bar_offset'].mean()/60:.1f}H")

# ─────────────────────────────────────────────
# PART 2 — Failed cascade analysis
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 2 — Failed Cascade Analysis (Chain Aborts at B vs Propagates to D)")
print("=" * 70)

# "Failed at B" = never reached B OB curl within 6H
failed_B = ev[~ev["reached_B"]].copy()
# "Succeeded to D+" = reached B AND reached D
success_D = ev[ev["reached_B"] & ev["reached_D"]].copy()

print(f"\n  Failed at B  : {len(failed_B)} events")
print(f"  Success to D+: {len(success_D)} events")

def compare_feature(col, failed, success, label):
    f_val = failed[col].mean()
    s_val = success[col].mean()
    print(f"    {label:<30} Failed={f_val:+.3f}   Success={s_val:+.3f}   Δ={s_val-f_val:+.3f}")

print(f"\n  Feature comparison (Failed at B vs Success to D+):")
compare_feature("fast_a_val",      failed_B, success_D, "fast_A value at entry")
compare_feature("fast_b_val",      failed_B, success_D, "fast_B value at entry")
compare_feature("fast_360m",       failed_B, success_D, "fast_360m at entry")
compare_feature("f360_depth",      failed_B, success_D, "fast_360m depth (6H deterioration)")
compare_feature("b_os_frac",       failed_B, success_D, "Group B OS fraction at entry")
compare_feature("momentum_30",     failed_B, success_D, "Momentum (30-bar, bps)")
compare_feature("atr",             failed_B, success_D, "ATR at entry")

# b_frac_declining comparison
fb_dec = failed_B["b_frac_declining"].mean() * 100
sd_dec = success_D["b_frac_declining"].mean() * 100
print(f"    {'B_frac declining at entry':<30} Failed={fb_dec:.1f}%   Success={sd_dec:.1f}%")

# fast_360m deterioration
print(f"\n  Group B OS fraction distribution:")
print(f"    Failed at B  : mean={failed_B['b_os_frac'].mean():.3f}  median={failed_B['b_os_frac'].median():.3f}")
print(f"    Success to D+: mean={success_D['b_os_frac'].mean():.3f}  median={success_D['b_os_frac'].median():.3f}")

print(f"\n  fast_360m depth (further below entry within 6H):")
print(f"    Failed at B  : mean={failed_B['f360_depth'].mean():.2f}  (positive = deteriorated more)")
print(f"    Success to D+: mean={success_D['f360_depth'].mean():.2f}")

# Breakdown: what fraction of "failed at B" had declining B OS fraction?
print(f"\n  Declining B OS fraction (was it already recovering before entry?):")
print(f"    Failed at B  — B_frac declining: {failed_B['b_frac_declining'].mean()*100:.1f}%")
print(f"    Success to D+ — B_frac declining: {success_D['b_frac_declining'].mean()*100:.1f}%")

# fast_A depth (lower = deeper OS = better conviction?)
print(f"\n  Fast_A depth at entry (lower = deeper OS):")
bins = [0, 10, 20, 30, 35]
for lo, hi in zip(bins, bins[1:]):
    f_pct = ((failed_B["fast_a_val"] >= lo) & (failed_B["fast_a_val"] < hi)).mean() * 100
    s_pct = ((success_D["fast_a_val"] >= lo) & (success_D["fast_a_val"] < hi)).mean() * 100
    print(f"    fast_A in [{lo:2d},{hi:2d}):  Failed={f_pct:.1f}%  Success={s_pct:.1f}%")

# ─────────────────────────────────────────────
# PART 3 — Mid-chain entry (Group B confirmation)
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 3 — Mid-chain Entry (Wait for Group B Confirmation within 4H)")
print("=" * 70)

# For each Group A curl event, check if within 4H (240 bars) ANY Group B TF fast > 35
# (any B TF crosses back above OS → B fraction starting recovery)
B_TF_COLS = [f"fast_{tf}m" for tf in GROUPS["B"] if f"fast_{tf}m" in fast_cols]
CONFIRM_WINDOW = 240  # 4H

confirmed_events = []
for _, row in ev.iterrows():
    i = int(row["bar_i"])
    confirm_bar = None
    for j in range(1, min(CONFIRM_WINDOW, n - i - 1)):
        # Any B TF fast > 35
        b_vals = [fast_cols[c][i+j] for c in B_TF_COLS]
        if any(v > OSC_OS for v in b_vals if not np.isnan(v)):
            confirm_bar = j
            break
    confirmed_events.append(confirm_bar)

ev["confirm_bar"] = confirmed_events
ev["confirmed"] = ev["confirm_bar"].notna()

# Count confirmation rate
n_confirmed = ev["confirmed"].sum()
print(f"\n  Group A curl events with B confirmation within 4H: {n_confirmed}/{N} = {n_confirmed/N*100:.1f}%")

# For confirmed events: use confirm_bar as effective entry offset
# Compare outcomes: same-bar entry vs confirmed entry
# Use reached_B/C/D/Macro as outcome proxy (identical since we're looking at the same event)
# The real question: does confirmation filter out failed cascades?

# Among confirmed — outcome rates
ev_confirmed = ev[ev["confirmed"]]
ev_unconfirmed = ev[~ev["confirmed"]]

print(f"\n  Outcome rates — Confirmed (B recovery within 4H) vs All:")
for grp, col in [("B", "reached_B"), ("C", "reached_C"), ("D", "reached_D"), ("Macro", "reached_Macro")]:
    all_r   = ev[col].mean() * 100
    conf_r  = ev_confirmed[col].mean() * 100 if len(ev_confirmed) > 0 else 0
    unconfd = ev_unconfirmed[col].mean() * 100 if len(ev_unconfirmed) > 0 else 0
    print(f"    Reach {grp:<5}: All={all_r:.1f}%  Confirmed={conf_r:.1f}%  Unconfirmed={unconfd:.1f}%")

# Confirmation improves precision?
print(f"\n  Confirmation filter precision (reach B):")
if len(ev_confirmed) > 0:
    print(f"    Confirmed events    : {ev_confirmed['reached_B'].mean()*100:.1f}% reach B  (n={len(ev_confirmed)})")
if len(ev_unconfirmed) > 0:
    print(f"    Unconfirmed events  : {ev_unconfirmed['reached_B'].mean()*100:.1f}% reach B  (n={len(ev_unconfirmed)})")
print(f"    All events          : {ev['reached_B'].mean()*100:.1f}% reach B")

# Entry delay cost: avg confirm_bar delay for confirmed events
if len(ev_confirmed) > 0:
    avg_delay = ev_confirmed["confirm_bar"].mean()
    print(f"\n  Avg confirmation delay: {avg_delay:.1f} bars ({avg_delay/60:.2f}H)")
    # For confirmed events that reached B: how much of the move was missed?
    conf_reached_B = ev_confirmed[ev_confirmed["reached_B"]]
    if len(conf_reached_B) > 0:
        # B reached at b_bar_offset bars; entry was at confirm_bar → remaining bars = b_bar_offset - confirm_bar
        conf_reached_B = conf_reached_B.copy()
        conf_reached_B["bars_remaining_to_B"] = conf_reached_B["b_bar_offset"] - conf_reached_B["confirm_bar"]
        pct_remaining = (conf_reached_B["bars_remaining_to_B"] > 0).mean() * 100
        avg_remaining = conf_reached_B["bars_remaining_to_B"].mean()
        print(f"  Confirmed events reaching B: {len(conf_reached_B)}")
        print(f"    Pct where B still not reached at confirm: {pct_remaining:.1f}%")
        print(f"    Avg bars from confirm to B OB curl: {avg_remaining:.1f} ({avg_remaining/60:.2f}H)")

# ─────────────────────────────────────────────
# PART 4 — TF-by-TF recovery speed and sequence
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 4 — TF-by-TF Recovery Speed and Sequence")
print("=" * 70)

# Track: which group OB curls FIRST, SECOND, etc.
# And: does Group A recovery within 1H predict full cascade success?

# For each event, find the first OB curl bar for each group
# Use the raw ob_curl arrays and the event bar

group_windows = {"A": T_B, "B": T_B, "C": T_C, "D": T_D, "Macro": T_Macro}

first_curl_bars = {g: [] for g in GROUP_ORDER}

for _, row in ev.iterrows():
    i = int(row["bar_i"])
    for g in GROUP_ORDER:
        win = min(group_windows.get(g, T_Macro), n - i - 1)
        future = ob_curl_arr[g][i+1 : i+1+win]
        if future.any():
            first_curl_bars[g].append(int(np.argmax(future)) + 1)
        else:
            first_curl_bars[g].append(None)

for g in GROUP_ORDER:
    ev[f"first_ob_{g}"] = first_curl_bars[g]

# Most common sequence: rank groups by their first OB curl bar
def rank_recovery(row):
    ranked = []
    for g in GROUP_ORDER:
        v = row.get(f"first_ob_{g}")
        ranked.append((g, v if v is not None else 999999))
    ranked.sort(key=lambda x: x[1])
    return "→".join([r[0] for r in ranked])

ev["recovery_seq"] = ev.apply(rank_recovery, axis=1)

seq_counts = ev["recovery_seq"].value_counts()
print(f"\n  Top 10 most common recovery sequences (across all {N} events):")
for seq, cnt in seq_counts.head(10).items():
    print(f"    {seq:<30} {cnt:>4} events  ({cnt/N*100:.1f}%)")

# Inversion rate: A does NOT recover first
a_first = ev["recovery_seq"].str.startswith("A").mean() * 100
print(f"\n  Group A recovers first: {a_first:.1f}%")
print(f"  Group A does NOT recover first (inversion): {100-a_first:.1f}%")

# Group A recovery within 1H (60 bars) → predict full cascade success?
ev["a_1h_recovery"] = ev["a_recovery_bar"].notna() & (ev["a_recovery_bar"] <= 60)

a1h = ev[ev["a_1h_recovery"]]
a_slow = ev[~ev["a_1h_recovery"]]
print(f"\n  Group A recovery speed (exits OS within 1H):")
print(f"    Fast A (within 1H): {len(a1h)} events")
print(f"    Slow A (>1H or none): {len(a_slow)} events")

print(f"\n  Fast vs Slow A recovery — cascade outcomes:")
for grp, col in [("B", "reached_B"), ("C", "reached_C"), ("D", "reached_D"), ("Macro", "reached_Macro")]:
    fast_r = a1h[col].mean() * 100  if len(a1h) > 0 else 0
    slow_r = a_slow[col].mean() * 100 if len(a_slow) > 0 else 0
    print(f"    Reach {grp:<5}: Fast_A={fast_r:.1f}%  Slow_A={slow_r:.1f}%  Δ={fast_r-slow_r:+.1f}pp")

# Avg recovery bar for Group A
a_rec_vals = ev["a_recovery_bar"].dropna()
if len(a_rec_vals) > 0:
    print(f"\n  Group A avg recovery bar: {a_rec_vals.mean():.1f} bars ({a_rec_vals.mean()/60:.2f}H)")
    print(f"  Group A % recovering within 1H: {(a_rec_vals <= 60).mean()*100:.1f}%")
    print(f"  Group A % recovering within 30m: {(a_rec_vals <= 30).mean()*100:.1f}%")

# Recovery speed for each group (given reached)
print(f"\n  Avg OB curl timing by group (given reached, hours):")
for g in GROUP_ORDER:
    col = f"first_ob_{g}"
    reached = ev[ev[col].notna()]
    if len(reached) > 0:
        avg_h = reached[col].mean() / 60
        med_h = reached[col].median() / 60
        pct   = len(reached) / N * 100
        print(f"    {g:<5}: {avg_h:5.1f}H avg  {med_h:5.1f}H median  (reached in {pct:.1f}% of events)")

# ─────────────────────────────────────────────
# SUMMARY CROSS-TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY — Key Findings")
print("=" * 70)

print(f"""
  Dataset : {N} Group A OS curl events in full B+C+D+Macro cascade alignment
  Period  : {ts[WARMUP]} → {ts[-1]}

  CHAIN PROPAGATION (Part 1):
    A→B (within 6H)  : {p_B_given_A*100:.1f}%
    B→C (within 24H) : {p_C_given_B*100:.1f}%  (conditional on B reached)
    C→D (within 72H) : {p_D_given_C*100:.1f}%  (conditional on C reached)
    D→Macro (w/ 7d)  : {p_Macro_given_D*100:.1f}%  (conditional on D reached)
    Full A→Macro chain: {n_full_chain/N*100:.1f}%

  FAILED vs SUCCESS DISTINGUISHING FEATURES (Part 2):
    Events failing at B : {len(failed_B)} ({len(failed_B)/N*100:.1f}%)
    Events reaching D+  : {len(success_D)} ({len(success_D)/N*100:.1f}%)

  MID-CHAIN ENTRY (Part 3):
    B-confirmation rate (within 4H): {n_confirmed/N*100:.1f}%
    Confirmed → reach B: {ev_confirmed['reached_B'].mean()*100:.1f}%
    All events → reach B: {ev['reached_B'].mean()*100:.1f}%

  RECOVERY SEQUENCE (Part 4):
    Most common sequence: {seq_counts.index[0] if len(seq_counts) > 0 else 'N/A'}
    A recovers first: {a_first:.1f}%
    Fast A (1H) → reach D: {a1h['reached_D'].mean()*100:.1f}%
    Slow A      → reach D: {a_slow['reached_D'].mean()*100:.1f}%
""")

print("Done.")
