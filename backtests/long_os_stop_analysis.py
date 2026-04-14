"""
long_os_stop_analysis.py — Post-stop forward path analysis

Core question: when the OS+cross_120m signal stops us out, was the stop correct?
  - "Real stop": price kept falling — the stop protected capital
  - "False stop": price reversed up and hit our target anyway — we got shaken out

If most stops are false, the stop level is wrong, not the trade idea.
If most stops are real, the entry is wrong.

Analyses:
  A — Forward path after stop: max gain, max loss, recovery rate (N bars: 30m, 1H, 2H, 4H, 8H, 1D, 2D, 3D)
  B — Recovery classification: what % of stops recover above entry price within 3D?
  C — "Phantom profit" analysis: if we had held through the stop, what was the actual P&L?
  D — Conditions at stop-out: what is fast_120m / slow_120m / osCount at the moment of stop?
      Compare false-stop vs real-stop conditions
  E — Decision tree: predict false stop vs real stop from conditions at entry + stop bar
  F — Oscillator state at stop bar: was the episode still active? Was fast_120m still below high_120m?
  G — Would holding have eventually triggered a proper EXIT (slow cross) or TIMEOUT?
      i.e., if we removed the stop entirely, what happens to stopped trades?
  H — Plot: price paths after stop, false vs real, with entry and stop levels marked
  I — Optimal hold-through: what stop threshold (in ATR) would have converted X% of false stops?
"""

import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ATR_MULT = 2.0
OS_LEVEL = 35.0
BARS_3D  = 4320

OUT_DIR = "./output/long_os_stop_analysis"
os.makedirs(OUT_DIR, exist_ok=True)
plt.style.use("dark_background")

# ─────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators...")
osc = compute_all(raw, [1,3,5,7,10,15,30,45,60,120,180,240,360])
close_arr = osc["close"].to_numpy(dtype=float)
atr_arr   = _compute_atr(osc["close"]).to_numpy(dtype=float)
n = len(close_arr)
print(f"  Bars: {n:,}")

def get(col):
    return osc[col].to_numpy(dtype=float) if col in osc.columns else np.full(n, np.nan)

fast120 = get("fast_120m"); slow120 = get("slow_120m"); high120 = get("high_120m")
fast60  = get("fast_60m");  high60  = get("high_60m")
fast30  = get("fast_30m");  high30  = get("high_30m")
fast240 = get("fast_240m"); high240 = get("high_240m")
fast360 = get("fast_360m"); high360 = get("high_360m")
os_count = get("osCount");  ema_lc   = get("emaLongCount")
ema200   = osc["close"].ewm(span=200, adjust=False).mean().to_numpy(dtype=float)

# Episode detection
episode_id = np.full(n, -1, dtype=int)
ep, in_ep = 0, False
for i in range(n):
    if np.isnan(fast120[i]):
        if in_ep: in_ep = False; ep += 1
        continue
    if fast120[i] < OS_LEVEL:
        if not in_ep: in_ep = True
        episode_id[i] = ep
    else:
        if in_ep: in_ep = False; ep += 1

# Cross detection
cross120 = np.zeros(n, dtype=bool)
for i in range(1, n):
    if not any(np.isnan([fast120[i], high120[i], fast120[i-1], high120[i-1]])):
        cross120[i] = (fast120[i-1] <= high120[i-1]) and (fast120[i] > high120[i])

# ─────────────────────────────────────────────────────
# SIMULATE FULL SIGNAL — collect all trades with full exit detail
# ─────────────────────────────────────────────────────

print("Simulating all trades...")
trades = []
ep_last = -1

for i in range(1, n):
    ep_i = episode_id[i]
    if ep_i < 0 or ep_i == ep_last or not cross120[i]:
        continue
    at = atr_arr[i]
    if np.isnan(at) or at <= 0: continue

    ep_last  = ep_i
    entry_px = close_arr[i]
    stop_px  = entry_px - at * ATR_MULT

    # Context at entry
    entry_ctx = {
        "entry_bar"     : i,
        "entry_px"      : entry_px,
        "stop_px"       : stop_px,
        "atr_at_entry"  : at,
        "atr_bps"       : at / entry_px * 10000,
        "fast120_entry" : fast120[i],
        "high120_entry" : high120[i],
        "gap_entry"     : fast120[i] - high120[i],
        "fast240_entry" : fast240[i],
        "fast360_entry" : fast360[i],
        "osCount_entry" : os_count[i],
        "emaLC_entry"   : ema_lc[i],
        "bull_regime"   : float(close_arr[i] > ema200[i]),
        "ep_id"         : ep_i,
    }

    # Run exit loop
    exit_bar = exit_px = net_bps = exit_type = None
    fast120_at_stop = slow120_at_stop = osCount_at_stop = None
    episode_still_active = still_below_high = None

    for j in range(i + 1, min(i + BARS_3D + 1, n)):
        cur  = close_arr[j]
        hold = j - i

        if cur <= stop_px:
            net_bps  = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            exit_bar = j
            exit_px  = cur
            exit_type = "STOP"
            # Oscillator state at moment of stop
            fast120_at_stop  = fast120[j]
            slow120_at_stop  = slow120[j]
            osCount_at_stop  = os_count[j]
            episode_still_active = float(episode_id[j] == ep_i)
            still_below_high     = float(fast120[j] < high120[j]) if not np.isnan(fast120[j]+high120[j]) else np.nan
            break

        f0, f1 = fast120[j-1], fast120[j]
        s0, s1 = slow120[j-1], slow120[j]
        if not any(np.isnan([f0,f1,s0,s1])):
            if f0 >= s0 and f1 < s1:
                net_bps  = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                exit_bar = j; exit_px = cur; exit_type = "EXIT"
                break

        if hold >= BARS_3D:
            net_bps  = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            exit_bar = j; exit_px = cur; exit_type = "TIMEOUT"
            break

    if exit_bar is None: continue

    trades.append({
        **entry_ctx,
        "exit_bar"           : exit_bar,
        "exit_px"            : exit_px,
        "net_bps"            : net_bps,
        "exit_type"          : exit_type,
        "hold_bars"          : exit_bar - i,
        "fast120_at_stop"    : fast120_at_stop,
        "slow120_at_stop"    : slow120_at_stop,
        "osCount_at_stop"    : osCount_at_stop,
        "episode_active_at_stop"  : episode_still_active,
        "still_below_high_at_stop": still_below_high,
    })

df = pd.DataFrame(trades)
print(f"  Total trades: {len(df)}")
stops = df[df["exit_type"] == "STOP"].copy()
non_stops = df[df["exit_type"] != "STOP"].copy()
print(f"  Stops: {len(stops)}  |  Non-stops (EXIT+TIMEOUT): {len(non_stops)}")

# ─────────────────────────────────────────────────────
# A — FORWARD PATH AFTER STOP
# For each stopped trade, compute price path for 3 days after stop
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("A — Forward path after stop fires")
print("="*65)

fwd_windows = [30, 60, 120, 240, 480, 1440, 2880, BARS_3D]
fwd_labels  = ["30m","1H","2H","4H","8H","1D","2D","3D"]

fwd_max_gain  = {lb: [] for lb in fwd_labels}  # max price gain from entry after stop
fwd_max_loss  = {lb: [] for lb in fwd_labels}
fwd_above_entry = {lb: [] for lb in fwd_labels}  # did price recover above entry?

for _, row in stops.iterrows():
    sb  = int(row["exit_bar"])   # bar where stop fired
    ep  = row["entry_px"]
    sp  = row["stop_px"]

    for lb, wb in zip(fwd_labels, fwd_windows):
        end = min(sb + wb, n)
        path = close_arr[sb: end]
        if len(path) < 2:
            fwd_max_gain[lb].append(np.nan)
            fwd_max_loss[lb].append(np.nan)
            fwd_above_entry[lb].append(np.nan)
            continue
        # From ENTRY price perspective (did we miss a profit?)
        gain_from_entry = (path.max() / ep - 1.0) * 10000.0 * LEVERAGE
        loss_from_entry = (path.min() / ep - 1.0) * 10000.0 * LEVERAGE
        above_entry     = float(path.max() > ep)
        fwd_max_gain[lb].append(gain_from_entry)
        fwd_max_loss[lb].append(loss_from_entry)
        fwd_above_entry[lb].append(above_entry)

print(f"\n  N stopped trades: {len(stops)}")
print(f"\n  {'Window':>4}  {'% recover>entry':>16}  {'med max gain (bps)':>19}  {'med max loss (bps)':>19}  {'% gain > 500bps':>16}")
print("  " + "-"*80)
for lb in fwd_labels:
    gains = np.array(fwd_max_gain[lb])
    above = np.array(fwd_above_entry[lb])
    mg    = np.nanmedian(gains)
    ml    = np.nanmedian(fwd_max_loss[lb])
    pct_a = np.nanmean(above) * 100
    pct_g = np.nanmean(gains > 500) * 100
    print(f"  {lb:>4}  {pct_a:>15.1f}%  {mg:>+18.0f}  {ml:>+18.0f}  {pct_g:>15.1f}%")

# ─────────────────────────────────────────────────────
# B — RECOVERY CLASSIFICATION
# False stop = price recovers above entry within 3D after stop
# Real stop  = price never recovers above entry within 3D
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("B — False stop vs real stop classification")
print("="*65)

recovery_flags = []
phantom_profits = []   # if we had held past stop, what was peak gain?
held_exit_types = []   # if we had held: EXIT, TIMEOUT, or still-falling?
held_bps        = []   # P&L if we'd held through to slow_120m cross or 3D timeout

for _, row in stops.iterrows():
    sb  = int(row["exit_bar"])
    ep  = row["entry_px"]
    ib  = int(row["entry_bar"])
    sp  = row["stop_px"]

    # Check if price recovers above entry within 3D of stop
    fwd_end  = min(sb + BARS_3D, n)
    fwd_path = close_arr[sb: fwd_end]
    recovered = bool(fwd_path.max() > ep) if len(fwd_path) > 1 else False
    recovery_flags.append(recovered)

    # Peak gain from entry if we had held (max from entry to 3D from entry)
    hold_end  = min(ib + BARS_3D + 1, n)
    full_path = close_arr[ib: hold_end]
    peak_bps  = (full_path.max() / ep - 1.0) * 10000.0 * LEVERAGE if len(full_path) > 1 else 0
    phantom_profits.append(peak_bps)

    # If we had held through the stop: what exit would have triggered?
    held_bps_val  = None
    held_xt       = "STILL_FALLING"
    for j in range(sb + 1, min(ib + BARS_3D + 1, n)):
        cur  = close_arr[j]
        hold = j - ib
        f0, f1 = fast120[j-1], fast120[j]
        s0, s1 = slow120[j-1], slow120[j]
        if not any(np.isnan([f0,f1,s0,s1])):
            if f0 >= s0 and f1 < s1:
                held_bps_val = (cur / ep - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                held_xt = "EXIT"
                break
        if hold >= BARS_3D:
            held_bps_val = (cur / ep - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            held_xt = "TIMEOUT"
            break
    if held_bps_val is None:
        # check final price
        final = close_arr[min(ib + BARS_3D, n-1)]
        held_bps_val = (final / ep - 1.0) * 10000.0 * LEVERAGE - FEE_BPS

    held_bps.append(held_bps_val)
    held_exit_types.append(held_xt)

stops = stops.copy()
stops["recovered"]    = recovery_flags
stops["phantom_peak"] = phantom_profits
stops["held_bps"]     = held_bps
stops["held_exit"]    = held_exit_types

false_stops = stops[stops["recovered"] == True]
real_stops  = stops[stops["recovered"] == False]

print(f"\n  Total stops: {len(stops)}")
print(f"  False stops (price recovered above entry within 3D): {len(false_stops)} ({len(false_stops)/len(stops)*100:.1f}%)")
print(f"  Real stops  (price never recovered above entry):     {len(real_stops)} ({len(real_stops)/len(stops)*100:.1f}%)")

print(f"\n  False stop phantom profits (if held through):")
print(f"    Median peak MFE from entry:  {false_stops['phantom_peak'].median():+.0f} bps")
print(f"    Mean peak MFE from entry:    {false_stops['phantom_peak'].mean():+.0f} bps")
print(f"    % with peak MFE > 500 bps:  {(false_stops['phantom_peak'] > 500).mean()*100:.0f}%")
print(f"    % with peak MFE > 1000 bps: {(false_stops['phantom_peak'] > 1000).mean()*100:.0f}%")

print(f"\n  Real stop phantom profits (if held through):")
print(f"    Median peak MFE from entry:  {real_stops['phantom_peak'].median():+.0f} bps")
print(f"    % with peak MFE > 500 bps:  {(real_stops['phantom_peak'] > 500).mean()*100:.0f}%")

print(f"\n  If we had held all stops through to exit/timeout:")
print(f"    False stops — held P&L breakdown:")
for xt in ["EXIT","TIMEOUT","STILL_FALLING"]:
    sub = false_stops[false_stops["held_exit"]==xt]
    if len(sub):
        print(f"      {xt:14s}: N={len(sub):3d}  avg held bps={sub['held_bps'].mean():+.0f}  "
              f"WR={( sub['held_bps']>0).mean()*100:.0f}%")

print(f"\n    Real stops — held P&L breakdown:")
for xt in ["EXIT","TIMEOUT","STILL_FALLING"]:
    sub = real_stops[real_stops["held_exit"]==xt]
    if len(sub):
        print(f"      {xt:14s}: N={len(sub):3d}  avg held bps={sub['held_bps'].mean():+.0f}  "
              f"WR={( sub['held_bps']>0).mean()*100:.0f}%")

# ─────────────────────────────────────────────────────
# C — WHAT WOULD HAVE HAPPENED IF WE HELD THROUGH ALL STOPS?
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("C — No-stop simulation: what if we never stopped out?")
print("="*65)

def sim_no_stop():
    trades_ns = []
    ep_last = -1
    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last or not cross120[i]:
            continue
        at = atr_arr[i]
        if np.isnan(at) or at <= 0: continue
        ep_last  = ep_i
        entry_px = close_arr[i]

        # Exit: slow_120m cross OR 3D timeout — NO stop
        xj = None; pnl = None; xt = None
        for j in range(i + 1, min(i + BARS_3D + 1, n)):
            cur = close_arr[j]
            hold = j - i
            f0,f1 = fast120[j-1], fast120[j]
            s0,s1 = slow120[j-1], slow120[j]
            if not any(np.isnan([f0,f1,s0,s1])):
                if f0 >= s0 and f1 < s1:
                    pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                    xj = j; xt = "EXIT"; break
            if hold >= BARS_3D:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                xj = j; xt = "TIMEOUT"; break

        if xj is None: continue
        trades_ns.append({"entry_bar":i,"exit_bar":xj,"net_bps":pnl,"exit_type":xt,
                           "hold_bars":xj-i,"entry_px":entry_px})
    return trades_ns

ns_trades = sim_no_stop()
df_ns = pd.DataFrame(ns_trades)
df_ns = df_ns[df_ns["net_bps"].notna()]

ns_wr  = (df_ns["net_bps"] > 0).mean() * 100
ns_avg = df_ns["net_bps"].mean()
ns_ann = ((1 + ns_avg/10000.0)**(len(df_ns)/N_YEARS) - 1.0) * 100

print(f"\n  No-stop (EXIT or 3D timeout only):")
print(f"    N={len(df_ns)}  WR={ns_wr:.1f}%  avg={ns_avg:+.0f} bps  annual={ns_ann:+.1f}%")
print(f"\n  Exit breakdown:")
for xt in ["EXIT","TIMEOUT"]:
    sub = df_ns[df_ns["exit_type"]==xt]
    wr_ = (sub["net_bps"]>0).mean()*100 if len(sub) else 0
    avg_= sub["net_bps"].mean() if len(sub) else 0
    print(f"    {xt:8s}: N={len(sub):3d} ({len(sub)/len(df_ns)*100:.0f}%)  WR={wr_:.0f}%  avg={avg_:+.0f} bps")

# ─────────────────────────────────────────────────────
# D — CONDITIONS AT STOP BAR: false vs real comparison
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("D — Oscillator conditions at stop bar: false vs real stops")
print("="*65)

features_stop = ["fast120_at_stop","slow120_at_stop","osCount_at_stop",
                 "episode_active_at_stop","still_below_high_at_stop"]
features_entry = ["fast120_entry","gap_entry","osCount_entry","emaLC_entry",
                  "bull_regime","atr_bps","fast360_entry"]

all_features = features_entry + features_stop
feat_labels = {
    "fast120_at_stop"        : "fast_120m at stop bar",
    "slow120_at_stop"        : "slow_120m at stop bar",
    "osCount_at_stop"        : "osCount at stop bar",
    "episode_active_at_stop" : "episode still active at stop",
    "still_below_high_at_stop": "fast_120m still below high_120m at stop",
    "fast120_entry"          : "fast_120m at entry",
    "gap_entry"              : "fast-high gap at entry",
    "osCount_entry"          : "osCount at entry",
    "emaLC_entry"            : "emaLongCount at entry",
    "bull_regime"            : "bull regime (close>EMA200)",
    "atr_bps"                : "ATR in bps at entry",
    "fast360_entry"          : "fast_360m at entry",
}

print(f"\n  {'Feature':42s}  {'False stops':>12}  {'Real stops':>12}  {'Diff':>8}")
print("  " + "-"*78)
for feat in all_features:
    if feat not in stops.columns: continue
    fs_med = false_stops[feat].median() if feat in false_stops else np.nan
    rs_med = real_stops[feat].median()  if feat in real_stops  else np.nan
    diff   = fs_med - rs_med
    lbl    = feat_labels.get(feat, feat)
    print(f"  {lbl:42s}  {fs_med:>12.2f}  {rs_med:>12.2f}  {diff:>+8.2f}")

# ─────────────────────────────────────────────────────
# E — DECISION TREE: predict false stop vs real stop
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("E — Decision tree: what predicts a false stop?")
print("="*65)

tree_features = [f for f in all_features if f in stops.columns]
X = stops[tree_features].copy()
y = stops["recovered"].astype(int)

# Fill NaN with median
for col in X.columns:
    X[col] = X[col].fillna(X[col].median())

from sklearn.tree import DecisionTreeClassifier, export_text
clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
clf.fit(X, y)

print(f"\n  Decision tree accuracy: {clf.score(X,y)*100:.1f}%")
print(f"  Base rate (% false stops): {y.mean()*100:.1f}%")
print(f"\n  Feature importances:")
imp = sorted(zip(tree_features, clf.feature_importances_), key=lambda x: -x[1])
for feat, fi in imp:
    if fi > 0.01:
        print(f"    {feat_labels.get(feat,feat):42s}  {fi:.3f}")

print(f"\n  Decision tree rules:")
print(export_text(clf, feature_names=tree_features, max_depth=3))

# ─────────────────────────────────────────────────────
# F — EPISODE STATE AT STOP
# ─────────────────────────────────────────────────────

print("="*65)
print("F — Was the 120m OS episode still active when we got stopped?")
print("="*65)

ep_active  = stops[stops["episode_active_at_stop"] == 1.0]
ep_dead    = stops[stops["episode_active_at_stop"] == 0.0]
print(f"\n  Episode active at stop:  {len(ep_active)} ({len(ep_active)/len(stops)*100:.1f}%)")
print(f"  Episode ended at stop:   {len(ep_dead)}  ({len(ep_dead)/len(stops)*100:.1f}%)")
print(f"\n  False stop rates:")
print(f"    When episode still active: {ep_active['recovered'].mean()*100:.1f}% false stops")
print(f"    When episode ended:        {ep_dead['recovered'].mean()*100:.1f}% false stops")

# fast_120m still below high_120m at stop bar
still_below = stops[stops["still_below_high_at_stop"] == 1.0]
already_above = stops[stops["still_below_high_at_stop"] == 0.0]
print(f"\n  fast_120m vs high_120m at stop bar:")
print(f"    Still below high_120m (cross reversed): {len(still_below)} ({len(still_below)/len(stops)*100:.1f}%)")
print(f"      → False stop rate: {still_below['recovered'].mean()*100:.1f}%")
print(f"      → Phantom peak MFE median: {still_below['phantom_peak'].median():+.0f} bps")
print(f"    Already above high_120m (cross held):  {len(already_above)} ({len(already_above)/len(stops)*100:.1f}%)")
print(f"      → False stop rate: {already_above['recovered'].mean()*100:.1f}%")
print(f"      → Phantom peak MFE median: {already_above['phantom_peak'].median():+.0f} bps")

# ─────────────────────────────────────────────────────
# G — SELECTIVE NO-STOP: only skip stop when episode still active
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("G — Conditional stop: skip stop if fast_120m episode still active")
print("="*65)
print("  Rule: take the stop ONLY if the 120m OS episode has ended at stop bar")
print("  If episode still active → hold, let EXIT or timeout decide")

def sim_conditional_stop(condition="episode_active"):
    """
    Run original signal but with conditional stop logic.
    condition: 'episode_active' = skip stop if still in OS episode
               'still_below'   = skip stop if fast_120m still below high_120m
               'both'          = skip if either condition holds
    """
    trades_cs = []
    ep_last = -1

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0 or ep_i == ep_last or not cross120[i]:
            continue
        at = atr_arr[i]
        if np.isnan(at) or at <= 0: continue
        ep_last  = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT

        exit_bar = exit_px = net_bps = exit_type = None

        for j in range(i + 1, min(i + BARS_3D + 1, n)):
            cur  = close_arr[j]
            hold = j - i

            # Conditional stop check
            if cur <= stop_px:
                ep_j = episode_id[j]
                f120j = fast120[j]; h120j = high120[j]

                ep_still   = (ep_j == ep_i)
                below_high = (not np.isnan(f120j + h120j)) and (f120j < h120j)

                take_stop = False
                if condition == "episode_active":
                    take_stop = not ep_still       # take stop only if episode ended
                elif condition == "still_below":
                    take_stop = not below_high     # take stop only if cross has reversed
                elif condition == "both":
                    take_stop = (not ep_still) and (not below_high)
                elif condition == "either":
                    take_stop = (not ep_still) or (not below_high)
                else:
                    take_stop = True

                if take_stop:
                    net_bps   = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                    exit_bar  = j; exit_px = cur; exit_type = "STOP"; break
                # else: don't stop — continue holding

            f0,f1 = fast120[j-1], fast120[j]
            s0,s1 = slow120[j-1], slow120[j]
            if not any(np.isnan([f0,f1,s0,s1])):
                if f0 >= s0 and f1 < s1:
                    net_bps  = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                    exit_bar = j; exit_px = cur; exit_type = "EXIT"; break

            if hold >= BARS_3D:
                net_bps  = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                exit_bar = j; exit_px = cur; exit_type = "TIMEOUT"; break

        if exit_bar is None: continue
        trades_cs.append({"entry_bar":i,"exit_bar":exit_bar,"net_bps":net_bps,
                           "exit_type":exit_type,"hold_bars":exit_bar-i})
    return trades_cs

def show_cond(label, tl):
    if not tl: print(f"  {label}: 0 trades"); return
    df_ = pd.DataFrame(tl); df_ = df_[df_["net_bps"].notna()]
    nn  = len(df_)
    wr  = (df_["net_bps"]>0).mean()*100
    sr  = (df_["exit_type"]=="STOP").mean()*100
    an  = ((1+df_["net_bps"].mean()/10000.0)**(nn/N_YEARS)-1.0)*100
    print(f"  {label:52s}  N={nn:3d}  WR={wr:5.1f}%  stop={sr:5.1f}%  annual={an:+7.1f}%")
    for xt in ["STOP","EXIT","TIMEOUT"]:
        sub = df_[df_["exit_type"]==xt]
        if len(sub):
            w_ = (sub["net_bps"]>0).mean()*100
            a_ = sub["net_bps"].mean()
            print(f"    {xt:8s}: N={len(sub):3d} ({len(sub)/nn*100:.0f}%)  WR={w_:.0f}%  avg={a_:+.0f} bps")

show_cond("A — Baseline (always stop)",      trades)
print()
show_cond("G1 — Skip stop if episode active",   sim_conditional_stop("episode_active"))
show_cond("G2 — Skip stop if below high_120m",  sim_conditional_stop("still_below"))
show_cond("G3 — Skip stop if BOTH conditions",  sim_conditional_stop("both"))
show_cond("G4 — Skip stop if EITHER condition", sim_conditional_stop("either"))
show_cond("G5 — Never stop (EXIT+timeout only)",ns_trades)

# ─────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────

print("\nGenerating plots...")

# ── Plot 1: False stop vs real stop price paths after stop ──
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

PLOT_BARS = BARS_3D
STEP = 10

def plot_post_stop_paths(ax, sub_df, color, title):
    medians = []
    for _, row in sub_df.iterrows():
        sb  = int(row["exit_bar"])
        ep  = row["entry_px"]
        end = min(sb + PLOT_BARS, n)
        path = close_arr[sb: end]
        if len(path) < 2: continue
        ys = ((path / ep) - 1.0) * 100.0  # % from entry price (not stop price)
        xs = np.arange(len(ys))
        ax.plot(xs, ys, color=color, alpha=0.06, lw=0.5)
        medians.append(ys)

    if medians:
        ml  = max(len(p) for p in medians)
        g   = np.full((len(medians), ml), np.nan)
        for k, p in enumerate(medians): g[k,:len(p)] = p
        med = np.nanmedian(g, axis=0)
        p25 = np.nanpercentile(g, 25, axis=0)
        p75 = np.nanpercentile(g, 75, axis=0)
        xs  = np.arange(ml)
        ax.plot(xs, med, color=color, lw=2.5, label=f"Median (N={len(medians)})")
        ax.fill_between(xs, p25, p75, color=color, alpha=0.12)

    ax.axhline(0, color="white", lw=1.2, alpha=0.7, label="Entry price")
    # Mark stop level (typical)
    stop_level = -(ATR_MULT * 32 / 10000) * 100 * LEVERAGE  # approx
    ax.axhline(stop_level, color="#ff8844", lw=1.0, linestyle="--", alpha=0.6, label="≈Stop level")
    ax.set_title(title, color="white", fontsize=11, pad=10)
    ax.set_xlabel("Bars after stop fires", color="white")
    ax.set_ylabel("Price change from ENTRY price (%)", color="white")
    ax.legend(fontsize=9)
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

plot_post_stop_paths(axes[0], false_stops, "#44ff88",
    f"FALSE Stops ({len(false_stops)} trades)\nPrice recovered above entry within 3D")
plot_post_stop_paths(axes[1], real_stops,  "#ff4444",
    f"REAL Stops ({len(real_stops)} trades)\nPrice never recovered above entry within 3D")

fig.suptitle("OS+cross_120m — Post-Stop Price Paths\n(measured from ENTRY price, stop fires at ~-3.2%)",
             color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/post_stop_paths.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

# ── Plot 2: Phantom profit distribution (false stops only) ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

axes[0].hist(false_stops["phantom_peak"].dropna(), bins=25, color="#44ff88", alpha=0.8, edgecolor="#0d0d0d")
axes[0].axvline(false_stops["phantom_peak"].median(), color="yellow", lw=2, linestyle="--",
                label=f"Median: {false_stops['phantom_peak'].median():+.0f} bps")
axes[0].axvline(0, color="white", lw=1)
axes[0].set_title("FALSE stops: Peak MFE from entry (bps)\n(what we missed by being stopped)", color="white")
axes[0].set_xlabel("Peak bps gain from entry (after stop fired)", color="white")
axes[0].legend(fontsize=9)
axes[0].tick_params(colors="white")

axes[1].hist(real_stops["phantom_peak"].dropna(), bins=25, color="#ff4444", alpha=0.8, edgecolor="#0d0d0d")
axes[1].axvline(real_stops["phantom_peak"].median(), color="yellow", lw=2, linestyle="--",
                label=f"Median: {real_stops['phantom_peak'].median():+.0f} bps")
axes[1].axvline(0, color="white", lw=1)
axes[1].set_title("REAL stops: Peak MFE from entry (bps)\n(did the trade ever recover?)", color="white")
axes[1].set_xlabel("Peak bps gain from entry (after stop fired)", color="white")
axes[1].legend(fontsize=9)
axes[1].tick_params(colors="white")

for ax in axes:
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

fig.suptitle("OS+cross_120m — Stop Analysis: False vs Real", color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/phantom_profit_dist.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

# ── Plot 3: Recovery rate by window ──
fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#0d0d0d"); ax.set_facecolor("#1a1a1a")

recovery_rates = [np.nanmean(fwd_above_entry[lb])*100 for lb in fwd_labels]
colors = ["#44ff88" if r > 40 else "#ffaa00" if r > 25 else "#ff4444" for r in recovery_rates]
bars = ax.bar(fwd_labels, recovery_rates, color=colors, alpha=0.85, width=0.6)
ax.axhline(50, color="white", lw=1, linestyle="--", alpha=0.5, label="50% (coin flip)")
for i, v in enumerate(recovery_rates):
    ax.text(i, v + 1, f"{v:.0f}%", ha="center", color="white", fontsize=10)
ax.set_title("% of Stopped Trades Where Price Recovered Above Entry\n(measured after stop fires)", color="white", fontsize=12)
ax.set_xlabel("Window after stop fires", color="white")
ax.set_ylabel("% recovered above entry price", color="white")
ax.set_ylim(0, 100)
ax.legend(fontsize=9)
ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_edgecolor("#333333")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/recovery_rate.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

print(f"  Plots saved to {OUT_DIR}/")
print("\nDone.")
