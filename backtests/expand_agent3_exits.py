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
OUT = Path("./backtests/output/expand_agent3")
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

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

crosses = {}
for tf in [60, 120, 180, 240, 360]:
    s, h, g = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"]
    crosses[tf] = {"bull": cross_above(s, h), "bear": cross_below(s, h), "gap": g}

# Standard baseline entry
base_long_entry = crosses[360]["bull"] & (crosses[360]["gap"] >= 0.5)
base_short_entry = crosses[360]["bear"] & (crosses[360]["gap"] >= 0.5)
base_long_exit = crosses[360]["bear"]
base_short_exit = crosses[360]["bull"]

def simulate_basic(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    """Standard simulate with timeout."""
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

def simulate_pt_sl(entry_sig, exit_sig, direction, profit_target_bps, stop_loss_bps, timeout=TIMEOUT_7D):
    """Simulate with profit target + stop loss in net bps."""
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS
            hit_pt = net >= profit_target_bps
            hit_sl = net <= -stop_loss_bps
            if exit_sig[i] or hold >= timeout or hit_pt or hit_sl:
                reason = "sig" if exit_sig[i] else ("to" if hold>=timeout else ("pt" if hit_pt else "sl"))
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year, "reason": reason})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def simulate_trailing(entry_sig, exit_sig, direction, trail_trigger_bps=200, trail_reversal_bps=100, timeout=TIMEOUT_7D):
    """After reaching trail_trigger_bps profit, exit if price reverses trail_reversal_bps from peak."""
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    peak_price = 0.0; trail_mode = False
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            cp = close_arr[i]
            pnl = (cp/ep - 1) if direction == "long" else (ep/cp - 1)
            net = pnl * 10000 * LEVERAGE - FEE_BPS

            # Update peak
            if direction == "long":
                if cp > peak_price:
                    peak_price = cp
                if net >= trail_trigger_bps:
                    trail_mode = True
                trail_exit = trail_mode and ((peak_price - cp) / peak_price * 10000 * LEVERAGE >= trail_reversal_bps)
            else:
                if cp < peak_price:
                    peak_price = cp
                if net >= trail_trigger_bps:
                    trail_mode = True
                trail_exit = trail_mode and ((cp - peak_price) / peak_price * 10000 * LEVERAGE >= trail_reversal_bps)

            if exit_sig[i] or hold >= timeout or trail_exit:
                reason = "sig" if exit_sig[i] else ("to" if hold>=timeout else "trail")
                trades.append({"entry_bar": eb, "exit_bar": i, "net_bps": net,
                               "hold_bars": hold, "year": idx_arr[eb].year, "reason": reason})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
            peak_price = close_arr[i]; trail_mode = False
    return trades

def combined(le, lx, se, sx, timeout=TIMEOUT_7D, pt=None, sl=None):
    if pt is not None:
        tl = simulate_pt_sl(le, lx, "long", pt, sl, timeout)
        ts = simulate_pt_sl(se, sx, "short", pt, sl, timeout)
    else:
        tl = simulate_basic(le, lx, "long", timeout)
        ts = simulate_basic(se, sx, "short", timeout)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def combined_trailing(le, lx, se, sx, trail_trigger=200, trail_rev=100, timeout=TIMEOUT_7D):
    tl = simulate_trailing(le, lx, "long", trail_trigger, trail_rev, timeout)
    ts = simulate_trailing(se, sx, "short", trail_trigger, trail_rev, timeout)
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

# ═══════════════════════════════════════════════════════════════════
# SECTION 1: TIMEOUT SENSITIVITY
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("SECTION 1: TIMEOUT SENSITIVITY (360m cross, gap>=0.5)")
print("="*90)

timeouts = {
    "3d  (4320)":  4320,
    "5d  (7200)":  7200,
    "7d  (10080)": 10080,
    "14d (20160)": 20160,
}

timeout_results = {}
for label, to in timeouts.items():
    trades = combined(base_long_entry, base_long_exit, base_short_entry, base_short_exit, timeout=to)
    m = metrics(trades, f"Timeout {label}")
    timeout_results[label] = m
    prow(m)

# Also break down by direction for each timeout
print("\n  --- By direction ---")
for label, to in timeouts.items():
    tl = simulate_basic(base_long_entry, base_long_exit, "long", timeout=to)
    ts = simulate_basic(base_short_entry, base_short_exit, "short", timeout=to)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    ml = metrics(tl, f"LONG  Timeout {label}")
    ms = metrics(ts, f"SHORT Timeout {label}")
    prow(ml)
    prow(ms)

# Show timeout exit rates
print("\n  --- Timeout exit rate analysis (7d baseline) ---")
trades_7d = combined(base_long_entry, base_long_exit, base_short_entry, base_short_exit, timeout=10080)
df_7d = pd.DataFrame(trades_7d)
# A trade is "timeout" if hold >= 10080
df_7d["timeout_exit"] = df_7d["hold_bars"] >= 10079
print(f"  Total trades: {len(df_7d)}")
print(f"  Timeout exits: {df_7d['timeout_exit'].sum()} ({df_7d['timeout_exit'].mean()*100:.1f}%)")
for d in ["long","short"]:
    g = df_7d[df_7d["direction"]==d]
    to_rate = (g["hold_bars"] >= 10079).mean()
    print(f"  {d.upper()} timeout rate: {to_rate*100:.1f}% | avg net bps timeout trades: {g[g['hold_bars']>=10079]['net_bps'].mean():.1f} | signal exits: {g[g['hold_bars']<10079]['net_bps'].mean():.1f}")

# ═══════════════════════════════════════════════════════════════════
# SECTION 2: OSCILLATOR-BASED EXIT
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("SECTION 2: OSCILLATOR-BASED EXIT")
print("="*90)

fast_360 = osc[360]["fast"]
slow_360 = osc[360]["slow"]
high_360 = osc[360]["high"]

# Tighter long exit: fast_360 drops below 50 OR slow crosses below high
osc_long_exit = (fast_360 < 50) | base_long_exit
# Tighter short exit: fast_360 rises above 50 OR slow crosses above high
osc_short_exit = (fast_360 > 50) | base_short_exit

osc_variants = [
    ("Baseline (opposite cross only)",                    base_long_exit,  base_short_exit,  10080),
    ("Osc exit: fast<50 OR opp-cross (7d timeout)",      osc_long_exit,   osc_short_exit,   10080),
    ("Osc exit: fast<50 OR opp-cross (3d timeout)",      osc_long_exit,   osc_short_exit,   4320),
    ("Osc exit: fast<50 OR opp-cross (5d timeout)",      osc_long_exit,   osc_short_exit,   7200),
    ("Osc exit: fast<50 OR opp-cross (14d timeout)",     osc_long_exit,   osc_short_exit,   20160),
]

for label, lx, sx, to in osc_variants:
    trades = combined(base_long_entry, lx, base_short_entry, sx, timeout=to)
    m = metrics(trades, label)
    prow(m)

print("\n  --- Oscillator exit by direction (7d timeout) ---")
for label, lx, sx, to in osc_variants[1:2]:
    tl = simulate_basic(base_long_entry, osc_long_exit, "long", timeout=10080)
    ts = simulate_basic(base_short_entry, osc_short_exit, "short", timeout=10080)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    ml = metrics(tl, "LONG  osc-exit (fast<50 | opp-cross)")
    ms = metrics(ts, "SHORT osc-exit (fast>50 | opp-cross)")
    prow(ml)
    prow(ms)

# Additional: fast threshold variations
print("\n  --- Fast threshold variations for osc exit ---")
for thresh in [40, 45, 50, 55, 60]:
    lx = (fast_360 < thresh) | base_long_exit
    sx = (fast_360 > (100 - thresh)) | base_short_exit
    trades = combined(base_long_entry, lx, base_short_entry, sx, timeout=10080)
    m = metrics(trades, f"Osc exit fast_long<{thresh} / fast_short>{100-thresh}")
    prow(m)

# ═══════════════════════════════════════════════════════════════════
# SECTION 3: PROFIT TARGET + STOP LOSS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("SECTION 3: PROFIT TARGET + STOP LOSS")
print("="*90)

pt_sl_combos = [
    ("Baseline no PT/SL (7d)", None, None),
    ("PT=500 SL=200",         500,  200),
    ("PT=500 SL=300",         500,  300),
    ("PT=300 SL=150",         300,  150),
    ("PT=800 SL=400",         800,  400),
    ("PT=1000 SL=500",       1000,  500),
    ("PT=200 SL=100",         200,  100),
    ("PT=400 SL=200",         400,  200),
    ("PT=600 SL=300",         600,  300),
    ("PT=300 SL=200",         300,  200),
]

for label, pt, sl in pt_sl_combos:
    trades = combined(base_long_entry, base_long_exit, base_short_entry, base_short_exit,
                      timeout=10080, pt=pt, sl=sl)
    m = metrics(trades, label)
    prow(m)

# Show exit reason breakdown for key configs
print("\n  --- Exit reason breakdown ---")
for label, pt, sl in pt_sl_combos[1:4]:
    if pt is None: continue
    trades = combined(base_long_entry, base_long_exit, base_short_entry, base_short_exit,
                      timeout=10080, pt=pt, sl=sl)
    df_t = pd.DataFrame(trades)
    if "reason" not in df_t.columns: continue
    reason_counts = df_t["reason"].value_counts()
    avg_by_reason = df_t.groupby("reason")["net_bps"].mean()
    print(f"\n  {label}:")
    for r in ["sig","pt","sl","to"]:
        cnt = reason_counts.get(r, 0)
        avg_r = avg_by_reason.get(r, float("nan"))
        print(f"    {r}: {cnt:>4} trades | avg net: {avg_r:>+7.1f} bps")

# ═══════════════════════════════════════════════════════════════════
# SECTION 4: TRAILING EXIT
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("SECTION 4: TRAILING EXIT (trail after profit)")
print("="*90)

trail_variants = [
    ("Baseline (no trail)",              None,  None),
    ("Trail: trigger=200 rev=100",       200,   100),
    ("Trail: trigger=300 rev=150",       300,   150),
    ("Trail: trigger=100 rev=50",        100,    50),
    ("Trail: trigger=200 rev=50",        200,    50),
    ("Trail: trigger=500 rev=200",       500,   200),
    ("Trail: trigger=200 rev=100 TO=5d", 200,   100),  # shorter timeout
    ("Trail: trigger=150 rev=75",        150,    75),
]

for label, trig, rev in trail_variants:
    if trig is None:
        trades = combined(base_long_entry, base_long_exit, base_short_entry, base_short_exit, timeout=10080)
    elif "5d" in label:
        trades = combined_trailing(base_long_entry, base_long_exit, base_short_entry, base_short_exit,
                                   trail_trigger=trig, trail_rev=rev, timeout=7200)
    else:
        trades = combined_trailing(base_long_entry, base_long_exit, base_short_entry, base_short_exit,
                                   trail_trigger=trig, trail_rev=rev, timeout=10080)
    m = metrics(trades, label)
    prow(m)

# Trail exit reason breakdown
print("\n  --- Trail exit reason breakdown ---")
for trig, rev in [(200, 100), (300, 150)]:
    trades = combined_trailing(base_long_entry, base_long_exit, base_short_entry, base_short_exit,
                               trail_trigger=trig, trail_rev=rev, timeout=10080)
    df_t = pd.DataFrame(trades)
    if "reason" not in df_t.columns: continue
    reason_counts = df_t["reason"].value_counts()
    avg_by_reason = df_t.groupby("reason")["net_bps"].mean()
    print(f"\n  Trail trigger={trig} rev={rev}:")
    for r in ["sig","trail","to"]:
        cnt = reason_counts.get(r, 0)
        avg_r = avg_by_reason.get(r, float("nan"))
        print(f"    {r}: {cnt:>4} trades | avg net: {avg_r:>+7.1f} bps")

# Trail by direction
print("\n  --- Trail exit by direction (trigger=200 rev=100) ---")
tl = simulate_trailing(base_long_entry, base_long_exit, "long", 200, 100, 10080)
ts = simulate_trailing(base_short_entry, base_short_exit, "short", 200, 100, 10080)
for t in tl: t["direction"] = "long"
for t in ts: t["direction"] = "short"
ml = metrics(tl, "LONG  trail (trig=200 rev=100)")
ms = metrics(ts, "SHORT trail (trig=200 rev=100)")
prow(ml)
prow(ms)

# ═══════════════════════════════════════════════════════════════════
# SECTION 5: BEST COMBINATIONS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "="*90)
print("SECTION 5: COMBINED BEST VARIANTS")
print("="*90)

# Try combining osc exit + trailing
print("  Osc exit + trailing stop combinations:")
for trig, rev in [(200, 100), (300, 150), (150, 75)]:
    # With osc exit signals
    tl = simulate_trailing(base_long_entry, osc_long_exit, "long", trig, rev, 10080)
    ts = simulate_trailing(base_short_entry, osc_short_exit, "short", trig, rev, 10080)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    trades = sorted(tl + ts, key=lambda x: x["entry_bar"])
    m = metrics(trades, f"Osc-exit + trail (trig={trig} rev={rev})")
    prow(m)

# Osc exit + PT/SL
print("\n  Osc exit + PT/SL combinations:")
for pt, sl in [(500, 300), (300, 150), (800, 400)]:
    tl = simulate_pt_sl(base_long_entry, osc_long_exit, "long", pt, sl, 10080)
    ts = simulate_pt_sl(base_short_entry, osc_short_exit, "short", pt, sl, 10080)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    trades = sorted(tl + ts, key=lambda x: x["entry_bar"])
    m = metrics(trades, f"Osc-exit + PT={pt} SL={sl}")
    prow(m)

# Optimized timeout + best osc exit
print("\n  Best timeout + osc exit combos:")
best_to = min(timeout_results, key=lambda k: -timeout_results[k]["sharpe"])
print(f"  Best timeout from Section 1: {best_to} (Sharpe={timeout_results[best_to]['sharpe']:.3f})")
for to_label, to_val in timeouts.items():
    tl = simulate_basic(base_long_entry, osc_long_exit, "long", timeout=to_val)
    ts = simulate_basic(base_short_entry, osc_short_exit, "short", timeout=to_val)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    trades = sorted(tl + ts, key=lambda x: x["entry_bar"])
    m = metrics(trades, f"Osc-exit + TO={to_label}")
    prow(m)

print("\n" + "="*90)
print("SUMMARY COMPLETE")
print("="*90)
