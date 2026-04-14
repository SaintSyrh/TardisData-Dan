"""
long_os_cross_later_entry.py — Later entry timing for OS+cross_high_120m signal

Finding from ltf_entry.py: earlier entries all fail — the original 120m cross is the
best entry point. But 75.8% stop rate persists.

Hypothesis: the initial 120m cross is sometimes a "false turn" — the oscillator
briefly pops above the high line then gets rejected back down.
Entering later, after the 120m cross has demonstrated commitment, should:
  - Filter out the early failures (smaller stops + less immediate follow-through)
  - Leave the genuine moves (the 24.2% that become EXIT/TIMEOUT wins)

Configs tested:
  A — Baseline: original 120m cross (entry bar = cross bar)
  B — Delay N bars after cross: wait N 1-minute bars before entering
      (5, 15, 30, 60, 120, 240 bars = 5min, 15min, 30min, 1H, 2H, 4H)
  C — Persistence: fast_120m must stay above high_120m for N consecutive bars
      (1=baseline, 2, 5, 10, 20, 30 bars = 2min, 5min, 10min, 20min, 30min)
  D — Pullback re-entry: wait for fast_120m to retrace below high_120m then
      cross above it AGAIN (second cross in episode — the real confirmation)
  E — LTF confirmation AFTER 120m cross: enter on first 30m cross that fires
      after the 120m cross has already happened in this episode
  F — LTF confirmation AFTER 120m cross: enter on first 60m cross after 120m
  G — HTF confirmation: enter when fast_240m also crosses above high_240m
      after the 120m cross has already unlocked
  H — Combined: persistence (N=5 bars) + LTF confirmation after cross
  I — Combined: delay (30 bars) + depth filter (fast_120m > 20 at delayed entry,
      meaning the oscillator held up, didn't immediately collapse)
  J — ATR sweep on baseline: 1x, 2x, 3x, 4x, 5x (the real lever)

Same exit throughout: slow_120m cross OR 3-day timeout
Fees: 8 bps, Leverage: 5x, ATR(14, Wilder, 15m) × 2.0 (unless sweep)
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

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades
from cascade_backtest import _compute_atr

# ─────────────────────────────────────────────────────
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ATR_MULT = 2.0
OS_LEVEL = 35.0
BARS_3D  = 4320

OUT_DIR = "./output/long_os_later_entry"
os.makedirs(OUT_DIR, exist_ok=True)
plt.style.use("dark_background")

def ann(total_bps, n_trades):
    if n_trades == 0: return 0.0
    avg = total_bps / n_trades
    tyr = n_trades / N_YEARS
    return ((1 + avg / 10000.0) ** tyr - 1.0) * 100.0

def summarise(trades_list, label):
    if not trades_list:
        print(f"  {label}: 0 trades")
        return None
    df = pd.DataFrame(trades_list)
    df = df[df["net_bps"].notna()]
    n  = len(df)
    wr = (df["net_bps"] > 0).mean() * 100
    avg = df["net_bps"].mean()
    sr  = (df["exit_type"] == "STOP").mean() * 100
    an  = ann(df["net_bps"].sum(), n)
    tyr = n / N_YEARS
    print(f"  {label:48s}  N={n:4d}  /yr={tyr:5.1f}  WR={wr:5.1f}%  avg={avg:+8.1f}  stop={sr:5.1f}%  annual={an:+7.1f}%")
    return df

# ─────────────────────────────────────────────────────
# DATA LOADING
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
fast60  = get("fast_60m");  slow60  = get("slow_60m");  high60  = get("high_60m")
fast30  = get("fast_30m");  slow30  = get("slow_30m");  high30  = get("high_30m")
fast240 = get("fast_240m"); high240 = get("high_240m")
fast360 = get("fast_360m"); high360 = get("high_360m")

# ─────────────────────────────────────────────────────
# EPISODE & CROSS DETECTION
# ─────────────────────────────────────────────────────

print("Detecting episodes and crossovers...")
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

cross120 = np.zeros(n, dtype=bool)
cross60  = np.zeros(n, dtype=bool)
cross30  = np.zeros(n, dtype=bool)
cross240 = np.zeros(n, dtype=bool)
for i in range(1, n):
    for fast, high, arr in [(fast120,high120,cross120),(fast60,high60,cross60),
                             (fast30,high30,cross30),(fast240,high240,cross240)]:
        if not any(np.isnan([fast[i],high[i],fast[i-1],high[i-1]])):
            arr[i] = (fast[i-1] <= high[i-1]) and (fast[i] > high[i])

print(f"  120m crosses: {cross120.sum():,}  |  episodes: {(episode_id>=0).sum():,} OS bars")

# ─────────────────────────────────────────────────────
# SHARED EXIT
# ─────────────────────────────────────────────────────

def simulate_exit(entry_i, entry_px, stop_px, atr_mult_override=None):
    actual_stop = entry_px - atr_arr[entry_i] * (atr_mult_override or ATR_MULT)
    for j in range(entry_i + 1, min(entry_i + BARS_3D + 1, n)):
        cur  = close_arr[j]
        hold = j - entry_i
        if cur <= actual_stop:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            return j, pnl, "STOP", hold
        f0,f1 = fast120[j-1], fast120[j]
        s0,s1 = slow120[j-1], slow120[j]
        if not any(np.isnan([f0,f1,s0,s1])):
            if f0 >= s0 and f1 < s1:
                pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
                return j, pnl, "EXIT", hold
        if hold >= BARS_3D:
            pnl = (cur / entry_px - 1.0) * 10000.0 * LEVERAGE - FEE_BPS
            return j, pnl, "TIMEOUT", hold
    return None, None, None, None

# ─────────────────────────────────────────────────────
# A — BASELINE
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("A — BASELINE (original 120m cross)")
print("="*65)

def sim_baseline(atr_mult=2.0):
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
        stop_px  = entry_px - at * atr_mult
        xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px, atr_mult)
        if xj is None: continue
        trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                        "fast120":fast120[i],"high120":high120[i],"atr_mult":atr_mult})
    return trades

a_trades = sim_baseline(2.0)
df_a = summarise(a_trades, "A — Baseline 120m cross (ATR 2x)")

# ─────────────────────────────────────────────────────
# B — DELAY N BARS AFTER CROSS
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("B — Delay N bars after the 120m cross")
print("="*65)
print("  Rationale: let initial volatility shake out weak entries")

def sim_delay(delay_bars):
    trades = []
    ep_last = -1
    cross_bar_per_ep = {}

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0: continue

        # Record first cross per episode
        if ep_i not in cross_bar_per_ep and cross120[i]:
            cross_bar_per_ep[ep_i] = i

        # Entry fires exactly at cross_bar + delay
        if ep_i in cross_bar_per_ep and ep_i != ep_last:
            target = cross_bar_per_ep[ep_i] + delay_bars
            if i != target: continue

            # Validate still in OS episode
            if episode_id[i] != ep_i: continue
            if np.isnan(fast120[i]) or fast120[i] >= OS_LEVEL: continue

            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                ep_last = ep_i; continue

            ep_last  = ep_i
            entry_px = close_arr[i]
            stop_px  = entry_px - at * ATR_MULT
            xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
            if xj is None: continue
            trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                            "fast120_at_entry":fast120[i],"delay_bars":delay_bars})
    return trades

b_results = {}
for delay in [5, 15, 30, 60, 120, 240, 480]:
    t = sim_delay(delay)
    b_results[delay] = t
    label = f"B — Delay {delay:4d} bars ({delay/60:.1f}H after cross)"
    summarise(t, label)

# ─────────────────────────────────────────────────────
# C — PERSISTENCE: fast_120m stays above high_120m for N bars
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("C — Persistence: fast_120m above high_120m for N consecutive bars")
print("="*65)
print("  Rationale: confirm the cross isn't immediately rejected")

def sim_persist(persist_bars):
    trades = []
    ep_last  = -1
    consec   = {}   # ep_id -> consecutive bars above high120

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0:
            consec = {}
            continue

        f, h = fast120[i], high120[i]
        if np.isnan(f) or np.isnan(h):
            consec.pop(ep_i, None)
            continue

        if f > h:
            consec[ep_i] = consec.get(ep_i, 0) + 1
        else:
            consec[ep_i] = 0

        if consec.get(ep_i, 0) == persist_bars and ep_i != ep_last:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                ep_last = ep_i; continue
            ep_last  = ep_i
            entry_px = close_arr[i]
            stop_px  = entry_px - at * ATR_MULT
            xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
            if xj is None: continue
            trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                            "persist_bars":persist_bars,"fast120":fast120[i]})
    return trades

c_results = {}
for pb in [1, 2, 5, 10, 20, 30, 60]:
    t = sim_persist(pb)
    c_results[pb] = t
    label = f"C — Persist {pb:3d} bars ({pb} min above high120)"
    summarise(t, label)

# ─────────────────────────────────────────────────────
# D — PULLBACK RE-ENTRY (second cross in episode)
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("D — Pullback re-entry: second cross above high_120m in same episode")
print("="*65)
print("  Rationale: first cross = noise; the retrace-and-reattack = conviction")

def sim_second_cross():
    trades = []
    ep_last   = -1
    cross_count = {}  # ep_id -> n crosses seen

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0:
            continue

        if cross120[i]:
            cross_count[ep_i] = cross_count.get(ep_i, 0) + 1

        # Enter on the SECOND cross
        if cross_count.get(ep_i, 0) == 2 and ep_i != ep_last:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                ep_last = ep_i; continue
            ep_last  = ep_i
            entry_px = close_arr[i]
            stop_px  = entry_px - at * ATR_MULT
            xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
            if xj is None: continue
            trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                            "fast120":fast120[i]})
    return trades

d_trades = sim_second_cross()
df_d = summarise(d_trades, "D — Second cross in episode (pullback re-entry)")

# ─────────────────────────────────────────────────────
# E — LTF CROSS AFTER 120m CROSS (30m then 60m)
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("E — Lower-TF cross fires AFTER 120m cross has already confirmed")
print("="*65)
print("  Rationale: 120m unlocks the trade; 30m/60m provides entry timing after confirmation")

def sim_ltf_after_120(ltf_cross_arr, ltf_fast_arr, ltf_label):
    """
    Enter on first ltf cross that fires AFTER the 120m cross has already fired in this episode.
    """
    trades = []
    ep_last = -1
    cross120_bar = {}  # ep_id -> bar when 120m cross fired

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0: continue

        # Record first 120m cross per episode
        if ep_i not in cross120_bar and cross120[i]:
            cross120_bar[ep_i] = i

        # LTF cross must fire AFTER 120m cross in same episode
        if ep_i not in cross120_bar: continue
        if i <= cross120_bar[ep_i]: continue  # must be strictly after
        if ep_i == ep_last: continue
        if not ltf_cross_arr[i]: continue
        if ltf_fast_arr[i] >= OS_LEVEL: continue  # ltf still OS

        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            ep_last = ep_i; continue

        ep_last  = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT
        xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
        if xj is None: continue
        bars_after_120 = i - cross120_bar[ep_i]
        trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                        "bars_after_120":bars_after_120,"fast120":fast120[i]})
    return trades

e_30_trades = sim_ltf_after_120(cross30, fast30, "30m")
df_e30 = summarise(e_30_trades, "E — 30m cross after 120m cross (30m OS)")

e_60_trades = sim_ltf_after_120(cross60, fast60, "60m")
df_e60 = summarise(e_60_trades, "E — 60m cross after 120m cross (60m OS)")

# Timing: how long after the 120m cross does the LTF confirm?
if e_30_trades:
    df_e30_ = pd.DataFrame(e_30_trades)
    print(f"\n  30m-after timing: median {df_e30_['bars_after_120'].median():.0f} bars "
          f"({df_e30_['bars_after_120'].median()/60:.1f}H) after 120m cross")
    for xt in ["STOP","EXIT","TIMEOUT"]:
        sub = df_e30_[df_e30_["exit_type"]==xt]
        if len(sub):
            print(f"    {xt}: N={len(sub)} ({len(sub)/len(df_e30_)*100:.0f}%)  "
                  f"WR={( sub['net_bps']>0).mean()*100:.0f}%  avg={sub['net_bps'].mean():+.0f} bps")

# ─────────────────────────────────────────────────────
# F — HTF CONFIRMATION: 240m cross fires after 120m
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("F — 240m cross fires after 120m (higher-TF confirmation)")
print("="*65)

def sim_htf_after_120():
    trades = []
    ep_last = -1
    cross120_bar = {}

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0: continue
        if ep_i not in cross120_bar and cross120[i]:
            cross120_bar[ep_i] = i
        if ep_i not in cross120_bar: continue
        if i <= cross120_bar[ep_i]: continue
        if ep_i == ep_last: continue
        if not cross240[i]: continue

        at = atr_arr[i]
        if np.isnan(at) or at <= 0:
            ep_last = ep_i; continue
        ep_last  = ep_i
        entry_px = close_arr[i]
        stop_px  = entry_px - at * ATR_MULT
        xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
        if xj is None: continue
        trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold,
                        "bars_after_120": i - cross120_bar[ep_i]})
    return trades

f_trades = sim_htf_after_120()
df_f = summarise(f_trades, "F — 240m cross after 120m cross (HTF confirmation)")

# ─────────────────────────────────────────────────────
# G — ATR SWEEP on baseline (THE real lever)
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("J — ATR multiplier sweep on baseline signal")
print("="*65)
print("  Rationale: stop is being hit before move follows through — widen it")

atr_results = {}
for mult in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]:
    t = sim_baseline(mult)
    atr_results[mult] = t
    summarise(t, f"J — ATR {mult:.1f}x")

# ─────────────────────────────────────────────────────
# H — DELAY + HEALTH CHECK: enter N bars later only if fast_120m still above high_120m
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("H — Delay + health check (fast_120m still above high_120m at delayed entry)")
print("="*65)
print("  Rationale: if the cross reversal has already failed, skip it")

def sim_delay_healthy(delay_bars):
    trades = []
    ep_last = -1
    cross_bar_per_ep = {}

    for i in range(1, n):
        ep_i = episode_id[i]
        if ep_i < 0: continue
        if ep_i not in cross_bar_per_ep and cross120[i]:
            cross_bar_per_ep[ep_i] = i
        if ep_i in cross_bar_per_ep and ep_i != ep_last:
            target = cross_bar_per_ep[ep_i] + delay_bars
            if i != target: continue
            if episode_id[i] != ep_i: continue
            # Health check: fast_120m still above high_120m
            if np.isnan(fast120[i]) or np.isnan(high120[i]): continue
            if fast120[i] <= high120[i]:
                ep_last = ep_i; continue  # failed — skip
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                ep_last = ep_i; continue
            ep_last  = ep_i
            entry_px = close_arr[i]
            stop_px  = entry_px - at * ATR_MULT
            xj, pnl, xt, hold = simulate_exit(i, entry_px, stop_px)
            if xj is None: continue
            trades.append({"entry_bar":i,"net_bps":pnl,"exit_type":xt,"hold_bars":hold})
    return trades

for delay in [5, 15, 30, 60, 120, 240]:
    t = sim_delay_healthy(delay)
    label = f"H — Delay {delay:4d}bars + still-above check ({delay/60:.1f}H)"
    summarise(t, label)

# ─────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────

print("\nGenerating plots...")

# ── Plot 1: ATR sweep curve ──
mults  = sorted(atr_results.keys())
annuals_atr = []
stop_rates  = []
wrs         = []

for m in mults:
    tl = atr_results[m]
    if not tl:
        annuals_atr.append(0); stop_rates.append(0); wrs.append(0)
        continue
    df_ = pd.DataFrame(tl)
    df_ = df_[df_["net_bps"].notna()]
    annuals_atr.append(ann(df_["net_bps"].sum(), len(df_)))
    stop_rates.append((df_["exit_type"]=="STOP").mean()*100)
    wrs.append((df_["net_bps"]>0).mean()*100)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

axes[0].plot(mults, annuals_atr, color="#44ff88", marker="o", lw=2)
axes[0].axhline(0, color="white", lw=0.5)
for m, v in zip(mults, annuals_atr):
    axes[0].annotate(f"{v:+.0f}%", (m, v), textcoords="offset points", xytext=(0,8),
                     ha="center", color="white", fontsize=8)
axes[0].set_title("Annual Return % by ATR multiplier", color="white")
axes[0].set_xlabel("ATR multiplier", color="white")
axes[0].tick_params(colors="white")

axes[1].plot(mults, stop_rates, color="#ff4444", marker="o", lw=2)
for m, v in zip(mults, stop_rates):
    axes[1].annotate(f"{v:.0f}%", (m, v), textcoords="offset points", xytext=(0,8),
                     ha="center", color="white", fontsize=8)
axes[1].set_title("Stop Rate % by ATR multiplier", color="white")
axes[1].set_xlabel("ATR multiplier", color="white")
axes[1].set_ylim(0, 100)
axes[1].tick_params(colors="white")

axes[2].plot(mults, wrs, color="#44aaff", marker="o", lw=2)
for m, v in zip(mults, wrs):
    axes[2].annotate(f"{v:.0f}%", (m, v), textcoords="offset points", xytext=(0,8),
                     ha="center", color="white", fontsize=8)
axes[2].set_title("Win Rate % by ATR multiplier", color="white")
axes[2].set_xlabel("ATR multiplier", color="white")
axes[2].set_ylim(0, 60)
axes[2].tick_params(colors="white")

for ax in axes:
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

fig.suptitle("OS+cross_120m — ATR Stop Multiplier Sweep", color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/atr_sweep.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

# ── Plot 2: Delay sweep (annual % vs delay) ──
delays = sorted(b_results.keys())
annuals_delay = []
stop_delay    = []
for d in delays:
    tl = b_results[d]
    if not tl:
        annuals_delay.append(0); stop_delay.append(0); continue
    df_ = pd.DataFrame(tl); df_ = df_[df_["net_bps"].notna()]
    annuals_delay.append(ann(df_["net_bps"].sum(), len(df_)))
    stop_delay.append((df_["exit_type"]=="STOP").mean()*100)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

delay_labels = [f"{d/60:.1f}H" for d in delays]
# Add baseline (0 delay = A)
if a_trades:
    df_a_ = pd.DataFrame(a_trades); df_a_ = df_a_[df_a_["net_bps"].notna()]
    base_an  = ann(df_a_["net_bps"].sum(), len(df_a_))
    base_sr  = (df_a_["exit_type"]=="STOP").mean()*100
else:
    base_an, base_sr = 0, 0

all_delays_x    = [0] + delays
all_annuals     = [base_an] + annuals_delay
all_stop_rates  = [base_sr] + stop_delay
all_xlabels     = ["0 (base)"] + delay_labels

colors = ["#44ff88" if v > 0 else "#ff4444" for v in all_annuals]
axes[0].bar(all_xlabels, all_annuals, color=colors, alpha=0.85)
axes[0].axhline(0, color="white", lw=0.5)
axes[0].set_title("Annual Return % by Delay (bars after 120m cross)", color="white")
axes[0].set_xlabel("Delay", color="white")
for i, v in enumerate(all_annuals):
    axes[0].text(i, v + (2 if v >= 0 else -4), f"{v:+.0f}%", ha="center",
                 color="white", fontsize=8, va="bottom" if v >= 0 else "top")
axes[0].tick_params(colors="white")

axes[1].bar(all_xlabels, all_stop_rates, color="#ff6644", alpha=0.85)
axes[1].set_title("Stop Rate % by Delay", color="white")
axes[1].set_xlabel("Delay", color="white")
axes[1].set_ylim(0, 100)
for i, v in enumerate(all_stop_rates):
    axes[1].text(i, v + 1, f"{v:.0f}%", ha="center", color="white", fontsize=8)
axes[1].tick_params(colors="white")

for ax in axes:
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

fig.suptitle("OS+cross_120m — Entry Delay Sweep", color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/delay_sweep.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

# ── Plot 3: Persist sweep ──
persts = sorted(c_results.keys())
annuals_persist = []
stop_persist    = []
for pb in persts:
    tl = c_results[pb]
    if not tl:
        annuals_persist.append(0); stop_persist.append(0); continue
    df_ = pd.DataFrame(tl); df_ = df_[df_["net_bps"].notna()]
    annuals_persist.append(ann(df_["net_bps"].sum(), len(df_)))
    stop_persist.append((df_["exit_type"]=="STOP").mean()*100)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

persist_labels = [f"{p}min" for p in persts]
colors_p = ["#44ff88" if v > 0 else "#ff4444" for v in annuals_persist]
axes[0].bar(persist_labels, annuals_persist, color=colors_p, alpha=0.85)
axes[0].axhline(0, color="white", lw=0.5)
axes[0].set_title("Annual % by Persistence (N bars above high_120m before entry)", color="white")
for i, v in enumerate(annuals_persist):
    axes[0].text(i, v + (2 if v >= 0 else -4), f"{v:+.0f}%", ha="center",
                 color="white", fontsize=8, va="bottom" if v >= 0 else "top")
axes[0].tick_params(colors="white")

axes[1].bar(persist_labels, stop_persist, color="#ff6644", alpha=0.85)
axes[1].set_title("Stop Rate % by Persistence", color="white")
axes[1].set_ylim(0, 100)
for i, v in enumerate(stop_persist):
    axes[1].text(i, v + 1, f"{v:.0f}%", ha="center", color="white", fontsize=8)
axes[1].tick_params(colors="white")

for ax in axes:
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

fig.suptitle("OS+cross_120m — Persistence Filter Sweep", color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/persist_sweep.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

# ── Plot 4: Path comparison — baseline vs best ATR vs best delay ──
best_atr_mult  = mults[int(np.argmax(annuals_atr))]
best_atr_trades = atr_results[best_atr_mult]

best_delay      = delays[int(np.argmax(annuals_delay))]
best_delay_trades = b_results[best_delay]

def add_paths(ax, trades_list, color_w, color_l, label):
    if not trades_list: return
    df_ = pd.DataFrame(trades_list)
    df_ = df_[df_["net_bps"].notna()].head(150)
    winners = df_[df_["net_bps"] > 0]
    losers  = df_[df_["net_bps"] <= 0]
    for sub, col, al in [(winners, color_w, 0.07),(losers, color_l, 0.07)]:
        paths = []
        for _, row in sub.iterrows():
            eb  = int(row["entry_bar"])
            xb  = int(row.get("exit_bar", eb + BARS_3D))
            seg = close_arr[eb: min(xb+1, eb+BARS_3D+1)]
            if len(seg) < 2: continue
            ys = ((seg / seg[0]) - 1.0) * 100.0
            ax.plot(np.arange(len(ys)), ys, color=col, alpha=al, lw=0.4)
            paths.append(ys)
        if paths:
            ml = max(len(p) for p in paths)
            g  = np.full((len(paths), ml), np.nan)
            for k,p in enumerate(paths): g[k,:len(p)] = p
            med = np.nanmedian(g, axis=0)
            lbl_str = f"{'W' if col==color_w else 'L'} median (N={len(paths)})"
            ax.plot(np.arange(ml), med, color=col, lw=2.0, label=lbl_str)
    ax.axhline(0, color="white", lw=0.8, alpha=0.4)
    ax.set_title(label, color="white", fontsize=10)
    ax.legend(fontsize=8)
    ax.set_xlabel("Bars after entry", color="white")
    ax.set_ylabel("Price change %", color="white")
    ax.tick_params(colors="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#333333")

fig, axes = plt.subplots(1, 3, figsize=(21, 6))
fig.patch.set_facecolor("#0d0d0d")
for ax in axes: ax.set_facecolor("#1a1a1a")

add_paths(axes[0], a_trades,         "#44ff88", "#ff4444", "A — Baseline (ATR 2x)")
add_paths(axes[1], best_atr_trades,  "#44ff88", "#ff4444", f"Best ATR: {best_atr_mult:.1f}x")
add_paths(axes[2], best_delay_trades,"#44ff88", "#ff4444", f"Best Delay: {best_delay/60:.1f}H")

fig.suptitle("OS+cross_120m — Price Paths: Baseline vs Best ATR vs Best Delay",
             color="white", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/paths_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
plt.close()

print(f"  All plots saved to {OUT_DIR}/")

# ─────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────

print("\n" + "="*65)
print("FULL SUMMARY")
print("="*65)
print(f"{'Config':52s}  {'N':>4}  {'/yr':>5}  {'WR%':>6}  {'stop%':>6}  {'annual%':>8}")
print("-"*90)

def row(label, tl):
    if not tl:
        print(f"  {label:50s}  {'0':>4}"); return
    df_ = pd.DataFrame(tl); df_ = df_[df_["net_bps"].notna()]
    nn  = len(df_)
    wr  = (df_["net_bps"]>0).mean()*100
    sr  = (df_["exit_type"]=="STOP").mean()*100
    an  = ann(df_["net_bps"].sum(), nn)
    print(f"  {label:50s}  {nn:4d}  {nn/N_YEARS:5.1f}  {wr:6.1f}%  {sr:6.1f}%  {an:+8.1f}%")

row("A — Baseline ATR 2x",          a_trades)
print()
for m in sorted(atr_results):
    row(f"J — ATR {m:.1f}x", atr_results[m])
print()
for d in sorted(b_results):
    row(f"B — Delay {d}bars ({d/60:.1f}H)", b_results[d])
print()
for pb in sorted(c_results):
    row(f"C — Persist {pb}bars above high120", c_results[pb])
print()
row("D — Second cross (pullback re-entry)", d_trades)
row("E — 30m cross AFTER 120m cross",      e_30_trades)
row("E — 60m cross AFTER 120m cross",      e_60_trades)
row("F — 240m cross AFTER 120m cross",     f_trades)

print(f"\nOutputs in: {OUT_DIR}/")
print("  atr_sweep.png, delay_sweep.png, persist_sweep.png, paths_comparison.png")
