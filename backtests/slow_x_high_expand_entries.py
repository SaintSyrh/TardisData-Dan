"""
slow_x_high_expand_entries.py

Use all research findings to expand entry frequency while maintaining quality.

Core insight from research:
  - 360m cross is a COMPLETION signal — 120m/240m turn first
  - high_360m in 40-50 range is the sweet spot (Pearson Q3 = 71% WR)
  - gap_5m large (>12) signals micro confirmation
  - os_frac_B high on SHORT entries improves outcome
  - LONG: mom<5%, fast_360m rising 12H, slow_120m>high
  - SHORT: mom Q3-Q4 (+0.4 to +6.5%), fast_240m<50

Expansion strategies:
  A. Loosen gap on 360m cross (0.3, 0.2) + apply quality filter (high_360m 40-55)
  B. Enter on 240m cross when 360m slope already rising/falling (pre-cross entry)
  C. Enter on 120m cross with both 240m AND 360m already aligned (slow>high)
  D. Cascade-of-crosses: enter when 2+ TF crosses fire within N bars
  E. Gap-based multi-TF: any of 240m/360m crosses gap≥1.0 combined
  F. Oscillator state signal: no cross needed, just state (high_360m 40-55 + slope turning)
  G. Combined best: 360m OR 240m cross + all quality filters applied
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS   = {"A":[3,5], "B":[7,10,15], "C":[30,45,60], "D":[120,180,240], "Macro":[360]}
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
TIMEOUT_7D  = 10080
TIMEOUT_14D = 20160
WARMUP      = 1000
YEARS       = [2021, 2022, 2023, 2024, 2025]

OUT = Path("./backtests/output/expand_entries")
OUT.mkdir(parents=True, exist_ok=True)

# ── load ──────────────────────────────────────────────────────────────────
print("Loading data...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"  {len(df):,} bars  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
idx_arr   = df.index
n         = len(close_arr)

# ── oscillator arrays ─────────────────────────────────────────────────────
print("Building arrays...")
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
                "gap": np.abs(slow - high), "slow_above": slow > high}
    for hrs in [1, 4, 12]:
        lb = hrs * 60
        sl = np.full(n, np.nan)
        sl[lb:] = fast[lb:] - fast[:-lb]
        osc[tf][f"slope_{hrs}h"] = sl

# momentum
mom_7d = np.full(n, np.nan); mom_3d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100
mom_3d[3*1440:] = (close_arr[3*1440:] / close_arr[:-3*1440] - 1) * 100

# ── helper arrays (from Pearson findings) ────────────────────────────────
high_360_midrange  = (osc[360]["high"] >= 38) & (osc[360]["high"] <= 55)  # Q3 sweet spot
high_240_midrange  = (osc[240]["high"] >= 35) & (osc[240]["high"] <= 55)
gap_5m_large       = osc[5]["gap"] > 10           # Q4-Q5 from Pearson
os_frac_B          = np.mean([osc[tf]["fast"] < 35 for tf in [7,10,15]], axis=0)

# ── cross detection ───────────────────────────────────────────────────────
def cross_above(s, h):
    return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h):
    return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

crosses = {}
for tf in [60, 120, 180, 240, 360]:
    s, h, g = osc[tf]["slow"], osc[tf]["high"], osc[tf]["gap"]
    crosses[tf] = {
        "bull": cross_above(s, h),
        "bear": cross_below(s, h),
        "gap":  g,
    }

# ── simulate ──────────────────────────────────────────────────────────────
def simulate(entry_sig, exit_sig, direction, timeout=TIMEOUT_7D):
    trades = []
    in_trade = False; eb = 0; ep = 0.0
    for i in range(WARMUP, n):
        if in_trade:
            hold = i - eb
            pnl  = (close_arr[i]/ep - 1) if direction == "long" else (ep/close_arr[i] - 1)
            net  = pnl * 10000 * LEVERAGE - FEE_BPS
            if exit_sig[i] or hold >= timeout:
                trades.append({"entry_bar": eb, "exit_bar": i,
                                "net_bps": net, "hold_bars": hold,
                                "year": idx_arr[eb].year})
                in_trade = False
        elif entry_sig[i]:
            in_trade = True; eb = i; ep = close_arr[i]
    return trades

def combined_simulate(long_entry, long_exit, short_entry, short_exit, timeout=TIMEOUT_7D):
    """Trade LONG and SHORT independently, merge by entry time."""
    tl = simulate(long_entry,  long_exit,  "long",  timeout)
    ts = simulate(short_entry, short_exit, "short", timeout)
    for t in tl: t["direction"] = "long"
    for t in ts: t["direction"] = "short"
    return sorted(tl + ts, key=lambda x: x["entry_bar"])

def metrics(trades, label=""):
    if len(trades) < 5:
        return {"label": label, "n": 0, "tpy": 0, "wr": 0,
                "avg": 0, "ann": 0, "sharpe": -99, "by_year": {}}
    df_t = pd.DataFrame(trades)
    tpy  = len(df_t) / N_YEARS
    wr   = (df_t["net_bps"] > 0).mean() * 100
    avg  = df_t["net_bps"].mean()
    ann  = avg / 10000 * tpy * 100
    std  = df_t["net_bps"].std()
    sh   = avg / std * np.sqrt(tpy) if std > 0 else 0
    by_yr = {}
    for yr, g in df_t.groupby("year"):
        g_avg = g["net_bps"].mean()
        by_yr[yr] = {"n": len(g), "wr": (g["net_bps"]>0).mean()*100,
                     "ann": g_avg/10000*len(g)*100}
    return {"label": label, "n": len(df_t), "tpy": round(tpy,1), "wr": round(wr,1),
            "avg": round(avg,1), "ann": round(ann,1), "sharpe": round(sh,3),
            "by_year": by_yr, "trades": df_t}

def pos_years(m):
    return sum(1 for yr in YEARS if m["by_year"].get(yr, {}).get("ann", -1) > 0)

def prow(m, tag=""):
    if m["n"] == 0: return
    py = pos_years(m)
    star = " ★" if m["sharpe"] > 1.0 else ""
    print(f"  {m['label']:<62} N={m['tpy']:>5.1f}  WR={m['wr']:>5.1f}%  "
          f"Sh={m['sharpe']:>6.3f}  Ann={m['ann']:>+7.1f}%  [{py}/5]{star}{tag}")

all_results = []

# ── BASELINE (reference) ──────────────────────────────────────────────────
print("\n" + "="*74)
print("  BASELINE — original S7 COMBINED 360m gap≥0.5")
print("="*74)

base_long_entry  = crosses[360]["bull"] & (crosses[360]["gap"] >= 0.5)
base_short_entry = crosses[360]["bear"] & (crosses[360]["gap"] >= 0.5)
base_long_exit   = crosses[360]["bear"]
base_short_exit  = crosses[360]["bull"]

m_base = metrics(
    combined_simulate(base_long_entry, base_long_exit,
                      base_short_entry, base_short_exit),
    "BASELINE S7 COMBINED 360m gap≥0.5"
)
prow(m_base); all_results.append(m_base)

# ── STRATEGY A: Gap relaxation + high_360m quality filter ────────────────
print("\n" + "="*74)
print("  STRATEGY A: Loosen 360m gap + apply high_360m midrange quality filter")
print("="*74)

for gap in [0.2, 0.3, 0.4, 0.5]:
    for use_hfilter in [False, True]:
        hf = high_360_midrange if use_hfilter else np.ones(n, dtype=bool)
        le = crosses[360]["bull"] & (crosses[360]["gap"] >= gap) & hf & (mom_7d < 5)
        se = crosses[360]["bear"] & (crosses[360]["gap"] >= gap) & hf
        m  = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                     f"A: 360m gap≥{gap} h360{'_mid' if use_hfilter else ''} mom<5")
        prow(m); all_results.append(m)

# ── STRATEGY B: Pre-cross on 240m — enter before 360m cross completes ────
print("\n" + "="*74)
print("  STRATEGY B: 240m cross + 360m slope turning (pre-360m-cross entry)")
print("="*74)

f360_rising_12h  = osc[360]["slope_12h"] > 0
f360_falling_12h = osc[360]["slope_12h"] < 0
s360_not_bull    = ~osc[360]["slow_above"]  # 360m hasn't crossed yet
s360_not_bear    = osc[360]["slow_above"]

for gap_240 in [0.5, 1.0]:
    # LONG: 240m bull cross while 360m slope rising but NOT yet crossed
    le = (crosses[240]["bull"] & (crosses[240]["gap"] >= gap_240)
          & f360_rising_12h & s360_not_bull & (mom_7d < 5))
    # SHORT: 240m bear cross while 360m slope falling but NOT yet crossed
    se = (crosses[240]["bear"] & (crosses[240]["gap"] >= gap_240)
          & f360_falling_12h & s360_not_bear)
    # Exit: wait for 360m cross to complete then reverse
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"B: 240m cross gap≥{gap_240} + 360m pre-cross slope")
    prow(m); all_results.append(m)

    # Also: 240m cross when 360m is already aligned (post-cross, same direction)
    le2 = (crosses[240]["bull"] & (crosses[240]["gap"] >= gap_240)
           & osc[360]["slow_above"] & (mom_7d < 5))
    se2 = (crosses[240]["bear"] & (crosses[240]["gap"] >= gap_240)
           & ~osc[360]["slow_above"])
    m2 = metrics(combined_simulate(le2, base_long_exit, se2, base_short_exit),
                 f"B: 240m cross gap≥{gap_240} + 360m aligned (same dir)")
    prow(m2); all_results.append(m2)

# ── STRATEGY C: 120m cross + 240m AND 360m aligned ───────────────────────
print("\n" + "="*74)
print("  STRATEGY C: 120m cross + 240m+360m already aligned (multi-TF confirm)")
print("="*74)

grpD_all_aligned_bull = np.all([osc[tf]["slow_above"] for tf in [120,180,240,360]], axis=0)
grpD_all_aligned_bear = np.all([~osc[tf]["slow_above"] for tf in [120,180,240,360]], axis=0)

for gap_120 in [0.5, 1.0, 2.0]:
    # LONG: 120m bull cross when ALL D-group + 360m already in uptrend
    le = (crosses[120]["bull"] & (crosses[120]["gap"] >= gap_120)
          & osc[240]["slow_above"] & osc[360]["slow_above"] & (mom_7d < 5))
    se = (crosses[120]["bear"] & (crosses[120]["gap"] >= gap_120)
          & ~osc[240]["slow_above"] & ~osc[360]["slow_above"])
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"C: 120m cross gap≥{gap_120} + 240m+360m aligned")
    prow(m); all_results.append(m)

# ── STRATEGY D: Cascade-of-crosses — 2+ TFs cross same direction ─────────
print("\n" + "="*74)
print("  STRATEGY D: Cascade — 2+ TF bull/bear crosses within N bars")
print("="*74)

def build_cascade_cross_signal(direction, tfs, window_bars, gap_min):
    """Fire when 2+ TFs cross in given direction within window_bars of each other."""
    # Track last cross time for each TF
    last_cross = {tf: -window_bars * 2 for tf in tfs}
    sig = np.zeros(n, dtype=bool)
    cross_key = "bull" if direction == "long" else "bear"
    for i in range(WARMUP, n):
        # Update last cross
        for tf in tfs:
            if crosses[tf][cross_key][i] and crosses[tf]["gap"][i] >= gap_min:
                last_cross[tf] = i
        # Count how many TFs crossed within window
        count = sum(1 for tf in tfs if i - last_cross[tf] <= window_bars)
        if count >= 2 and not any(crosses[tf][cross_key][i] for tf in tfs):
            pass  # already counted at cross moment
        # Fire signal when LATEST cross brings count to 2+
        if any(crosses[tf][cross_key][i] and crosses[tf]["gap"][i] >= gap_min
               for tf in tfs):
            count_now = sum(1 for tf in tfs
                           if i - last_cross[tf] <= window_bars and last_cross[tf] <= i)
            if count_now >= 2:
                sig[i] = True
    return sig

for window in [720, 1440, 2880]:  # 12H, 24H, 48H
    for gap in [0.5, 1.0]:
        le = build_cascade_cross_signal("long",  [120,240,360], window, gap) & (mom_7d < 5)
        se = build_cascade_cross_signal("short", [120,240,360], window, gap)
        lbl = f"D: cascade 120+240+360 cross w={window//60}H gap≥{gap}"
        m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit), lbl)
        prow(m); all_results.append(m)

# ── STRATEGY E: 360m OR 240m cross — union of signals ────────────────────
print("\n" + "="*74)
print("  STRATEGY E: Union — 360m OR 240m cross with quality filters")
print("="*74)

# Quality filters from all research
quality_long  = (mom_7d < 5) & high_360_midrange
quality_short = ~high_360_midrange | (osc[360]["fast"] < 50)  # NOT high OB on 360m

for gap in [0.5, 1.0]:
    le = ((crosses[360]["bull"] & (crosses[360]["gap"] >= gap)) |
          (crosses[240]["bull"] & (crosses[240]["gap"] >= gap) & osc[360]["slow_above"])) & quality_long
    se = ((crosses[360]["bear"] & (crosses[360]["gap"] >= gap)) |
          (crosses[240]["bear"] & (crosses[240]["gap"] >= gap) & ~osc[360]["slow_above"]))
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"E: (360m OR 240m+ctx) gap≥{gap} + quality filters")
    prow(m); all_results.append(m)

# Without quality filter on LONG to see raw count
for gap in [0.5, 1.0]:
    le = ((crosses[360]["bull"] & (crosses[360]["gap"] >= gap)) |
          (crosses[240]["bull"] & (crosses[240]["gap"] >= gap) & osc[360]["slow_above"]))
    se = ((crosses[360]["bear"] & (crosses[360]["gap"] >= gap)) |
          (crosses[240]["bear"] & (crosses[240]["gap"] >= gap) & ~osc[360]["slow_above"]))
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"E: (360m OR 240m+ctx) gap≥{gap} no extra filter")
    prow(m); all_results.append(m)

# ── STRATEGY F: Oscillator STATE signal (no cross required) ──────────────
# Enter when: high_360m in 40-55, fast_360m rising 12H, slow crosses above high within 2 days
# Effectively: "pre-cross + midrange state"
print("\n" + "="*74)
print("  STRATEGY F: Oscillator state — high_360m midrange + slope turning")
print("="*74)

# State-based: high_360m enters 40-55 band while slope is turning positive
h360_prev = np.roll(osc[360]["high"], 1)
entering_midrange_bull = (h360_prev < 40) & (osc[360]["high"] >= 40) & (osc[360]["high"] <= 55)
entering_midrange_bear = (h360_prev > 55) & (osc[360]["high"] <= 55) & (osc[360]["high"] >= 38)

for slope_thresh in [0, 2, 5]:
    le = (entering_midrange_bull & (osc[360]["slope_12h"] > slope_thresh)
          & (mom_7d < 5))
    se = (entering_midrange_bear & (osc[360]["slope_12h"] < -slope_thresh))
    m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                f"F: h360 enters midrange + slope>{slope_thresh}")
    prow(m); all_results.append(m)

# ── STRATEGY G: Best combined — 360m cross + top filters + 240m extension ─
print("\n" + "="*74)
print("  STRATEGY G: Research-informed combined signal — all quality layers")
print("="*74)

# LONG: 360m bull cross OR 240m bull cross (360m already aligned)
# Filters: mom<5, fast_360m rising 12H, slow_120m>high (already aligned on 2H)
f360_rising  = osc[360]["slope_12h"] > 0
f360_falling = osc[360]["slope_12h"] < 0
s120_bull    = osc[120]["slow_above"]
s120_bear    = ~osc[120]["slow_above"]

combos = [
    # (long_extra_filters, short_extra_filters, label_suffix)
    (f360_rising,          f360_falling,         "f360_slope"),
    (s120_bull,            s120_bear,             "s120_aligned"),
    (f360_rising & s120_bull, f360_falling & s120_bear, "slope+s120"),
    (f360_rising & high_360_midrange, f360_falling, "slope+h360mid"),
    (f360_rising & s120_bull & (mom_7d < 5), f360_falling & s120_bear, "slope+s120+mom"),
    (f360_rising & s120_bull & (mom_7d < 5) & high_360_midrange,
     f360_falling & s120_bear, "FULL_COMBO"),
]

for gap in [0.3, 0.5]:
    for lf, sf, sfx in combos:
        # 360m core + 240m extension
        le = ((crosses[360]["bull"] & (crosses[360]["gap"] >= gap)) |
              (crosses[240]["bull"] & (crosses[240]["gap"] >= gap) & osc[360]["slow_above"])) & lf
        se = ((crosses[360]["bear"] & (crosses[360]["gap"] >= gap)) |
              (crosses[240]["bear"] & (crosses[240]["gap"] >= gap) & ~osc[360]["slow_above"])) & sf
        m = metrics(combined_simulate(le, base_long_exit, se, base_short_exit),
                    f"G gap≥{gap}: 360+240ctx  {sfx}")
        prow(m); all_results.append(m)

# ── SUMMARY ───────────────────────────────────────────────────────────────
print("\n" + "="*74)
print("  FINAL LEADERBOARD — sorted by Sharpe (N/yr ≥ 15, Sharpe > 0.8)")
print("="*74)
print(f"\n  {'Label':<62}  {'N/yr':>5}  {'WR':>6}  {'Sharpe':>7}  {'Ann%':>7}  {'Pos/5':>6}")
print("  " + "-"*100)

valid = [r for r in all_results if r["tpy"] >= 15 and r["sharpe"] > 0.8 and r["n"] > 0]
valid.sort(key=lambda x: x["sharpe"], reverse=True)
seen = set()
for r in valid:
    k = r["label"]
    if k in seen: continue
    seen.add(k)
    py = pos_years(r)
    star = " ★" if r["sharpe"] > 1.2 else ""
    print(f"  {r['label']:<62}  {r['tpy']:>5.1f}  {r['wr']:>5.1f}%  "
          f"{r['sharpe']:>7.3f}  {r['ann']:>+7.1f}%  {py}/5{star}")

print("\n" + "="*74)
print("  HIGH FREQUENCY TABLE — sorted by N/yr (Sharpe > 1.0)")
print("="*74)
print(f"\n  {'Label':<62}  {'N/yr':>5}  {'WR':>6}  {'Sharpe':>7}  {'Ann%':>7}  {'Pos/5':>6}")
print("  " + "-"*100)
hf = [r for r in all_results if r["sharpe"] > 1.0 and r["n"] > 0]
hf.sort(key=lambda x: x["tpy"], reverse=True)
seen2 = set()
for r in hf[:20]:
    k = r["label"]
    if k in seen2: continue
    seen2.add(k)
    py = pos_years(r)
    print(f"  {r['label']:<62}  {r['tpy']:>5.1f}  {r['wr']:>5.1f}%  "
          f"{r['sharpe']:>7.3f}  {r['ann']:>+7.1f}%  {py}/5")

# ── PLOTS ─────────────────────────────────────────────────────────────────
BG = "#0d0d1a"; PANEL = "#1a1a2e"
C_WIN = "#2ecc71"; C_LOSS = "#e74c3c"; C_LONG = "#3498db"

def style(ax):
    ax.set_facecolor(PANEL); ax.tick_params(colors="white", labelsize=8)
    for sp in ["bottom","left"]: ax.spines[sp].set_color("#444")
    for sp in ["top","right"]:   ax.spines[sp].set_visible(False)

print("\nGenerating plots...")

# Pick best configs at different frequency bands for plotting
freq_bands = [
    ("10-20/yr", [r for r in all_results if 10<=r["tpy"]<20 and r["sharpe"]>0.9]),
    ("20-35/yr", [r for r in all_results if 20<=r["tpy"]<35 and r["sharpe"]>0.9]),
    ("35-60/yr", [r for r in all_results if 35<=r["tpy"]<60 and r["sharpe"]>0.8]),
    (">60/yr",   [r for r in all_results if r["tpy"]>=60    and r["sharpe"]>0.7]),
]

# ── Plot 1: Sharpe vs N/yr scatter (all results) ──────────────────────────
fig, ax = plt.subplots(figsize=(14, 8))
fig.suptitle("Expanded entry universe — Sharpe vs Trade Frequency", fontsize=13, fontweight="bold", color="white")

for r in all_results:
    if r["n"] == 0: continue
    py = pos_years(r)
    col = C_WIN if r["sharpe"] > 1.0 else C_LONG if r["sharpe"] > 0.5 else C_LOSS
    size = 80 if r["sharpe"] > 1.0 else 40
    ax.scatter(r["tpy"], r["sharpe"], c=col, s=size, alpha=0.75, edgecolors="white", linewidth=0.3)

# Label top configs
top_label = sorted([r for r in all_results if r["n"]>0], key=lambda x: x["sharpe"], reverse=True)[:12]
for r in top_label:
    short_lbl = r["label"][:35] + "…" if len(r["label"]) > 35 else r["label"]
    ax.annotate(short_lbl, (r["tpy"], r["sharpe"]),
                fontsize=6, color="white", alpha=0.9,
                xytext=(6, 3), textcoords="offset points")

# Reference lines
ax.axhline(1.366, color="yellow", linewidth=1, linestyle="--", alpha=0.5, label="Baseline Sharpe 1.366")
ax.axhline(1.0,   color="white",  linewidth=0.7, linestyle=":", alpha=0.4, label="Sharpe = 1.0")
ax.axvline(29,    color="yellow", linewidth=1, linestyle="--", alpha=0.5, label="Baseline 29/yr")

ax.set_xlabel("Trades per year", color="white", fontsize=11)
ax.set_ylabel("Sharpe ratio", color="white", fontsize=11)
ax.legend(fontsize=8, facecolor=PANEL, labelcolor="white")
style(ax)
fig.patch.set_facecolor(BG)
plt.tight_layout()
p1 = OUT / "fig1_sharpe_vs_freq.png"
plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

# ── Plot 2: Best config per freq band — year-by-year ─────────────────────
best_per_band = []
for band_label, candidates in freq_bands:
    if candidates:
        best = max(candidates, key=lambda x: x["sharpe"])
        best_per_band.append((band_label, best))

n_plots = len(best_per_band) + 1  # +1 for baseline
fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 6))
fig.suptitle("Best config per frequency band — year-by-year annual return", fontsize=13, fontweight="bold", color="white")
if n_plots == 1: axes = [axes]

# Baseline first
for idx, (lbl, m) in enumerate([(f"Baseline\n29/yr", m_base)] + best_per_band):
    ax = axes[idx]
    yr_data = m["by_year"]
    ys  = [yr for yr in YEARS if yr in yr_data]
    anv = [yr_data[yr]["ann"] for yr in ys]
    cols = [C_WIN if a > 0 else C_LOSS for a in anv]
    bars = ax.bar(ys, anv, color=cols, alpha=0.85, edgecolor="#333")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    for bar, a in zip(bars, anv):
        ax.text(bar.get_x()+bar.get_width()/2, a+(5 if a>=0 else -12),
                f"{a:+.0f}%", ha="center", fontsize=7, color="white")
    py = pos_years(m)
    ax.set_title(f"{lbl if idx==0 else m['label'][:30]}\nSh={m['sharpe']:.3f}  "
                 f"N={m['tpy']:.1f}/yr  [{py}/5]", fontsize=8, color="white")
    style(ax)

fig.patch.set_facecolor(BG)
plt.tight_layout()
p2 = OUT / "fig2_best_per_freq_band.png"
plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

# ── Plot 3: Cumulative equity for top 5 by Sharpe ────────────────────────
top5 = sorted([r for r in all_results if r["n"]>0 and "trades" in r],
              key=lambda x: x["sharpe"], reverse=True)[:5]

fig, axes = plt.subplots(1, len(top5), figsize=(5*len(top5), 5))
fig.suptitle("Cumulative equity — top 5 expanded entry configs", fontsize=13, fontweight="bold", color="white")
if len(top5) == 1: axes = [axes]
for idx, m in enumerate(top5):
    ax = axes[idx]
    df_t = m["trades"].sort_values("entry_bar").reset_index(drop=True)
    cum  = df_t["net_bps"].cumsum()
    col  = C_WIN if cum.iloc[-1] > 0 else C_LOSS
    ax.plot(cum.values, color=col, linewidth=2)
    ax.fill_between(range(len(cum)), cum.values, alpha=0.2, color=col)
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
    lbl = m["label"][:35] + "…" if len(m["label"]) > 35 else m["label"]
    ax.set_title(f"{lbl}\nSh={m['sharpe']:.3f}  {m['tpy']:.0f}/yr", fontsize=8, color="white")
    ax.set_xlabel("Trade #", color="white", fontsize=8)
    style(ax)
    if idx == 0: ax.set_ylabel("Cumulative net_bps", color="white")

fig.patch.set_facecolor(BG)
plt.tight_layout()
p3 = OUT / "fig3_top5_cumulative.png"
plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

print(f"  Saved: {p1.name}, {p2.name}, {p3.name}")
print("\nOpening charts...")
import subprocess
for p in [p1, p2, p3]:
    subprocess.Popen(["open", str(p)])
print("Done.")
