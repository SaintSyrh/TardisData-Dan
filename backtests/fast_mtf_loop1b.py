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

FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high),
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1)}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

def cross_above_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] <= b[i-1]) and (a[i] > b[i])
    return result

def cross_below_arr(a, b):
    result = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if not np.isnan(a[i]) and not np.isnan(b[i]):
            result[i] = (a[i-1] >= b[i-1]) and (a[i] < b[i])
    return result

def simulate_long_only(le, lx, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]: pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx[i] if lx is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

# Output directory
OUT = BASE / "backtests/output/fast_mtf_loop1b"
OUT.mkdir(parents=True, exist_ok=True)

TIMEOUT_7D = 7 * 24 * 60  # 7 days in minutes

# Store results for charts
all_results = {}  # label -> sharpe

print("=" * 80)
print("FAST MTF LOOP1B — OS+Cross on 60m, 180m, 240m (vs 120m benchmark)")
print("=" * 80)

# ─────────────────────────────────────────────
# 120m BENCHMARK (reference)
# ─────────────────────────────────────────────
print("\n--- 120m BENCHMARK ---")
f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
os120 = f120 < 35
cu120 = cross_above_arr(f120, h120)
gap120 = (f120 - h120) >= 0.5
lx120 = cross_below_arr(f120, s120)

# LTF for 120m: 15m and 30m
f15 = osc[15]["fast"]; s15 = osc[15]["slow"]
f30 = osc[30]["fast"]; s30 = osc[30]["slow"]
ltf_filter_120 = (f15 < s15) | (f30 < s30)

le_bench = os120 & cu120 & gap120 & ltf_filter_120
t_bench = simulate_long_only(le_bench, lx120, TIMEOUT_7D, "120m: OS+cross+gap0.5+LTF[15,30]")
if len(t_bench) > 0:
    s = t_bench.net_bps.mean() / t_bench.net_bps.std() * np.sqrt(len(t_bench) / N_YEARS)
    all_results["120m_benchmark"] = s

# ─────────────────────────────────────────────
# PER TIMEFRAME TESTING
# ─────────────────────────────────────────────

TF_CONFIGS = {
    60:  {"ltf": [10, 15],  "label": "60m",  "timeout": TIMEOUT_7D},
    180: {"ltf": [30, 45],  "label": "180m", "timeout": TIMEOUT_7D},
    240: {"ltf": [45, 60],  "label": "240m", "timeout": TIMEOUT_7D},
}

best_per_tf = {}  # tf -> (label, sharpe, trades_df, le_arr)

for TF, cfg in TF_CONFIGS.items():
    print(f"\n{'='*60}")
    print(f"TIMEFRAME: {TF}m  (LTF: {cfg['ltf'][0]}m + {cfg['ltf'][1]}m)")
    print('='*60)

    f = osc[TF]["fast"]; s = osc[TF]["slow"]; h = osc[TF]["high"]
    os_zone = f < 35
    cross_up = cross_above_arr(f, h)
    gap_ok = (f - h) >= 0.5
    lx = cross_below_arr(f, s)

    ltf_a_tf = cfg["ltf"][0]; ltf_b_tf = cfg["ltf"][1]
    fa = osc[ltf_a_tf]["fast"]; sa = osc[ltf_a_tf]["slow"]
    fb = osc[ltf_b_tf]["fast"]; sb = osc[ltf_b_tf]["slow"]
    ltf_filter = (fa < sa) | (fb < sb)

    timeout = cfg["timeout"]
    lbl = cfg["label"]
    best_sharpe = -999
    best_label = ""
    best_trades = None
    best_le = None

    # 1. Base: OS + cross_up + gap>=0.5, no LTF
    le1 = os_zone & cross_up & gap_ok
    t1 = simulate_long_only(le1, lx, timeout, f"{lbl}: OS+cross+gap0.5 (no LTF)")
    if len(t1) > 0:
        sh = t1.net_bps.mean() / t1.net_bps.std() * np.sqrt(len(t1) / N_YEARS) if t1.net_bps.std() > 0 else 0
        all_results[f"{lbl}_base"] = sh
        if sh > best_sharpe: best_sharpe = sh; best_label = f"{lbl}_base"; best_trades = t1; best_le = le1

    # 2. + LTF filter
    le2 = os_zone & cross_up & gap_ok & ltf_filter
    t2 = simulate_long_only(le2, lx, timeout, f"{lbl}: OS+cross+gap0.5+LTF")
    if len(t2) > 0:
        sh = t2.net_bps.mean() / t2.net_bps.std() * np.sqrt(len(t2) / N_YEARS) if t2.net_bps.std() > 0 else 0
        all_results[f"{lbl}_ltf"] = sh
        if sh > best_sharpe: best_sharpe = sh; best_label = f"{lbl}_ltf"; best_trades = t2; best_le = le2

    # 3. + LTF filter + mom_7d < -3%
    mom_filter_3 = mom_7d < -3
    le3 = os_zone & cross_up & gap_ok & ltf_filter & mom_filter_3
    t3 = simulate_long_only(le3, lx, timeout, f"{lbl}: OS+cross+gap0.5+LTF+mom<-3%")
    if len(t3) > 0:
        sh = t3.net_bps.mean() / t3.net_bps.std() * np.sqrt(len(t3) / N_YEARS) if t3.net_bps.std() > 0 else 0
        all_results[f"{lbl}_ltf_mom3"] = sh
        if sh > best_sharpe: best_sharpe = sh; best_label = f"{lbl}_ltf_mom3"; best_trades = t3; best_le = le3

    # 4. + LTF filter + mom_7d < -5%
    mom_filter_5 = mom_7d < -5
    le4 = os_zone & cross_up & gap_ok & ltf_filter & mom_filter_5
    t4 = simulate_long_only(le4, lx, timeout, f"{lbl}: OS+cross+gap0.5+LTF+mom<-5%")
    if len(t4) > 0:
        sh = t4.net_bps.mean() / t4.net_bps.std() * np.sqrt(len(t4) / N_YEARS) if t4.net_bps.std() > 0 else 0
        all_results[f"{lbl}_ltf_mom5"] = sh
        if sh > best_sharpe: best_sharpe = sh; best_label = f"{lbl}_ltf_mom5"; best_trades = t4; best_le = le4

    # 5. Gap sweep: 0.3, 0.5, 0.75, 1.0
    print(f"\n  -- Gap sweep for {lbl} --")
    for gap_thresh in [0.3, 0.5, 0.75, 1.0]:
        gap_filt = (f - h) >= gap_thresh
        le_g = os_zone & cross_up & gap_filt & ltf_filter
        t_g = simulate_long_only(le_g, lx, timeout, f"{lbl}: gap>={gap_thresh}+LTF")
        if len(t_g) > 0:
            sh = t_g.net_bps.mean() / t_g.net_bps.std() * np.sqrt(len(t_g) / N_YEARS) if t_g.net_bps.std() > 0 else 0
            all_results[f"{lbl}_gap{gap_thresh}"] = sh
            if sh > best_sharpe: best_sharpe = sh; best_label = f"{lbl}_gap{gap_thresh}"; best_trades = t_g; best_le = le_g

    best_per_tf[TF] = {"label": best_label, "sharpe": best_sharpe, "trades": best_trades, "le": best_le}

    # Per-year breakdown if Sharpe > 1.0
    if best_sharpe > 1.0 and best_trades is not None and len(best_trades) > 0:
        print(f"\n  *** Per-year breakdown for BEST: {best_label} (Sharpe={best_sharpe:.3f}) ***")
        for yr in YEARS:
            yt = best_trades[best_trades.year == yr]
            if len(yt) == 0:
                print(f"    {yr}: NO TRADES")
            else:
                net = yt.net_bps.sum()
                wr = (yt.net_bps > 0).mean() * 100
                print(f"    {yr}: N={len(yt):3d}  WR={wr:.1f}%  total={net:.0f}bps  mean={yt.net_bps.mean():.0f}bps")

# ─────────────────────────────────────────────
# MULTI-TF STRATEGIES
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print("MULTI-TF STRATEGIES (60m + 120m)")
print('='*60)

# Setup 60m signals
f60 = osc[60]["fast"]; s60 = osc[60]["slow"]; h60 = osc[60]["high"]
os60 = f60 < 35
cu60 = cross_above_arr(f60, h60)
gap60_ok = (f60 - h60) >= 0.5
lx60 = cross_below_arr(f60, s60)
f10 = osc[10]["fast"]; s10 = osc[10]["slow"]
f15b = osc[15]["fast"]; s15b = osc[15]["slow"]
ltf_filter_60 = (f10 < s10) | (f15b < s15b)
le60 = os60 & cu60 & gap60_ok & ltf_filter_60

# Setup 120m signals (already computed above)
le120 = le_bench  # OS+cross+gap+LTF

# 1. Multi-TF Union: 60m OR 120m (no overlap, 60m priority)
def simulate_union_60_120(le_60, lx_60, le_120, lx_120, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0; which_tf = 0
    for i in range(WARMUP, n):
        if pos == 0:
            # 60m has priority
            if le_60[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; which_tf = 60
            elif le_120[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; which_tf = 120
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_60[i] if which_tf == 60 else lx_120[i]
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i, "tf": which_tf})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

t_union = simulate_union_60_120(le60, lx60, le120, lx120, TIMEOUT_7D, "Union: 60m OR 120m (60m priority)")
if len(t_union) > 0:
    sh = t_union.net_bps.mean() / t_union.net_bps.std() * np.sqrt(len(t_union) / N_YEARS)
    all_results["union_60_120"] = sh

# 2. Multi-TF Stacked: 120m fires AND 60m already fired within last 120 bars
def simulate_stacked_120_confirmed_by_60(le_60, lx_120, timeout_bars, label):
    # Track 60m fires in a rolling window
    last_60m_fire = np.full(n, -9999)
    last_fire_idx = -9999
    for i in range(WARMUP, n):
        if le_60[i]:
            last_fire_idx = i
        last_60m_fire[i] = last_fire_idx

    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            # 120m fires AND 60m fired within last 120 bars
            if le120[i] and (i - last_60m_fire[i]) <= 120:
                pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_120[i]
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

t_stacked = simulate_stacked_120_confirmed_by_60(le60, lx120, TIMEOUT_7D, "Stacked: 120m + 60m prior (120 bars)")
if len(t_stacked) > 0:
    sh = t_stacked.net_bps.mean() / t_stacked.net_bps.std() * np.sqrt(len(t_stacked) / N_YEARS)
    all_results["stacked_120_conf_60"] = sh

# 3. Pyramid: enter on 60m cross, add on 120m cross if still in position
def simulate_pyramid_60_120(le_60, lx_60, le_120, lx_120, timeout_bars, label):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    size = 0  # 1 = 60m only, 2 = 60m + 120m
    add_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le_60[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; size = 1; add_p = 0.0
        else:
            # Add on 120m signal if still in position and not already added
            if size == 1 and le_120[i]:
                add_p = close_arr[i]; size = 2
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_60[i]
            if exit_sig or timeout:
                if size == 1:
                    raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                else:
                    # Average entry: (entry_p + add_p) / 2
                    avg_entry = (entry_p + add_p) / 2
                    raw_ret = (close_arr[i] / avg_entry - 1) * LEVERAGE * 10000 - FEE_BPS * (2 + 2)  # extra fee for 2nd entry
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i, "size": size})
                pos = 0; size = 0; add_p = 0.0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0: print(f"  {label}: NO TRADES"); return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    n2 = (df_t["size"] == 2).sum()
    print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]  (2x={n2})")
    return df_t

t_pyramid = simulate_pyramid_60_120(le60, lx60, le120, lx120, TIMEOUT_7D, "Pyramid: enter 60m, add 120m")
if len(t_pyramid) > 0:
    sh = t_pyramid.net_bps.mean() / t_pyramid.net_bps.std() * np.sqrt(len(t_pyramid) / N_YEARS)
    all_results["pyramid_60_120"] = sh

# ─────────────────────────────────────────────
# Per-year breakdown for multi-TF configs with Sharpe > 1.0
# ─────────────────────────────────────────────
multi_tf_results = [
    ("Union 60/120", t_union),
    ("Stacked 120+60", t_stacked),
    ("Pyramid 60+120", t_pyramid),
]
for lbl, tdf in multi_tf_results:
    if len(tdf) == 0: continue
    sh = tdf.net_bps.mean() / tdf.net_bps.std() * np.sqrt(len(tdf) / N_YEARS) if tdf.net_bps.std() > 0 else 0
    if sh > 1.0:
        print(f"\n  *** Per-year breakdown: {lbl} (Sharpe={sh:.3f}) ***")
        for yr in YEARS:
            yt = tdf[tdf.year == yr]
            if len(yt) == 0:
                print(f"    {yr}: NO TRADES")
            else:
                net = yt.net_bps.sum()
                wr = (yt.net_bps > 0).mean() * 100
                print(f"    {yr}: N={len(yt):3d}  WR={wr:.1f}%  total={net:.0f}bps  mean={yt.net_bps.mean():.0f}bps")

# ─────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print("Generating charts...")

# Equity curves for best config per TF
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Equity Curves — Best Config per Timeframe", fontsize=14)
tf_list = [60, 120, 180, 240]

for idx, TF in enumerate(tf_list):
    ax = axes[idx // 2][idx % 2]
    if TF == 120:
        tdf = t_bench
        lbl = "120m benchmark"
    else:
        info = best_per_tf.get(TF, {})
        tdf = info.get("trades")
        lbl = info.get("label", f"{TF}m best")

    if tdf is None or len(tdf) == 0:
        ax.set_title(f"{TF}m — NO TRADES")
        continue

    cumulative = tdf.net_bps.cumsum() / 10000 * 100  # convert to % (simplified)
    ax.plot(cumulative.values, linewidth=1.2)
    sh = tdf.net_bps.mean() / tdf.net_bps.std() * np.sqrt(len(tdf) / N_YEARS) if tdf.net_bps.std() > 0 else 0
    ax.set_title(f"{TF}m — {lbl}\nSharpe={sh:.3f}  N={len(tdf)}")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative bps/10000 x 100")
    ax.axhline(0, color="red", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "equity_curves.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"  Saved: equity_curves.png")

# Comparison bar chart — Sharpe across all configs
fig, ax = plt.subplots(figsize=(18, 7))
if all_results:
    labels = list(all_results.keys())
    sharpes = list(all_results.values())
    colors = []
    for lbl in labels:
        if lbl.startswith("60m"): colors.append("#2196F3")
        elif lbl.startswith("120m"): colors.append("#FF9800")
        elif lbl.startswith("180m"): colors.append("#4CAF50")
        elif lbl.startswith("240m"): colors.append("#9C27B0")
        else: colors.append("#607D8B")

    bars = ax.bar(range(len(labels)), sharpes, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(1.262, color="red", linewidth=2, linestyle="--", label="120m benchmark (1.262)")
    ax.axhline(1.0, color="orange", linewidth=1.5, linestyle=":", label="Sharpe = 1.0")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Sharpe Comparison — All Timeframes & Configs\n(Blue=60m, Orange=120m, Green=180m, Purple=240m, Gray=Multi-TF)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Annotate bars
    for i, (bar, sh) in enumerate(zip(bars, sharpes)):
        if abs(sh) > 0.01:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{sh:.2f}", ha="center", va="bottom", fontsize=7, rotation=45)

plt.tight_layout()
plt.savefig(OUT / "sharpe_comparison.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"  Saved: sharpe_comparison.png")

# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print("SUMMARY — All Sharpe Values")
print('='*60)
sorted_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)
for lbl, sh in sorted_results:
    marker = " *** BEAT BENCHMARK ***" if sh > 1.262 else (" >> above 1.0" if sh > 1.0 else "")
    print(f"  {lbl:<50}  Sharpe={sh:.3f}{marker}")

print(f"\nDone. Charts saved to {OUT}")
