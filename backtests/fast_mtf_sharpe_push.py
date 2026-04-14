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

print("Loading data...")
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

def simulate_long_only(le, lx_arr, timeout_bars, label, verbose=True, return_full=False):
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]
        else:
            timeout = (i - entry_i) >= timeout_bars
            exit_sig = lx_arr[i] if lx_arr is not None else False
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "net_bps": raw_ret, "hold_bars": i - entry_i,
                                "timeout": timeout and not exit_sig,
                                "entry_i": entry_i, "exit_i": i})
                pos = 0
    df_t = pd.DataFrame(trades)
    if len(df_t) == 0:
        if verbose: print(f"  {label}: NO TRADES")
        return df_t
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_t.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum() > 0)
    if verbose:
        print(f"  {label:<60} N={N:3d}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  mean={mean_bps:.0f}bps  Ann={ann:.0f}%  [{pos_years}/5]")
    return df_t

TIMEOUT = 7 * 1440
OUTDIR = BASE / "backtests/output/fast_mtf_sharpe_push"
all_results = []

# -------------------------------------------------------
# Build all signals
# -------------------------------------------------------
f120 = osc[120]["fast"]; s120 = osc[120]["slow"]; h120 = osc[120]["high"]
f60  = osc[60]["fast"];  s60  = osc[60]["slow"];  h60  = osc[60]["high"]
f180 = osc[180]["fast"]; s180 = osc[180]["slow"]; h180 = osc[180]["high"]
f240 = osc[240]["fast"]; s240 = osc[240]["slow"]; h240 = osc[240]["high"]
f5  = osc[5]["fast"];  s5  = osc[5]["slow"]
f7  = osc[7]["fast"];  s7  = osc[7]["slow"]
f15 = osc[15]["fast"]; s15 = osc[15]["slow"]

ltf_5m  = f5 < s5
ltf_7m  = f7 < s7
ltf_or  = ltf_5m | ltf_7m

# TOP 3 CONFIGS (from Script 1 expected results):
# Config A: gap>=0.5 + ltf_5m|ltf_7m + mom<-3  (expected best)
# Config B: gap>=0.5 + ltf_5m&ltf_7m + mom<-3  (stricter LTF)
# Config C: gap>=0.5 + ltf_5m|ltf_7m (no mom)  (baseline LTF)

def make_120m_entry(gap_thresh, ltf_filter, mom_thresh=None):
    os_zone = f120 < 35
    cross_up = cross_above_arr(f120, h120)
    gap_ok = (f120 - h120) >= gap_thresh
    entry = os_zone & cross_up & gap_ok & ltf_filter
    if mom_thresh is not None:
        entry = entry & (mom_7d < mom_thresh)
    return entry

lx_120 = cross_below_arr(f120, s120)

top3_configs = [
    ("A: gap>=0.5+ltf_5m|7m+mom<-3", make_120m_entry(0.5, ltf_or, -3), lx_120),
    ("B: gap>=0.5+ltf_5m&7m+mom<-3", make_120m_entry(0.5, ltf_5m & ltf_7m, -3), lx_120),
    ("C: gap>=0.5+ltf_5m|7m (no mom)", make_120m_entry(0.5, ltf_or, None), lx_120),
]

# ============================================================
print("\n" + "="*80)
print("SECTION 1 — Per-Year Breakdown for Top 3 Configs")
print("="*80)

for cfg_name, entry, lx in top3_configs:
    print(f"\n  {cfg_name}")
    df_t = simulate_long_only(entry, lx, TIMEOUT, cfg_name)
    if len(df_t) == 0:
        continue
    N = len(df_t)
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe_total = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    all_results.append({"label": cfg_name, "N": N,
                        "WR": (df_t.net_bps > 0).mean()*100,
                        "tpy": N/N_YEARS, "sharpe": sharpe_total,
                        "mean_bps": mean_bps,
                        "ann": df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100,
                        "pos_years": sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum()>0)})

    print(f"  {'Year':<6} {'N':>4} {'WR%':>6} {'SumBps':>8} {'Sharpe_yr':>10}")
    print(f"  {'-'*40}")
    for yr in YEARS:
        sub = df_t[df_t.year == yr]
        if len(sub) == 0:
            print(f"  {yr}   N=0")
            continue
        wr = (sub.net_bps > 0).mean() * 100
        sum_b = sub.net_bps.sum()
        std_y = sub.net_bps.std()
        sh_y = sub.net_bps.mean() / std_y * np.sqrt(len(sub)) if std_y > 0 else 0
        print(f"  {yr}   {len(sub):>4}  {wr:>5.1f}%  {sum_b:>8.0f}  {sh_y:>9.3f}")
    print(f"  {'ALL':6} {N:>4}  {(df_t.net_bps>0).mean()*100:>5.1f}%  {df_t.net_bps.sum():>8.0f}  {sharpe_total:>9.3f}")

# ============================================================
print("\n" + "="*80)
print("SECTION 2 — Top Decile vs Bottom Decile Trade Analysis")
print("="*80)

# Use Config A as reference
cfg_a_name, cfg_a_entry, cfg_a_lx = top3_configs[0]
df_a = simulate_long_only(cfg_a_entry, cfg_a_lx, TIMEOUT, cfg_a_name, verbose=False)

if len(df_a) >= 10:
    # Attach oscillator values at entry
    def attach_osc_vals(df_trades):
        idxs = df_trades["entry_i"].values
        d = df_trades.copy()
        d["f120_e"]   = [f120[i]    if i < n else np.nan for i in idxs]
        d["h120_e"]   = [h120[i]    if i < n else np.nan for i in idxs]
        d["gap_e"]    = [f120[i]-h120[i] if i < n else np.nan for i in idxs]
        d["h240_e"]   = [osc[240]["high"][i] if i < n else np.nan for i in idxs]
        d["h360_e"]   = [osc[360]["high"][i] if i < n else np.nan for i in idxs]
        d["mom7d_e"]  = [mom_7d[i] if i < n else np.nan for i in idxs]
        d["f60_e"]    = [f60[i]    if i < n else np.nan for i in idxs]
        d["f180_e"]   = [f180[i]   if i < n else np.nan for i in idxs]
        d["f240_e"]   = [f240[i]   if i < n else np.nan for i in idxs]
        return d

    df_a_full = attach_osc_vals(df_a)
    decile_n = max(1, len(df_a_full) // 10)
    top_d = df_a_full.nlargest(decile_n, "net_bps")
    bot_d = df_a_full.nsmallest(decile_n, "net_bps")

    def fmt_row(label, top_s, bot_s):
        print(f"  {label:<20}  top_d={top_s.mean():>8.3f}  bot_d={bot_s.mean():>8.3f}  diff={top_s.mean()-bot_s.mean():>8.3f}")

    print(f"\n  Config A: {cfg_a_name}")
    print(f"  Top decile N={len(top_d)}, Bot decile N={len(bot_d)}")
    print(f"  {'Metric':<20}  {'Top Decile':>10}  {'Bot Decile':>10}  {'Diff':>10}")
    print(f"  {'-'*55}")
    fmt_row("net_bps",    top_d.net_bps,  bot_d.net_bps)
    fmt_row("f120_at_entry", top_d.f120_e, bot_d.f120_e)
    fmt_row("h120_at_entry", top_d.h120_e, bot_d.h120_e)
    fmt_row("gap_at_entry",  top_d.gap_e,  bot_d.gap_e)
    fmt_row("h240_at_entry", top_d.h240_e, bot_d.h240_e)
    fmt_row("h360_at_entry", top_d.h360_e, bot_d.h360_e)
    fmt_row("mom7d_at_entry",top_d.mom7d_e, bot_d.mom7d_e)
    fmt_row("f60_at_entry",  top_d.f60_e,  bot_d.f60_e)
    fmt_row("f180_at_entry", top_d.f180_e, bot_d.f180_e)
    fmt_row("f240_at_entry", top_d.f240_e, bot_d.f240_e)
    fmt_row("hold_bars",  top_d.hold_bars, bot_d.hold_bars)

    print(f"\n  Top decile trade outcomes (net_bps):")
    print(f"    min={top_d.net_bps.min():.0f}  median={top_d.net_bps.median():.0f}  max={top_d.net_bps.max():.0f}")
    print(f"  Bot decile trade outcomes (net_bps):")
    print(f"    min={bot_d.net_bps.min():.0f}  median={bot_d.net_bps.median():.0f}  max={bot_d.net_bps.max():.0f}")

    # Additional quantile analysis
    print(f"\n  Year distribution — top decile:")
    print(f"    {top_d.year.value_counts().sort_index().to_dict()}")
    print(f"  Year distribution — bot decile:")
    print(f"    {bot_d.year.value_counts().sort_index().to_dict()}")

# ============================================================
print("\n" + "="*80)
print("SECTION 3 — Same Structure on Other Timeframes (60m, 180m, 240m)")
print("="*80)

def run_tf_variant(tf, gap_thresh=0.5, ltf_tf1=5, ltf_tf2=7, mom_thresh=-3, timeout_days=7):
    f  = osc[tf]["fast"];  s  = osc[tf]["slow"]; h  = osc[tf]["high"]
    lx = cross_below_arr(f, s)
    f_ltf1 = osc[ltf_tf1]["fast"]; s_ltf1 = osc[ltf_tf1]["slow"]
    f_ltf2 = osc[ltf_tf2]["fast"]; s_ltf2 = osc[ltf_tf2]["slow"]
    ltf_f = (f_ltf1 < s_ltf1) | (f_ltf2 < s_ltf2)

    os_z   = f < 35
    cross  = cross_above_arr(f, h)
    gap_ok = (f - h) >= gap_thresh
    entry  = os_z & cross & gap_ok & ltf_f & (mom_7d < mom_thresh)

    timeout_bars = timeout_days * 24 * 60  # minutes
    label = f"{tf}m OS+cross+gap>={gap_thresh}+ltf_{ltf_tf1}m|{ltf_tf2}m+mom<{mom_thresh}"
    df_t = simulate_long_only(entry, lx, timeout_bars, label)
    if len(df_t) > 0:
        N = len(df_t)
        mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
        sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
        all_results.append({"label": label, "N": N,
                             "WR": (df_t.net_bps > 0).mean()*100,
                             "tpy": N/N_YEARS, "sharpe": sharpe,
                             "mean_bps": mean_bps,
                             "ann": df_t.net_bps.sum()/10000*LEVERAGE/N_YEARS*100,
                             "pos_years": sum(1 for y in YEARS if df_t[df_t.year==y].net_bps.sum()>0)})
    return df_t

print("\n  60m timeframe variants:")
run_tf_variant(60)
run_tf_variant(60, gap_thresh=0.3)
run_tf_variant(60, mom_thresh=-2)
run_tf_variant(60, mom_thresh=-5)

print("\n  180m timeframe variants:")
run_tf_variant(180)
run_tf_variant(180, gap_thresh=0.3)
run_tf_variant(180, mom_thresh=-2)
run_tf_variant(180, mom_thresh=-5)

print("\n  240m timeframe variants:")
run_tf_variant(240)
run_tf_variant(240, gap_thresh=0.3)
run_tf_variant(240, mom_thresh=-2)
run_tf_variant(240, mom_thresh=-5)

# ============================================================
print("\n" + "="*80)
print("SECTION 4 — Union of 120m + 60m Entries")
print("="*80)

# Build 60m entry
os_60 = f60 < 35
cross_60 = cross_above_arr(f60, h60)
gap_60 = (f60 - h60) >= 0.5
ltf_60_entry = os_60 & cross_60 & gap_60 & ltf_or & (mom_7d < -3)
lx_60 = cross_below_arr(f60, s60)

# 120m entry (Config A)
cfg_a_entry_clean = make_120m_entry(0.5, ltf_or, -3)

# Union strategy: enter on either signal, use respective TF exit
# Approach: track which signal triggered, use corresponding exit
print("\n  Union: 120m OR 60m entry (exit on respective TF cross_below)")
trades_union = []
pos = 0; entry_i_u = 0; entry_p_u = 0.0; active_tf = None

for i in range(WARMUP, n):
    if pos == 0:
        if cfg_a_entry_clean[i]:
            pos = 1; entry_i_u = i; entry_p_u = close_arr[i]; active_tf = 120
        elif ltf_60_entry[i]:
            pos = 1; entry_i_u = i; entry_p_u = close_arr[i]; active_tf = 60
    else:
        timeout = (i - entry_i_u) >= TIMEOUT
        if active_tf == 120:
            exit_sig = lx_120[i]
        else:
            exit_sig = lx_60[i]
        if exit_sig or timeout:
            raw_ret = (close_arr[i] / entry_p_u - 1) * LEVERAGE * 10000 - FEE_BPS * 2
            yr = idx_arr[i].year
            trades_union.append({"year": yr, "net_bps": raw_ret,
                                  "hold_bars": i - entry_i_u,
                                  "timeout": timeout and not exit_sig,
                                  "tf": active_tf})
            pos = 0

df_u = pd.DataFrame(trades_union)
if len(df_u) > 0:
    N = len(df_u); WR = (df_u.net_bps > 0).mean() * 100
    mean_bps = df_u.net_bps.mean(); std_bps = df_u.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    tpy = N / N_YEARS
    ann = df_u.net_bps.sum() / 10000 * LEVERAGE / N_YEARS * 100
    pos_years = sum(1 for y in YEARS if df_u[df_u.year==y].net_bps.sum() > 0)
    print(f"  Union 120m+60m  N={N}  WR={WR:.1f}%  t/yr={tpy:.1f}  Sharpe={sharpe:.3f}  Ann={ann:.0f}%  [{pos_years}/5]")
    print(f"  Signal breakdown: 120m trades={df_u[df_u.tf==120].shape[0]}, 60m trades={df_u[df_u.tf==60].shape[0]}")
    all_results.append({"label": "Union 120m+60m entry", "N": N, "WR": WR, "tpy": tpy,
                         "sharpe": sharpe, "mean_bps": mean_bps, "ann": ann, "pos_years": pos_years})

    print(f"\n  Per-year (union):")
    for yr in YEARS:
        sub = df_u[df_u.year == yr]
        if len(sub) == 0: print(f"  {yr}: N=0"); continue
        wr = (sub.net_bps > 0).mean() * 100
        sh = sub.net_bps.mean() / sub.net_bps.std() * np.sqrt(len(sub)) if sub.net_bps.std() > 0 else 0
        print(f"  {yr}  N={len(sub):3d}  WR={wr:.1f}%  sum={sub.net_bps.sum():.0f}bps  Sharpe_yr={sh:.3f}")

# ============================================================
print("\n" + "="*80)
print("FINAL LEADERBOARD — All Configs Tested (Sharpe)")
print("="*80)
lb = pd.DataFrame(all_results).sort_values("sharpe", ascending=False)
for rank, (_, row) in enumerate(lb.head(15).iterrows(), 1):
    print(f"  #{rank:2d}  Sharpe={row.sharpe:.3f}  t/yr={row.tpy:.1f}  WR={row.WR:.1f}%  Ann={row.ann:.0f}%  [{int(row.pos_years)}/5]  {row.label}")

# ============================================================
print("\n  Generating charts...")

# Chart 1: Equity curves of top 3 configs side by side
fig, axes = plt.subplots(3, 1, figsize=(14, 14))
for idx, (cfg_name, entry, lx) in enumerate(top3_configs):
    df_t = simulate_long_only(entry, lx, TIMEOUT, cfg_name, verbose=False)
    if len(df_t) == 0:
        continue
    cumret = (df_t.net_bps.cumsum() / 10000 * LEVERAGE + 1)
    N = len(df_t); WR = (df_t.net_bps > 0).mean() * 100
    mean_bps = df_t.net_bps.mean(); std_bps = df_t.net_bps.std()
    sharpe = mean_bps / std_bps * np.sqrt(N / N_YEARS) if std_bps > 0 else 0
    axes[idx].plot(cumret.values, linewidth=1.5)
    axes[idx].axhline(1, color="gray", linestyle="--", alpha=0.5)
    axes[idx].set_title(f"Config {['A','B','C'][idx]}: {cfg_name[:60]}\nSharpe={sharpe:.3f}  N={N}  WR={WR:.1f}%", fontsize=9)
    axes[idx].set_ylabel("Cum Return")
    axes[idx].grid(True, alpha=0.3)

axes[-1].set_xlabel("Trade #")
plt.tight_layout()
plt.savefig(str(OUTDIR / "equity_curves_top3.png"), dpi=150)
plt.close()
print(f"  Saved equity_curves_top3.png")

# Chart 2: Sharpe scatter across TF variants + top3
fig, ax = plt.subplots(figsize=(12, 7))
lb_plot = lb[lb.N > 0]
colors_map = {"60": "blue", "120": "green", "180": "orange", "240": "red", "Union": "purple"}
for _, row in lb_plot.iterrows():
    tf_key = "Union" if "Union" in row.label else row.label.split("m")[0].strip()
    c = colors_map.get(tf_key, "gray")
    ax.scatter(row.tpy, row.sharpe, color=c, s=80, alpha=0.7, edgecolors="black", linewidth=0.4)

ax.axhline(1.0, color="orange", linestyle="--", alpha=0.5, label="Sharpe=1.0")
ax.axhline(1.262, color="green", linestyle="--", alpha=0.5, label="Sharpe=1.262 (baseline)")
ax.set_xlabel("Trades per Year")
ax.set_ylabel("Sharpe Ratio")
ax.set_title("Sharpe vs Trades/Year — All TF Variants")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Label top points
for _, row in lb_plot.head(5).iterrows():
    ax.annotate(f"S={row.sharpe:.3f}", (row.tpy, row.sharpe),
                fontsize=7, ha="left", va="bottom",
                xytext=(3, 3), textcoords="offset points")

plt.tight_layout()
plt.savefig(str(OUTDIR / "sharpe_scatter_all_tfs.png"), dpi=150)
plt.close()
print(f"  Saved sharpe_scatter_all_tfs.png")

lb.to_csv(str(OUTDIR / "all_results.csv"), index=False)
print(f"\nAll results saved to {OUTDIR}/all_results.csv")
print("\nScript 2 complete.")
