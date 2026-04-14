import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

FEE_BPS = 8.0; LEVERAGE = 5.0; N_YEARS = 5.3; TIMEOUT_7D = 10080; WARMUP = 1000
YEARS = [2021, 2022, 2023, 2024, 2025]
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
OUT = Path("./backtests/output/high_sharpe_charts")
OUT.mkdir(parents=True, exist_ok=True)

raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values; idx_arr = df.index; n = len(close_arr)
print(f"  Loaded {n:,} bars")

osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
               "gap": np.abs(slow - high),
               "gap_rel": np.abs(slow - high) / np.where(fast > 0, fast, 1),
               "slow_above": slow > high}

mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)

s360 = osc[360]["slow"]; h360 = osc[360]["high"]
gr360 = osc[360]["gap_rel"]
h240 = osc[240]["high"]

bull = cross_above(s360, h360)  # LONG entry
bear = cross_below(s360, h360)  # SHORT entry


# ═══════════════════════════════════════════════════════════════════════════════
# Simulation Engines
# ═══════════════════════════════════════════════════════════════════════════════

def simulate(le, se, lx, sx, label=""):
    """Standard simulation: entry/exit arrays, 7d timeout."""
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0; direction = 0
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; direction = 1
            elif se[i]:
                pos = -1; entry_i = i; entry_p = close_arr[i]; direction = -1
        else:
            timeout = (i - entry_i) >= TIMEOUT_7D
            exit_sig = (pos == 1 and lx[i]) or (pos == -1 and sx[i])
            if exit_sig or timeout:
                raw_ret = (close_arr[i] / entry_p - 1) * direction * LEVERAGE * 10000 - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "direction": "long" if direction==1 else "short",
                                "net_bps": raw_ret, "entry_i": entry_i, "exit_i": i,
                                "hold_bars": i - entry_i, "timeout": timeout and not exit_sig})
                pos = 0
    return pd.DataFrame(trades)

def simulate_trail(le, se, lx, sx, trig=300, rev=150, label=""):
    """Trailing stop simulation."""
    trades = []
    pos = 0; entry_i = 0; entry_p = 0.0; direction = 0; peak_bps = 0.0; trailing = False
    for i in range(WARMUP, n):
        if pos == 0:
            if le[i]:
                pos = 1; entry_i = i; entry_p = close_arr[i]; direction = 1; peak_bps = 0.0; trailing = False
            elif se[i]:
                pos = -1; entry_i = i; entry_p = close_arr[i]; direction = -1; peak_bps = 0.0; trailing = False
        else:
            curr_bps = (close_arr[i] / entry_p - 1) * direction * LEVERAGE * 10000
            if curr_bps > peak_bps:
                peak_bps = curr_bps
            if peak_bps >= trig:
                trailing = True
            timeout = (i - entry_i) >= TIMEOUT_7D
            trail_stop = trailing and (peak_bps - curr_bps) >= rev
            exit_sig = (pos == 1 and lx[i]) or (pos == -1 and sx[i])
            if exit_sig or timeout or trail_stop:
                raw_ret = curr_bps - FEE_BPS * 2
                yr = idx_arr[i].year
                trades.append({"year": yr, "direction": "long" if direction==1 else "short",
                                "net_bps": raw_ret, "entry_i": entry_i, "exit_i": i,
                                "hold_bars": i - entry_i, "timeout": timeout and not exit_sig and not trail_stop,
                                "trail_exit": trail_stop})
                pos = 0
    return pd.DataFrame(trades)


# ═══════════════════════════════════════════════════════════════════════════════
# Run Configs
# ═══════════════════════════════════════════════════════════════════════════════

print("\n  Running BASELINE...")
df_base = simulate(
    le=bull & (osc[360]["gap"] >= 0.5),
    se=bear & (osc[360]["gap"] >= 0.5),
    lx=bear, sx=bull, label="BASELINE"
)

print("  Running GR006_MOM...")
le_gr006 = bull & (gr360 >= 0.006) & (mom_7d < 5)
se_gr006 = bear & (gr360 >= 0.006) & (mom_7d < 5)
df_gr006 = simulate(le=le_gr006, se=se_gr006, lx=bear, sx=bull, label="GR006_MOM")

print("  Running GR006_MOM_TRAIL...")
df_gr006t = simulate_trail(le=le_gr006, se=se_gr006, lx=bear, sx=bull,
                            trig=300, rev=150, label="GR006_MOM_TRAIL")

print("  Running GR008_TRAIL_H240...")
le_gr008 = bull & (gr360 >= 0.008) & (h240 < 55)
se_gr008 = bear & (gr360 >= 0.008) & (h240 > 45)
df_gr008t = simulate_trail(le=le_gr008, se=se_gr008, lx=bear, sx=bull,
                            trig=300, rev=150, label="GR008_TRAIL_H240")

configs = {
    "BASELINE":         df_base,
    "GR006_MOM":        df_gr006,
    "GR006_MOM_TRAIL":  df_gr006t,
    "GR008_TRAIL_H240": df_gr008t,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Summary Stats
# ═══════════════════════════════════════════════════════════════════════════════

def stats(df_t, name):
    if df_t.empty:
        return {"name": name, "N": 0, "WR": 0, "mean_bps": 0, "Sharpe": 0, "Ann%": 0, "TPY": 0}
    N = len(df_t)
    wr = (df_t["net_bps"] > 0).mean() * 100
    mean_bps = df_t["net_bps"].mean()
    std_bps = df_t["net_bps"].std()
    sharpe = (mean_bps / std_bps * np.sqrt(N / N_YEARS)) if std_bps > 0 else 0
    ann_pct = df_t["net_bps"].sum() * LEVERAGE / 10000 / N_YEARS * 100
    tpy = N / N_YEARS
    return {"name": name, "N": N, "WR": wr, "mean_bps": mean_bps,
            "Sharpe": sharpe, "Ann%": ann_pct, "TPY": tpy}

summary = [stats(v, k) for k, v in configs.items()]
summary_df = pd.DataFrame(summary)

print("\n" + "="*80)
print(f"{'Config':<22} {'N':>5} {'WR%':>7} {'Mean bps':>10} {'Sharpe':>8} {'Ann%':>8} {'TPY':>6}")
print("-"*80)
for r in summary:
    print(f"{r['name']:<22} {r['N']:>5} {r['WR']:>7.1f} {r['mean_bps']:>10.1f} "
          f"{r['Sharpe']:>8.3f} {r['Ann%']:>8.1f} {r['TPY']:>6.1f}")
print("="*80)


# ═══════════════════════════════════════════════════════════════════════════════
# Chart helpers
# ═══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "BASELINE":         "#999999",
    "GR006_MOM":        "#4da6ff",
    "GR006_MOM_TRAIL":  "#ff9933",
    "GR008_TRAIL_H240": "#ff4444",
}

plt.style.use("dark_background")


# ─── Chart 1: Equity Curves ───────────────────────────────────────────────────

print("\n  Generating Chart 1: Equity Curves...")
fig, ax = plt.subplots(figsize=(14, 8))

for name, df_t in configs.items():
    if df_t.empty:
        continue
    r = next(x for x in summary if x["name"] == name)
    label = f"{name}  Sharpe={r['Sharpe']:.2f}  WR={r['WR']:.0f}%"
    cumsum = df_t["net_bps"].cumsum().values
    ax.plot(range(len(cumsum)), cumsum, color=COLORS[name], linewidth=1.6, label=label)

ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
ax.set_title("Cumulative P&L (bps) — All 4 Configurations", fontsize=14, pad=12)
ax.set_xlabel("Trade Number", fontsize=11)
ax.set_ylabel("Cumulative bps", fontsize=11)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(fontsize=9, loc="upper left")
ax.grid(alpha=0.2)
plt.tight_layout()
fig.savefig(OUT / "hs_fig1_equity_curves.png", dpi=150)
plt.close(fig)
print(f"    Saved: {OUT / 'hs_fig1_equity_curves.png'}")


# ─── Chart 2: Year Returns ────────────────────────────────────────────────────

print("  Generating Chart 2: Annual Returns...")
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()

for idx, (name, df_t) in enumerate(configs.items()):
    ax = axes[idx]
    r = next(x for x in summary if x["name"] == name)
    yr_ret = {}
    for yr in YEARS:
        sub = df_t[df_t["year"] == yr] if not df_t.empty else pd.DataFrame()
        yr_ret[yr] = sub["net_bps"].sum() / 10000 * LEVERAGE * 100 if not sub.empty else 0.0
    years_list = list(yr_ret.keys())
    vals = [yr_ret[y] for y in years_list]
    bar_colors = ["#44bb44" if v >= 0 else "#cc3333" for v in vals]
    bars = ax.bar(years_list, vals, color=bar_colors, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if val >= 0 else -1.5),
                f"{val:.1f}%", ha="center", va="bottom" if val >= 0 else "top",
                fontsize=8.5, color="white")
    ax.axhline(0, color="white", linewidth=0.5, alpha=0.5)
    ax.set_title(f"{name}\nSharpe={r['Sharpe']:.2f}", fontsize=10)
    ax.set_xlabel("Year", fontsize=9)
    ax.set_ylabel("Annual Return (%)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.2)

fig.suptitle("Annual Returns by Config (5× Leverage)", fontsize=13, y=1.01)
plt.tight_layout()
fig.savefig(OUT / "hs_fig2_year_returns.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {OUT / 'hs_fig2_year_returns.png'}")


# ─── Chart 3: Trade Distribution ─────────────────────────────────────────────

print("  Generating Chart 3: Trade Distribution...")
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()

for idx, (name, df_t) in enumerate(configs.items()):
    ax = axes[idx]
    r = next(x for x in summary if x["name"] == name)
    if not df_t.empty:
        longs = df_t[df_t["direction"] == "long"]["net_bps"]
        shorts = df_t[df_t["direction"] == "short"]["net_bps"]
        all_bps = df_t["net_bps"]
        bins = np.linspace(all_bps.min(), all_bps.max(), 41)
        if len(longs): ax.hist(longs, bins=bins, color="#4488ff", alpha=0.6, label="Long")
        if len(shorts): ax.hist(shorts, bins=bins, color="#ff8833", alpha=0.6, label="Short")
        ax.axvline(0, color="white", linewidth=1.2, linestyle="--", alpha=0.8)
        ax.axvline(r["mean_bps"], color="#ffff44", linewidth=1.2, linestyle="-", alpha=0.9,
                   label=f"Mean={r['mean_bps']:.0f}")
        ax.legend(fontsize=8)
    ax.set_title(f"{name}\nWR={r['WR']:.1f}%  Mean={r['mean_bps']:.1f} bps", fontsize=10)
    ax.set_xlabel("Net bps per Trade", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.2)

fig.suptitle("Trade Return Distribution — Long vs Short", fontsize=13, y=1.01)
plt.tight_layout()
fig.savefig(OUT / "hs_fig3_trade_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"    Saved: {OUT / 'hs_fig3_trade_distribution.png'}")


# ─── Chart 4: Drawdown ───────────────────────────────────────────────────────

print("  Generating Chart 4: Drawdown...")
fig, ax = plt.subplots(figsize=(14, 8))

for name, df_t in configs.items():
    if df_t.empty:
        continue
    cumsum = df_t["net_bps"].cumsum().values
    running_max = np.maximum.accumulate(cumsum)
    drawdown = cumsum - running_max  # negative values
    x = np.arange(len(drawdown))
    max_dd = drawdown.min()
    ax.plot(x, drawdown, color=COLORS[name], linewidth=1.5, label=f"{name}  MaxDD={max_dd:,.0f} bps")
    ax.fill_between(x, drawdown, 0, color=COLORS[name], alpha=0.18)
    # Annotate max drawdown
    worst_i = np.argmin(drawdown)
    ax.annotate(f"{max_dd:,.0f}", xy=(worst_i, max_dd),
                xytext=(worst_i + max(5, len(drawdown)//20), max_dd * 0.85),
                color=COLORS[name], fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=COLORS[name], lw=0.8))

ax.axhline(0, color="white", linewidth=0.5, alpha=0.4)
ax.set_title("Drawdown Curves — All 4 Configurations", fontsize=14, pad=12)
ax.set_xlabel("Trade Number", fontsize=11)
ax.set_ylabel("Drawdown (bps)", fontsize=11)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(fontsize=9, loc="lower left")
ax.grid(alpha=0.2)
plt.tight_layout()
fig.savefig(OUT / "hs_fig4_drawdown.png", dpi=150)
plt.close(fig)
print(f"    Saved: {OUT / 'hs_fig4_drawdown.png'}")

print("\n  All charts saved to:", OUT)
print("  Done.")
