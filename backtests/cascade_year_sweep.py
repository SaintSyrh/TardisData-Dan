"""
cascade_year_sweep.py
Per-year independent sweep across all cascade parameters to maximise Sharpe.
Goal: find what signal parameters work in each market environment.

Sweeps:
  - Entry group (A, B, C)
  - ATR stop multiplier (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, none)
  - Context strictness at entry (50%, 75%, 100%)
  - fast_360m minimum at entry (none, >15, >20, >25)
  - Timeout at each level (tight: 4H/12H/36H/5d, standard: 6H/24H/72H/7d, loose: 12H/48H/5d/14d)
  - fast_360m maximum (exclude OB entries: <65)

Reports best Sharpe per year plus heatmap of Sharpe vs ATR mult × entry group.
"""
import os, sys, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
os.chdir(str(Path(__file__).parent.parent))

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    _compute_atr, build_group_signals, build_entry_mask,
    GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade
)

FEE_BPS = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3

TIMEOUTS = {
    "tight":    {"B": 240,  "C": 720,  "D": 2160, "Macro": 7200},
    "standard": {"B": 360,  "C": 1440, "D": 4320, "Macro": 10080},
    "loose":    {"B": 720,  "C": 2880, "D": 7200, "Macro": 20160},
}

def run_cascade_custom(
    df, idx, close_arr, atr_arr,
    os_curls, ob_curls, os_frac,
    entry_group="A",
    atr_mult=3.0,
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    fast360_min=0,
    fast360_max=100,
    timeout_set="standard",
    year_filter=None,  # if set, only return trades from this year
):
    n = len(close_arr)
    timeouts = TIMEOUTS[timeout_set]
    eg_idx = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx+1:]
    if not ctx_groups:
        return pd.DataFrame()

    entry_mask_base = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl      = os_curls[entry_group].values

    fast360 = df["fast_360m"].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades = []
    in_trade = False; entry_bar = 0; entry_price = 0.0
    stop_price = 0.0; target_level = ""

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]; hold = i - entry_bar
            timeout = timeouts.get(target_level, 360)

            # stop
            if atr_mult > 0 and cur <= stop_price:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl, "STOP", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False; continue

            # OB curl at target
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_upgrade(upgrade_ctx, i):
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[ci+1]
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_"+target_level, entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            # timeout
            if hold >= timeout:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl, "TIMEOUT", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False; continue

        if not in_trade and entry_curl[i] and entry_mask_base[i]:
            f360 = fast360[i]
            if f360 < fast360_min or f360 > fast360_max:
                continue
            at = atr_arr[i] if atr_mult > 0 else 0
            if atr_mult > 0 and (np.isnan(at) or at <= 0):
                continue
            in_trade = True; entry_bar = i; entry_price = close_arr[i]
            stop_price = entry_price - at * atr_mult if atr_mult > 0 else 0
            target_level = ctx_groups[0]

    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    t["year"]   = pd.to_datetime(t["entry_time"]).dt.year
    if year_filter is not None:
        t = t[t["year"] == year_filter]
    return t

def sharpe(bps_arr, n_per_yr):
    if len(bps_arr) < 3: return -99
    pct = bps_arr / 10000
    if pct.std() == 0: return -99
    return pct.mean() / pct.std() * np.sqrt(n_per_yr)

def trade_metrics(t):
    if t.empty or len(t) < 3: return None
    bps = t["eq_bps"].values
    npy = len(bps) / N_YEARS
    ann = bps.sum() / N_YEARS / 100
    wr  = (bps > 0).mean()
    sh  = sharpe(bps, npy)
    cum = np.cumsum(bps)
    dd  = (cum - np.maximum.accumulate(cum)).min()
    return {"n": len(bps), "npy": npy, "wr": wr, "ann": ann, "sharpe": sh,
            "avg": bps.mean(), "maxdd": dd}

def main():
    print("Loading …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
    idx = df.index
    close_arr = df["close"].values
    atr       = _compute_atr(df["close"])
    atr_arr   = atr.values
    os_curls, ob_curls, os_frac = build_group_signals(df)
    print("  Ready.\n")

    years = [2021, 2022, 2023, 2024, 2025]

    # ── Parameter grid ────────────────────────────────────────────────────────
    param_grid = list(itertools.product(
        ["A", "B", "C"],        # entry_group
        [1.5, 2.0, 3.0, 4.0, 0],  # atr_mult (0 = no stop)
        [0.5, 0.75, 1.0],       # ctx_strictness
        [0, 15, 20, 25],        # fast360_min
        ["tight", "standard", "loose"],  # timeout_set
    ))
    print(f"Grid size: {len(param_grid)} combinations × {len(years)} years\n")

    # ── Per-year sweep ────────────────────────────────────────────────────────
    print("="*80)
    print("PER-YEAR BEST PARAMETERS (maximised for Sharpe, min 5 trades/yr)")
    print("="*80)

    all_year_best = {}

    for year in years:
        print(f"\n--- {year} ---")
        best = []
        for (eg, am, ctx, f360min, tset) in param_grid:
            t = run_cascade_custom(
                df, idx, close_arr, atr_arr,
                os_curls, ob_curls, os_frac,
                entry_group=eg, atr_mult=am,
                ctx_strictness=ctx,
                fast360_min=f360min,
                timeout_set=tset,
                year_filter=year,
            )
            if t.empty or len(t) < 3: continue
            m = trade_metrics(t)
            if m is None or m["npy"] < 3: continue  # min 3/yr for that year
            best.append({
                "entry": eg, "atr_mult": am, "ctx": ctx,
                "f360min": f360min, "timeout": tset,
                **m
            })

        if not best:
            print(f"  No configurations with ≥3 trades/yr")
            continue

        df_best = pd.DataFrame(best).sort_values("sharpe", ascending=False)
        all_year_best[year] = df_best

        print(f"  Top 10 by Sharpe (year={year}):")
        print(f"  {'Entry':>5}  {'ATR':>4}  {'Ctx':>4}  {'F360min':>6}  {'TOut':>8}  "
              f"{'N/yr':>5}  {'WR':>5}  {'Avg':>7}  {'Ann%':>6}  {'Sharpe':>6}")
        print("  " + "-"*72)
        for _, row in df_best.head(10).iterrows():
            print(f"  {row['entry']:>5}  {row['atr_mult']:>4.1f}  {row['ctx']:>4.2f}  "
                  f"{row['f360min']:>6}  {row['timeout']:>8}  "
                  f"{row['npy']:>5.1f}  {row['wr']:>5.0%}  {row['avg']:>+7.0f}  "
                  f"{row['ann']:>+6.1f}%  {row['sharpe']:>6.2f}")

    # ── Cross-year consistency check ──────────────────────────────────────────
    print("\n" + "="*80)
    print("CROSS-YEAR: Do any configs work in 3+ years?")
    print("="*80)

    # Collect configs that appear in top-20 for each year
    from collections import Counter
    config_appearances = Counter()
    config_data = defaultdict(dict)

    for year, df_yr in all_year_best.items():
        for _, row in df_yr.head(20).iterrows():
            key = (row["entry"], row["atr_mult"], row["ctx"], row["f360min"], row["timeout"])
            config_appearances[key] += 1
            config_data[key][year] = {"sharpe": row["sharpe"], "ann": row["ann"], "wr": row["wr"], "n": int(row["n"])}

    consistent = [(k, v) for k, v in config_appearances.items() if v >= 3]
    consistent.sort(key=lambda x: x[1], reverse=True)

    if not consistent:
        print("  No config appears in top-20 for 3+ years.")
        # Show configs appearing in 2+ years
        two_yr = [(k, v) for k, v in config_appearances.items() if v >= 2]
        two_yr.sort(key=lambda x: x[1], reverse=True)
        print(f"  Configs in top-20 for 2+ years: {len(two_yr)}")
        for key, count in two_yr[:15]:
            eg, am, ctx, f360min, tset = key
            yr_data = config_data[key]
            yr_str = "  ".join(f"{y}:{d['ann']:+.0f}%({d['sharpe']:.1f})" for y,d in sorted(yr_data.items()))
            print(f"    {eg}/{am:.1f}×/ctx{ctx:.2f}/f360>{f360min}/{tset}  →  {yr_str}")
    else:
        print(f"  {len(consistent)} configs appear in top-20 for 3+ years:")
        for key, count in consistent[:20]:
            eg, am, ctx, f360min, tset = key
            yr_data = config_data[key]
            yr_str = "  ".join(f"{y}:{d['ann']:+.0f}%({d['sharpe']:.1f})" for y,d in sorted(yr_data.items()))
            print(f"  {count}yrs  {eg}/{am:.1f}×/ctx{ctx:.2f}/f360>{f360min}/{tset}  →  {yr_str}")

    # ── Full backtest of top cross-year configs ───────────────────────────────
    print("\n" + "="*80)
    print("FULL 5.3-YEAR BACKTEST: Top cross-year configs")
    print("="*80)

    # also manually test some promising ones from the per-year analysis
    candidates = []
    if consistent:
        candidates = [k for k, _ in consistent[:5]]
    if len(candidates) < 5:
        two_yr = [(k,v) for k,v in config_appearances.items() if v >= 2]
        two_yr.sort(key=lambda x: x[1], reverse=True)
        candidates += [k for k, _ in two_yr[:10-len(candidates)]]

    # add baseline
    candidates = [("A", 3.0, 1.0, 0, "standard")] + candidates

    print(f"\n  {'Config':45}  {'N':>3}  {'N/yr':>5}  {'WR':>5}  "
          f"{'Avg':>7}  {'Ann%':>7}  {'Sharpe':>6}  {'MaxDD':>8}")
    print("  " + "-"*95)

    for key in candidates:
        eg, am, ctx, f360min, tset = key
        t = run_cascade_custom(
            df, idx, close_arr, atr_arr,
            os_curls, ob_curls, os_frac,
            entry_group=eg, atr_mult=am,
            ctx_strictness=ctx,
            fast360_min=f360min,
            timeout_set=tset,
        )
        if t.empty: continue
        m = trade_metrics(t)
        if m is None: continue
        label = f"{eg}/ATR{am:.1f}/ctx{ctx:.2f}/f360>{f360min}/{tset}"
        print(f"  {label:45}  {m['n']:>3}  {m['npy']:>5.1f}  {m['wr']:>5.0%}  "
              f"{m['avg']:>+7.0f}  {m['ann']:>+7.1f}%  {m['sharpe']:>6.2f}  {m['maxdd']:>8,.0f}")
        # year by year
        for yr in years:
            ty = t[t["year"] == yr]
            if ty.empty: continue
            bps = ty["eq_bps"].values
            wr  = (bps>0).mean()
            tot = bps.sum()/100
            print(f"    {yr}: {len(ty):2} trades  WR={wr:.0%}  total={tot:+.0f}%")
        print()

    print("Done.")

if __name__ == "__main__":
    main()
