"""
cascade_regime_analysis.py
What made 2021 cascade entries work and 2022+ fail?
Deep year-by-year analysis to find a working regime filter.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.chdir(str(Path(__file__).parent.parent))

from fast_mtf import compute_all
from correlate import load_trades
from backtests.cascade_backtest import (
    _compute_atr, build_group_signals, run_cascade
)

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
ALL_TFS  = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

def load():
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    return compute_all(raw, ALL_TFS)

def get_timestamps(df):
    return df.index

def yoy(trades_df, eq_col="eq_bps"):
    trades_df = trades_df.copy()
    trades_df["year"] = pd.to_datetime(trades_df["entry_time"]).dt.year
    out = {}
    for yr, g in trades_df.groupby("year"):
        n  = len(g)
        wr = (g[eq_col] > 0).mean()
        tot = g[eq_col].sum()
        out[yr] = {"n": n, "wr": wr, "total_bps": tot, "pct": tot/100}
    return out

def print_yoy(label, yb):
    print(f"\n  {label}")
    for yr in sorted(yb):
        d = yb[yr]
        sign = "+" if d["pct"] >= 0 else ""
        print(f"    {yr}: {d['n']:3} trades  WR={d['wr']:.0%}  {sign}{d['pct']:.0f}%")

def run_filtered_cascade(df, idx_arr, atr, os_curls, ob_curls, os_frac,
                         filter_mask=None, label=""):
    """Run cascade with an optional entry filter mask."""
    from backtests.cascade_backtest import (
        build_entry_mask, GROUP_ORDER, TIMEOUT_BY_TARGET,
        CONTEXT_FOR_UPGRADE, _trade
    )
    OSC_OB = 65.0; ATR_MULT = 3.0

    close_arr = df["close"].values
    atr_arr   = atr.values
    n         = len(close_arr)

    ctx_groups = GROUP_ORDER[1:]  # A entry → B,C,D,Macro context
    entry_mask_base = build_entry_mask(os_frac, ctx_groups, 1.0).values
    entry_curl      = os_curls["A"].values

    if filter_mask is not None:
        entry_mask_base = entry_mask_base & filter_mask

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    trades = []
    in_trade = False; entry_bar = 0; entry_price = 0.0
    stop_price = 0.0; target_level = ""; best_price = 0.0

    def check_ctx(groups, i, strictness=0.5):
        return all(os_frac_arr[g][i] >= strictness for g in groups)

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if cur <= stop_price:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({**_trade(entry_bar, i, entry_price, cur, hold, pnl, "STOP", "A", target_level),
                                "entry_time": idx_arr[entry_bar]})
                in_trade = False; continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_ctx(upgrade_ctx, i, 0.5):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti+1]
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({**_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                   "CURL_EXIT_"+target_level, "A", target_level),
                                   "entry_time": idx_arr[entry_bar]})
                    in_trade = False; continue

            if hold >= timeout:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({**_trade(entry_bar, i, entry_price, cur, hold, pnl, "TIMEOUT", "A", target_level),
                                "entry_time": idx_arr[entry_bar]})
                in_trade = False; continue

        if not in_trade and entry_curl[i] and entry_mask_base[i]:
            at = atr_arr[i]
            if np.isnan(at) or at <= 0: continue
            in_trade = True; entry_bar = i; entry_price = close_arr[i]
            stop_price = entry_price - at * ATR_MULT
            best_price = entry_price
            target_level = ctx_groups[0]

    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    return t

def summary_line(label, df):
    if df.empty: print(f"  {label:40}: NO TRADES"); return
    n=len(df); nyr=n/N_YEARS; wr=(df.eq_bps>0).mean()
    avg=df.eq_bps.mean(); ann=df.eq_bps.sum()/N_YEARS/100
    dd = (np.cumsum(df.eq_bps.values) - np.maximum.accumulate(np.cumsum(df.eq_bps.values))).min()
    print(f"  {label:40}: {n:3} ({nyr:5.1f}/yr)  WR={wr:.0%}  avg={avg:+6.0f}  Ann={ann:+6.1f}%  MaxDD={dd:,.0f}")

def main():
    print("Loading data …")
    df  = load()
    idx = df.index
    close = df["close"].values

    print("  Computing ATR and group signals …")
    atr = _compute_atr(df["close"])
    os_curls, ob_curls, os_frac = build_group_signals(df)
    n = len(df)

    # ── Baseline ──────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("BASELINE — full cascade, no regime filter")
    print("="*70)
    base = run_filtered_cascade(df, idx, atr, os_curls, ob_curls, os_frac, label="Baseline")
    summary_line("Baseline (no filter)", base)
    if not base.empty: print_yoy("Year-by-year:", yoy(base))

    # ── Characterise entry conditions per year ────────────────────────────────
    print("\n" + "="*70)
    print("ENTRY CONDITIONS — what was different in 2021 vs 2022?")
    print("="*70)

    if not base.empty:
        base_e = base.copy()
        base_e["year"] = pd.to_datetime(base_e["entry_time"]).dt.year
        base_e["entry_bar"] = base_e["entry_bar"].astype(int)

        # fast_360m, fast_120m, osCount at entry
        base_e["fast_360m_at_entry"] = df["fast_360m"].values[base_e["entry_bar"].values]
        base_e["fast_120m_at_entry"] = df["fast_120m"].values[base_e["entry_bar"].values]
        base_e["osCount_at_entry"]   = df["osCount"].values[base_e["entry_bar"].values]
        base_e["atr_pct_at_entry"]   = (atr.values[base_e["entry_bar"].values] /
                                         close[base_e["entry_bar"].values]) * 100
        # 200-bar EMA of close (on 1m = ~3.3H) — too short. Use 200*60 = 200H EMA
        ema200d = df["close"].ewm(span=200*60*24, adjust=False).mean()
        base_e["close_vs_200d"]     = (close[base_e["entry_bar"].values] /
                                        ema200d.values[base_e["entry_bar"].values] - 1) * 100

        print(f"\n  {'Year':4}  {'N':>3}  {'fast_360m':>10}  {'fast_120m':>10}  {'osCount':>8}  {'ATR%':>6}  {'vs200d%':>8}  {'WR':>5}  {'Ann%':>7}")
        print("  " + "-"*75)
        for yr, g in base_e.groupby("year"):
            wr  = (g.eq_bps > 0).mean()
            ann = g.eq_bps.sum() / N_YEARS / 100
            print(f"  {yr}  {len(g):3}  "
                  f"{g.fast_360m_at_entry.mean():10.1f}  "
                  f"{g.fast_120m_at_entry.mean():10.1f}  "
                  f"{g.osCount_at_entry.mean():8.1f}  "
                  f"{g.atr_pct_at_entry.mean():6.2f}  "
                  f"{g.close_vs_200d.mean():8.1f}  "
                  f"{wr:5.0%}  {ann:+7.1f}%")

    # ── Regime filters ────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("REGIME FILTER TESTS")
    print("="*70)

    close_s  = df["close"]
    ema200d  = close_s.ewm(span=200*60*24, adjust=False).mean()
    ema50d   = close_s.ewm(span=50*60*24, adjust=False).mean()
    ema200w  = close_s.ewm(span=200*60*24*7, adjust=False).mean()
    fast360  = df["fast_360m"].values
    atr_pct  = (atr.values / close) * 100

    filters = [
        ("close > 200d EMA",     (close_s > ema200d).values),
        ("close > 50d EMA",      (close_s > ema50d).values),
        ("close > 200w EMA",     (close_s > ema200w).values),
        ("fast_360m > 20",       fast360 > 20),
        ("fast_360m > 25",       fast360 > 25),
        ("fast_360m 15-65",      (fast360 >= 15) & (fast360 <= 65)),
        ("fast_360m < 30",       fast360 < 30),
        ("ATR% < 0.3",           atr_pct < 0.3),
        ("ATR% < 0.4",           atr_pct < 0.4),
        ("ATR% < 0.5",           atr_pct < 0.5),
        ("close > 200d + fast_360m > 20", (close_s > ema200d).values & (fast360 > 20)),
        ("close > 50d + ATR%<0.4",        (close_s > ema50d).values & (atr_pct < 0.4)),
        ("close > 200d + ATR%<0.5",       (close_s > ema200d).values & (atr_pct < 0.5)),
        ("close > 50d + fast360>20",      (close_s > ema50d).values & (fast360 > 20)),
    ]

    results = []
    for label, fmask in filters:
        t = run_filtered_cascade(df, idx, atr, os_curls, ob_curls, os_frac,
                                 filter_mask=fmask, label=label)
        summary_line(label, t)
        if not t.empty:
            results.append((label, t))

    # ── Year-by-year for top candidates ───────────────────────────────────────
    print("\n" + "="*70)
    print("YEAR-BY-YEAR FOR TOP FILTER CANDIDATES")
    print("="*70)

    # rank by ann return
    ranked = sorted(results, key=lambda x: x[1]["eq_bps"].sum(), reverse=True)
    for label, t in ranked[:5]:
        yb = yoy(t)
        print_yoy(label, yb)

    # ── ATR stop sensitivity ──────────────────────────────────────────────────
    print("\n" + "="*70)
    print("ATR STOP MULTIPLIER SENSITIVITY (no regime filter)")
    print("="*70)

    from backtests.cascade_backtest import build_entry_mask, GROUP_ORDER, TIMEOUT_BY_TARGET, CONTEXT_FOR_UPGRADE, _trade as _t2

    for atr_mult in [1.5, 2.0, 2.5, 3.0, 4.0]:
        class _Runner:
            def __init__(self, mult):
                self.mult = mult
            def run(self, df, idx, atr, os_curls, ob_curls, os_frac):
                close_arr = df["close"].values
                atr_arr   = atr.values
                n         = len(close_arr)
                ctx_groups = GROUP_ORDER[1:]
                entry_mask = build_entry_mask(os_frac, ctx_groups, 1.0).values
                entry_curl = os_curls["A"].values
                ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
                os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}
                trades = []; in_trade=False; entry_bar=0
                entry_price=0.0; stop_price=0.0; target_level=""
                def check_ctx(groups, i):
                    return all(os_frac_arr[g][i] >= 0.5 for g in groups)
                for i in range(200, n):
                    if in_trade:
                        cur=close_arr[i]; hold=i-entry_bar
                        timeout=TIMEOUT_BY_TARGET.get(target_level,360)
                        if cur <= stop_price:
                            pnl=(cur/entry_price-1)*10000-FEE_BPS
                            trades.append({**_t2(entry_bar,i,entry_price,cur,hold,pnl,"STOP","A",target_level),"entry_time":idx[entry_bar]})
                            in_trade=False; continue
                        if target_level and ob_curl_arr[target_level][i]:
                            upgrade_ctx=CONTEXT_FOR_UPGRADE.get(target_level,[])
                            if upgrade_ctx and check_ctx(upgrade_ctx,i):
                                ci=GROUP_ORDER.index(target_level)
                                if ci+1<len(GROUP_ORDER): target_level=GROUP_ORDER[ci+1]
                            else:
                                pnl=(cur/entry_price-1)*10000-FEE_BPS
                                trades.append({**_t2(entry_bar,i,entry_price,cur,hold,pnl,"CURL_EXIT_"+target_level,"A",target_level),"entry_time":idx[entry_bar]})
                                in_trade=False; continue
                        if hold >= timeout:
                            pnl=(cur/entry_price-1)*10000-FEE_BPS
                            trades.append({**_t2(entry_bar,i,entry_price,cur,hold,pnl,"TIMEOUT","A",target_level),"entry_time":idx[entry_bar]})
                            in_trade=False; continue
                    if not in_trade and entry_curl[i] and entry_mask[i]:
                        at=atr_arr[i]
                        if np.isnan(at) or at<=0: continue
                        in_trade=True; entry_bar=i; entry_price=close_arr[i]
                        stop_price=entry_price-at*self.mult
                        target_level=ctx_groups[0]
                if not trades: return pd.DataFrame()
                t=pd.DataFrame(trades)
                t["eq_bps"]=t["net_bps"]*LEVERAGE
                t["win"]=t["eq_bps"]>0
                return t

        r = _Runner(atr_mult)
        t = r.run(df, idx, atr, os_curls, ob_curls, os_frac)
        summary_line(f"ATR×{atr_mult}", t)

    # ── Best combined filter year-by-year ────────────────────────────────────
    print("\n" + "="*70)
    print("BEST FILTER: close>200d EMA — FULL YEAR-BY-YEAR")
    print("="*70)
    best_mask = (close_s > ema200d).values
    best_t = run_filtered_cascade(df, idx, atr, os_curls, ob_curls, os_frac, filter_mask=best_mask)
    if not best_t.empty:
        best_t["year"] = pd.to_datetime(best_t["entry_time"]).dt.year
        best_t["entry_bar"] = best_t["entry_bar"].astype(int)
        best_t["fast_360m"] = df["fast_360m"].values[best_t["entry_bar"].values]
        best_t["atr_pct"]   = (atr.values[best_t["entry_bar"].values] / close[best_t["entry_bar"].values]) * 100

        print(f"\n  {'Year':4}  {'N':>3}  {'WR':>5}  {'Avg bps':>8}  {'Ann%':>7}  {'fast360':>8}  {'ATR%':>6}")
        print("  " + "-"*55)
        for yr, g in best_t.groupby("year"):
            wr  = (g.eq_bps > 0).mean()
            ann = g.eq_bps.sum() / N_YEARS / 100
            print(f"  {yr}  {len(g):3}  {wr:5.0%}  {g.eq_bps.mean():+8.0f}  {ann:+7.1f}%  "
                  f"{g.fast_360m.mean():8.1f}  {g.atr_pct.mean():6.2f}")

        # by final target
        print("\n  By final target (200d EMA filter):")
        for tgt, g in best_t.groupby("final_target"):
            wr=(g.eq_bps>0).mean(); avg=g.eq_bps.mean(); ann=g.eq_bps.sum()/N_YEARS/100
            print(f"    {tgt}: n={len(g)} ({len(g)/N_YEARS:.1f}/yr)  WR={wr:.0%}  avg={avg:+.0f}  Ann={ann:+.1f}%")

    # ── Combined best: 200d + ATR filter ─────────────────────────────────────
    print("\n" + "="*70)
    print("COMBINED: close>200d + ATR%<0.5 — YEAR-BY-YEAR")
    print("="*70)
    combo_mask = (close_s > ema200d).values & (atr_pct < 0.5)
    combo_t = run_filtered_cascade(df, idx, atr, os_curls, ob_curls, os_frac, filter_mask=combo_mask)
    if not combo_t.empty:
        summary_line("200d + ATR%<0.5", combo_t)
        print_yoy("Year-by-year:", yoy(combo_t))

    print("\nDone.")

if __name__ == "__main__":
    main()
