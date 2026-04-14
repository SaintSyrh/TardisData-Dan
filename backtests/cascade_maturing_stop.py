"""
cascade_maturing_stop.py
Tests various "maturing stop" schemes for the cascade strategy.

Idea: as the trade upgrades its target (B→C→D→Macro), switch to an ATR
computed on the target group's native timeframe. Prevents multi-day trades
being shaken out by 15m noise; at entry, avoids compounding losses in trends.

Stop recalculation at each upgrade:
  new_stop = max(current_stop, curl_price - new_ATR * mult)
  (stop can only move UP — profit floor is never weakened)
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
    build_group_signals, build_entry_mask,
    GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade
)

FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]

TIMEOUTS = {
    "tight":    {"B": 240,  "C": 720,  "D": 2160, "Macro": 7200},
    "standard": {"B": 360,  "C": 1440, "D": 4320, "Macro": 10080},
}


# ── ATR computation ────────────────────────────────────────────────────────────

def compute_atr_tf(close_series, tf_minutes, n=14):
    """ATR on tf_minutes-minute bars, forward-filled to 1m resolution."""
    freq  = f"{tf_minutes}min"
    df_tf = close_series.resample(freq, label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()
    prev = df_tf["close"].shift(1)
    tr   = pd.concat([
        df_tf["high"] - df_tf["low"],
        (df_tf["high"] - prev).abs(),
        (df_tf["low"]  - prev).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=n, adjust=False).mean()
    return atr.reindex(close_series.index, method="ffill").values


# ── Core simulator ─────────────────────────────────────────────────────────────

def run_cascade_scheme(
    df, idx, close_arr, atr_arrs,
    os_curls, ob_curls, os_frac,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    fast360_min=0,
    timeout_set="standard",
    entry_stop_tf=15,    # ATR timeframe at entry; 0 = no initial stop
    entry_stop_mult=3.0,
    upgrade_stops=None,  # {target_level: (atr_tf_min, mult)} — applied when upgrading TO that level
    year_filter=None,
):
    """
    upgrade_stops example:
      {"C": (60, 2.0), "D": (240, 2.0), "Macro": (360, 2.0)}
      When the trade upgrades to target C, recalculate stop as:
        max(current_stop, curl_price - 60m_ATR * 2.0)
      This widens the timeframe of the stop but never lowers the floor.
    """
    if upgrade_stops is None:
        upgrade_stops = {}

    n        = len(close_arr)
    timeouts = TIMEOUTS[timeout_set]
    eg_idx   = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx+1:]
    if not ctx_groups:
        return pd.DataFrame()

    entry_mask_base = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl      = os_curls[entry_group].values
    fast360         = df["fast_360m"].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades = []
    in_trade    = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0
    stop_active = False
    target_level = ""

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = timeouts.get(target_level, 360)

            # ATR stop
            if stop_active and cur <= stop_price:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                "STOP", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False; continue

            # OB curl at current target
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and check_upgrade(upgrade_ctx, i)

                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        new_target = GROUP_ORDER[ci+1]

                        # Apply maturing stop when upgrading to new target
                        if new_target in upgrade_stops:
                            tf, mult = upgrade_stops[new_target]
                            atr_val  = atr_arrs[tf][i]
                            if not np.isnan(atr_val) and atr_val > 0:
                                new_stop = cur - atr_val * mult
                                # Only move stop UP (never widen the floor)
                                if stop_active:
                                    stop_price = max(stop_price, new_stop)
                                else:
                                    stop_price  = new_stop
                                    stop_active = True

                        target_level = new_target
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_"+target_level, entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            # Timeout
            if hold >= timeout:
                pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                "TIMEOUT", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False; continue

        if not in_trade and entry_curl[i] and entry_mask_base[i]:
            f360 = fast360[i]
            if f360 < fast360_min:
                continue

            ep = close_arr[i]

            # Initial stop at entry
            if entry_stop_tf > 0:
                at = atr_arrs[entry_stop_tf][i]
                if np.isnan(at) or at <= 0:
                    continue
                stop_price  = ep - at * entry_stop_mult
                stop_active = True
            else:
                stop_price  = 0.0
                stop_active = False

            in_trade     = True
            entry_bar    = i
            entry_price  = ep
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


# ── Metrics ────────────────────────────────────────────────────────────────────

def metrics(t):
    if t.empty or len(t) < 3:
        return None
    bps  = t["eq_bps"].values
    npy  = len(bps) / N_YEARS
    ann  = bps.sum() / N_YEARS / 100
    wr   = (bps > 0).mean()
    pct  = bps / 10000
    sh   = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 0 else -99
    cum  = np.cumsum(bps)
    dd   = (cum - np.maximum.accumulate(cum)).min()
    sp   = (t.get("exit_type", pd.Series()) == "STOP").mean()
    tout = (t.get("exit_type", pd.Series()) == "TIMEOUT").mean()
    return {
        "n": len(bps), "npy": npy, "wr": wr, "ann": ann,
        "sharpe": sh, "avg": bps.mean(), "maxdd": dd,
        "stop_pct": sp, "tout_pct": tout,
    }


# ── Scheme definitions ─────────────────────────────────────────────────────────
# (label, entry_tf, entry_mult, upgrade_stops, f360_min, timeout_set)

SCHEMES = [
    # ── Baselines ─────────────────────────────────────────────────────────────
    ("■ Fixed 15m×3.0 (original)",
     15, 3.0, {},                                                         0, "standard"),

    ("■ No stop, tight timeout (sweep winner)",
      0, 0.0, {},                                                          0, "tight"),

    ("■ No stop, tight timeout + f360>20",
      0, 0.0, {},                                                         20, "tight"),

    ("■ Fixed 15m×3.0 + f360>20",
     15, 3.0, {},                                                         20, "standard"),

    # ── No entry stop → activate maturing stop at first upgrade ───────────────
    ("  NoEntry → 15m×2@C, 60m×2@D, 240m×2@M  tight",
      0, 0.0, {"C":(15,2.0),"D":(60,2.0),"Macro":(240,2.0)},             0, "tight"),

    ("  NoEntry → 60m×2@C, 240m×2@D, 360m×2@M  tight",
      0, 0.0, {"C":(60,2.0),"D":(240,2.0),"Macro":(360,2.0)},            0, "tight"),

    ("  NoEntry → 60m×2@C, 240m×2@D, 360m×2@M  tight + f360>20",
      0, 0.0, {"C":(60,2.0),"D":(240,2.0),"Macro":(360,2.0)},           20, "tight"),

    ("  NoEntry → 60m×1.5@C, 240m×1.5@D  tight",
      0, 0.0, {"C":(60,1.5),"D":(240,1.5)},                               0, "tight"),

    ("  NoEntry → 60m×3@C, 240m×3@D  tight",
      0, 0.0, {"C":(60,3.0),"D":(240,3.0)},                               0, "tight"),

    ("  NoEntry → only 240m×2@D  tight",
      0, 0.0, {"D":(240,2.0)},                                             0, "tight"),

    ("  NoEntry → only 240m×2@D  tight + f360>20",
      0, 0.0, {"D":(240,2.0)},                                            20, "tight"),

    # ── No entry stop + standard timeout ─────────────────────────────────────
    ("  NoEntry standard timeout",
      0, 0.0, {},                                                           0, "standard"),

    ("  NoEntry std + 60m×2@C, 240m×2@D",
      0, 0.0, {"C":(60,2.0),"D":(240,2.0)},                               0, "standard"),

    ("  NoEntry std + 60m×2@C, 240m×2@D + f360>20",
      0, 0.0, {"C":(60,2.0),"D":(240,2.0)},                              20, "standard"),

    # ── 15m entry stop → widen at each upgrade ───────────────────────────────
    ("  15m×2 entry → 60m×2@C → 240m×2@D  standard",
     15, 2.0, {"C":(60,2.0),"D":(240,2.0)},                               0, "standard"),

    ("  15m×3 entry → 60m×2@C → 240m×2@D  standard",
     15, 3.0, {"C":(60,2.0),"D":(240,2.0)},                               0, "standard"),

    ("  15m×2 → full maturing + f360>20  standard",
     15, 2.0, {"C":(60,2.0),"D":(240,2.0),"Macro":(360,2.0)},            20, "standard"),

    ("  15m×3 → full maturing + f360>20  standard",
     15, 3.0, {"C":(60,2.0),"D":(240,2.0),"Macro":(360,2.0)},            20, "standard"),

    ("  15m×2 → full maturing + f360>20  tight",
     15, 2.0, {"C":(60,2.0),"D":(240,2.0),"Macro":(360,2.0)},            20, "tight"),

    # ── Fixed wider ATR throughout ────────────────────────────────────────────
    ("  Fixed 60m×2.0  standard",
     60, 2.0, {},                                                           0, "standard"),

    ("  Fixed 60m×2.0  standard + f360>20",
     60, 2.0, {},                                                          20, "standard"),

    ("  Fixed 60m×3.0  standard",
     60, 3.0, {},                                                           0, "standard"),

    ("  Fixed 240m×2.0  standard",
    240, 2.0, {},                                                           0, "standard"),

    ("  Fixed 240m×2.0  standard + f360>20",
    240, 2.0, {},                                                          20, "standard"),
]


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("Loading …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
    close_series = df["close"]
    close_arr    = close_series.values
    idx          = df.index

    print("Building oscillator signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    print("Computing ATR arrays (15m / 60m / 240m / 360m) …")
    atr_arrs = {}
    for tf in [15, 60, 240, 360]:
        print(f"  {tf}m …", end=" ", flush=True)
        atr_arrs[tf] = compute_atr_tf(close_series, tf)
        print("done")
    print()

    # ── Full metrics table ─────────────────────────────────────────────────────
    print("=" * 130)
    print("MATURING STOP SCHEME COMPARISON  (Entry group A, ctx_strictness=1.0, upgrade_ctx=0.5)")
    print("=" * 130)
    hdr = (f"  {'Scheme':<55}  {'N':>3}  {'N/yr':>5}  {'WR':>5}  {'Avg':>7}  "
           f"{'Ann%':>6}  {'Sharpe':>6}  {'MaxDD':>8}  {'Stop%':>5}  {'Tout%':>5}")
    print(hdr)
    print("  " + "-" * 120)

    all_results = []

    for scheme in SCHEMES:
        label, entry_tf, entry_mult, upgrade_stops, f360_min, tset = scheme
        t = run_cascade_scheme(
            df, idx, close_arr, atr_arrs,
            os_curls, ob_curls, os_frac,
            entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
            fast360_min=f360_min, timeout_set=tset,
            entry_stop_tf=entry_tf, entry_stop_mult=entry_mult,
            upgrade_stops=upgrade_stops,
        )
        m = metrics(t)
        if m is None:
            print(f"  {label:<55}  (no trades)")
            continue
        all_results.append((label, scheme, t, m))
        print(f"  {label:<55}  {m['n']:>3}  {m['npy']:>5.1f}  {m['wr']:>5.0%}  "
              f"{m['avg']:>+7.0f}  {m['ann']:>+6.1f}%  {m['sharpe']:>6.2f}  "
              f"{m['maxdd']:>8,.0f}  {m['stop_pct']:>5.0%}  {m['tout_pct']:>5.0%}")

    # ── Year-by-year for top schemes ───────────────────────────────────────────
    print("\n" + "=" * 130)
    print("YEAR-BY-YEAR BREAKDOWN — Top 10 by Sharpe")
    print("=" * 130)

    top = sorted(all_results, key=lambda x: x[3]["sharpe"], reverse=True)[:10]

    for rank, (label, scheme, t, m) in enumerate(top, 1):
        print(f"\n  #{rank}  {label}  [Sharpe {m['sharpe']:.2f} | +{m['ann']:.0f}%/yr | MaxDD {m['maxdd']:,.0f}]")
        print(f"       {'Year':>6}  {'N':>3}  {'WR':>5}  {'Avg':>7}  {'Tot%':>6}  {'Stop%':>6}  {'Tout%':>6}")
        print("       " + "-"*52)
        for yr in YEARS:
            ty = t[t["year"] == yr]
            if ty.empty:
                print(f"       {yr:>6}    0    —       —       —")
                continue
            bps  = ty["eq_bps"].values
            wr   = (bps > 0).mean()
            avg  = bps.mean()
            tot  = bps.sum() / 100
            sp   = (ty["exit_type"] == "STOP").mean()
            tout = (ty["exit_type"] == "TIMEOUT").mean()
            print(f"       {yr:>6}  {len(ty):>3}  {wr:>5.0%}  {avg:>+7.0f}  {tot:>+6.0f}%  "
                  f"{sp:>5.0%}  {tout:>5.0%}")
        print(f"       {'TOTAL':>6}  {m['n']:>3}  {m['wr']:>5.0%}  {m['avg']:>+7.0f}  "
              f"{m['ann']*N_YEARS:>+6.0f}%")

    # ── 2022 stop% analysis ────────────────────────────────────────────────────
    print("\n" + "=" * 130)
    print("2022 STOP-OUT RATE — All schemes (understanding the bear market problem)")
    print("=" * 130)
    print(f"  {'Scheme':<55}  {'2022 N':>6}  {'2022 WR':>7}  {'2022 Tot%':>9}  {'Stop%':>6}")
    print("  " + "-" * 90)
    for label, scheme, t, m in all_results:
        ty = t[t["year"] == 2022]
        if ty.empty:
            print(f"  {label:<55}   —")
            continue
        bps  = ty["eq_bps"].values
        wr   = (bps > 0).mean()
        tot  = bps.sum() / 100
        sp   = (ty["exit_type"] == "STOP").mean()
        print(f"  {label:<55}  {len(ty):>6}  {wr:>7.0%}  {tot:>+9.0f}%  {sp:>6.0%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
