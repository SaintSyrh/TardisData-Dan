"""
cascade_stop_study.py — Comprehensive stop loss mechanism study for MTF Cascade strategy.

5 parts:
  Part 1 — ATR(14, 15m) multiplier sweep (Group A entry, standard timeout)
  Part 2 — Fixed bps stop
  Part 3 — Trailing stop (activates at profit threshold, trails from peak)
  Part 4 — Maturing stop (widens ATR timeframe as cascade advances)
  Part 5 — Breakeven stop (move stop to entry / small profit after reaching threshold)
"""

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
from backtests.cascade_backtest import build_group_signals, build_entry_mask, GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS  = 8.0
LEVERAGE = 5.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]

TIMEOUT_BY_TARGET = {
    "B"    : 360,
    "C"    : 1440,
    "D"    : 4320,
    "Macro": 10080,
}

GROUPS = {
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}


# ── ATR computation ─────────────────────────────────────────────────────────────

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


# ── Metrics ──────────────────────────────────────────────────────────────────────

def metrics(t):
    if t is None or t.empty or len(t) < 3:
        return None
    bps  = t["eq_bps"].values
    npy  = len(bps) / N_YEARS
    ann  = bps.sum() / N_YEARS / 100
    wr   = (bps > 0).mean()
    pct  = bps / 10000
    sh   = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 0 else -99.0
    cum  = np.cumsum(bps)
    dd   = (cum - np.maximum.accumulate(cum)).min()
    sp   = (t["exit_type"] == "STOP").mean() if "exit_type" in t.columns else 0.0
    tout = (t["exit_type"] == "TIMEOUT").mean() if "exit_type" in t.columns else 0.0
    return {
        "n": len(bps), "npy": npy, "wr": wr, "ann": ann,
        "sharpe": sh, "avg": bps.mean(), "maxdd_bps": dd,
        "stop_pct": sp, "tout_pct": tout,
    }


def print_row(label, m, width=60):
    if m is None:
        print(f"  {label:<{width}}  (no trades)")
        return
    dd_k = m['maxdd_bps'] / 1000
    print(f"  {label:<{width}}  "
          f"N={m['n']:>3}  t/yr={m['npy']:>5.1f}  WR={m['wr']:>5.1%}  "
          f"mean={m['avg']:>+7.0f}bps  Sharpe={m['sharpe']:>5.2f}  "
          f"MaxDD={dd_k:>+7.1f}k-eq  Stop={m['stop_pct']:>4.0%}  Tout={m['tout_pct']:>4.0%}")


def year_by_year(t, label, indent="    "):
    if t is None or t.empty:
        return
    if "year" not in t.columns:
        t = t.copy()
        t["year"] = pd.to_datetime(t.get("entry_time", pd.Series(dtype="datetime64[ns]"))).dt.year
    print(f"\n  Year-by-year: {label}")
    print(f"  {indent}{'Year':>5}  {'N':>3}  {'WR':>5}  {'Avg eq':>8}  {'Tot%':>7}  {'Stop%':>6}  {'Tout%':>6}")
    print(f"  {indent}" + "-"*52)
    for yr in YEARS:
        ty = t[t["year"] == yr]
        if ty.empty:
            print(f"  {indent}{yr:>5}    0    —       —       —")
            continue
        bps  = ty["eq_bps"].values
        wr   = (bps > 0).mean()
        avg  = bps.mean()
        tot  = bps.sum() / 100
        sp   = (ty["exit_type"] == "STOP").mean() if "exit_type" in ty.columns else 0.0
        tout = (ty["exit_type"] == "TIMEOUT").mean() if "exit_type" in ty.columns else 0.0
        print(f"  {indent}{yr:>5}  {len(ty):>3}  {wr:>5.1%}  {avg:>+8.0f}  {tot:>+7.1f}%  {sp:>5.1%}  {tout:>5.1%}")


# ─────────────────────────────────────────────────────────────────────────────────
# CORE SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────────

def run_study_sim(
    close_arr, idx, atr_arrs,
    os_curls, ob_curls, os_frac,
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    # Stop type selection
    stop_mode="atr",        # "none" | "atr" | "fixed_bps" | "trail" | "maturing" | "breakeven"
    # ATR stop params
    atr_tf=15,
    atr_mult=2.5,
    # Fixed bps stop (from entry)
    fixed_stop_bps=None,    # e.g. -200 (negative = loss in bps, pre-leverage)
    # Trailing stop params
    trail_activate_bps=None,  # activate after this gain (bps, pre-leverage, e.g. 150)
    trail_distance_bps=None,  # trail this many bps below peak (e.g. 100)
    # Maturing stop params
    entry_stop_tf=15,
    entry_stop_mult=2.0,
    upgrade_stops=None,     # {target_level: (atr_tf_min, mult)}
    # Breakeven params
    be_activate_bps=None,   # move stop to entry after this gain (e.g. 150)
    be_lock_bps=0,          # lock in this many bps above entry (e.g. 50)
):
    """
    Unified simulator supporting all stop modes.
    """
    if upgrade_stops is None:
        upgrade_stops = {}

    n = len(close_arr)
    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx + 1:]
    if not ctx_groups:
        return pd.DataFrame()

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades      = []
    in_trade    = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0
    stop_active = False
    target_level = ""
    peak_price  = 0.0
    trail_live  = False
    be_triggered = False

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)
            gain_bps = (cur / entry_price - 1) * 10000  # pre-leverage, pre-fee

            # ── Trail stop logic ────────────────────────────────────────────────
            if stop_mode == "trail":
                if cur > peak_price:
                    peak_price = cur
                # Activate trail after threshold
                if not trail_live and gain_bps >= trail_activate_bps:
                    trail_live  = True
                    peak_price  = cur
                if trail_live:
                    new_stop = peak_price * (1 - trail_distance_bps / 10000)
                    stop_price  = max(stop_price, new_stop)
                    stop_active = True

            # ── Breakeven logic ─────────────────────────────────────────────────
            elif stop_mode == "breakeven":
                if not be_triggered and gain_bps >= be_activate_bps:
                    be_triggered = True
                    lock_price   = entry_price * (1 + be_lock_bps / 10000)
                    stop_price   = max(stop_price, lock_price)
                    stop_active  = True

            # ── ATR stop ────────────────────────────────────────────────────────
            if stop_active and cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl, "STOP", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False
                continue

            # ── OB curl at current target ────────────────────────────────────────
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and check_upgrade(upgrade_ctx, i)

                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        new_target = GROUP_ORDER[ci + 1]
                        # Maturing stop: widen ATR TF at each upgrade
                        if stop_mode == "maturing" and new_target in upgrade_stops:
                            tf, mult = upgrade_stops[new_target]
                            atr_val  = atr_arrs[tf][i]
                            if not np.isnan(atr_val) and atr_val > 0:
                                new_stop = cur - atr_val * mult
                                if stop_active:
                                    stop_price = max(stop_price, new_stop)
                                else:
                                    stop_price  = new_stop
                                    stop_active = True
                        target_level = new_target
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_" + target_level, entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── Timeout ─────────────────────────────────────────────────────────
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                "TIMEOUT", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False
                continue

        # ── New entry ────────────────────────────────────────────────────────────
        if not in_trade and entry_curl[i] and entry_mask[i]:
            ep = close_arr[i]

            stop_price   = 0.0
            stop_active  = False
            trail_live   = False
            be_triggered = False
            peak_price   = ep

            if stop_mode == "atr":
                at = atr_arrs[atr_tf][i] if atr_tf in atr_arrs else np.nan
                if np.isnan(at) or at <= 0:
                    continue
                stop_price  = ep - at * atr_mult
                stop_active = True

            elif stop_mode == "fixed_bps":
                stop_price  = ep * (1 + fixed_stop_bps / 10000)
                stop_active = True

            elif stop_mode == "maturing":
                if entry_stop_tf > 0:
                    at = atr_arrs[entry_stop_tf][i] if entry_stop_tf in atr_arrs else np.nan
                    if np.isnan(at) or at <= 0:
                        continue
                    stop_price  = ep - at * entry_stop_mult
                    stop_active = True

            elif stop_mode == "trail":
                # Trail not yet active; no initial stop unless explicitly set
                stop_active = False

            elif stop_mode == "breakeven":
                stop_active = False

            # "none" mode: stop_active stays False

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
    return t


# ─────────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 100)
    print("  CASCADE STOP LOSS STUDY")
    print("  5 Parts: ATR sweep | Fixed bps | Trailing | Maturing | Breakeven")
    print("=" * 100)

    print("\nLoading data …")
    raw          = load_trades("./output/BTCUSDT_trades_all.csv")
    df           = compute_all(raw, ALL_TFS)
    close_series = df["close"]
    close_arr    = close_series.values
    idx          = df.index
    print(f"  {len(close_arr):,} bars  |  {close_series.index[0].date()} → {close_series.index[-1].date()}")

    print("\nBuilding oscillator signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    print("\nComputing ATR arrays (10m / 15m / 60m / 240m / 360m) …")
    atr_arrs = {}
    for tf in [10, 15, 60, 240, 360]:
        print(f"  {tf}m …", end=" ", flush=True)
        atr_arrs[tf] = compute_atr_tf(close_series, tf)
        print("done")

    # common sim kwargs
    sim_kw = dict(
        close_arr=close_arr, idx=idx, atr_arrs=atr_arrs,
        os_curls=os_curls, ob_curls=ob_curls, os_frac=os_frac,
        entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
    )

    all_results = []  # (label, t, m) for final ranking

    W = 60  # label column width

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 1 — ATR multiplier sweep
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  PART 1 — ATR(14, 15m) Multiplier Sweep  [Group A entry, standard timeout]")
    print("=" * 100)

    p1_configs = [
        ("No stop (baseline)",              "none",  None,  None),
        ("ATR×1.5",                         "atr",   15,    1.5),
        ("ATR×2.0",                         "atr",   15,    2.0),
        ("ATR×2.5 (current documented)",    "atr",   15,    2.5),
        ("ATR×3.0",                         "atr",   15,    3.0),
        ("ATR×4.0",                         "atr",   15,    4.0),
    ]

    print(f"\n  {'Config':<{W}}  {'N':>3}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}  {'Stop%':>5}  {'Tout%':>5}")
    print("  " + "-" * 105)

    p1_results = []
    for label, mode, tf, mult in p1_configs:
        kw = {"stop_mode": mode}
        if mode == "atr":
            kw["atr_tf"]   = tf
            kw["atr_mult"] = mult
        t = run_study_sim(**sim_kw, **kw)
        m = metrics(t)
        p1_results.append((label, t, m))
        all_results.append((f"P1: {label}", t, m))
        print_row(label, m, W)

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 2 — Fixed bps stop
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  PART 2 — Fixed bps Stop  (pre-leverage, measured from entry)")
    print("=" * 100)

    p2_configs = [
        ("No stop (baseline)",    "none",       None),
        ("−150 bps stop",         "fixed_bps", -150),
        ("−200 bps stop",         "fixed_bps", -200),
        ("−300 bps stop",         "fixed_bps", -300),
        ("−500 bps stop",         "fixed_bps", -500),
    ]

    print(f"\n  {'Config':<{W}}  {'N':>3}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}  {'Stop%':>5}  {'Tout%':>5}")
    print("  " + "-" * 105)

    for label, mode, fbps in p2_configs:
        kw = {"stop_mode": mode}
        if mode == "fixed_bps":
            kw["fixed_stop_bps"] = fbps
        t = run_study_sim(**sim_kw, **kw)
        m = metrics(t)
        all_results.append((f"P2: {label}", t, m))
        print_row(label, m, W)

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 3 — Trailing stop
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  PART 3 — Trailing Stop  (Trail activates at X bps gain, trails Y bps from peak)")
    print("=" * 100)

    p3_configs = [
        ("Trail: activate +150bps, trail 100bps",                150, 100),
        ("Trail: activate +200bps, trail 150bps",                200, 150),
        ("Trail: activate +300bps, trail 150bps (proven config)", 300, 150),
        ("Trail: activate +300bps, trail 200bps",                300, 200),
    ]

    print(f"\n  {'Config':<{W}}  {'N':>3}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}  {'Stop%':>5}  {'Tout%':>5}")
    print("  " + "-" * 105)

    for label, act, dist in p3_configs:
        t = run_study_sim(**sim_kw,
                          stop_mode="trail",
                          trail_activate_bps=act,
                          trail_distance_bps=dist)
        m = metrics(t)
        all_results.append((f"P3: {label}", t, m))
        print_row(label, m, W)

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 4 — Maturing stop
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  PART 4 — Maturing Stop  (ATR TF widens with each cascade upgrade)")
    print("  Stop recalculates as max(current_stop, cur - new_ATR×mult)")
    print("=" * 100)

    maturing_upgrade = {
        "C"    : (60,  2.0),
        "D"    : (240, 2.0),
        "Macro": (360, 2.0),
    }

    # Maturing: 15m×2.0 entry → widen at upgrades
    t_mat_2  = run_study_sim(**sim_kw,
                              stop_mode="maturing",
                              entry_stop_tf=15, entry_stop_mult=2.0,
                              upgrade_stops=maturing_upgrade)
    m_mat_2  = metrics(t_mat_2)

    # Reference: fixed ATR×2.0 throughout (no widening)
    t_fix_2  = run_study_sim(**sim_kw,
                              stop_mode="atr", atr_tf=15, atr_mult=2.0)
    m_fix_2  = metrics(t_fix_2)

    p4_rows = [
        ("Maturing: 15m×2.0 → 60m×2.0@C → 240m×2.0@D → 360m×2.0@Macro", t_mat_2, m_mat_2),
        ("Fixed ATR×2.0 throughout (reference)",                           t_fix_2, m_fix_2),
    ]

    print(f"\n  {'Config':<{W}}  {'N':>3}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}  {'Stop%':>5}  {'Tout%':>5}")
    print("  " + "-" * 105)

    for label, t, m in p4_rows:
        all_results.append((f"P4: {label}", t, m))
        print_row(label, m, W)

    # ═══════════════════════════════════════════════════════════════════════════
    # PART 5 — Breakeven stop
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  PART 5 — Breakeven Stop")
    print("=" * 100)

    p5_configs = [
        ("BE: move to entry after +150bps (breakeven)",     150,  0),
        ("BE: move to +50bps after +200bps (profit lock)",  200, 50),
    ]

    print(f"\n  {'Config':<{W}}  {'N':>3}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}  {'Stop%':>5}  {'Tout%':>5}")
    print("  " + "-" * 105)

    for label, act, lock in p5_configs:
        t = run_study_sim(**sim_kw,
                          stop_mode="breakeven",
                          be_activate_bps=act,
                          be_lock_bps=lock)
        m = metrics(t)
        all_results.append((f"P5: {label}", t, m))
        print_row(label, m, W)

    # ═══════════════════════════════════════════════════════════════════════════
    # SUMMARY TABLE — All configs ranked by Sharpe
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  SUMMARY — All Configs Ranked by Sharpe")
    print("=" * 100)

    valid = [(lbl, t, m) for (lbl, t, m) in all_results if m is not None]
    ranked = sorted(valid, key=lambda x: x[2]["sharpe"], reverse=True)

    print(f"\n  {'Rank':<5}  {'Config':<{W}}  {'t/yr':>5}  {'WR':>5}  {'mean_bps':>8}  {'Sharpe':>6}  {'MaxDD(kbps)':>11}")
    print("  " + "-" * 110)
    for rank, (lbl, t, m) in enumerate(ranked, 1):
        dd_k = m["maxdd_bps"] / 1000
        print(f"  {rank:<5}  {lbl:<{W}}  {m['npy']:>5.1f}  {m['wr']:>5.1%}  "
              f"{m['avg']:>+8.0f}  {m['sharpe']:>6.2f}  {dd_k:>+11.1f}k")

    # ═══════════════════════════════════════════════════════════════════════════
    # YEAR-BY-YEAR for configs with Sharpe > 0.8
    # ═══════════════════════════════════════════════════════════════════════════
    strong = [(lbl, t, m) for (lbl, t, m) in ranked if m["sharpe"] > 0.8]
    if strong:
        print("\n" + "=" * 100)
        print(f"  YEAR-BY-YEAR BREAKDOWN — {len(strong)} config(s) with Sharpe > 0.8")
        print("=" * 100)
        for lbl, t, m in strong:
            year_by_year(t, lbl)

    # ═══════════════════════════════════════════════════════════════════════════
    # EXIT TYPE ANALYSIS — baseline vs best stop
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("  EXIT TYPE ANALYSIS — Baseline (no stop) vs Best Stop Config")
    print("=" * 100)

    baseline = next((lbl, t, m) for (lbl, t, m) in all_results if "No stop" in lbl and "P1" in lbl)
    best     = ranked[0]

    for lbl, t, m in [baseline, best]:
        if t is None or t.empty:
            continue
        print(f"\n  {lbl}  [Sharpe {m['sharpe']:.2f}]")
        print(f"  {'Exit type':<28}  {'N':>4}  {'WR':>5}  {'Avg eq bps':>10}  {'Avg hold (H)':>12}")
        print("  " + "-" * 65)
        for et in sorted(t["exit_type"].unique()):
            sub = t[t["exit_type"] == et]
            wr  = (sub["eq_bps"] > 0).mean()
            avg = sub["eq_bps"].mean()
            hld = (sub["hold_bars"] / 60).mean()
            print(f"  {et:<28}  {len(sub):>4}  {wr:>5.1%}  {avg:>+10.0f}  {hld:>10.1f}H")

    print("\nDone.")


if __name__ == "__main__":
    main()
