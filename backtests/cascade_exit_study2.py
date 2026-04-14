"""
cascade_exit_study2.py
Building on cascade_exit_study.py and cascade_conditional_exit.py.

What's already been tested (cascade_exit_study.py):
  - Timeout sweep: tight/standard/loose/none
  - f360 deterioration exits (delta >3/5/7/10)
  - f360 abyss exits (<15/12/10)
  - Group A re-curl (failed bounce)
  - OS stagnation (4H/6H/12H)
  - Various combos of the above with fallback timeouts

What's already been tested (cascade_conditional_exit.py):
  - Conditional 4H→24H extension based on Group C os_frac at the 4H mark

NEW in this script:
  Part 1 — Timeout sweep (re-establish baseline with standardised metrics)
  Part 2 — Structural invalidation exits as REPLACEMENT for timeout
             (f360 delta-7, Group-A re-curl, ATR stop, context collapse)
  Part 3 — Hybrid: tight timeout + structural invalidation
  Part 4 — Early exit at Group D OB curl (skip Macro wait)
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
from backtests.cascade_backtest import (
    build_group_signals, build_entry_mask,
    GROUP_ORDER, CONTEXT_FOR_UPGRADE, _trade as _mk_trade,
)

ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
YEARS     = [2021, 2022, 2023, 2024, 2025]

# Timeout sets (bars = minutes for 1-min data)
TIMEOUTS = {
    "tight":    {"B": 240,    "C": 720,    "D": 2160,   "Macro": 7200},
    "standard": {"B": 360,    "C": 1440,   "D": 4320,   "Macro": 10080},
    "loose":    {"B": 720,    "C": 2880,   "D": 7200,   "Macro": 20160},
    "none":     {"B": 999999, "C": 999999, "D": 999999,  "Macro": 999999},
}

OSC_OS = 35.0   # oversold threshold
OSC_OB = 65.0   # overbought threshold


# ── ATR helper ────────────────────────────────────────────────────────────────

def _build_atr(close_series, n=14):
    """ATR(14) on 15-min bars, reindexed back to 1-min."""
    df15 = close_series.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()
    prev = df15["close"].shift(1)
    tr   = pd.concat([
        df15["high"] - df15["low"],
        (df15["high"] - prev).abs(),
        (df15["low"]  - prev).abs(),
    ], axis=1).max(axis=1)
    atr15 = tr.ewm(span=n, adjust=False).mean()
    return atr15.reindex(close_series.index, method="ffill")


# ── Core simulator ────────────────────────────────────────────────────────────

def run_exits(
    df, idx, close_arr, atr_arr,
    os_curls, ob_curls, os_frac,
    fast_arr,                 # dict {tf: np.array}
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    fast360_min=20,
    timeout_set="tight",      # "tight" | "standard" | "loose" | "none"
    # ── Structural invalidation exits ──
    f360_delta_exit=None,     # exit if fast_360 drops > N below entry_f360
    use_group_a_recurl=False, # exit if Group A re-curls back into OS after escaping
    atr_stop_mult=None,       # exit if price falls > mult × ATR(14,15m) below entry
    ctx_collapse_bars=None,   # exit if ALL ctx groups 100% OS for this many bars
    # ── Part 4 special ──
    exit_at_D_curl=False,         # exit on Group D OB curl (don't wait for Macro)
    exit_at_D_if_macro_lt50=False,# exit on D curl only if Macro fast < 50
    exit_at_D_profit_lock=False,  # exit on D curl only if currently >= +200 bps (unlevered)
):
    n          = len(close_arr)
    timeouts   = TIMEOUTS[timeout_set]
    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx + 1:]
    if not ctx_groups:
        return pd.DataFrame()

    entry_mask  = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl  = os_curls[entry_group].values

    fast360     = fast_arr[360]
    fast3       = fast_arr[3]
    fast5       = fast_arr[5]
    fast_macro  = fast_arr[360]          # Macro group is 360m

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    # ctx_collapse: track a rolling window counter per trade
    trades       = []
    in_trade     = False
    entry_bar    = 0
    entry_price  = 0.0
    entry_f360   = 0.0
    atr_stop     = 0.0
    target_level = ""
    a_escaped_os = False    # for re-curl detection

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = timeouts.get(target_level, 360)

            # ── Structural exit 1: f360 deterioration ──────────────────────
            if f360_delta_exit is not None:
                if fast360[i] < entry_f360 - f360_delta_exit:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "F360_DETER", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── Structural exit 2: Group A re-curl down ────────────────────
            if use_group_a_recurl:
                if not a_escaped_os and (fast3[i] >= OSC_OS and fast5[i] >= OSC_OS):
                    a_escaped_os = True
                if a_escaped_os and (fast3[i] < OSC_OS or fast5[i] < OSC_OS):
                    # Re-entered OS zone → thesis broken
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "A_RECURL", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── Structural exit 3: ATR stop ────────────────────────────────
            if atr_stop_mult is not None and atr_stop > 0:
                if cur <= atr_stop:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "ATR_STOP", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── Structural exit 4: Context collapse (all ctx still 100% OS) ─
            if ctx_collapse_bars is not None and hold >= ctx_collapse_bars:
                if all(os_frac_arr[g][i] >= 1.0 for g in ctx_groups):
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CTX_COLLAPSE", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── OB curl at target ──────────────────────────────────────────

            # Part 4: special Group D exit logic (before standard cascade check)
            if exit_at_D_curl and target_level == "D" and ob_curl_arr["D"][i]:
                should_exit = True
                if exit_at_D_if_macro_lt50:
                    # Only exit early if Macro fast line hasn't moved above 50
                    should_exit = fast_macro[i] < 50
                if exit_at_D_profit_lock:
                    # Only exit early if already up >= +200 bps (unlevered)
                    unlevered_bps = (cur / entry_price - 1) * 10000
                    should_exit = unlevered_bps >= 200
                if should_exit:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "D_CURL_EARLY", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and all(
                    os_frac_arr[g][i] >= upgrade_strictness for g in upgrade_ctx
                )
                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[ci + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_" + target_level, entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False
                    continue

            # ── Timeout ────────────────────────────────────────────────────
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                "TIMEOUT", entry_group, target_level),
                    "entry_time": idx[entry_bar],
                })
                in_trade = False
                continue

        # ── Entry ──────────────────────────────────────────────────────────
        if not in_trade and entry_curl[i] and entry_mask[i]:
            f360 = fast360[i]
            if f360 < fast360_min:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = close_arr[i]
            entry_f360   = f360
            a_escaped_os = False
            target_level = ctx_groups[0]
            # ATR stop level (fixed, no trail)
            if atr_stop_mult is not None and not np.isnan(atr_arr[i]) and atr_arr[i] > 0:
                atr_stop = close_arr[i] - atr_arr[i] * atr_stop_mult
            else:
                atr_stop = 0.0

    if not trades:
        return pd.DataFrame()
    t = pd.DataFrame(trades)
    t["eq_bps"] = t["net_bps"] * LEVERAGE
    t["win"]    = t["eq_bps"] > 0
    t["year"]   = pd.to_datetime(t["entry_time"]).dt.year
    return t


# ── Metrics ───────────────────────────────────────────────────────────────────

def metrics(t):
    if t.empty or len(t) < 3:
        return None
    bps = t["eq_bps"].values
    npy = len(bps) / N_YEARS
    ann = bps.sum() / N_YEARS / 100
    wr  = (bps > 0).mean()
    pct = bps / 10000
    sh  = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 1e-12 else -99.0
    cum = np.cumsum(bps)
    dd  = (cum - np.maximum.accumulate(cum)).min()
    return {"n": len(bps), "npy": npy, "wr": wr, "ann": ann,
            "sharpe": sh, "avg": bps.mean(), "maxdd": dd}


def year_row(t, yr):
    ty = t[t["year"] == yr]
    if ty.empty:
        return None
    bps = ty["eq_bps"].values
    wr  = (bps > 0).mean()
    avg = bps.mean()
    tot = bps.sum() / 100
    return len(ty), wr, avg, tot


def exit_breakdown(t):
    if t.empty or "exit_type" not in t.columns:
        return
    etypes = sorted(t["exit_type"].unique())
    print(f"    {'Type':<22} {'N':>4}  {'WR':>5}  {'Avg':>8}  {'Tot%':>7}")
    print("    " + "-" * 50)
    for et in etypes:
        sub = t[t["exit_type"] == et]
        wr  = (sub["eq_bps"] > 0).mean()
        avg = sub["eq_bps"].mean()
        tot = sub["eq_bps"].sum() / 100
        print(f"    {et:<22} {len(sub):>4}  {wr:>5.0%}  {avg:>+8.0f}  {tot:>+7.0f}%")


def print_summary_row(label, m, width=60):
    if m is None:
        print(f"  {label:<{width}}  (no trades)")
        return
    score = sum(1 for yr in YEARS if True)  # placeholder — real score below
    print(f"  {label:<{width}}  {m['n']:>3}  {m['npy']:>5.1f}  {m['wr']:>5.0%}  "
          f"{m['avg']:>+7.0f}  {m['ann']:>+6.1f}%  {m['sharpe']:>6.2f}  {m['maxdd']:>+8.0f}")


def year_score(t):
    """Count profitable years."""
    score = 0
    for yr in YEARS:
        ty = t[t["year"] == yr]
        if not ty.empty and ty["eq_bps"].sum() > 0:
            score += 1
    return score


def full_row(label, t, m, width=60):
    if m is None:
        print(f"  {label:<{width}}  (no trades)")
        return
    sc = year_score(t)
    print(f"  {label:<{width}}  {m['n']:>3}  {m['npy']:>5.1f}  {m['wr']:>5.0%}  "
          f"{m['avg']:>+7.0f}  {m['ann']:>+6.1f}%  {m['sharpe']:>6.2f}  [{sc}/5]")


def year_by_year(t, label):
    print(f"\n    {label}")
    print(f"    {'Year':>6}  {'N':>3}  {'WR':>5}  {'Avg':>7}  {'Tot%':>6}")
    print("    " + "-" * 35)
    for yr in YEARS:
        r = year_row(t, yr)
        if r is None:
            print(f"    {yr:>6}    0    —       —       —")
        else:
            n, wr, avg, tot = r
            print(f"    {yr:>6}  {n:>3}  {wr:>5.0%}  {avg:>+7.0f}  {tot:>+6.0f}%")
    m = metrics(t)
    if m:
        print(f"    {'TOTAL':>6}  {m['n']:>3}  {m['wr']:>5.0%}  {m['avg']:>+7.0f}  "
              f"{m['ann']*N_YEARS:>+6.0f}%  Sharpe={m['sharpe']:.2f}")


HDR = (f"  {'Label':<60}  {'N':>3}  {'N/yr':>5}  {'WR':>5}  "
       f"{'Avg':>7}  {'Ann%':>6}  {'Sharpe':>6}  {'[X/5]':>6}")
SEP = "  " + "-" * 110


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data …")
    raw       = load_trades("./output/BTCUSDT_trades_all.csv")
    df        = compute_all(raw, ALL_TFS)
    close_arr = df["close"].values
    idx       = df.index

    print("Building ATR(14, 15m) …")
    atr_arr = _build_atr(df["close"]).values

    print("Building group signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    # Collect all fast oscillator arrays needed
    fast_arr = {}
    for tf in [3, 5, 360]:
        fast_arr[tf] = df[f"fast_{tf}m"].values

    print("Ready.\n")

    # Store all results for cross-section ranking at end
    all_results = []   # (label, t, m)

    # ─────────────────────────────────────────────────────────────────────────
    # PART 1 — TIMEOUT SWEEP (baseline re-establishment)
    # ─────────────────────────────────────────────────────────────────────────
    print("=" * 112)
    print("PART 1 — TIMEOUT SWEEP (baseline re-establish)")
    print("Entry: Group A OS curl | ctx=1.0 | f360>20 | no structural exits")
    print("=" * 112)
    print(HDR)
    print(SEP)

    TIMEOUT_CONFIGS = [
        ("Tight    B=240  C=720  D=2160  Macro=7200",  "tight"),
        ("Standard B=360  C=1440 D=4320  Macro=10080", "standard"),
        ("Loose    B=720  C=2880 D=7200  Macro=20160", "loose"),
        ("No timeout (B=C=D=Macro=999999)",             "none"),
    ]

    for label, tset in TIMEOUT_CONFIGS:
        t = run_exits(df, idx, close_arr, atr_arr, os_curls, ob_curls, os_frac,
                      fast_arr, timeout_set=tset)
        m = metrics(t)
        full_row(label, t, m)
        all_results.append((label, t, m))

    # ─────────────────────────────────────────────────────────────────────────
    # PART 2 — STRUCTURAL INVALIDATION AS REPLACEMENT FOR TIMEOUT
    # All use timeout_set="none" so only the structural condition terminates
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("PART 2 — STRUCTURAL INVALIDATION (replaces timeout entirely)")
    print("timeout_set=none on all; only the structural condition triggers exit")
    print("=" * 112)
    print(HDR)
    print(SEP)

    STRUCTURAL_CONFIGS = [
        # f360 deterioration
        ("f360 deter >7: exit if fast_360 drops 7 below entry value",
         dict(f360_delta_exit=7)),
        # Group A re-curl
        ("Group A re-curl: 3m/5m escapes OS zone then returns below 35",
         dict(use_group_a_recurl=True)),
        # ATR stop
        ("ATR stop 2.5×ATR(14,15m) below entry price",
         dict(atr_stop_mult=2.5)),
        # Context collapse: all B+C+D+Macro at 100% OS after 12H (720 bars)
        ("Context collapse 12H: all ctx groups 100% OS after 720 bars",
         dict(ctx_collapse_bars=720)),
    ]

    for label, kwargs in STRUCTURAL_CONFIGS:
        t = run_exits(df, idx, close_arr, atr_arr, os_curls, ob_curls, os_frac,
                      fast_arr, timeout_set="none", **kwargs)
        m = metrics(t)
        full_row(label, t, m)
        all_results.append((label, t, m))

    # ─────────────────────────────────────────────────────────────────────────
    # PART 3 — HYBRID: TIGHT TIMEOUT + STRUCTURAL INVALIDATION
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("PART 3 — HYBRID: tight timeout OR structural (whichever fires first)")
    print("=" * 112)
    print(HDR)
    print(SEP)

    HYBRID_CONFIGS = [
        ("Tight timeout OR f360 deter >7",
         dict(f360_delta_exit=7)),
        ("Tight timeout OR Group A re-curl",
         dict(use_group_a_recurl=True)),
        ("All three: tight timeout + f360 deter >7 + Group A re-curl",
         dict(f360_delta_exit=7, use_group_a_recurl=True)),
    ]

    for label, kwargs in HYBRID_CONFIGS:
        t = run_exits(df, idx, close_arr, atr_arr, os_curls, ob_curls, os_frac,
                      fast_arr, timeout_set="tight", **kwargs)
        m = metrics(t)
        full_row(label, t, m)
        all_results.append((label, t, m))

    # ─────────────────────────────────────────────────────────────────────────
    # PART 4 — EARLY EXIT AT GROUP D CURL (SKIP MACRO WAIT)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("PART 4 — EARLY EXIT AT GROUP D OB CURL (don't wait for Macro)")
    print("Standard cascade logic runs to Groups B/C normally.")
    print("At Group D OB curl: apply the early-exit rule instead of upgrading to Macro.")
    print("=" * 112)
    print(HDR)
    print(SEP)

    # Baseline with tight timeout for context
    t_base = run_exits(df, idx, close_arr, atr_arr, os_curls, ob_curls, os_frac,
                       fast_arr, timeout_set="tight")
    m_base = metrics(t_base)
    full_row("REFERENCE: tight timeout (no D-curl early exit)", t_base, m_base)

    D_CONFIGS = [
        ("Exit at Group D OB curl (always — skip Macro)",
         dict(exit_at_D_curl=True, exit_at_D_if_macro_lt50=False,
              exit_at_D_profit_lock=False)),
        ("Exit at Group D OB curl IF Macro fast_360 < 50",
         dict(exit_at_D_curl=True, exit_at_D_if_macro_lt50=True,
              exit_at_D_profit_lock=False)),
        ("Exit at Group D OB curl IF currently >= +200 bps (profit lock)",
         dict(exit_at_D_curl=True, exit_at_D_if_macro_lt50=False,
              exit_at_D_profit_lock=True)),
    ]

    for label, kwargs in D_CONFIGS:
        t = run_exits(df, idx, close_arr, atr_arr, os_curls, ob_curls, os_frac,
                      fast_arr, timeout_set="tight", **kwargs)
        m = metrics(t)
        full_row(label, t, m)
        all_results.append((label, t, m))

    # ─────────────────────────────────────────────────────────────────────────
    # YEAR-BY-YEAR for configs with Sharpe > 0.8
    # ─────────────────────────────────────────────────────────────────────────
    strong = [(lbl, t, m) for lbl, t, m in all_results
              if m is not None and m["sharpe"] > 0.8]
    strong.sort(key=lambda x: x[2]["sharpe"], reverse=True)

    print("\n" + "=" * 112)
    print(f"YEAR-BY-YEAR BREAKDOWN — configs with Sharpe > 0.8  ({len(strong)} found)")
    print("=" * 112)

    for label, t, m in strong:
        year_by_year(t, label)
        print()
        exit_breakdown(t)
        print()

    # ─────────────────────────────────────────────────────────────────────────
    # FINAL RANKING — all configs, sorted by Sharpe
    # ─────────────────────────────────────────────────────────────────────────
    print("=" * 112)
    print("FINAL RANKING — all configs by Sharpe")
    print(HDR)
    print(SEP)

    ranked = sorted(all_results, key=lambda x: (x[2]["sharpe"] if x[2] else -99),
                    reverse=True)
    for i, (label, t, m) in enumerate(ranked, 1):
        tag = f"#{i:2d} {label}"
        full_row(tag, t, m, width=63)

    # ─────────────────────────────────────────────────────────────────────────
    # CONCEPT VERDICT
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 112)
    print("CONCEPT VERDICT")
    print("=" * 112)

    # Tight timeout baseline
    t_tight = next((t for lbl, t, m in all_results if "Tight    B=240" in lbl), None)
    m_tight = metrics(t_tight) if t_tight is not None else None

    best_structural = max(
        [(lbl, t, m) for lbl, t, m in all_results
         if m is not None and any(k in lbl for k in ["f360 deter", "re-curl", "ATR stop", "Context collapse"])],
        key=lambda x: x[2]["sharpe"],
        default=(None, None, None),
    )

    best_hybrid = max(
        [(lbl, t, m) for lbl, t, m in all_results if "Hybrid" in lbl or "OR" in lbl or "three" in lbl],
        key=lambda x: x[2]["sharpe"],
        default=(None, None, None),
    )

    if m_tight:
        print(f"\n  Tight timeout baseline:  Sharpe={m_tight['sharpe']:.2f}  Ann={m_tight['ann']:+.1f}%")

    if best_structural[2] is not None:
        lbl, _, bm = best_structural
        verdict = "BEATS timeout" if bm["sharpe"] > (m_tight["sharpe"] if m_tight else 0) else "DOES NOT beat timeout"
        print(f"\n  Best structural-only:    Sharpe={bm['sharpe']:.2f}  Ann={bm['ann']:+.1f}%  — {verdict}")
        print(f"    Config: {lbl}")

    if best_hybrid[2] is not None:
        lbl, _, bm = best_hybrid
        verdict = "BEATS timeout" if bm["sharpe"] > (m_tight["sharpe"] if m_tight else 0) else "DOES NOT beat timeout"
        print(f"\n  Best hybrid:             Sharpe={bm['sharpe']:.2f}  Ann={bm['ann']:+.1f}%  — {verdict}")
        print(f"    Config: {lbl}")

    print("\nDone.")


if __name__ == "__main__":
    main()
