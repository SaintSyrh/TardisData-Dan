"""
confluence_entries_backtest.py — New entry universes driven by bullish confluence signals.

The existing cascade requires ALL of B+C+D+Macro to be 100% OS — very strict.
This script tests whether relaxing the macro context requirement and relying instead
on high confluence of bullish entry signals (velocity, freshness, depth, ADX, macro depth)
can find more high-quality trades the current cascade misses.

Entry universes (all require a Group A OS curl as the trigger):
  Universe A  : Baseline — ALL of B+C+D+Macro 100% OS (existing cascade)
  Universe B  : Relaxed context — only D+Macro 100% OS + confluence score >= 4
  Universe C  : Confluence-driven — NO group alignment, Group A curl + score >= 5
  Universe D  : Ultra-confluence — Group A curl + score >= 6

All use identical cascade exit logic:
  - Target Group B OB curl; extend to C, D, Macro if context still intact
  - ATR stop (3x ATR)
  - Timeouts per target level
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cascade_backtest import (
    load_data, build_group_signals, _compute_atr,
    GROUPS, GROUP_ORDER, OSC_OS, OSC_OB,
    FEE_BPS, LEVERAGE, N_YEARS, TIMEOUT_BY_TARGET, CONTEXT_FOR_UPGRADE,
    detect_curl, build_entry_mask, check_context, _max_consec_loss,
)

OUT_DIR = "./output/confluence_entries"
os.makedirs(OUT_DIR, exist_ok=True)

ATR_MULT = 3.0


# ─────────────────────────────────────────────────────────────────────────────
# ADX on 15-min resampled bars, forward-filled to 1-min
# ─────────────────────────────────────────────────────────────────────────────

def compute_adx_15m(close: pd.Series, n: int = 14) -> pd.Series:
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()

    high    = df15["high"]
    low     = df15["low"]
    close15 = df15["close"]

    prev_close = close15.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    up_move   = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm  = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df15.index, dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df15.index, dtype=float,
    )

    atr_w      = tr.ewm(alpha=1.0/n, adjust=False).mean()
    plus_dm_w  = plus_dm.ewm(alpha=1.0/n, adjust=False).mean()
    minus_dm_w = minus_dm.ewm(alpha=1.0/n, adjust=False).mean()

    plus_di  = 100.0 * plus_dm_w  / atr_w.replace(0, np.nan)
    minus_di = 100.0 * minus_dm_w / atr_w.replace(0, np.nan)
    dx       = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx      = dx.ewm(alpha=1.0/n, adjust=False).mean()

    return adx.reindex(close.index, method="ffill")


# ─────────────────────────────────────────────────────────────────────────────
# PRECOMPUTE ALL 8 CONFLUENCE FLAGS AT EVERY BAR
# ─────────────────────────────────────────────────────────────────────────────

def build_confluence_score_series(osc: pd.DataFrame, close: pd.Series) -> pd.Series:
    """
    Compute the 0-8 confluence score at every 1-minute bar.

    Conditions:
      1. slope_3m > 1.5          → fast_3m[i] - fast_3m[i-2]
      2. div_3m > 0.8            → fast_3m[i] - mean(fast_3m[i-2:i+1])
      3. slope_accel_3m > 1.0    → (fast_3m[i]-fast_3m[i-2]) - (fast_3m[i-1]-fast_3m[i-3])
      4. biz_15m < 50            → count consecutive OS bars on 15m going backward
      5. depth_15m < 7.0         → 35 - fast_15m[i]
      6. adx_15m < 50            → ADX(14) on 15m OHLC
      7. biz_180m < 1600         → count consecutive OS bars on 180m going backward
      8. fast_360m > 24          → macro not too deep
    """
    print("  Computing slope_3m, div_3m, slope_accel_3m...")
    f3 = osc["fast_3m"]

    slope_3m       = f3 - f3.shift(2)
    rolling_3      = f3.rolling(3).mean()
    div_3m         = f3 - rolling_3
    slope_accel_3m = (f3 - f3.shift(2)) - (f3.shift(1) - f3.shift(3))

    print("  Computing biz_15m...")
    f15 = osc["fast_15m"].values
    n   = len(f15)
    biz15 = np.zeros(n, dtype=np.float32)
    # Efficient vectorised-ish: walk forward, maintain running count
    count = 0
    for i in range(n):
        if f15[i] < 35.0:
            count += 1
        else:
            count = 0
        biz15[i] = count
    biz15_s = pd.Series(biz15, index=osc.index)

    print("  Computing depth_15m...")
    depth_15m = 35.0 - osc["fast_15m"]

    print("  Computing ADX(14) on 15m bars...")
    adx_1m = compute_adx_15m(close)

    print("  Computing biz_180m...")
    f180 = osc["fast_180m"].values
    biz180 = np.zeros(n, dtype=np.float32)
    count = 0
    for i in range(n):
        if f180[i] < 35.0:
            count += 1
        else:
            count = 0
        biz180[i] = count
    biz180_s = pd.Series(biz180, index=osc.index)

    print("  Computing fast_360m condition...")
    fast360 = osc["fast_360m"]

    print("  Summing conditions into score...")
    score = (
        (slope_3m       > 1.5).astype(int)
        + (div_3m         > 0.8).astype(int)
        + (slope_accel_3m > 1.0).astype(int)
        + (biz15_s        < 50).astype(int)
        + (depth_15m      < 7.0).astype(int)
        + (adx_1m         < 50).astype(int)
        + (biz180_s       < 1600).astype(int)
        + (fast360        > 24).astype(int)
    )

    return score.fillna(0).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# CASCADE SIMULATOR WITH FLEXIBLE ENTRY UNIVERSE
# ─────────────────────────────────────────────────────────────────────────────

def run_universe(
    universe_name: str,
    close: pd.Series,
    atr_df: pd.Series,
    osc: pd.DataFrame,
    os_curls: dict,
    ob_curls: dict,
    os_frac: dict,
    confluence_score: pd.Series,
    min_score: int = 0,
    ctx_groups_required: list = None,   # groups that must be 100% OS; None = no requirement
    ctx_strictness: float = 1.0,
    upgrade_strictness: float = 0.5,
    atr_mult: float = ATR_MULT,
    entry_group: str = "A",
) -> pd.DataFrame:
    """
    Run a cascade backtest with flexible entry requirements.

    Entry triggers at bar i if ALL of:
      1. Group A OS curl fires
      2. All ctx_groups_required are >= ctx_strictness fraction in OS (if any specified)
      3. confluence_score[i] >= min_score

    Exit logic is identical to the standard cascade:
      - Target Group B OB curl, extend to C/D/Macro on context check
      - ATR stop
      - Timeout per target level
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    score_arr = confluence_score.values
    n         = len(close_arr)

    # Group A curl (the entry trigger)
    entry_curl = os_curls[entry_group].values

    # Optional context mask
    if ctx_groups_required:
        ctx_mask = build_entry_mask(os_frac, ctx_groups_required, ctx_strictness).values
    else:
        ctx_mask = np.ones(n, dtype=bool)

    # For the cascade exit: the first exit target is always Group B
    # (we enter on Group A, so context groups for exit are B and above)
    ei = GROUP_ORDER.index(entry_group)
    exit_ctx_groups = GROUP_ORDER[ei+1:]   # ["B","C","D","Macro"]
    first_target    = exit_ctx_groups[0] if exit_ctx_groups else GROUP_ORDER[-1]

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values   for g in GROUP_ORDER}

    trades   = []
    in_trade = False

    for i in range(200, n):
        # ── manage open trade ─────────────────────────────────────────────
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            # ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar"       : entry_bar,
                    "exit_bar"        : i,
                    "entry_price"     : entry_price,
                    "exit_price"      : cur,
                    "hold_bars"       : hold,
                    "net_bps"         : pnl,
                    "exit_type"       : "STOP",
                    "entry_group"     : entry_group,
                    "final_target"    : target_level,
                    "confluence_score": trade_score,
                    "universe"        : universe_name,
                })
                in_trade = False
                continue

            # OB curl at current target
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(os_frac_arr, upgrade_ctx, i, upgrade_strictness):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    trades.append({
                        "entry_bar"       : entry_bar,
                        "exit_bar"        : i,
                        "entry_price"     : entry_price,
                        "exit_price"      : cur,
                        "hold_bars"       : hold,
                        "net_bps"         : pnl,
                        "exit_type"       : "CURL_EXIT_" + target_level,
                        "entry_group"     : entry_group,
                        "final_target"    : target_level,
                        "confluence_score": trade_score,
                        "universe"        : universe_name,
                    })
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append({
                    "entry_bar"       : entry_bar,
                    "exit_bar"        : i,
                    "entry_price"     : entry_price,
                    "exit_price"      : cur,
                    "hold_bars"       : hold,
                    "net_bps"         : pnl,
                    "exit_type"       : "TIMEOUT",
                    "entry_group"     : entry_group,
                    "final_target"    : target_level,
                    "confluence_score": trade_score,
                    "universe"        : universe_name,
                })
                in_trade = False
                continue

        # ── new entry ─────────────────────────────────────────────────────
        if not in_trade and entry_curl[i] and ctx_mask[i] and score_arr[i] >= min_score:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            target_level = first_target
            trade_score  = int(score_arr[i])

    df = pd.DataFrame(trades)
    if df.empty:
        return df

    df["hold_H"]       = df["hold_bars"] / 60
    df["eq_bps"]       = df["net_bps"] * LEVERAGE
    df["win"]          = df["net_bps"] > 0
    df["reached_macro"] = (
        df["exit_type"].str.contains("Macro") |
        (df["final_target"] == "Macro")
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, label: str) -> dict:
    if df.empty:
        print(f"\n  ── {label}")
        print(f"     NO TRADES")
        return {"label": label, "n": 0, "n_yr": 0, "wr": 0, "net": 0, "eq": 0,
                "annual": 0, "macro_pct": 0, "calmar": 0}

    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = net * LEVERAGE
    ann  = eq * yr / 100
    hold = df["hold_H"].mean()
    worst = df["net_bps"].min()
    mcl  = _max_consec_loss(df["net_bps"])
    mac  = df["reached_macro"].mean() * 100
    avg_s = df["confluence_score"].mean()

    curl_pct = df["exit_type"].str.startswith("CURL_EXIT").mean() * 100
    stop_pct = (df["exit_type"] == "STOP").mean() * 100
    tout_pct = (df["exit_type"] == "TIMEOUT").mean() * 100

    # Calmar
    eq_curve    = (df["eq_bps"] / 10000 + 1).cumprod()
    rolling_max = eq_curve.cummax()
    drawdowns   = (eq_curve - rolling_max) / rolling_max
    max_dd      = drawdowns.min() * 100
    calmar      = ann / abs(max_dd) if max_dd < -0.001 else float("inf")

    print(f"\n  ── {label}")
    print(f"     Trades    : {n}  ({yr:.1f}/yr)  |  Avg score: {avg_s:.2f}")
    print(f"     Win rate  : {wr:.1f}%")
    print(f"     Net/trade : {net:+.1f} bps  →  {eq:+.1f} eq bps")
    print(f"     Annual    : {ann:+.1f}%  (5× lev)")
    print(f"     Macro reach: {mac:.1f}%")
    print(f"     Avg hold  : {hold:.1f}H")
    print(f"     Worst     : {worst:.1f} bps")
    print(f"     Max cons L: {mcl}")
    print(f"     Max DD    : {max_dd:.1f}%")
    print(f"     Calmar    : {calmar:.2f}")
    print(f"     Exits     : curl={curl_pct:.0f}%  stop={stop_pct:.0f}%  timeout={tout_pct:.0f}%")

    return {"label": label, "n": n, "n_yr": yr, "wr": wr, "net": net, "eq": eq,
            "annual": ann, "macro_pct": mac, "calmar": calmar, "max_dd": max_dd,
            "hold": hold, "worst": worst, "mcl": mcl,
            "curl_pct": curl_pct, "stop_pct": stop_pct, "tout_pct": tout_pct,
            "avg_score": avg_s}


def score_dist_at_curl_bars(os_curls, confluence_score: pd.Series):
    """Show score distribution across all Group A OS curl bars."""
    curl_bars = os_curls["A"]
    active_scores = confluence_score[curl_bars].values
    total_curls   = int(curl_bars.sum())

    print(f"\n  Total Group A OS curl bars: {total_curls}  ({total_curls/N_YEARS:.0f}/yr)")
    print(f"\n  {'Score':>6}  {'N':>6}  {'Cumul≥':>8}  {'% of curls':>11}")
    print("  " + "-" * 38)

    for s in range(9):
        n_at   = (active_scores == s).sum()
        n_geq  = (active_scores >= s).sum()
        pct    = n_at / total_curls * 100
        print(f"  {s:>6}  {n_at:>6}  {n_geq:>8}  {pct:>10.1f}%")

    print(f"\n  Score 4+ at curl bars: {(active_scores >= 4).sum()} ({(active_scores >= 4).mean()*100:.1f}%)")
    print(f"  Score 5+ at curl bars: {(active_scores >= 5).sum()} ({(active_scores >= 5).mean()*100:.1f}%)")
    print(f"  Score 6+ at curl bars: {(active_scores >= 6).sum()} ({(active_scores >= 6).mean()*100:.1f}%)")


def exit_breakdown(df: pd.DataFrame, label: str):
    print(f"\n     Exit breakdown — {label}")
    print(f"     {'Type':<22} {'N':>4}   {'Mean net':>8}   {'WR':>6}   {'Avg hold':>8}")
    for etype in sorted(df["exit_type"].unique()):
        sub = df[df["exit_type"] == etype]
        wr  = sub["win"].mean() * 100
        mn  = sub["net_bps"].mean()
        mh  = sub["hold_H"].mean()
        print(f"     {etype:<22} {len(sub):>4}   {mn:>+8.1f}   {wr:>5.1f}%   {mh:>6.1f}H")


def score_breakdown_within_universe(df: pd.DataFrame, label: str):
    """Show per-score performance within a universe."""
    print(f"\n  Score breakdown — {label}")
    print(f"  {'Score':>6}  {'N':>5}  {'WR':>7}  {'Net/t':>9}  {'Annual':>9}  {'Macro%':>8}")
    print("  " + "-" * 55)
    for s in sorted(df["confluence_score"].unique()):
        sub = df[df["confluence_score"] == s]
        n   = len(sub)
        wr  = sub["win"].mean() * 100
        net = sub["net_bps"].mean()
        ann = net * LEVERAGE * (n / N_YEARS) / 100
        mac = sub["reached_macro"].mean() * 100
        print(f"  {s:>6}  {n:>5}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+8.1f}%  {mac:>7.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  Confluence Entries Backtest — Relaxed Context Universe Testing")
    print("  Hypothesis: strict B+C+D+Macro alignment may be filtering")
    print("  high-quality entries where velocity/freshness/ADX signals are strong")
    print("=" * 80)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    # ── Build group signals ───────────────────────────────────────────────────
    print("\nBuilding group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g, tfs in GROUPS.items():
        yr_curls = os_curls[g].sum() / N_YEARS
        print(f"  Group {g} ({tfs}): {yr_curls:.0f} OS curls/yr")

    # ── Compute 0-8 confluence score at every bar ─────────────────────────────
    print("\nComputing 8-condition confluence score at every bar...")
    confluence_score = build_confluence_score_series(osc, close)
    print(f"  Score range: {confluence_score.min()} – {confluence_score.max()}")
    print(f"  Mean score (all bars): {confluence_score.mean():.3f}")

    # ── Score distribution at Group A curl bars ───────────────────────────────
    print("\n" + "=" * 80)
    print("  SCORE DISTRIBUTION AT ALL GROUP A OS CURL BARS")
    print("=" * 80)
    score_dist_at_curl_bars(os_curls, confluence_score)

    # ── Universe A: existing cascade (baseline) ───────────────────────────────
    print("\n" + "=" * 80)
    print("  UNIVERSE A — Baseline cascade")
    print("  Entry: Group A curl + ALL of B+C+D+Macro 100% OS")
    print("  (no confluence score requirement)")
    print("=" * 80)

    df_A = run_universe(
        "A_baseline",
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_score=confluence_score,
        min_score=0,
        ctx_groups_required=["B", "C", "D", "Macro"],
        ctx_strictness=1.0,
        upgrade_strictness=0.5,
    )
    stats_A = summarise(df_A, "Universe A — Group A curl + ALL B+C+D+Macro OS")
    if not df_A.empty:
        exit_breakdown(df_A, "Universe A")
        score_breakdown_within_universe(df_A, "Universe A")

    # ── Universe B: relaxed context (D+Macro only) + score >= 4 ──────────────
    print("\n" + "=" * 80)
    print("  UNIVERSE B — Relaxed context")
    print("  Entry: Group A curl + D+Macro 100% OS + confluence score >= 4")
    print("  (drops the B and C group OS requirements)")
    print("=" * 80)

    df_B = run_universe(
        "B_relaxed",
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_score=confluence_score,
        min_score=4,
        ctx_groups_required=["D", "Macro"],
        ctx_strictness=1.0,
        upgrade_strictness=0.5,
    )
    stats_B = summarise(df_B, "Universe B — D+Macro OS + score >= 4")
    if not df_B.empty:
        exit_breakdown(df_B, "Universe B")
        score_breakdown_within_universe(df_B, "Universe B")

    # ── Universe C: confluence-driven, no group alignment, score >= 5 ─────────
    print("\n" + "=" * 80)
    print("  UNIVERSE C — Confluence-driven (no mandatory group alignment)")
    print("  Entry: Group A curl + confluence score >= 5 of 8 conditions")
    print("=" * 80)

    df_C = run_universe(
        "C_confluence5",
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_score=confluence_score,
        min_score=5,
        ctx_groups_required=None,   # no mandatory group alignment
        upgrade_strictness=0.5,
    )
    stats_C = summarise(df_C, "Universe C — No group alignment, score >= 5")
    if not df_C.empty:
        exit_breakdown(df_C, "Universe C")
        score_breakdown_within_universe(df_C, "Universe C")

    # ── Universe D: ultra-confluence, score >= 6 ──────────────────────────────
    print("\n" + "=" * 80)
    print("  UNIVERSE D — Ultra-confluence")
    print("  Entry: Group A curl + confluence score >= 6 of 8 conditions")
    print("=" * 80)

    df_D = run_universe(
        "D_confluence6",
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_score=confluence_score,
        min_score=6,
        ctx_groups_required=None,
        upgrade_strictness=0.5,
    )
    stats_D = summarise(df_D, "Universe D — No group alignment, score >= 6")
    if not df_D.empty:
        exit_breakdown(df_D, "Universe D")
        score_breakdown_within_universe(df_D, "Universe D")

    # ── Additional universe: Macro-only + score >= 5 ──────────────────────────
    print("\n" + "=" * 80)
    print("  UNIVERSE E — Macro-only context + confluence score >= 5")
    print("  Entry: Group A curl + Macro 100% OS + score >= 5")
    print("=" * 80)

    df_E = run_universe(
        "E_macro5",
        close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_score=confluence_score,
        min_score=5,
        ctx_groups_required=["Macro"],
        ctx_strictness=1.0,
        upgrade_strictness=0.5,
    )
    stats_E = summarise(df_E, "Universe E — Macro OS + score >= 5")
    if not df_E.empty:
        exit_breakdown(df_E, "Universe E")
        score_breakdown_within_universe(df_E, "Universe E")

    # ── New-only trades: B/C/D/E that were NOT in baseline A ─────────────────
    print("\n" + "=" * 80)
    print("  INCREMENTAL ANALYSIS — Trades captured beyond baseline A")
    print("=" * 80)

    baseline_entries = set(df_A["entry_bar"].tolist()) if not df_A.empty else set()

    for name, df_u, label in [
        ("B", df_B, "Universe B (D+Macro+score≥4)"),
        ("C", df_C, "Universe C (score≥5 only)"),
        ("D", df_D, "Universe D (score≥6 only)"),
        ("E", df_E, "Universe E (Macro+score≥5)"),
    ]:
        if df_u.empty:
            print(f"\n  {label}: no trades")
            continue
        new = df_u[~df_u["entry_bar"].isin(baseline_entries)]
        overlap = df_u[df_u["entry_bar"].isin(baseline_entries)]
        print(f"\n  {label}:")
        print(f"    Total trades: {len(df_u)}  ({len(df_u)/N_YEARS:.1f}/yr)")
        print(f"    Overlap with Baseline A: {len(overlap)}")
        print(f"    NEW trades (not in A):   {len(new)}  ({len(new)/N_YEARS:.1f}/yr)")
        if not new.empty:
            wr  = new["win"].mean() * 100
            net = new["net_bps"].mean()
            ann = net * LEVERAGE * (len(new) / N_YEARS) / 100
            mac = new["reached_macro"].mean() * 100
            avg_s = new["confluence_score"].mean()
            print(f"    New-trade WR: {wr:.1f}%  Net/t: {net:+.1f} bps  Annual: {ann:+.1f}%  Macro%: {mac:.1f}%  AvgScore: {avg_s:.2f}")

    # ── Final comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  FINAL COMPARISON TABLE")
    print("=" * 80)
    print(f"\n  {'Universe':<42}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  "
          f"{'Annual':>9}  {'Macro%':>8}  {'Calmar':>7}")
    print("  " + "-" * 100)

    all_stats = [
        (stats_A, "A — Group A curl + ALL B+C+D+Macro OS"),
        (stats_B, "B — D+Macro OS + score >= 4"),
        (stats_C, "C — No alignment + score >= 5"),
        (stats_D, "D — No alignment + score >= 6"),
        (stats_E, "E — Macro OS + score >= 5"),
    ]

    best_annual = max((s["annual"] for s, _ in all_stats if s.get("n", 0) > 0), default=0)
    best_calmar = max((s["calmar"] for s, _ in all_stats if s.get("n", 0) > 0 and s.get("calmar", 0) != float("inf")), default=0)

    for s, label in all_stats:
        if s.get("n", 0) == 0:
            print(f"  {label:<42}  {'—':>6}  {'—':>7}  {'—':>9}  {'—':>9}  {'—':>8}  {'—':>7}")
            continue
        ann_marker = " *ann" if abs(s["annual"] - best_annual) < 0.01 else ""
        cal_marker = " *cal" if s.get("calmar", 0) != float("inf") and abs(s.get("calmar", 0) - best_calmar) < 0.01 else ""
        print(f"  {label:<42}  {s['n_yr']:>6.1f}  {s['wr']:>6.1f}%  "
              f"{s['net']:>+9.1f}  {s['annual']:>+8.1f}%  {s['macro_pct']:>7.1f}%  "
              f"{s.get('calmar', 0):>7.2f}{ann_marker}{cal_marker}")

    # ── Save outputs ───────────────────────────────────────────────────────────
    all_dfs = []
    for name, df_u in [("A", df_A), ("B", df_B), ("C", df_C), ("D", df_D), ("E", df_E)]:
        if not df_u.empty:
            df_u.to_csv(f"{OUT_DIR}/universe_{name}_trades.csv", index=False)
            all_dfs.append(df_u)

    if all_dfs:
        pd.concat(all_dfs, ignore_index=True).to_csv(f"{OUT_DIR}/all_universes.csv", index=False)

    print(f"\n  Outputs saved to {OUT_DIR}/")

    # ── Key findings ───────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  KEY FINDINGS")
    print("=" * 80)

    for s, label in all_stats:
        if s.get("n", 0) == 0:
            continue
        extra_vs_A = s["n_yr"] - stats_A.get("n_yr", 0)
        sign = "+" if extra_vs_A >= 0 else ""
        print(f"\n  {label}")
        print(f"    {s['n_yr']:.1f} trades/yr ({sign}{extra_vs_A:.1f} vs baseline A)")
        print(f"    WR {s['wr']:.1f}%  |  {s['net']:+.1f} bps/t  |  {s['annual']:+.1f}%/yr  |  Calmar {s.get('calmar',0):.2f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
