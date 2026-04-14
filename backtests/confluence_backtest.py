"""
confluence_backtest.py — Confluence score analysis for MTF cascade trades.

For each of the 144 cascade A trades, computes a CONFLUENCE SCORE (0-8)
at the entry bar by checking 8 bullish conditions identified via Cohen's d
feature analysis. Then tests cascade gates at score >= 4/5/6 and position
sizing by score/8 * max_size.

Conditions (all measured at the 1-minute entry bar):
  1. slope_3m > 1.5          (3m oscillator turning aggressively upward)
  2. div_3m > 0.8            (fast above slow on 3m, momentum building)
  3. slope_accel_3m > 1.0    (acceleration of the 3m curl)
  4. biz_15m < 50            (15m freshly entered OS zone)
  5. depth_15m < 7.0         (15m not too deeply oversold)
  6. adx_15m < 50            (not in a strong downtrend)
  7. biz_180m < 1600         (3H OS zone not exhausted)
  8. fast_360m > 24          (macro oscillator not at extreme depth)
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
    load_data, build_group_signals, run_cascade,
    _compute_atr, GROUPS, GROUP_ORDER, OSC_OS, OSC_OB,
    FEE_BPS, LEVERAGE, N_YEARS, TIMEOUT_BY_TARGET, CONTEXT_FOR_UPGRADE,
    _max_consec_loss,
)

OUT_DIR = "./output/confluence"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# ADX COMPUTATION (Wilder, on 15-min resampled OHLC)
# ─────────────────────────────────────────────────────────────────────────────

def compute_adx_15m(close: pd.Series, n: int = 14) -> pd.Series:
    """
    Compute ADX(14) on 15-minute OHLC bars (resampled from 1m close),
    then forward-fill back to 1-minute resolution.
    """
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()

    high  = df15["high"]
    low   = df15["low"]
    close15 = df15["close"]

    prev_close = close15.shift(1)
    prev_high  = high.shift(1)
    prev_low   = low.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    up_move   = high - prev_high
    down_move = prev_low - low

    plus_dm  = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    plus_dm  = pd.Series(plus_dm,  index=df15.index, dtype=float)
    minus_dm = pd.Series(minus_dm, index=df15.index, dtype=float)

    # Wilder smoothing
    atr_w     = tr.ewm(alpha=1.0/n, adjust=False).mean()
    plus_dm_w = plus_dm.ewm(alpha=1.0/n, adjust=False).mean()
    minus_dm_w= minus_dm.ewm(alpha=1.0/n, adjust=False).mean()

    plus_di  = 100.0 * plus_dm_w  / atr_w.replace(0, np.nan)
    minus_di = 100.0 * minus_dm_w / atr_w.replace(0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0/n, adjust=False).mean()

    return adx.reindex(close.index, method="ffill")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE COMPUTATION AT ENTRY BAR
# ─────────────────────────────────────────────────────────────────────────────

def compute_biz(fast_series: np.ndarray, bar_i: int, threshold: float = 35.0) -> int:
    """
    Count consecutive bars (going backwards from bar_i inclusive)
    where fast < threshold (i.e. in OS zone).
    """
    count = 0
    j = bar_i
    while j >= 0 and fast_series[j] < threshold:
        count += 1
        j -= 1
    return count


def compute_confluence_features(osc: pd.DataFrame, close: pd.Series, entry_bars: np.ndarray) -> pd.DataFrame:
    """
    For each entry bar index, compute the 8 confluence features.
    Returns a DataFrame with one row per trade.
    """
    fast3  = osc["fast_3m"].values
    fast15 = osc["fast_15m"].values
    fast180= osc["fast_180m"].values
    fast360= osc["fast_360m"].values

    # Precompute ADX on 15m
    adx_1m = compute_adx_15m(close).values

    rows = []
    for i_1m in entry_bars:
        i = int(i_1m)

        # 1. slope_3m: fast_3m[i] - fast_3m[i-2]
        slope_3m = fast3[i] - fast3[i-2] if i >= 2 else np.nan

        # 2. div_3m: fast_3m[i] - rolling_3bar_mean of fast_3m ending at i
        if i >= 2:
            div_3m = fast3[i] - np.mean(fast3[i-2:i+1])
        else:
            div_3m = np.nan

        # 3. slope_accel_3m: (fast3[i]-fast3[i-2]) - (fast3[i-1]-fast3[i-3])
        if i >= 3:
            slope_accel_3m = (fast3[i] - fast3[i-2]) - (fast3[i-1] - fast3[i-3])
        else:
            slope_accel_3m = np.nan

        # 4. biz_15m: consecutive bars where fast_15m < 35 going backward
        biz_15m = compute_biz(fast15, i, threshold=35.0)

        # 5. depth_15m: 35 - fast_15m[i]
        depth_15m = 35.0 - fast15[i]

        # 6. adx_15m at bar i (already forward-filled from 15m)
        adx_15m = adx_1m[i] if not np.isnan(adx_1m[i]) else 100.0

        # 7. biz_180m: consecutive bars where fast_180m < 35 going backward
        biz_180m = compute_biz(fast180, i, threshold=35.0)

        # 8. fast_360m
        fast_360m = fast360[i]

        rows.append({
            "entry_bar"     : i,
            "slope_3m"      : slope_3m,
            "div_3m"        : div_3m,
            "slope_accel_3m": slope_accel_3m,
            "biz_15m"       : biz_15m,
            "depth_15m"     : depth_15m,
            "adx_15m"       : adx_15m,
            "biz_180m"      : biz_180m,
            "fast_360m"     : fast_360m,
        })

    return pd.DataFrame(rows)


def score_row(row: pd.Series) -> int:
    """Compute 0-8 confluence score from a feature row."""
    score = 0
    if row["slope_3m"]       > 1.5:    score += 1
    if row["div_3m"]         > 0.8:    score += 1
    if row["slope_accel_3m"] > 1.0:    score += 1
    if row["biz_15m"]        < 50:     score += 1
    if row["depth_15m"]      < 7.0:    score += 1
    if row["adx_15m"]        < 50:     score += 1
    if row["biz_180m"]       < 1600:   score += 1
    if row["fast_360m"]      > 24:     score += 1
    return score


# ─────────────────────────────────────────────────────────────────────────────
# CONFLUENCE-GATED CASCADE SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

def run_cascade_with_confluence(
    entry_group,
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    confluence_scores: dict,   # {entry_bar_idx: score}
    min_score: int = 0,        # gate: only enter if score >= min_score
    size_by_score: bool = False,  # if True, size = score/8, else size = 1
    atr_mult: float = 3.0,
    ctx_strictness: float = 1.0,
    upgrade_strictness: float = 0.5,
):
    """
    Modified cascade simulation that respects a confluence gate and/or
    position sizing by score. Returns the same trade DataFrame format
    as run_cascade() but with additional 'confluence_score' and 'size' columns.
    """
    from cascade_backtest import build_entry_mask, check_context, _trade

    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    ei = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei+1:]

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values   for g in GROUP_ORDER}

    trades   = []
    in_trade = False

    for i in range(200, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if cur <= stop_price:
                raw_pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                net_pnl = raw_pnl * position_size
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold,
                                         raw_pnl, net_pnl, "STOP",
                                         entry_group, target_level,
                                         trade_score, position_size))
                in_trade = False
                continue

            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(os_frac_arr, upgrade_ctx, i, upgrade_strictness):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    raw_pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    net_pnl = raw_pnl * position_size
                    exit_type = "CURL_EXIT_" + target_level
                    trades.append(_make_trade(entry_bar, i, entry_price, cur, hold,
                                             raw_pnl, net_pnl, exit_type,
                                             entry_group, target_level,
                                             trade_score, position_size))
                    in_trade = False
                    continue

            if hold >= timeout:
                raw_pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                net_pnl = raw_pnl * position_size
                trades.append(_make_trade(entry_bar, i, entry_price, cur, hold,
                                         raw_pnl, net_pnl, "TIMEOUT",
                                         entry_group, target_level,
                                         trade_score, position_size))
                in_trade = False
                continue

        if not in_trade and entry_curl[i] and entry_mask[i]:
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue

            # Get confluence score for this entry bar
            trade_score = confluence_scores.get(i, 0)

            # Apply gate
            if trade_score < min_score:
                continue

            # Apply sizing
            if size_by_score:
                position_size = trade_score / 8.0
                if position_size <= 0:
                    continue
            else:
                position_size = 1.0

            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"]   = df["hold_bars"] / 60
    df["eq_bps"]   = df["net_bps"] * LEVERAGE
    df["win"]      = df["net_bps"] > 0
    return df


def _make_trade(entry_bar, exit_bar, ep, xp, hold, raw_pnl, net_pnl,
                etype, entry_g, target_g, score, size):
    return {
        "entry_bar"       : entry_bar,
        "exit_bar"        : exit_bar,
        "entry_price"     : ep,
        "exit_price"      : xp,
        "hold_bars"       : hold,
        "net_bps"         : raw_pnl,   # raw (unscaled) bps for comparability
        "scaled_bps"      : net_pnl,   # size-weighted bps
        "exit_type"       : etype,
        "entry_group"     : entry_g,
        "final_target"    : target_g,
        "confluence_score": score,
        "position_size"   : size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# REPORTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def print_score_distribution(df_trades: pd.DataFrame):
    """Table: for each score level 0-8, show N, WR, avg bps, Macro-reach %."""
    print("\n" + "=" * 80)
    print("  SCORE DISTRIBUTION — All 144 cascade A trades")
    print("  (outcome by confluence score at entry bar)")
    print("=" * 80)
    print(f"  {'Score':>6}  {'N':>5}  {'WR':>7}  {'AvgBps':>8}  {'AvgEqBps':>10}  "
          f"{'MacroReach':>11}  {'Macro%':>7}  {'STOP%':>6}")
    print("  " + "-" * 72)

    macro_exits = df_trades["exit_type"].isin(["CURL_EXIT_Macro"]) | (df_trades["final_target"] == "Macro")
    df_trades = df_trades.copy()
    df_trades["reached_macro"] = (
        df_trades["exit_type"].str.contains("Macro") |
        (df_trades["final_target"] == "Macro")
    )

    totals = []
    for s in range(9):
        sub = df_trades[df_trades["confluence_score"] == s]
        n = len(sub)
        if n == 0:
            print(f"  {s:>6}  {n:>5}  {'—':>7}  {'—':>8}  {'—':>10}  {'—':>11}  {'—':>7}  {'—':>6}")
            totals.append({"score": s, "n": 0})
            continue
        wr    = sub["win"].mean() * 100
        avg_b = sub["net_bps"].mean()
        avg_e = avg_b * LEVERAGE
        mac_n = sub["reached_macro"].sum()
        mac_p = mac_n / n * 100
        stp_p = (sub["exit_type"] == "STOP").mean() * 100
        print(f"  {s:>6}  {n:>5}  {wr:>6.1f}%  {avg_b:>+8.1f}  {avg_e:>+10.1f}  "
              f"  {mac_n:>5}/{n:<4}  {mac_p:>6.1f}%  {stp_p:>5.1f}%")
        totals.append({"score": s, "n": n, "wr": wr, "avg_bps": avg_b,
                       "macro_pct": mac_p, "stop_pct": stp_p})
    return totals


def summarise_gate(df: pd.DataFrame, label: str) -> dict:
    """Print and return summary stats for a gated/sized strategy."""
    if df.empty:
        print(f"  {label}: NO TRADES")
        return {}
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100

    # Use scaled_bps for sizing experiments, raw net_bps for gate (size=1)
    use_scaled = "scaled_bps" in df.columns and (df["position_size"] != 1.0).any()
    bps_col = "scaled_bps" if use_scaled else "net_bps"
    net  = df[bps_col].mean()
    eq   = net * LEVERAGE
    ann  = eq * yr / 100

    worst = df["net_bps"].min()
    mcl   = _max_consec_loss(df["net_bps"])
    mac_p = (df["reached_macro"].sum() / n * 100) if "reached_macro" in df.columns else 0.0
    avg_s = df["confluence_score"].mean() if "confluence_score" in df.columns else 0.0

    curl_pct = df["exit_type"].str.startswith("CURL_EXIT").mean() * 100
    stop_pct = (df["exit_type"] == "STOP").mean() * 100
    tout_pct = (df["exit_type"] == "TIMEOUT").mean() * 100

    print(f"\n  ── {label}")
    print(f"     Trades    : {n}  ({yr:.1f}/yr)  |  Avg score: {avg_s:.2f}")
    print(f"     Win rate  : {wr:.1f}%")
    print(f"     Net/trade : {net:+.1f} bps  →  {eq:+.1f} eq bps  ({'scaled' if use_scaled else 'unscaled'})")
    print(f"     Annual    : {ann:+.1f}%  (5× lev)")
    print(f"     Macro reach: {mac_p:.1f}%")
    print(f"     Worst     : {worst:.1f} bps")
    print(f"     Max cons L: {mcl}")
    print(f"     Exits     : curl={curl_pct:.0f}%  stop={stop_pct:.0f}%  timeout={tout_pct:.0f}%")

    return {"label": label, "n": n, "n_yr": yr, "wr": wr, "net": net,
            "eq": eq, "annual": ann, "macro_pct": mac_p}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  Confluence Backtest — MTF Cascade A")
    print("  8-condition entry quality scoring vs trade outcomes")
    print("=" * 80)

    # ── 1. Load data ─────────────────────────────────────────────────────────
    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")
    print(f"  OSC columns: {[c for c in osc.columns if c.startswith('fast_')]}")

    # Check required columns exist
    required = ["fast_3m", "fast_15m", "fast_180m", "fast_360m"]
    missing  = [c for c in required if c not in osc.columns]
    if missing:
        print(f"  ERROR: Missing oscillator columns: {missing}")
        sys.exit(1)

    # ── 2. Build signals ─────────────────────────────────────────────────────
    print("\nBuilding cascade signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    # ── 3. Run baseline cascade A (all 144 trades) ───────────────────────────
    print("\nRunning baseline cascade A...")
    df_base = run_cascade(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        ctx_strictness=1.0, upgrade_strictness=0.5,
    )
    print(f"  Baseline trades: {len(df_base)}")
    if df_base.empty:
        print("  ERROR: No trades generated. Check data and signals.")
        sys.exit(1)

    # ── 4. Compute confluence features at each entry bar ─────────────────────
    print("\nComputing confluence features at entry bars...")
    entry_bars = df_base["entry_bar"].values
    feat_df = compute_confluence_features(osc, close, entry_bars)

    # Score each trade
    feat_df["score"] = feat_df.apply(score_row, axis=1)

    # Merge back into trade DataFrame
    df_base = df_base.copy()
    entry_to_score = dict(zip(feat_df["entry_bar"].astype(int), feat_df["score"]))
    df_base["confluence_score"] = df_base["entry_bar"].map(entry_to_score)

    df_base["reached_macro"] = (
        df_base["exit_type"].str.contains("Macro") |
        (df_base["final_target"] == "Macro")
    )

    # Save full feature table
    feat_df_out = feat_df.copy()
    feat_df_out["entry_bar"]  = entry_bars
    feat_df_out["net_bps"]    = df_base["net_bps"].values
    feat_df_out["win"]        = df_base["win"].values
    feat_df_out["exit_type"]  = df_base["exit_type"].values
    feat_df_out["final_target"] = df_base["final_target"].values
    feat_df_out.to_csv(f"{OUT_DIR}/confluence_features.csv", index=False)

    # ── 5. Score distribution ─────────────────────────────────────────────────
    print("\nScore distribution across all 144 trades:")
    print_score_distribution(df_base)

    # ── 6. Feature-level condition hit rates ──────────────────────────────────
    print("\n" + "=" * 80)
    print("  CONDITION HIT RATES — Winners vs Failed trades")
    print("=" * 80)
    winners = df_base[df_base["win"]]
    losers  = df_base[~df_base["win"]]
    macro_r = df_base[df_base["reached_macro"]]
    non_mac = df_base[~df_base["reached_macro"]]

    conditions = [
        ("slope_3m > 1.5",       "slope_3m",       ">", 1.5),
        ("div_3m > 0.8",         "div_3m",         ">", 0.8),
        ("slope_accel_3m > 1.0", "slope_accel_3m", ">", 1.0),
        ("biz_15m < 50",         "biz_15m",        "<", 50),
        ("depth_15m < 7.0",      "depth_15m",       "<", 7.0),
        ("adx_15m < 50",         "adx_15m",        "<", 50),
        ("biz_180m < 1600",      "biz_180m",       "<", 1600),
        ("fast_360m > 24",       "fast_360m",       ">", 24),
    ]

    # Build full feature frame for all trades
    feat_all = feat_df.set_index("entry_bar")
    feat_all = feat_all.reindex(df_base["entry_bar"].values)

    print(f"\n  {'Condition':<25}  {'All%':>6}  {'Win%':>6}  {'Loss%':>6}  {'Macro%':>7}  {'NonMac%':>8}")
    print("  " + "-" * 62)

    def pct_hits(sub_df, col, op, threshold):
        idxs = sub_df["entry_bar"].values
        vals = feat_all.loc[idxs, col].values if col in feat_all.columns else np.full(len(idxs), np.nan)
        if op == ">":
            return (vals > threshold).mean() * 100
        else:
            return (vals < threshold).mean() * 100

    for label, col, op, thresh in conditions:
        all_p = pct_hits(df_base, col, op, thresh)
        win_p = pct_hits(winners, col, op, thresh)
        los_p = pct_hits(losers,  col, op, thresh)
        mac_p = pct_hits(macro_r, col, op, thresh)
        non_p = pct_hits(non_mac, col, op, thresh)
        print(f"  {label:<25}  {all_p:>5.1f}%  {win_p:>5.1f}%  {los_p:>5.1f}%  {mac_p:>6.1f}%  {non_p:>7.1f}%")

    # ── 7. Score stats ────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  SCORE STATISTICS")
    print("=" * 80)
    print(f"\n  Score distribution: {dict(df_base['confluence_score'].value_counts().sort_index())}")
    print(f"  Mean score  (all):     {df_base['confluence_score'].mean():.2f}")
    print(f"  Mean score  (winners): {df_base[df_base['win']]['confluence_score'].mean():.2f}")
    print(f"  Mean score  (losers):  {df_base[~df_base['win']]['confluence_score'].mean():.2f}")
    print(f"  Mean score  (Macro):   {df_base[df_base['reached_macro']]['confluence_score'].mean():.2f}")

    # Spearman correlation: score vs net_bps
    from scipy.stats import spearmanr, mannwhitneyu
    rho, p = spearmanr(df_base["confluence_score"], df_base["net_bps"])
    print(f"\n  Spearman(score, net_bps): rho={rho:+.3f}  p={p:.4f}")

    # Mann-Whitney: score ≥ 5 vs < 5
    high_scores = df_base[df_base["confluence_score"] >= 5]["net_bps"]
    low_scores  = df_base[df_base["confluence_score"] < 5]["net_bps"]
    if len(high_scores) > 0 and len(low_scores) > 0:
        stat, p_mw = mannwhitneyu(high_scores, low_scores, alternative="greater")
        print(f"  Mann-Whitney (score≥5 > score<5): U={stat:.0f}  p={p_mw:.4f}")

    # ── 8. Build confluence score map for gated backtests ─────────────────────
    confluence_scores = entry_to_score

    # ── 9. Confluence-gated cascade backtests ────────────────────────────────
    print("\n" + "=" * 80)
    print("  CONFLUENCE GATE BACKTESTS — Cascade A")
    print("  Baseline (all trades) vs score >= 4 / >= 5 / >= 6")
    print("=" * 80)

    gate_results = {}

    # Baseline (no gate, score >= 0)
    df_g0 = run_cascade_with_confluence(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_scores=confluence_scores, min_score=0,
        size_by_score=False,
    )
    df_g0["reached_macro"] = (
        df_g0["exit_type"].str.contains("Macro") |
        (df_g0["final_target"] == "Macro")
    )
    s0 = summarise_gate(df_g0, "Baseline (score >= 0, all trades)")
    gate_results[0] = s0

    for gate in [4, 5, 6]:
        df_g = run_cascade_with_confluence(
            "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
            confluence_scores=confluence_scores, min_score=gate,
            size_by_score=False,
        )
        if not df_g.empty:
            df_g["reached_macro"] = (
                df_g["exit_type"].str.contains("Macro") |
                (df_g["final_target"] == "Macro")
            )
        s = summarise_gate(df_g, f"Gate score >= {gate}")
        gate_results[gate] = s

    # ── 10. Position sizing by score ─────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  POSITION SIZING BY SCORE — size = score/8 × max_position")
    print("  All trades entered, but sized proportionally to confluence")
    print("=" * 80)

    df_sized = run_cascade_with_confluence(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        confluence_scores=confluence_scores, min_score=0,
        size_by_score=True,
    )
    if not df_sized.empty:
        df_sized["reached_macro"] = (
            df_sized["exit_type"].str.contains("Macro") |
            (df_sized["final_target"] == "Macro")
        )
    s_sized = summarise_gate(df_sized, "Variable sizing (score/8 × max)")

    # Compare fixed vs variable sizing in detail
    if not df_sized.empty:
        print(f"\n  Size distribution by score:")
        print(f"  {'Score':>6}  {'N':>5}  {'AvgSize':>8}  {'AvgRawBps':>10}  {'AvgScaledBps':>13}")
        for s in sorted(df_sized["confluence_score"].unique()):
            sub = df_sized[df_sized["confluence_score"] == s]
            avg_sz  = sub["position_size"].mean()
            avg_raw = sub["net_bps"].mean()
            avg_scl = sub["scaled_bps"].mean()
            print(f"  {s:>6}  {len(sub):>5}  {avg_sz:>8.3f}  {avg_raw:>+10.1f}  {avg_scl:>+13.1f}")

    # ── 11. Annual return comparison across thresholds ────────────────────────
    print("\n" + "=" * 80)
    print("  ANNUAL RETURN COMPARISON — Which threshold optimises returns?")
    print("=" * 80)
    print(f"\n  {'Strategy':<35}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>9}  {'Macro%':>7}")
    print("  " + "-" * 80)

    def fmt_row(label, res):
        if not res:
            print(f"  {label:<35}  {'—':>6}  {'—':>7}  {'—':>9}  {'—':>9}  {'—':>7}")
            return
        print(f"  {label:<35}  {res['n_yr']:>6.1f}  {res['wr']:>6.1f}%  "
              f"{res['net']:>+9.1f}  {res['annual']:>+8.1f}%  {res['macro_pct']:>6.1f}%")

    fmt_row("Baseline (no filter)",    gate_results.get(0, {}))
    fmt_row("Gate >= 4",               gate_results.get(4, {}))
    fmt_row("Gate >= 5",               gate_results.get(5, {}))
    fmt_row("Gate >= 6",               gate_results.get(6, {}))
    fmt_row("Variable sizing (0-8/8)", s_sized)

    # ── 12. Risk-adjusted ranking ─────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  RISK-ADJUSTED RANKING (Calmar proxy = Annual / MaxDrawdown)")
    print("=" * 80)

    strategies = {
        "Baseline (no filter)":    df_g0,
        "Gate >= 4":               gate_results.get(4, None),
        "Gate >= 5":               gate_results.get(5, None),
        "Gate >= 6":               gate_results.get(6, None),
    }

    # Rebuild DataFrames for gated strategies for Calmar
    dfs_gated = {
        "Baseline (no filter)": df_g0,
    }
    for gate in [4, 5, 6]:
        df_g = run_cascade_with_confluence(
            "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
            confluence_scores=confluence_scores, min_score=gate,
            size_by_score=False,
        )
        dfs_gated[f"Gate >= {gate}"] = df_g
    dfs_gated["Variable sizing"] = df_sized

    print(f"\n  {'Strategy':<30}  {'Annual':>9}  {'MaxDD':>8}  {'Calmar':>7}  {'Sharpe':>7}")
    print("  " + "-" * 65)

    best_calmar = -999
    best_label  = ""

    for label, df_g in dfs_gated.items():
        if df_g is None or df_g.empty:
            print(f"  {label:<30}  {'—':>9}  {'—':>8}  {'—':>7}  {'—':>7}")
            continue

        bps_col = "scaled_bps" if (label == "Variable sizing" and "scaled_bps" in df_g.columns) else "net_bps"
        eq_curve = (df_g[bps_col] * LEVERAGE / 10000 + 1).cumprod()
        rolling_max = eq_curve.cummax()
        drawdowns   = (eq_curve - rolling_max) / rolling_max
        max_dd      = drawdowns.min() * 100  # as % loss

        n_yr  = len(df_g) / N_YEARS
        net   = df_g[bps_col].mean()
        ann   = net * LEVERAGE * n_yr / 100

        # Sharpe: annualised / std of eq returns
        eq_rets = df_g[bps_col] * LEVERAGE / 10000
        sharpe  = (eq_rets.mean() / eq_rets.std() * np.sqrt(n_yr * N_YEARS)) if eq_rets.std() > 0 else 0.0

        calmar = ann / abs(max_dd) if max_dd < 0 else float("inf")

        marker = " ← BEST" if calmar > best_calmar else ""
        if calmar > best_calmar:
            best_calmar = calmar
            best_label  = label

        print(f"  {label:<30}  {ann:>+8.1f}%  {max_dd:>7.1f}%  {calmar:>7.2f}  {sharpe:>7.2f}{marker}")

    print(f"\n  Best risk-adjusted strategy: {best_label}")

    # ── 13. Score threshold sweep: find optimal gate ──────────────────────────
    print("\n" + "=" * 80)
    print("  GATE SWEEP 0-7 — Annual return vs trade count trade-off")
    print("=" * 80)
    print(f"\n  {'MinScore':>8}  {'N':>5}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  "
          f"{'Annual':>9}  {'MaxDD':>8}  {'Calmar':>7}")
    print("  " + "-" * 75)

    sweep_results = []
    for gate in range(0, 8):
        df_sw = run_cascade_with_confluence(
            "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
            confluence_scores=confluence_scores, min_score=gate,
            size_by_score=False,
        )
        if df_sw.empty:
            print(f"  {gate:>8}  {'0':>5}  {'—':>6}  {'—':>7}  {'—':>9}  {'—':>9}  {'—':>8}  {'—':>7}")
            sweep_results.append({"gate": gate, "n": 0, "annual": 0, "calmar": 0})
            continue

        n     = len(df_sw)
        n_yr  = n / N_YEARS
        wr    = df_sw["win"].mean() * 100
        net   = df_sw["net_bps"].mean()
        ann   = net * LEVERAGE * n_yr / 100

        eq_curve    = (df_sw["net_bps"] * LEVERAGE / 10000 + 1).cumprod()
        rolling_max = eq_curve.cummax()
        drawdowns   = (eq_curve - rolling_max) / rolling_max
        max_dd      = drawdowns.min() * 100

        calmar = ann / abs(max_dd) if max_dd < 0 else ann
        sweep_results.append({"gate": gate, "n": n, "annual": ann, "calmar": calmar})

        print(f"  {gate:>8}  {n:>5}  {n_yr:>6.1f}  {wr:>6.1f}%  {net:>+9.1f}  "
              f"{ann:>+8.1f}%  {max_dd:>7.1f}%  {calmar:>7.2f}")

    # Optimal gate by annual return and calmar
    sw_df = pd.DataFrame(sweep_results)
    if not sw_df.empty and sw_df["n"].max() > 0:
        best_ann    = sw_df.loc[sw_df["annual"].idxmax(), "gate"]
        best_cal    = sw_df.loc[sw_df["calmar"].idxmax(), "gate"]
        print(f"\n  Best annual return: score >= {best_ann}")
        print(f"  Best Calmar ratio:  score >= {best_cal}")

    # ── Save output ───────────────────────────────────────────────────────────
    df_base.to_csv(f"{OUT_DIR}/trades_with_scores.csv", index=False)
    feat_df_out.to_csv(f"{OUT_DIR}/confluence_features.csv", index=False)
    sw_df.to_csv(f"{OUT_DIR}/gate_sweep.csv", index=False)

    print(f"\n  Outputs saved to {OUT_DIR}/")
    print("\nDone.")


if __name__ == "__main__":
    main()
