"""
velocity_filter_backtest.py — Tests velocity, freshness, and dynamic stop filters
on the MTF cascade strategy (Group A entry: 3m, 5m).

Filters tested:
  1. Velocity filter  : slope_3m > 2.0 AND slope_accel_3m > 0.0 at entry
  2. Freshness filter : biz_15m < 60  (15m has been OS for fewer than 60 consecutive bars)
  3. Dynamic stop     : entry quality score = (slope_3m + slope_accel_3m) / 2
                         score > 3.0  → ATR × 3.5
                         score < 1.0  → ATR × 1.5
                         otherwise    → ATR × 3.0
  4. All combined

Variants:
  baseline, velocity_only, freshness_only, dynamic_stop, all_combined
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from cascade_backtest import (
    load_data,
    build_group_signals,
    GROUPS,
    GROUP_ORDER,
    OSC_OS,
    OSC_OB,
    _compute_atr,
    FEE_BPS,
    LEVERAGE,
    N_YEARS,
    TIMEOUT_BY_TARGET,
    CONTEXT_FOR_UPGRADE,
)

# ─────────────────────────────────────────────
# CONSTANTS (matching cascade_backtest.py)
# ─────────────────────────────────────────────
ATR_MULT_DEFAULT = 3.0
SLOPE_N = 2           # bars used for slope calculation (matching detect_curl)
SLOPE_THRESH = 2.0    # velocity filter: slope_3m must exceed this
ACCEL_THRESH = 0.0    # velocity filter: slope_accel_3m must exceed this
BIZ_THRESH = 60       # freshness filter: 15m must have been OS < 60 consecutive bars

# Dynamic stop score thresholds
SCORE_HIGH = 3.0      # above → ATR × 3.5
SCORE_LOW  = 1.0      # below → ATR × 1.5
ATR_HIGH   = 3.5
ATR_MID    = 3.0
ATR_LOW    = 1.5


# ─────────────────────────────────────────────
# FEATURE COMPUTATION
# ─────────────────────────────────────────────

def compute_slope_features(osc):
    """
    Compute bar-by-bar slope and acceleration for the 3m oscillator.

    slope_3m[i]       = fast_3m[i] - fast_3m[i-2]
    slope_accel_3m[i] = slope_3m[i] - slope_3m[i-1]

    Returns numpy arrays (same length as osc).
    """
    fast3 = osc["fast_3m"].values.astype(float)
    n = len(fast3)

    slope = np.full(n, np.nan)
    for i in range(SLOPE_N, n):
        slope[i] = fast3[i] - fast3[i - SLOPE_N]

    accel = np.full(n, np.nan)
    for i in range(1, n):
        if not (np.isnan(slope[i]) or np.isnan(slope[i - 1])):
            accel[i] = slope[i] - slope[i - 1]

    return slope, accel


def compute_biz_15m(osc):
    """
    For each bar i, count consecutive bars (looking backwards) where fast_15m < OSC_OS (35).
    This is the 'bars in zone' (biz) for the 15m oscillator.

    Returns a numpy int array.
    """
    fast15 = osc["fast_15m"].values.astype(float)
    n = len(fast15)
    biz = np.zeros(n, dtype=np.int32)

    for i in range(1, n):
        if fast15[i] < OSC_OS:
            biz[i] = biz[i - 1] + 1
        else:
            biz[i] = 0

    return biz


# ─────────────────────────────────────────────
# HELPER (same as cascade_backtest)
# ─────────────────────────────────────────────

def build_entry_mask(os_frac, context_groups, strictness=1.0):
    mask = None
    for g in context_groups:
        m = (os_frac[g] >= strictness)
        mask = m if mask is None else (mask & m)
    return mask.fillna(False) if mask is not None else pd.Series(True, index=os_frac["A"].index)


def check_context(os_frac_arrs, groups, i, strictness):
    for g in groups:
        if os_frac_arrs[g][i] < strictness:
            return False
    return True


def _trade(entry_bar, exit_bar, ep, xp, hold, pnl, etype, entry_g, target_g,
           slope_3m=np.nan, accel_3m=np.nan, biz_15m=0, atr_mult_used=ATR_MULT_DEFAULT):
    return {
        "entry_bar":    entry_bar,
        "exit_bar":     exit_bar,
        "entry_price":  ep,
        "exit_price":   xp,
        "hold_bars":    hold,
        "net_bps":      pnl,
        "exit_type":    etype,
        "entry_group":  entry_g,
        "final_target": target_g,
        "slope_3m":     slope_3m,
        "accel_3m":     accel_3m,
        "biz_15m":      biz_15m,
        "atr_mult_used": atr_mult_used,
    }


# ─────────────────────────────────────────────
# MODIFIED CASCADE SIMULATOR
# ─────────────────────────────────────────────

def run_cascade_filtered(
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    slope_arr, accel_arr, biz_arr,
    # Filter flags
    use_velocity=False,
    use_freshness=False,
    use_dynamic_stop=False,
    # Standard params
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    trail_stop=False,
):
    """
    Modified cascade simulation adding optional velocity/freshness filters
    and dynamic ATR stop sizing, for Group A entry only.
    """
    close_arr = close.values
    atr_arr_v = atr_df.values
    n = len(close_arr)

    entry_group = "A"
    ei = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei + 1:]  # ["B", "C", "D", "Macro"]

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values  for g in GROUP_ORDER}

    trades = []
    in_trade    = False
    entry_bar   = 0
    entry_price = 0.0
    stop_price  = 0.0
    target_level = ""
    best_price   = 0.0
    atr_mult_used = ATR_MULT_DEFAULT

    # Stored entry-bar features
    entry_slope = np.nan
    entry_accel = np.nan
    entry_biz   = 0

    for i in range(200, n):
        # ── manage open trade ──────────────────────────────
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            if trail_stop and cur > best_price:
                best_price = cur
                at = atr_arr_v[i]
                if not np.isnan(at):
                    new_stop = best_price - at * atr_mult_used
                    stop_price = max(stop_price, new_stop)

            # 1. ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "STOP", entry_group, target_level,
                                     entry_slope, entry_accel, entry_biz, atr_mult_used))
                in_trade = False
                continue

            # 2. Check OB curl at current target level
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(os_frac_arr, upgrade_ctx, i, upgrade_strictness):
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                else:
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    exit_type = "CURL_EXIT_" + target_level
                    trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                         pnl, exit_type, entry_group, target_level,
                                         entry_slope, entry_accel, entry_biz, atr_mult_used))
                    in_trade = False
                    continue

            # 3. Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "TIMEOUT", entry_group, target_level,
                                     entry_slope, entry_accel, entry_biz, atr_mult_used))
                in_trade = False
                continue

        # ── new entry ──────────────────────────────────────
        if not in_trade and entry_curl[i] and entry_mask[i]:
            ep = close_arr[i]
            at = atr_arr_v[i]
            if np.isnan(at) or at <= 0:
                continue

            sl = slope_arr[i]
            ac = accel_arr[i]
            bz = int(biz_arr[i])

            # Skip if feature values are NaN (early bars)
            if np.isnan(sl) or np.isnan(ac):
                continue

            # ── Velocity filter ──
            if use_velocity:
                if sl <= SLOPE_THRESH or ac <= ACCEL_THRESH:
                    continue

            # ── Freshness filter ──
            if use_freshness:
                if bz >= BIZ_THRESH:
                    continue

            # ── Dynamic stop ──
            if use_dynamic_stop:
                score = (sl + ac) / 2.0
                if score > SCORE_HIGH:
                    atr_m = ATR_HIGH
                elif score < SCORE_LOW:
                    atr_m = ATR_LOW
                else:
                    atr_m = ATR_MID
            else:
                atr_m = ATR_MULT_DEFAULT

            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_m
            best_price   = ep
            target_level = ctx_groups[0]  # "B"
            atr_mult_used = atr_m
            entry_slope  = sl
            entry_accel  = ac
            entry_biz    = bz

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


# ─────────────────────────────────────────────
# REPORTING
# ─────────────────────────────────────────────

def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx  = max(mx, cur)
    return mx


def summarise_dict(df, label):
    if df.empty:
        return {"label": label, "n_total": 0, "n_yr": 0, "wr": 0,
                "net": 0, "eq": 0, "annual": 0, "hold": 0,
                "stop_pct": 0, "curl_pct": 0, "tout_pct": 0}
    n      = len(df)
    yr     = n / N_YEARS
    wr     = df["win"].mean() * 100
    net    = df["net_bps"].mean()
    eq     = df["eq_bps"].mean()
    ann    = eq * yr / 100
    hold   = df["hold_H"].mean()
    worst  = df["net_bps"].min()
    mcl    = _max_consec_loss(df["net_bps"])
    curl_n = df["exit_type"].str.startswith("CURL_EXIT").sum()
    stop_n = (df["exit_type"] == "STOP").sum()
    tout_n = (df["exit_type"] == "TIMEOUT").sum()
    return {
        "label":     label,
        "n_total":   n,
        "n_yr":      yr,
        "wr":        wr,
        "net":       net,
        "eq":        eq,
        "annual":    ann,
        "hold":      hold,
        "worst":     worst,
        "mcl":       mcl,
        "stop_pct":  stop_n / n * 100,
        "curl_pct":  curl_n / n * 100,
        "tout_pct":  tout_n / n * 100,
    }


def target_breakdown_print(df, label):
    if df.empty:
        return
    print(f"\n  Target breakdown — {label}")
    print(f"  {'Target':<8} {'N':>5}  {'WR':>6}  {'Net/t':>8}  {'Hold':>6}")
    for lvl in GROUP_ORDER:
        sub = df[df["final_target"] == lvl]
        if sub.empty:
            continue
        wr  = sub["win"].mean() * 100
        net = sub["net_bps"].mean()
        hld = sub["hold_H"].mean()
        print(f"  {lvl:<8} {len(sub):>5}  {wr:>5.1f}%  {net:>+8.1f}  {hld:>5.1f}H")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 72)
    print("  Velocity / Freshness / Dynamic-Stop Filter Backtest")
    print("  Entry: Group A (3m, 5m)  |  Context: B+C+D+Macro all OS")
    print("=" * 72)

    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)

    print("\nComputing slope / acceleration / biz features...")
    slope_arr, accel_arr = compute_slope_features(osc)
    biz_arr = compute_biz_15m(osc)

    # Quick feature sanity check
    valid = ~(np.isnan(slope_arr) | np.isnan(accel_arr))
    print(f"  slope_3m  : mean={np.nanmean(slope_arr):+.3f}  std={np.nanstd(slope_arr):.3f}")
    print(f"  accel_3m  : mean={np.nanmean(accel_arr):+.3f}  std={np.nanstd(accel_arr):.3f}")
    print(f"  biz_15m   : median={np.median(biz_arr[valid]):.0f}  p90={np.percentile(biz_arr[valid], 90):.0f}")

    # ── Run variants ──────────────────────────────────────────────────
    VARIANTS = [
        ("baseline",       dict(use_velocity=False, use_freshness=False, use_dynamic_stop=False)),
        ("velocity_only",  dict(use_velocity=True,  use_freshness=False, use_dynamic_stop=False)),
        ("freshness_only", dict(use_velocity=False, use_freshness=True,  use_dynamic_stop=False)),
        ("dynamic_stop",   dict(use_velocity=False, use_freshness=False, use_dynamic_stop=True)),
        ("all_combined",   dict(use_velocity=True,  use_freshness=True,  use_dynamic_stop=True)),
    ]

    results = {}
    dfs     = {}
    for name, flags in VARIANTS:
        print(f"\n  Running {name}...")
        df = run_cascade_filtered(
            close, atr_df, osc,
            os_curls, ob_curls, os_frac,
            slope_arr, accel_arr, biz_arr,
            ctx_strictness=1.0,
            upgrade_strictness=0.5,
            **flags,
        )
        results[name] = summarise_dict(df, name)
        dfs[name]     = df
        print(f"    → {results[name]['n_total']} trades  ({results[name]['n_yr']:.0f}/yr)")

    # ── Comparison Table ──────────────────────────────────────────────
    print("\n")
    print("=" * 90)
    print("  COMPARISON TABLE — Velocity / Freshness / Dynamic-Stop Filters")
    print("=" * 90)
    hdr = (f"  {'Variant':<18} {'N/yr':>6}  {'WR%':>6}  {'Net bps/t':>10}  "
           f"{'Ann% (5×)':>10}  {'Hold H':>7}  {'Stop%':>6}  {'Curl%':>6}  {'MCL':>4}")
    print(hdr)
    print("  " + "-" * 86)

    base = results["baseline"]
    for name, _ in VARIANTS:
        r = results[name]
        delta_ann = r["annual"] - base["annual"] if name != "baseline" else 0.0
        delta_str = f"  ({delta_ann:+.1f}%)" if name != "baseline" else ""
        print(
            f"  {r['label']:<18} {r['n_yr']:>6.0f}  {r['wr']:>5.1f}%  "
            f"{r['net']:>+10.1f}  {r['annual']:>+9.1f}%{delta_str:<10}  "
            f"{r['hold']:>7.1f}  {r['stop_pct']:>5.0f}%  {r['curl_pct']:>5.0f}%  {r['mcl']:>4}"
        )

    # ── Per-variant detail ────────────────────────────────────────────
    print("\n")
    print("=" * 72)
    print("  PER-VARIANT DETAIL")
    print("=" * 72)

    for name, flags in VARIANTS:
        r  = results[name]
        df = dfs[name]
        print(f"\n  ── {name.upper()}")
        flags_str = ", ".join(f"{k}={v}" for k, v in flags.items())
        print(f"     Flags    : {flags_str}")
        print(f"     Trades   : {r['n_total']}  ({r['n_yr']:.0f}/yr)")
        print(f"     Win rate : {r['wr']:.1f}%")
        print(f"     Net/trade: {r['net']:+.1f} bps  ({r['eq']:+.1f} eq-bps)")
        print(f"     Annual   : {r['annual']:+.1f}%  (5× leverage)")
        print(f"     Avg hold : {r['hold']:.1f}H")
        if not df.empty:
            print(f"     Worst    : {r['worst']:+.1f} bps")
            print(f"     MaxConsL : {r['mcl']}")
            print(f"     Exits    : stop={r['stop_pct']:.0f}%  curl={r['curl_pct']:.0f}%  timeout={r['tout_pct']:.0f}%")
            target_breakdown_print(df, name)

    # ── Entry-feature stats for filtered vs rejected trades ────────────
    print("\n")
    print("=" * 72)
    print("  ENTRY FEATURE STATS (baseline trades, by win/loss)")
    print("=" * 72)
    df_base = dfs["baseline"]
    if not df_base.empty:
        wins  = df_base[df_base["win"]]
        losses = df_base[~df_base["win"]]
        print(f"\n  slope_3m   : winners={wins['slope_3m'].mean():+.3f}  losers={losses['slope_3m'].mean():+.3f}")
        print(f"  accel_3m   : winners={wins['accel_3m'].mean():+.3f}  losers={losses['accel_3m'].mean():+.3f}")
        print(f"  biz_15m    : winners={wins['biz_15m'].mean():.1f}   losers={losses['biz_15m'].mean():.1f}")
        # How many baseline trades pass the velocity filter
        vel_mask = (df_base["slope_3m"] > SLOPE_THRESH) & (df_base["accel_3m"] > ACCEL_THRESH)
        frsh_mask = df_base["biz_15m"] < BIZ_THRESH
        print(f"\n  Velocity filter would keep : {vel_mask.sum()} / {len(df_base)} trades "
              f"({vel_mask.mean()*100:.1f}%)")
        print(f"  Freshness filter would keep: {frsh_mask.sum()} / {len(df_base)} trades "
              f"({frsh_mask.mean()*100:.1f}%)")
        print(f"  Both filters combined      : {(vel_mask & frsh_mask).sum()} / {len(df_base)} trades "
              f"({(vel_mask & frsh_mask).mean()*100:.1f}%)")

        # Win rate within and outside filter
        for mask, label in [(vel_mask, "velocity-pass"), (~vel_mask, "velocity-fail"),
                            (frsh_mask, "freshness-pass"), (~frsh_mask, "freshness-fail")]:
            sub = df_base[mask]
            if len(sub):
                wr  = sub["win"].mean() * 100
                net = sub["net_bps"].mean()
                print(f"    {label:<22} N={len(sub):>4}  WR={wr:>5.1f}%  Net={net:>+7.1f} bps")

    # ── Key findings ─────────────────────────────────────────────────
    print("\n")
    print("=" * 72)
    print("  KEY FINDINGS")
    print("=" * 72)

    best_name = max(results, key=lambda k: results[k]["annual"])
    best      = results[best_name]
    baseline  = results["baseline"]
    print(f"\n  Best variant by annual return: {best_name}")
    print(f"    Annual: {best['annual']:+.1f}%  vs baseline {baseline['annual']:+.1f}%"
          f"  (delta: {best['annual']-baseline['annual']:+.1f}%)")
    print(f"    Trades/yr: {best['n_yr']:.0f}  vs baseline {baseline['n_yr']:.0f}"
          f"  (delta: {best['n_yr']-baseline['n_yr']:+.0f})")
    print(f"    Win rate : {best['wr']:.1f}%  vs baseline {baseline['wr']:.1f}%")
    print(f"    Net/trade: {best['net']:+.1f} bps  vs baseline {baseline['net']:+.1f} bps")

    print(f"\n  Filter retention rates:")
    print(f"    Velocity filter (slope_3m > {SLOPE_THRESH}, accel_3m > {ACCEL_THRESH})")
    print(f"    Freshness filter (biz_15m < {BIZ_THRESH})")
    print(f"    Dynamic stop (score=(slope+accel)/2: >3.0→ATR×3.5, <1.0→ATR×1.5, else ATR×3.0)")

    print("\n")


if __name__ == "__main__":
    main()
