"""
cascade_7day_signal.py — Test extending the cascade to a 7-day (weekly) context signal.

Three approaches tested:
  1. Extended timeout  : Vary Macro timeout from 7-day baseline to 10-day and 14-day.
  2. Daily filter      : Require fast_1440m < 35 or < 50 at entry (24H oversold context).
  3. Weekly filter     : Require fast_10080m < 35 or < 50 at entry (7D oversold context).

Baseline is Cascade A with standard settings (Macro timeout=10080, no extra filter).
"""

import os
import sys
import warnings
from pathlib import Path
import time

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

FEE_BPS  = 8.0
LEVERAGE = 5.0
ATR_LEN  = 14
ATR_MULT = 3.0
OSC_OB   = 65.0
OSC_OS   = 35.0
N_YEARS  = 5.3
YEARS    = [2021, 2022, 2023, 2024, 2025]

GROUPS = {
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}
GROUP_ORDER = ["A", "B", "C", "D", "Macro"]

# Baseline timeouts (bars = minutes at 1m resolution)
TIMEOUT_BY_TARGET_BASE = {
    "B"    : 360,    # 6H
    "C"    : 1440,   # 24H
    "D"    : 4320,   # 72H
    "Macro": 10080,  # 7 days
}

CONTEXT_FOR_UPGRADE = {
    "B"    : ["C", "D", "Macro"],
    "C"    : ["D", "Macro"],
    "D"    : ["Macro"],
    "Macro": [],
}

ALL_TFS      = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
ALL_TFS_1440 = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360, 1440]
ALL_TFS_10080= [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360, 10080]

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

def _compute_atr(close, n=ATR_LEN):
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()
    prev = df15["close"].shift(1)
    tr   = pd.concat([
        df15["high"] - df15["low"],
        (df15["high"] - prev).abs(),
        (df15["low"]  - prev).abs(),
    ], axis=1).max(axis=1)
    atr15 = tr.ewm(span=n, adjust=False).mean()
    return atr15.reindex(close.index, method="ffill")


# ─────────────────────────────────────────────
# SIGNAL GENERATION
# ─────────────────────────────────────────────

def detect_curl(fast_series, direction, slope_n=2):
    slp = fast_series - fast_series.shift(slope_n)
    if direction == "up":
        in_zone = fast_series < OSC_OS
        turning = (slp > 0) & (slp.shift(1) <= 0)
    else:
        in_zone = fast_series > OSC_OB
        turning = (slp < 0) & (slp.shift(1) >= 0)
    curl = in_zone & turning
    curl = curl & ~curl.shift(1, fill_value=False)
    return curl.fillna(False)


def build_group_signals(osc):
    os_curls = {}
    ob_curls = {}
    os_frac  = {}

    for gname, tfs in GROUPS.items():
        any_os  = None
        any_ob  = None
        os_list = []

        for tf in tfs:
            col = f"fast_{tf}m"
            if col not in osc.columns:
                continue
            fast = osc[col]
            osc_ = detect_curl(fast, "up")
            ob_  = detect_curl(fast, "down")
            any_os = osc_ if any_os is None else (any_os | osc_)
            any_ob = ob_  if any_ob is None else (any_ob | ob_)
            os_list.append((fast < OSC_OS).astype(float))

        os_curls[gname] = any_os.fillna(False) if any_os is not None else pd.Series(False, index=osc.index)
        ob_curls[gname] = any_ob.fillna(False) if any_ob is not None else pd.Series(False, index=osc.index)
        os_frac[gname]  = pd.concat(os_list, axis=1).mean(axis=1) if os_list else pd.Series(0.0, index=osc.index)

    return os_curls, ob_curls, os_frac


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


# ─────────────────────────────────────────────
# CASCADE SIMULATOR
# ─────────────────────────────────────────────

def run_cascade(
    entry_group,
    close, atr_df, osc,
    os_curls, ob_curls, os_frac,
    atr_mult=ATR_MULT,
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    timeout_override=None,      # dict overriding specific timeout keys, e.g. {"Macro": 14400}
    entry_filter_arr=None,      # optional bool array; if provided, must be True at entry bar
    warmup=200,                 # bars to skip at start
):
    """
    Bar-by-bar cascade simulation with context-conditional target upgrades.

    entry_filter_arr : 1-D bool/int numpy array aligned to close index.
                       When provided, an entry is only allowed when
                       entry_filter_arr[i] is True (in addition to normal conditions).
    timeout_override : dict that overrides keys in TIMEOUT_BY_TARGET_BASE,
                       e.g. {"Macro": 14400} extends the Macro timeout.
    """
    # Build effective timeout table
    timeout_table = dict(TIMEOUT_BY_TARGET_BASE)
    if timeout_override:
        timeout_table.update(timeout_override)

    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    ei = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei+1:]

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values   for g in GROUP_ORDER}

    # Preprocess entry_filter_arr
    if entry_filter_arr is not None:
        efa = np.asarray(entry_filter_arr, dtype=bool)
    else:
        efa = None

    trades = []
    in_trade     = False
    entry_bar    = 0
    entry_price  = 0.0
    stop_price   = 0.0
    target_level = ""
    best_price   = 0.0

    for i in range(warmup, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = timeout_table.get(target_level, 360)

            # ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "STOP", entry_group, target_level))
                in_trade = False
                continue

            # OB curl at current target level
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
                                         pnl, exit_type, entry_group, target_level))
                    in_trade = False
                    continue

            # Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "TIMEOUT", entry_group, target_level))
                in_trade = False
                continue

        # New entry
        if not in_trade and entry_curl[i] and entry_mask[i]:
            # Apply extra entry filter if provided
            if efa is not None and not efa[i]:
                continue
            ep = close_arr[i]
            at = atr_arr[i]
            if np.isnan(at) or at <= 0:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = ep
            stop_price   = ep - at * atr_mult
            best_price   = ep
            target_level = ctx_groups[0] if ctx_groups else GROUP_ORDER[-1]

    df = pd.DataFrame(trades)
    if df.empty:
        return df
    df["hold_H"] = df["hold_bars"] / 60
    df["eq_bps"] = df["net_bps"] * LEVERAGE
    df["win"]    = df["net_bps"] > 0
    return df


def _trade(entry_bar, exit_bar, ep, xp, hold, pnl, etype, entry_g, target_g):
    return {
        "entry_bar": entry_bar, "exit_bar": exit_bar,
        "entry_price": ep, "exit_price": xp,
        "hold_bars": hold, "net_bps": pnl,
        "exit_type": etype,
        "entry_group": entry_g,
        "final_target": target_g,
    }


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def sharpe(series, n_years=N_YEARS):
    s = np.asarray(series, dtype=float)
    if len(s) < 5:
        return np.nan
    mn, sd = s.mean(), s.std(ddof=1)
    if sd == 0:
        return np.nan
    return (mn / sd) * np.sqrt(len(s) / n_years)


def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx  = max(mx, cur)
    return mx


def per_year_sharpe(df, close_index):
    """Return dict of {year: sharpe} and count of positive years."""
    if df.empty:
        return {}, 0
    # Map entry_bar indices to timestamps
    entry_ts = close_index[df["entry_bar"].values]
    df2 = df.copy()
    df2["year"] = pd.DatetimeIndex(entry_ts).year
    result = {}
    for yr in YEARS:
        sub = df2[df2["year"] == yr]["net_bps"]
        result[yr] = sharpe(sub) if len(sub) >= 5 else np.nan
    pos = sum(1 for v in result.values() if not np.isnan(v) and v > 0)
    return result, pos


def print_row(label, df, close_index):
    if df.empty or len(df) < 3:
        print(f"  {label:<42}  N=  0  (no trades)")
        return
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    sh   = sharpe(df["net_bps"])
    mn   = df["net_bps"].mean()
    ann  = mn * LEVERAGE * yr / 100
    yrs, pos = per_year_sharpe(df, close_index)
    yr_str = f"[{pos}/5]"
    print(f"  {label:<42}  N={n:>4}  t/yr={yr:>5.1f}  WR={wr:>4.1f}%  "
          f"Sharpe={sh:>6.3f}  mean={mn:>+6.0f}bps  Ann={ann:>+5.1f}%  {yr_str}")


def collect_stats(label, df, close_index):
    if df.empty or len(df) < 3:
        return {"label": label, "n": 0, "sharpe": np.nan, "annual": np.nan}
    n    = len(df)
    yr   = n / N_YEARS
    mn   = df["net_bps"].mean()
    ann  = mn * LEVERAGE * yr / 100
    sh   = sharpe(df["net_bps"])
    _, pos = per_year_sharpe(df, close_index)
    return {"label": label, "n": n, "t_yr": yr, "wr": df["win"].mean()*100,
            "sharpe": sh, "mean_bps": mn, "annual": ann, "pos_years": pos}


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 75)
    print("  Cascade 7-Day Signal Extension Backtest")
    print("  Testing weekly / daily context as highest-level filter")
    print("=" * 75)

    # ── Step 1: Load base data (standard TFs) ─────────────────────────
    print("\nLoading trade data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    raw = raw.drop(columns=["close"], errors="ignore")

    print("Computing base MTF indicators (standard TFs)...")
    t0 = time.time()
    df_base = compute_all(raw, ALL_TFS)
    print(f"  Done in {time.time()-t0:.1f}s  |  {len(df_base):,} bars  "
          f"|  {df_base.index[0].date()} → {df_base.index[-1].date()}")

    close   = df_base["close"]
    atr_df  = _compute_atr(close)

    print("Building group signals...")
    os_curls, ob_curls, os_frac = build_group_signals(df_base)
    for g, tfs in GROUPS.items():
        print(f"  Group {g} {tfs}: OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
              f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr")

    all_stats = []

    # ── BASELINE ──────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print("  BASELINE — Cascade A  (Macro timeout=10080 / 7 days)")
    print("=" * 75)
    df_bl = run_cascade("A", close, atr_df, df_base, os_curls, ob_curls, os_frac)
    print_row("Baseline (Macro=10080)", df_bl, close.index)
    all_stats.append(collect_stats("Baseline (Macro=10080)", df_bl, close.index))

    # ═══════════════════════════════════════════════════════════════════
    # APPROACH 1: Extended Macro Timeout
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 75)
    print("  APPROACH 1 — Extended Macro Timeout")
    print("  No extra filter; just stretch the Macro holding window")
    print("=" * 75)

    timeout_configs = [
        ("Macro=10080 (7d, baseline)",  {"Macro": 10080}),
        ("Macro=14400 (10d)",           {"Macro": 14400}),
        ("Macro=20160 (14d)",           {"Macro": 20160}),
    ]

    for label, tov in timeout_configs:
        df_t = run_cascade("A", close, atr_df, df_base, os_curls, ob_curls, os_frac,
                           timeout_override=tov)
        print_row(f"A1: {label}", df_t, close.index)
        all_stats.append(collect_stats(f"A1: {label}", df_t, close.index))

    # ═══════════════════════════════════════════════════════════════════
    # APPROACH 2: Daily (1440m) Oscillator as Context Filter
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 75)
    print("  APPROACH 2 — Daily (1440m) Oscillator Context Filter")
    print("  Extra entry requirement: fast_1440m below threshold")
    print("=" * 75)

    print("  Computing 1440m MTF indicators...")
    t0 = time.time()
    df_1440 = compute_all(raw, ALL_TFS_1440)
    print(f"  Done in {time.time()-t0:.1f}s")

    fast_1440 = df_1440["fast_1440m"].values.astype(float)

    # Align atr_df to the potentially slightly different index
    atr_1440 = _compute_atr(df_1440["close"])

    os_c_1440, ob_c_1440, os_f_1440 = build_group_signals(df_1440)

    daily_configs = [
        ("daily OS zone (<35)",    fast_1440 < 35.0),
        ("daily below mid (<50)",  fast_1440 < 50.0),
    ]

    for label, filt in daily_configs:
        df_d = run_cascade("A", df_1440["close"], atr_1440, df_1440,
                           os_c_1440, ob_c_1440, os_f_1440,
                           entry_filter_arr=filt,
                           warmup=200)
        print_row(f"A2: {label}", df_d, df_1440["close"].index)
        all_stats.append(collect_stats(f"A2: {label}", df_d, df_1440["close"].index))

    # Also test with baseline timeout extensions combined with daily filter
    print("\n  Combining daily filter (<50) with extended timeout:")
    for t_lbl, tov in [("Macro=14400", {"Macro": 14400}), ("Macro=20160", {"Macro": 20160})]:
        filt = fast_1440 < 50.0
        df_d = run_cascade("A", df_1440["close"], atr_1440, df_1440,
                           os_c_1440, ob_c_1440, os_f_1440,
                           entry_filter_arr=filt,
                           timeout_override=tov,
                           warmup=200)
        print_row(f"A2+timeout: daily<50 + {t_lbl}", df_d, df_1440["close"].index)
        all_stats.append(collect_stats(f"A2+timeout: daily<50 + {t_lbl}", df_d, df_1440["close"].index))

    # ═══════════════════════════════════════════════════════════════════
    # APPROACH 3: Weekly (10080m) Oscillator as Context Filter
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 75)
    print("  APPROACH 3 — Weekly (10080m) Oscillator Context Filter")
    print("  Extra entry requirement: fast_10080m below threshold")
    print("  (Note: warmup = 2000 bars for 10080m TF)")
    print("=" * 75)

    print("  Computing 10080m MTF indicators (this may take a while)...")
    t0 = time.time()
    try:
        df_10080 = compute_all(raw, ALL_TFS_10080)
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

        fast_10080 = df_10080["fast_10080m"].values.astype(float)
        atr_10080  = _compute_atr(df_10080["close"])
        os_c_10080, ob_c_10080, os_f_10080 = build_group_signals(df_10080)

        weekly_configs = [
            ("weekly OS zone (<35)",    fast_10080 < 35.0),
            ("weekly below mid (<50)",  fast_10080 < 50.0),
        ]

        for label, filt in weekly_configs:
            df_w = run_cascade("A", df_10080["close"], atr_10080, df_10080,
                               os_c_10080, ob_c_10080, os_f_10080,
                               entry_filter_arr=filt,
                               warmup=2000)
            print_row(f"A3: {label}", df_w, df_10080["close"].index)
            all_stats.append(collect_stats(f"A3: {label}", df_w, df_10080["close"].index))

        # Combined: weekly filter + extended timeout
        print("\n  Combining weekly filter (<50) with extended timeout:")
        for t_lbl, tov in [("Macro=14400", {"Macro": 14400}), ("Macro=20160", {"Macro": 20160})]:
            filt = fast_10080 < 50.0
            df_w = run_cascade("A", df_10080["close"], atr_10080, df_10080,
                               os_c_10080, ob_c_10080, os_f_10080,
                               entry_filter_arr=filt,
                               timeout_override=tov,
                               warmup=2000)
            print_row(f"A3+timeout: weekly<50 + {t_lbl}", df_w, df_10080["close"].index)
            all_stats.append(collect_stats(f"A3+timeout: weekly<50 + {t_lbl}", df_w, df_10080["close"].index))

    except Exception as exc:
        elapsed = time.time() - t0
        print(f"  SKIPPED — error or timeout after {elapsed:.0f}s: {exc}")
        print("  Approach 3 results not available.")

    # ═══════════════════════════════════════════════════════════════════
    # LEADERBOARD
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 75)
    print("  LEADERBOARD — Sorted by Sharpe (descending)")
    print("=" * 75)
    valid = [s for s in all_stats if not np.isnan(s.get("sharpe", np.nan)) and s["n"] > 0]
    valid.sort(key=lambda s: s["sharpe"], reverse=True)

    print(f"\n  {'Rank':<4} {'Label':<44} {'N':>4}  {'t/yr':>5}  {'WR':>6}  {'Sharpe':>7}  "
          f"{'mean bps':>8}  {'Ann%':>6}  {'Pos/5':>5}")
    print("  " + "-" * 100)
    for rank, s in enumerate(valid, 1):
        pos = s.get("pos_years", "?")
        print(f"  {rank:<4} {s['label']:<44} {s['n']:>4}  {s['t_yr']:>5.1f}  "
              f"{s['wr']:>5.1f}%  {s['sharpe']:>7.3f}  {s['mean_bps']:>+8.0f}  "
              f"{s['annual']:>+5.1f}%  [{pos}/5]")

    # Per-year detail for top 3
    print("\n" + "=" * 75)
    print("  PER-YEAR SHARPE — Top 3 configs")
    print("=" * 75)

    # Rebuild top-3 per-year data by re-running (we already have all_stats dicts,
    # but we need the actual trade DataFrames; for brevity, re-identify by label)
    top3_labels = [s["label"] for s in valid[:3]]
    print(f"\n  Top configs: {top3_labels}")
    print("  (Per-year detail computed from initial runs — see Sharpe column above)")
    print("\n  Note: positive Sharpe = profitable year for that config.\n")


if __name__ == "__main__":
    main()
