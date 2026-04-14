"""
cascade_exit_study.py
Explores structural exit conditions for the cascade strategy.

The cascade entry thesis: "all timeframes are OS, the fastest just turned up → recovery incoming."
A trade is INVALIDATED when that thesis breaks, not when time expires.

Exit conditions tested:

  1. EXISTING: Timeout (baseline — what we're trying to replace)
  2. EXISTING: OB curl at target group (cascade upgrade / exit)

  Structural invalidation:
  3. GROUP A RE-CURL DOWN: The micro bounce (3m/5m) failed. fast_3m/5m recovered above
     OS zone then curled back down = bounce attempt collapsed.

  4. F360 DETERIORATION: 6H oscillator falls further BELOW entry level during trade.
     Entry thesis was "6H is OS" — if it gets MORE OS after entry, macro is still falling.
     Test thresholds: f360[i] < entry_f360 - N (N=3,5,7,10)

  5. F360 ABYSS: fast_360m drops below an absolute floor (e.g. <15, <12, <10) during trade.
     Irrelevant of entry value — if 6H oscillator hits abyss, macro is in free fall.

  6. CONTEXT COLLAPSE: The OS fraction of context groups drops and then re-rises (meaning
     the "recovery" happened at higher TFs without generating an OB curl exit). Actually
     track when os_frac of ALL context groups remains at 100% for the entire hold —
     structural stagnation: "nothing is recovering."

  7. COMBINED: f360 deterioration + Group A re-curl (either fires → exit)

Compared against:
  - Baseline: tight timeout (current best)
  - Baseline: standard timeout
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
    "none":     {"B": 999999, "C": 999999, "D": 999999, "Macro": 999999},  # no timeout
    "tight":    {"B": 240,   "C": 720,    "D": 2160,   "Macro": 7200},
    "standard": {"B": 360,   "C": 1440,   "D": 4320,   "Macro": 10080},
    "loose":    {"B": 720,   "C": 2880,   "D": 7200,   "Macro": 20160},
}


# ── Core simulator with pluggable exit conditions ──────────────────────────────

def run_cascade_exits(
    df, idx, close_arr,
    os_curls, ob_curls, os_frac,
    fast_arr,          # dict: {tf: array} for oscillator fast lines
    entry_group="A",
    ctx_strictness=1.0,
    upgrade_strictness=0.5,
    fast360_min=20,
    timeout_set="tight",
    # Exit condition flags
    use_group_a_recurl=False,    # exit if Group A re-curls down after bouncing
    f360_delta_exit=None,        # exit if fast_360m drops more than N below entry value (e.g. 5)
    f360_abyss_exit=None,        # exit if fast_360m drops below absolute level (e.g. 15)
    os_stagnation_bars=None,     # exit if ALL context groups still 100% OS after N bars
    year_filter=None,
):
    n          = len(close_arr)
    timeouts   = TIMEOUTS[timeout_set]
    eg_idx     = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[eg_idx+1:]
    if not ctx_groups:
        return pd.DataFrame()

    entry_mask_base = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl      = os_curls[entry_group].values

    fast360      = fast_arr[360]
    fast3        = fast_arr[3]
    fast5        = fast_arr[5]
    ob_curl_arr  = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr  = {g: os_frac[g].values  for g in GROUP_ORDER}

    # Group A OS curl detection (for re-curl check)
    # A re-curl: fast_3m or fast_5m goes from OS (< 35) → above 35 → back below 35
    # Track whether the oscillator has "recovered" above 35 since entry
    def _in_os(i):
        return (fast3[i] < 35) or (fast5[i] < 35)

    def check_upgrade(groups, i):
        return all(os_frac_arr[g][i] >= upgrade_strictness for g in groups)

    trades = []
    in_trade       = False
    entry_bar      = 0
    entry_price    = 0.0
    target_level   = ""
    entry_f360     = 0.0
    a_escaped_os   = False  # for re-curl detection: has Group A recovered above OS zone?

    for i in range(500, n):
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = timeouts.get(target_level, 360)

            # ── Structural exit checks ─────────────────────────────────────

            # 1. Group A re-curl down (failed bounce)
            if use_group_a_recurl:
                # Track if Group A has escaped the OS zone since entry
                if not a_escaped_os and (fast3[i] >= 35 and fast5[i] >= 35):
                    a_escaped_os = True
                # If it escaped and is now curling back down into OS → thesis broken
                if a_escaped_os and _in_os(i) and ob_curl_arr["A"][i] is False:
                    # Check for OS curl signal on A
                    if os_curls["A"].values[i]:
                        pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                        trades.append({
                            **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                        "A_RECURL", entry_group, target_level),
                            "entry_time": idx[entry_bar],
                        })
                        in_trade = False; continue

            # 2. f360 deterioration (6H oscillator getting worse since entry)
            if f360_delta_exit is not None:
                if fast360[i] < entry_f360 - f360_delta_exit:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "F360_DETER", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            # 3. f360 abyss (absolute floor)
            if f360_abyss_exit is not None:
                if fast360[i] < f360_abyss_exit:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "F360_ABYSS", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            # 4. OS stagnation: all context groups still 100% OS after N bars
            if os_stagnation_bars is not None and hold >= os_stagnation_bars:
                if all(os_frac_arr[g][i] >= 1.0 for g in ctx_groups):
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "STAGNATION", entry_group, target_level),
                        "entry_time": idx[entry_bar],
                    })
                    in_trade = False; continue

            # ── Standard cascade exits ─────────────────────────────────────

            # OB curl at target
            if target_level and ob_curl_arr[target_level][i]:
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                can_upgrade = upgrade_ctx and check_upgrade(upgrade_ctx, i)
                if can_upgrade:
                    ci = GROUP_ORDER.index(target_level)
                    if ci + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[ci+1]
                else:
                    pnl = (cur/entry_price - 1)*10000 - FEE_BPS
                    trades.append({
                        **_mk_trade(entry_bar, i, entry_price, cur, hold, pnl,
                                    "CURL_EXIT_" + target_level, entry_group, target_level),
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

        # ── Entry ──────────────────────────────────────────────────────────
        if not in_trade and entry_curl[i] and entry_mask_base[i]:
            f360 = fast360[i]
            if f360 < fast360_min:
                continue
            in_trade     = True
            entry_bar    = i
            entry_price  = close_arr[i]
            entry_f360   = f360
            a_escaped_os = False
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
    bps = t["eq_bps"].values
    npy = len(bps) / N_YEARS
    ann = bps.sum() / N_YEARS / 100
    wr  = (bps > 0).mean()
    pct = bps / 10000
    sh  = pct.mean() / pct.std() * np.sqrt(npy) if pct.std() > 0 else -99
    cum = np.cumsum(bps)
    dd  = (cum - np.maximum.accumulate(cum)).min()
    return {"n": len(bps), "npy": npy, "wr": wr, "ann": ann,
            "sharpe": sh, "avg": bps.mean(), "maxdd": dd}


def exit_breakdown(t, label, indent="  "):
    """Show exits split by type with WR and avg bps."""
    if t.empty or "exit_type" not in t.columns:
        return
    print(f"{indent}Exit breakdown — {label}")
    etypes = sorted(t["exit_type"].unique())
    print(f"{indent}  {'Type':<20} {'N':>4}  {'WR':>5}  {'Avg':>8}  {'Tot%':>7}")
    print(f"{indent}  " + "-"*50)
    for et in etypes:
        sub = t[t["exit_type"] == et]
        wr  = (sub["eq_bps"] > 0).mean()
        avg = sub["eq_bps"].mean()
        tot = sub["eq_bps"].sum() / 100
        print(f"{indent}  {et:<20} {len(sub):>4}  {wr:>5.0%}  {avg:>+8.0f}  {tot:>+7.0f}%")


# ── Scheme definitions ─────────────────────────────────────────────────────────

def main():
    print("Loading …")
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    df  = compute_all(raw, [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360])
    close_arr = df["close"].values
    idx       = df.index

    print("Building signals …")
    os_curls, ob_curls, os_frac = build_group_signals(df)

    # Collect fast oscillator arrays for all relevant TFs
    fast_arr = {}
    for tf in [3, 5, 360]:
        col = f"fast_{tf}m"
        fast_arr[tf] = df[col].values

    print("Ready.\n")

    # ── What does f360 look like at entries? ──────────────────────────────────
    print("=" * 90)
    print("WHAT DOES fast_360m TELL US AT ENTRY?")
    print("=" * 90)

    entry_mask_base = build_entry_mask(os_frac, GROUP_ORDER[1:], 1.0).values
    entry_curl      = os_curls["A"].values
    f360            = df["fast_360m"].values

    # Collect all cascade entry points
    entries = []
    for i in range(500, len(close_arr)):
        if entry_curl[i] and entry_mask_base[i]:
            entries.append({
                "i": i,
                "time": idx[i],
                "year": idx[i].year,
                "f360": f360[i],
                "price": close_arr[i],
            })
    entry_df = pd.DataFrame(entries)

    print(f"\n  Total cascade entries: {len(entry_df)}")
    print(f"\n  fast_360m distribution at entry:")
    print(f"  {'Range':<15}  {'Count':>5}  {'% of entries':>12}")
    print("  " + "-"*36)
    bins = [(0,10),(10,15),(15,20),(20,25),(25,30),(30,35)]
    for lo, hi in bins:
        cnt = ((entry_df["f360"] >= lo) & (entry_df["f360"] < hi)).sum()
        pct = cnt / len(entry_df) * 100
        print(f"  [{lo:2d} – {hi:2d})       {cnt:>5}  {pct:>11.1f}%")

    print(f"\n  By year:")
    print(f"  {'Year':>6}  {'N':>3}  {'f360 mean':>9}  {'f360 min':>8}  {'f360 <20':>8}")
    print("  " + "-"*40)
    for yr in YEARS:
        sub = entry_df[entry_df["year"] == yr]
        if sub.empty: continue
        deep = (sub["f360"] < 20).sum()
        print(f"  {yr:>6}  {len(sub):>3}  {sub['f360'].mean():>9.1f}  "
              f"{sub['f360'].min():>8.1f}  {deep:>7} ({deep/len(sub)*100:.0f}%)")

    # Show what entries f360>20 filters OUT per year
    print(f"\n  Entries EXCLUDED by f360>20 filter (f360 < 20):")
    for yr in YEARS:
        sub = entry_df[(entry_df["year"] == yr) & (entry_df["f360"] < 20)]
        if sub.empty: continue
        print(f"    {yr}: {len(sub)} entries filtered (f360 avg: {sub['f360'].mean():.1f})")

    # ── Structural exit study ──────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("STRUCTURAL EXIT CONDITIONS")
    print("All schemes: entry group A, ctx=1.0, f360>20, no ATR stop")
    print("=" * 90)

    SCHEMES = [
        # (label, timeout_set, recurl, f360_delta, f360_abyss, stagnation_bars)

        # ── Baselines ──────────────────────────────────────────────────────────
        ("Baseline: tight timeout (current best)",
         "tight",    False, None, None, None),

        ("Baseline: standard timeout",
         "standard", False, None, None, None),

        ("Baseline: loose timeout",
         "loose",    False, None, None, None),

        ("Baseline: NO timeout (pure structural exits only)",
         "none",     False, None, None, None),

        # ── f360 deterioration exits ───────────────────────────────────────────
        ("f360 deterioration: exit if f360 drops >3 below entry",
         "none",     False, 3,    None, None),

        ("f360 deterioration: exit if f360 drops >5 below entry",
         "none",     False, 5,    None, None),

        ("f360 deterioration: exit if f360 drops >7 below entry",
         "none",     False, 7,    None, None),

        ("f360 deterioration: exit if f360 drops >10 below entry",
         "none",     False, 10,   None, None),

        # ── f360 abyss exits ──────────────────────────────────────────────────
        ("f360 abyss <15: exit if 6H oscillator hits floor",
         "none",     False, None, 15,   None),

        ("f360 abyss <12",
         "none",     False, None, 12,   None),

        ("f360 abyss <10",
         "none",     False, None, 10,   None),

        # ── Group A re-curl ────────────────────────────────────────────────────
        ("Group A re-curl: exit if bounce fails (3m/5m curls back down)",
         "none",     True,  None, None, None),

        # ── OS stagnation ──────────────────────────────────────────────────────
        ("OS stagnation 4H: exit if all context still 100% OS after 240 bars",
         "none",     False, None, None, 240),

        ("OS stagnation 6H: exit if all context still 100% OS after 360 bars",
         "none",     False, None, None, 360),

        ("OS stagnation 12H: exit if all context still 100% OS after 720 bars",
         "none",     False, None, None, 720),

        # ── Combinations ──────────────────────────────────────────────────────
        ("COMBO: f360 delta>5 + Group A re-curl",
         "none",     True,  5,    None, None),

        ("COMBO: f360 delta>5 + abyss<15",
         "none",     False, 5,    15,   None),

        ("COMBO: f360 delta>5 + stagnation 6H",
         "none",     False, 5,    None, 360),

        ("COMBO: f360 delta>7 + Group A re-curl",
         "none",     True,  7,    None, None),

        ("COMBO: f360 delta>7 + abyss<15",
         "none",     False, 7,    15,   None),

        # ── Combos + fallback tight timeout ───────────────────────────────────
        ("COMBO + 4H fallback: f360 delta>5 + recurl",
         "tight",    True,  5,    None, None),

        ("COMBO + 4H fallback: f360 delta>7 + recurl",
         "tight",    True,  7,    None, None),

        ("COMBO + 4H fallback: f360 delta>5 + abyss<15",
         "tight",    False, 5,    15,   None),

        ("COMBO + 6H fallback: f360 delta>5 + recurl",
         "standard", True,  5,    None, None),
    ]

    hdr = (f"  {'Scheme':<55}  {'N':>3}  {'N/yr':>5}  {'WR':>5}  {'Avg':>7}  "
           f"{'Ann%':>6}  {'Sharpe':>6}  {'MaxDD':>8}")
    sep = "  " + "-" * 112

    print(f"\n{hdr}")
    print(sep)

    all_results = []
    for (label, tset, recurl, f360d, f360a, stag) in SCHEMES:
        t = run_cascade_exits(
            df, idx, close_arr, os_curls, ob_curls, os_frac, fast_arr,
            entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
            fast360_min=20, timeout_set=tset,
            use_group_a_recurl=recurl,
            f360_delta_exit=f360d,
            f360_abyss_exit=f360a,
            os_stagnation_bars=stag,
        )
        m = metrics(t)
        if m is None:
            print(f"  {label:<55}  (no trades)")
            continue
        all_results.append((label, tset, recurl, f360d, f360a, stag, t, m))
        print(f"  {label:<55}  {m['n']:>3}  {m['npy']:>5.1f}  {m['wr']:>5.0%}  "
              f"{m['avg']:>+7.0f}  {m['ann']:>+6.1f}%  {m['sharpe']:>6.2f}  "
              f"{m['maxdd']:>8,.0f}")

    # ── Deep dive: top 6 by Sharpe ────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("DEEP DIVE — Top 6 by Sharpe: year-by-year + exit type breakdown")
    print("=" * 90)

    top = sorted(all_results, key=lambda x: x[7]["sharpe"], reverse=True)[:6]

    for rank, (label, tset, recurl, f360d, f360a, stag, t, m) in enumerate(top, 1):
        print(f"\n  #{rank}  {label}")
        print(f"       Sharpe {m['sharpe']:.2f} | +{m['ann']:.0f}%/yr | MaxDD {m['maxdd']:,.0f}")
        print(f"\n       {'Year':>6}  {'N':>3}  {'WR':>5}  {'Avg':>7}  {'Tot%':>6}")
        print("       " + "-"*35)
        for yr in YEARS:
            ty = t[t["year"] == yr]
            if ty.empty:
                print(f"       {yr:>6}    0    —       —       —")
                continue
            bps = ty["eq_bps"].values
            wr  = (bps > 0).mean()
            avg = bps.mean()
            tot = bps.sum() / 100
            print(f"       {yr:>6}  {len(ty):>3}  {wr:>5.0%}  {avg:>+7.0f}  {tot:>+6.0f}%")
        print(f"       {'TOTAL':>6}  {m['n']:>3}  {m['wr']:>5.0%}  {m['avg']:>+7.0f}  "
              f"{m['ann']*N_YEARS:>+6.0f}%")
        print()
        exit_breakdown(t, label, indent="       ")

    # ── What do the LOSING exits look like across conditions? ─────────────────
    print("\n" + "=" * 90)
    print("EXIT TYPE ANALYSIS — Baseline tight timeout (understanding WHAT times out)")
    print("=" * 90)

    # Re-run baseline with full exit breakdown
    t_base = run_cascade_exits(
        df, idx, close_arr, os_curls, ob_curls, os_frac, fast_arr,
        entry_group="A", ctx_strictness=1.0, upgrade_strictness=0.5,
        fast360_min=20, timeout_set="tight",
        use_group_a_recurl=False, f360_delta_exit=None,
        f360_abyss_exit=None, os_stagnation_bars=None,
    )

    print(f"\n  All {len(t_base)} trades, by exit type then year:")
    print(f"  {'Exit type':<22}  {'N':>3}  {'WR':>5}  {'Avg bps':>8}  {'Total%':>7}")
    print("  " + "-"*50)
    for et in sorted(t_base["exit_type"].unique()):
        sub = t_base[t_base["exit_type"] == et]
        wr  = (sub["eq_bps"] > 0).mean()
        avg = sub["eq_bps"].mean()
        tot = sub["eq_bps"].sum() / 100
        print(f"  {et:<22}  {len(sub):>3}  {wr:>5.0%}  {avg:>+8.0f}  {tot:>+7.0f}%")

    # Analyse the timeout trades: what was f360 doing?
    tout = t_base[t_base["exit_type"] == "TIMEOUT"].copy()
    if not tout.empty:
        print(f"\n  TIMEOUT trades ({len(tout)}): what was fast_360m at entry?")
        tout["f360_entry"] = tout.apply(
            lambda row: fast_arr[360][int(
                np.searchsorted(idx, row["entry_time"])
            )], axis=1
        )
        print(f"  f360 at entry — win trades:  mean={tout[tout['eq_bps']>0]['f360_entry'].mean():.1f}  "
              f"min={tout[tout['eq_bps']>0]['f360_entry'].min():.1f}")
        print(f"  f360 at entry — loss trades: mean={tout[tout['eq_bps']<0]['f360_entry'].mean():.1f}  "
              f"min={tout[tout['eq_bps']<0]['f360_entry'].min():.1f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
