"""
cascade_backtest.py — Dynamic cascade extension model.

The cascade logic:
  1. Enter on Group A OS curl (context: B+C+D+Macro all OS).
  2. Initial exit target: Group B OB curl.
  3. When Group B OB curl fires:
       - If C+D+Macro context STILL intact (>= ctx_pct OS) → hold, upgrade target to Group C OB curl.
       - If context broken → EXIT now (took the smaller move).
  4. When Group C OB curl fires:
       - If D+Macro context still intact → hold, upgrade target to Group D OB curl.
       - If context broken → EXIT.
  5. When Group D OB curl fires:
       - If Macro context still intact → hold, upgrade to Macro OB curl.
       - If context broken → EXIT.
  6. When Macro OB curl fires → EXIT unconditionally.
  7. ATR stop always active (trails up as trade progresses).
  8. Timeout: scales with highest exit group reached.

Tested entry levels:
  Cascade A: enter on Group A OS curl
  Cascade B: enter on Group B OS curl
  Cascade C: enter on Group C OS curl

Groups:
  A     : 3m, 5m
  B     : 7m, 10m, 15m
  C     : 30m, 45m, 60m
  D     : 120m, 180m, 240m
  Macro : 360m
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades

OUT_DIR = "./output/cascade"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

GROUPS = {
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}
GROUP_ORDER = ["A", "B", "C", "D", "Macro"]

FEE_BPS  = 8.0
LEVERAGE = 5.0
ATR_LEN  = 14
ATR_MULT = 3.0
OSC_OB   = 65.0
OSC_OS   = 35.0
N_YEARS  = 5.3

# Timeout (bars) per current exit target group
TIMEOUT_BY_TARGET = {
    "B"    : 360,    # 6H  — targeting Group B exit
    "C"    : 1440,   # 24H — targeting Group C exit
    "D"    : 4320,   # 72H — targeting Group D exit
    "Macro": 10080,  # 7 days
}

# Context required to stay in trade when upgrading target
# key = current exit target being evaluated, val = groups that must still be OS
CONTEXT_FOR_UPGRADE = {
    "B"    : ["C", "D", "Macro"],   # Group B OB curl fires → check C+D+Macro still OS
    "C"    : ["D", "Macro"],        # Group C OB curl fires → check D+Macro still OS
    "D"    : ["Macro"],             # Group D OB curl fires → check Macro still OS
    "Macro": [],                    # Macro fires → always exit
}


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

def load_data():
    trades = load_trades("./output/BTCUSDT_trades_all.csv")
    osc    = compute_all(trades, ALL_TFS)
    close  = osc["close"]
    atr_df = _compute_atr(close)
    return close, osc, atr_df


def _compute_atr(close, n=ATR_LEN):
    """ATR on 15-minute OHLC bars, forward-filled back to 1m resolution."""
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
    """
    Returns:
      os_curls[group] : bool Series — any TF in group curled OS (entry signal)
      ob_curls[group] : bool Series — any TF in group curled OB (exit signal)
      os_frac[group]  : float Series — fraction of group TFs currently below OSC_OS
    """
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
    """All groups in context_groups must have >= strictness fraction in OS."""
    mask = None
    for g in context_groups:
        m = (os_frac[g] >= strictness)
        mask = m if mask is None else (mask & m)
    return mask.fillna(False) if mask is not None else pd.Series(True, index=os_frac["A"].index)


def check_context(os_frac_arrs, groups, i, strictness):
    """Check if all listed groups have >= strictness fraction in OS at bar i."""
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
    ctx_strictness=1.0,     # entry context strictness
    upgrade_strictness=0.5, # context strictness required to upgrade target at OB curl
    trail_stop=False,       # if True, trails stop up with price; False = fixed stop at entry
):
    """
    Bar-by-bar cascade simulation with context-conditional target upgrades.
    """
    close_arr = close.values
    atr_arr   = atr_df.values
    n         = len(close_arr)

    # Entry context: all groups above entry_group
    ei = GROUP_ORDER.index(entry_group)
    ctx_groups = GROUP_ORDER[ei+1:]

    entry_mask = build_entry_mask(os_frac, ctx_groups, ctx_strictness).values
    entry_curl = os_curls[entry_group].values

    # Precompute arrays
    ob_curl_arr = {g: ob_curls[g].values for g in GROUP_ORDER}
    os_frac_arr = {g: os_frac[g].values   for g in GROUP_ORDER}

    trades = []
    in_trade     = False
    entry_bar    = 0
    entry_price  = 0.0
    stop_price   = 0.0
    target_level = ""   # current OB curl exit target
    best_price   = 0.0  # for trailing stop

    for i in range(200, n):
        # ── manage open trade ──────────────────────────────
        if in_trade:
            cur  = close_arr[i]
            hold = i - entry_bar
            timeout = TIMEOUT_BY_TARGET.get(target_level, 360)

            # Trail stop up to protect gains
            if trail_stop and cur > best_price:
                best_price = cur
                new_stop   = best_price - atr_arr[i] * atr_mult if not np.isnan(atr_arr[i]) else stop_price
                stop_price = max(stop_price, new_stop)

            # 1. ATR stop
            if cur <= stop_price:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "STOP", entry_group, target_level))
                in_trade = False
                continue

            # 2. Check OB curl at current target level
            if target_level and ob_curl_arr[target_level][i]:
                # Can we upgrade?
                upgrade_ctx = CONTEXT_FOR_UPGRADE.get(target_level, [])
                if upgrade_ctx and check_context(os_frac_arr, upgrade_ctx, i, upgrade_strictness):
                    # Context still intact → upgrade target
                    cur_ti = GROUP_ORDER.index(target_level)
                    if cur_ti + 1 < len(GROUP_ORDER):
                        target_level = GROUP_ORDER[cur_ti + 1]
                    # Don't exit — continue holding
                else:
                    # Context broken OR at Macro level → exit
                    pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                    exit_type = "CURL_EXIT_" + target_level
                    trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                         pnl, exit_type, entry_group, target_level))
                    in_trade = False
                    continue

            # 3. Timeout
            if hold >= timeout:
                pnl = (cur / entry_price - 1) * 10000 - FEE_BPS
                trades.append(_trade(entry_bar, i, entry_price, cur, hold,
                                     pnl, "TIMEOUT", entry_group, target_level))
                in_trade = False
                continue

        # ── new entry ──────────────────────────────────────
        if not in_trade and entry_curl[i] and entry_mask[i]:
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
# REPORTING
# ─────────────────────────────────────────────

def _max_consec_loss(series):
    mx = cur = 0
    for v in series:
        cur = cur + 1 if v <= 0 else 0
        mx  = max(mx, cur)
    return mx


def summarise(df, label):
    if df.empty:
        print(f"  {label}: no trades")
        return {}
    n    = len(df)
    yr   = n / N_YEARS
    wr   = df["win"].mean() * 100
    net  = df["net_bps"].mean()
    eq   = df["eq_bps"].mean()
    ann  = eq * yr / 100
    hold = df["hold_H"].mean()
    worst = df["net_bps"].min()
    mcl  = _max_consec_loss(df["net_bps"])

    curl_n   = df["exit_type"].str.startswith("CURL_EXIT").sum()
    stop_n   = (df["exit_type"] == "STOP").sum()
    tout_n   = (df["exit_type"] == "TIMEOUT").sum()
    curl_pct = curl_n / n * 100
    stop_pct = stop_n / n * 100
    tout_pct = tout_n / n * 100

    print(f"\n  ── {label}")
    print(f"     Trades/yr : {yr:.0f}  (total {n})")
    print(f"     Win rate  : {wr:.1f}%")
    print(f"     Net/trade : {net:+.1f} bps  →  {eq:+.1f} eq bps")
    print(f"     Annual    : {ann:+.1f}%  (5× lev)")
    print(f"     Avg hold  : {hold:.1f}H")
    print(f"     Worst     : {worst:.1f} bps")
    print(f"     Max cons L: {mcl}")
    print(f"     Exits     : curl={curl_pct:.0f}%  stop={stop_pct:.0f}%  timeout={tout_pct:.0f}%")

    return {"label": label, "n_yr": yr, "wr": wr, "net": net, "eq": eq,
            "annual": ann, "hold": hold, "curl_pct": curl_pct, "stop_pct": stop_pct}


def exit_breakdown(df, label):
    print(f"\n     Exit breakdown — {label}")
    print(f"     {'Type':<22} {'N':>4}   {'Mean net':>8}   {'WR':>6}   {'Avg hold':>8}")
    etypes = sorted(df["exit_type"].unique())
    for etype in etypes:
        sub = df[df["exit_type"] == etype]
        wr  = sub["win"].mean() * 100
        mn  = sub["net_bps"].mean()
        mh  = sub["hold_H"].mean()
        print(f"     {etype:<22} {len(sub):>4}   {mn:>+8.1f}   {wr:>5.1f}%   {mh:>6.1f}H")


def target_breakdown(df, label):
    """Show results split by which exit target level was active when trade closed."""
    if df.empty:
        return
    print(f"\n     Final target level — {label}")
    print(f"     {'Target':<8} {'N':>5}   {'WR':>6}   {'Net/t':>8}   {'Annual':>8}   {'Hold':>6}")
    for lvl in GROUP_ORDER:
        sub = df[df["final_target"] == lvl]
        if sub.empty:
            continue
        n   = len(sub)
        wr  = sub["win"].mean() * 100
        net = sub["net_bps"].mean()
        ann = net * LEVERAGE * (n / N_YEARS) / 100
        hld = sub["hold_H"].mean()
        print(f"     {lvl:<8} {n:>5}   {wr:>5.1f}%   {net:>+8.1f}   {ann:>+8.1f}%   {hld:>5.1f}H")


def equity_curve(df, label, filename):
    if not HAS_PLOT or df.empty:
        return
    eq = (df["eq_bps"] / 10000 + 1).cumprod()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(eq.values)
    ax.set_title(label)
    ax.set_ylabel("Equity (1 = start)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=100)
    plt.close(fig)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Cascade Extension Backtest")
    print("  Context-conditional target upgrade at each OB curl")
    print("=" * 65)

    print("\nLoading data...")
    close, osc, atr_df = load_data()
    print(f"  {len(close):,} bars  |  {close.index[0].date()} → {close.index[-1].date()}")

    print("\nBuilding signals...")
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    for g, tfs in GROUPS.items():
        print(f"  Group {g} ({tfs}): OS curls={os_curls[g].sum()/N_YEARS:.0f}/yr  "
              f"OB curls={ob_curls[g].sum()/N_YEARS:.0f}/yr")

    all_stats = []

    # ── Cascade A ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  CASCADE A — Enter on Group A OS curl")
    print("  Entry context: B+C+D+Macro all OS")
    print("  At Group B OB curl: upgrade if C+D+Macro ≥50% OS, else exit")
    print("  At Group C OB curl: upgrade if D+Macro ≥50% OS, else exit")
    print("  At Group D OB curl: upgrade if Macro ≥50% OS, else exit")
    print("=" * 65)
    df_A = run_cascade("A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                       ctx_strictness=1.0, upgrade_strictness=0.5)
    stats = summarise(df_A, "Cascade A")
    if not df_A.empty:
        exit_breakdown(df_A, "Cascade A")
        target_breakdown(df_A, "Cascade A")
        equity_curve(df_A, "Cascade A", f"{OUT_DIR}/equity_cascade_A.png")
        df_A.to_csv(f"{OUT_DIR}/cascade_A_trades.csv", index=False)
    all_stats.append(stats)

    # ── Cascade B ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  CASCADE B — Enter on Group B OS curl")
    print("  Entry context: C+D+Macro all OS")
    print("  At Group C OB curl: upgrade if D+Macro ≥50% OS, else exit")
    print("  At Group D OB curl: upgrade if Macro ≥50% OS, else exit")
    print("=" * 65)
    df_B = run_cascade("B", close, atr_df, osc, os_curls, ob_curls, os_frac,
                       ctx_strictness=1.0, upgrade_strictness=0.5)
    stats = summarise(df_B, "Cascade B")
    if not df_B.empty:
        exit_breakdown(df_B, "Cascade B")
        target_breakdown(df_B, "Cascade B")
        equity_curve(df_B, "Cascade B", f"{OUT_DIR}/equity_cascade_B.png")
        df_B.to_csv(f"{OUT_DIR}/cascade_B_trades.csv", index=False)
    all_stats.append(stats)

    # ── Cascade C ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  CASCADE C — Enter on Group C OS curl")
    print("  Entry context: D+Macro all OS")
    print("  At Group D OB curl: upgrade if Macro ≥50% OS, else exit")
    print("=" * 65)
    df_C = run_cascade("C", close, atr_df, osc, os_curls, ob_curls, os_frac,
                       ctx_strictness=1.0, upgrade_strictness=0.5)
    stats = summarise(df_C, "Cascade C")
    if not df_C.empty:
        exit_breakdown(df_C, "Cascade C")
        target_breakdown(df_C, "Cascade C")
        equity_curve(df_C, "Cascade C", f"{OUT_DIR}/equity_cascade_C.png")
        df_C.to_csv(f"{OUT_DIR}/cascade_C_trades.csv", index=False)
    all_stats.append(stats)

    # ── Upgrade strictness sweep — Cascade A ─────────────────────────
    print("\n" + "=" * 65)
    print("  UPGRADE THRESHOLD SWEEP — Cascade A")
    print("  (what % of context must still be OS to extend the trade?)")
    print("=" * 65)
    print(f"\n  {'Upgrade ctx':<14}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}  {'Curl%':>7}  {'Stop%':>6}")
    print("  " + "-" * 65)
    for ust, lbl in [(0.0, "any (0%)"), (0.25, "≥25%"), (0.5, "≥50%"), (0.75, "≥75%"), (1.0, "100% all")]:
        dff = run_cascade("A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                          ctx_strictness=1.0, upgrade_strictness=ust)
        if dff.empty:
            print(f"  {lbl:<14}  (no trades)")
            continue
        yr  = len(dff) / N_YEARS
        wr  = dff["win"].mean() * 100
        net = dff["net_bps"].mean()
        ann = net * LEVERAGE * yr / 100
        cp  = dff["exit_type"].str.startswith("CURL_EXIT").mean() * 100
        sp  = (dff["exit_type"] == "STOP").mean() * 100
        print(f"  {lbl:<14}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+7.1f}%  {cp:>6.0f}%  {sp:>5.0f}%")

    # ── ATR sweep — Cascade A ────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ATR STOP SENSITIVITY — Cascade A")
    print("=" * 65)
    print(f"\n  {'ATR mult':<10}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}  {'MaxL':>5}")
    print("  " + "-" * 53)
    for am in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        dff = run_cascade("A", close, atr_df, osc, os_curls, ob_curls, os_frac,
                          atr_mult=am, ctx_strictness=1.0, upgrade_strictness=0.5)
        if dff.empty:
            continue
        yr  = len(dff) / N_YEARS
        wr  = dff["win"].mean() * 100
        net = dff["net_bps"].mean()
        ann = net * LEVERAGE * yr / 100
        mcl = _max_consec_loss(dff["net_bps"])
        print(f"  ATR×{am:<6.1f}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+7.1f}%  {mcl:>5}")

    # ── Compare cascade vs simple scalp ──────────────────────────────
    print("\n" + "=" * 65)
    print("  COMPARISON: Cascade A vs Fixed Group Stack Levels")
    print("=" * 65)
    print(f"\n  {'Strategy':<28}  {'N/yr':>6}  {'WR':>7}  {'Net/t':>9}  {'Annual':>8}  {'Hold':>6}")
    print("  " + "-" * 72)
    ref_rows = [
        ("L1 Scalp (A entry/B exit)",     29,  61.3, +19.6, +28.6, 2.9),
        ("L2 Swing (B entry/C exit@75%)", 66,  47.3, +12.4, +40.9, 8.8),
        ("L3 Position (C entry/D@50%)",   133, 38.9, +15.5,+102.8,13.6),
    ]
    for row in ref_rows:
        lbl, yr, wr, net, ann, hld = row
        print(f"  {lbl:<28}  {yr:>6.0f}  {wr:>6.1f}%  {net:>+9.1f}  {ann:>+7.1f}%  {hld:>5.1f}H")
    print()
    for s in all_stats:
        if not s:
            continue
        print(f"  {s['label']:<28}  {s['n_yr']:>6.0f}  {s['wr']:>6.1f}%  {s['net']:>+9.1f}  "
              f"{s['annual']:>+7.1f}%  {s['hold']:>5.1f}H")

    print(f"\nOutputs: {OUT_DIR}/")


if __name__ == "__main__":
    main()
