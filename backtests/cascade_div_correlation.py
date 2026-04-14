"""
cascade_div_correlation.py

Research question: Does bullish or bearish divergence in a HIGHER cascade group
predict better/worse entry outcomes in the GROUP DIRECTLY BELOW IT?

Pairs tested:
  Macro → D  : 360m divergence → Group D OS curls (120m/180m/240m)
  D → C      : Group D divergence → Group C OS curls (30m/45m/60m)
  C → B      : Group C divergence → Group B OS curls (7m/10m/15m)
  B → A      : Group B divergence → Group A OS curls (3m/5m)
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── Constants ────────────────────────────────────────────────────────────────
ALL_TFS   = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
YEARS     = [2021, 2022, 2023, 2024, 2025]

OSC_OS    = 35.0
OSC_OB    = 65.0

# Cascade groups
GROUPS = {
    "A":     [3, 5],
    "B":     [7, 10, 15],
    "C":     [30, 45, 60],
    "D":     [120, 180, 240],
    "Macro": [360],
}

# HTF → LTF pairs
PAIRS = [
    ("Macro", "D"),
    ("D",     "C"),
    ("C",     "B"),
    ("B",     "A"),
]

HORIZONS = [5, 15, 60, 240, 1440]

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading trades …")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")

print("Computing indicators …")
df = compute_all(raw, ALL_TFS)
close_arr = df["close"].values
n = len(close_arr)

# Add year column for sub-analysis
df["year"] = pd.to_datetime(df.index).year

print(f"Data shape: {df.shape}  |  bars: {n}  |  {df.index[0]} → {df.index[-1]}\n")


# ── Helper functions ─────────────────────────────────────────────────────────

def group_div(df_: pd.DataFrame, tfs: list, kind: str) -> np.ndarray:
    """Return boolean array: any TF in group has active divergence."""
    col_name = f"{kind}_div_{{tf}}m"
    arrs = []
    for tf in tfs:
        col = col_name.format(tf=tf)
        if col in df_.columns:
            arrs.append((df_[col].values > 0).astype(float))
    if not arrs:
        return np.zeros(len(df_))
    return np.any(np.stack(arrs, axis=1), axis=1).astype(float)


def group_avg_fast(df_: pd.DataFrame, tfs: list) -> np.ndarray:
    """Average fast oscillator across group TFs."""
    arrs = []
    for tf in tfs:
        col = f"fast_{tf}m"
        if col in df_.columns:
            arrs.append(df_[col].values)
    if not arrs:
        return np.full(len(df_), np.nan)
    return np.nanmean(np.stack(arrs, axis=1), axis=1)


def detect_os_curl(fast_arr: np.ndarray, slope_n: int = 2) -> np.ndarray:
    """Oversold curl-up entries. Returns boolean array."""
    n_ = len(fast_arr)
    slp = fast_arr - np.concatenate([np.full(slope_n, np.nan), fast_arr[:-slope_n]])
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    in_zone   = fast_arr < OSC_OS
    turning   = (slp > 0) & (slp_prev <= 0)
    curl_raw  = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    # Dedup consecutive
    result = np.zeros(n_, dtype=bool)
    for i in range(1, n_):
        if curl_raw[i] and not result[i - 1]:
            result[i] = True
    return result


def detect_ob_curl(fast_arr: np.ndarray, slope_n: int = 2) -> np.ndarray:
    """Overbought curl-down entries. Returns boolean array."""
    n_ = len(fast_arr)
    slp = fast_arr - np.concatenate([np.full(slope_n, np.nan), fast_arr[:-slope_n]])
    slp_prev = np.concatenate([[np.nan], slp[:-1]])
    in_zone   = fast_arr > OSC_OB
    turning   = (slp < 0) & (slp_prev >= 0)
    curl_raw  = in_zone & turning & ~np.isnan(slp) & ~np.isnan(slp_prev)
    result = np.zeros(n_, dtype=bool)
    for i in range(1, n_):
        if curl_raw[i] and not result[i - 1]:
            result[i] = True
    return result


def forward_return(close_arr_: np.ndarray, entry_idx: int, horizon: int) -> float:
    """Raw bps return from entry to entry+horizon."""
    if entry_idx + horizon >= len(close_arr_):
        return np.nan
    return (close_arr_[entry_idx + horizon] / close_arr_[entry_idx] - 1) * 10_000


def t_test(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return t, p


def summarise(returns):
    """Return (mean_bps, win_rate) for an array of returns."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return np.nan, np.nan
    return np.mean(r), np.mean(r > 0)


# ── Pre-compute group divergence arrays ─────────────────────────────────────
print("Pre-computing divergence arrays …")
div_arrs = {}  # (group, kind) -> np.ndarray of 0/1
for gname, tfs in GROUPS.items():
    for kind in ("bull", "bear"):
        div_arrs[(gname, kind)] = group_div(df, tfs, kind)

# Pre-compute group avg-fast arrays for entry detection
print("Pre-computing group avg-fast arrays …")
avg_fast = {}  # group -> np.ndarray
for gname, tfs in GROUPS.items():
    avg_fast[gname] = group_avg_fast(df, tfs)

# Per-TF fast arrays for individual curl detection
fast_by_tf = {}
for tf in ALL_TFS:
    col = f"fast_{tf}m"
    if col in df.columns:
        fast_by_tf[tf] = df[col].values


def group_os_curls(gname: str) -> np.ndarray:
    """Boolean array of OS-curl entries for a group (union across TFs)."""
    tfs = GROUPS[gname]
    # Use per-TF curls, union them (any TF in group has a curl)
    union = np.zeros(n, dtype=bool)
    for tf in tfs:
        if tf in fast_by_tf:
            curl = detect_os_curl(fast_by_tf[tf])
            union |= curl
    return union


def group_ob_curls(gname: str) -> np.ndarray:
    """Boolean array of OB-curl entries for a group."""
    tfs = GROUPS[gname]
    union = np.zeros(n, dtype=bool)
    for tf in tfs:
        if tf in fast_by_tf:
            curl = detect_ob_curl(fast_by_tf[tf])
            union |= curl
    return union


# Also pre-compute avg-fast curls (alternative: use avg fast for the group)
def group_os_curls_avg(gname: str) -> np.ndarray:
    """OS-curl on the group average fast."""
    return detect_os_curl(avg_fast[gname])


# ── Main study ───────────────────────────────────────────────────────────────
print("\n" + "═" * 90)
print("CASCADE DIVERGENCE CORRELATION STUDY")
print("Does HTF group divergence predict better LTF group entry outcomes?")
print("═" * 90)

summary_rows = []  # For final summary table

years_arr = df["year"].values

for htf_group, ltf_group in PAIRS:
    for div_kind in ("bull", "bear"):
        direction = "long" if div_kind == "bull" else "short"
        curl_fn   = group_os_curls if div_kind == "bull" else group_ob_curls

        htf_div   = div_arrs[(htf_group, div_kind)]          # 1 where HTF has div active
        ltf_curls = curl_fn(ltf_group)                       # True where LTF has entry
        entry_idx = np.where(ltf_curls)[0]

        total_entries = len(entry_idx)
        with_div    = int(np.sum(htf_div[entry_idx]))
        without_div = total_entries - with_div

        label = f"{htf_group}→{ltf_group}  [{div_kind} div]"
        print(f"\n{'=' * 90}")
        print(f"  {label}")
        print(f"  HTF divergence: {htf_group} ({', '.join(str(t)+'m' for t in GROUPS[htf_group])})")
        print(f"  LTF entries:    {ltf_group} ({', '.join(str(t)+'m' for t in GROUPS[ltf_group])}) "
              f"{'OS' if div_kind=='bull' else 'OB'} curls")
        print(f"  Total LTF entries: {total_entries:,}  ({total_entries/N_YEARS:.1f}/yr)")
        print(f"  With HTF {div_kind}_div: {with_div} ({with_div/max(total_entries,1)*100:.1f}%)  "
              f"Without: {without_div} ({without_div/max(total_entries,1)*100:.1f}%)")
        print()

        if with_div < 3 or without_div < 3:
            print("  *** Insufficient samples for comparison ***")
            continue

        # Split entry indices
        mask_yes = htf_div[entry_idx].astype(bool)
        idx_yes  = entry_idx[mask_yes]
        idx_no   = entry_idx[~mask_yes]

        # Header
        sign = "+" if div_kind == "bull" else "-"
        hdr = (f"  {'Horizon':8s} │ {'div=YES':>20s}  │ {'div=NO':>20s}  │ "
               f"{'Δ(YES-NO)':>12s} │ {'t-stat':>7s} │ {'p-val':>7s}")
        sep = "  " + "─" * 8 + "┼" + "─" * 22 + "┼" + "─" * 22 + "┼" + "─" * 14 + "┼" + "─" * 9 + "┼" + "─" * 9
        print(hdr)
        print(sep)

        best_delta_240 = None
        best_tstat_240 = None

        for horizon in HORIZONS:
            rets_yes = [forward_return(close_arr, i, horizon) for i in idx_yes]
            rets_no  = [forward_return(close_arr, i, horizon) for i in idx_no]

            mean_yes, wr_yes = summarise(rets_yes)
            mean_no,  wr_no  = summarise(rets_no)
            delta = mean_yes - mean_no
            t, p  = t_test(rets_yes, rets_no)

            t_str = f"{t:+.2f}" if not np.isnan(t) else "  n/a"
            p_str = f"{p:.3f}"  if not np.isnan(p) else "  n/a"

            if not np.isnan(mean_yes) and not np.isnan(mean_no):
                yes_str = f"mean={mean_yes:+.0f}bps WR={wr_yes:.0%}"
                no_str  = f"mean={mean_no:+.0f}bps WR={wr_no:.0%}"
                d_str   = f"{delta:+.0f}bps"
            else:
                yes_str = no_str = d_str = "n/a"

            print(f"  {str(horizon)+' bars':8s} │ {yes_str:>20s}  │ {no_str:>20s}  │ "
                  f"{d_str:>12s} │ {t_str:>7s} │ {p_str:>7s}")

            if horizon == 240:
                best_delta_240 = delta if not np.isnan(delta) else None
                best_tstat_240 = t     if not np.isnan(t)     else None

        # Track for summary
        summary_rows.append({
            "pair":      label,
            "htf":       htf_group,
            "ltf":       ltf_group,
            "div_kind":  div_kind,
            "n_total":   total_entries,
            "n_yes":     with_div,
            "n_no":      without_div,
            "delta_240": best_delta_240,
            "tstat_240": best_tstat_240,
        })

        # Per-TF within the LTF group breakdown
        print(f"\n  Per-TF breakdown within {ltf_group} group (240-bar horizon):")
        for tf in GROUPS[ltf_group]:
            if tf not in fast_by_tf:
                continue
            tf_curl = (detect_os_curl(fast_by_tf[tf]) if div_kind == "bull"
                       else detect_ob_curl(fast_by_tf[tf]))
            tf_idx = np.where(tf_curl)[0]
            if len(tf_idx) == 0:
                continue
            tf_yes = tf_idx[htf_div[tf_idx].astype(bool)]
            tf_no  = tf_idx[~htf_div[tf_idx].astype(bool)]
            ry = [forward_return(close_arr, i, 240) for i in tf_yes]
            rn = [forward_return(close_arr, i, 240) for i in tf_no]
            my, wy = summarise(ry)
            mn, wn = summarise(rn)
            d = my - mn
            tt, _ = t_test(ry, rn)
            print(f"    {tf:4d}m | YES({len(tf_yes):4d}) mean={my:+.0f}bps WR={wy:.0%}  |  "
                  f"NO({len(tf_no):4d}) mean={mn:+.0f}bps WR={wn:.0%}  |  Δ={d:+.0f}bps  t={tt:+.2f}")


# ── Find most interesting pair for year breakdown ────────────────────────────
# Most interesting = largest absolute Δ at 240-bar horizon AND |t-stat| > 1.5

interesting = [r for r in summary_rows
               if r["delta_240"] is not None
               and r["tstat_240"] is not None
               and abs(r["tstat_240"]) > 1.5]

if interesting:
    best = max(interesting, key=lambda r: abs(r["delta_240"]))
else:
    # Fall back to largest Δ regardless of t-stat
    valid = [r for r in summary_rows if r["delta_240"] is not None]
    best  = max(valid, key=lambda r: abs(r["delta_240"])) if valid else None

if best is not None:
    print("\n" + "═" * 90)
    print(f"YEAR-BY-YEAR BREAKDOWN — Most interesting pair: {best['pair']}")
    print("═" * 90)

    htf_group = best["htf"]
    ltf_group = best["ltf"]
    div_kind  = best["div_kind"]
    htf_div   = div_arrs[(htf_group, div_kind)]
    curl_fn   = group_os_curls if div_kind == "bull" else group_ob_curls
    ltf_curls = curl_fn(ltf_group)
    entry_idx = np.where(ltf_curls)[0]

    print(f"\n  {'Year':6s} │ {'n_yes':>6s} {'n_no':>6s} │ "
          f"{'YES mean':>10s} {'YES WR':>7s} │ {'NO mean':>10s} {'NO WR':>7s} │ "
          f"{'Δ':>8s} │ {'t':>6s}")
    print("  " + "─" * 90)

    for yr in YEARS:
        yr_mask = (years_arr[entry_idx] == yr)
        yr_idx  = entry_idx[yr_mask]
        if len(yr_idx) == 0:
            print(f"  {yr}   │   no entries")
            continue
        mask_yes = htf_div[yr_idx].astype(bool)
        yi  = yr_idx[mask_yes]
        ni  = yr_idx[~mask_yes]
        ry  = [forward_return(close_arr, i, 240) for i in yi]
        rn  = [forward_return(close_arr, i, 240) for i in ni]
        my, wy = summarise(ry)
        mn, wn = summarise(rn)
        d   = my - mn
        t, _ = t_test(ry, rn)
        print(f"  {yr}   │ {len(yi):6d} {len(ni):6d} │ "
              f"{my:+10.0f} {wy:7.0%} │ {mn:+10.0f} {wn:7.0%} │ "
              f"{d:+8.0f} │ {t:+6.2f}")

    # Bear div check for opposite direction
    print(f"\n  Bear divergence check (same pair, opposite signal):")
    opp_kind   = "bear" if div_kind == "bull" else "bull"
    htf_div_opp = div_arrs[(htf_group, opp_kind)]
    print(f"  HTF {opp_kind} div active at entry bars:")
    for horizon in [240, 1440]:
        mask_opp = htf_div_opp[entry_idx].astype(bool)
        ro = [forward_return(close_arr, i, horizon) for i in entry_idx[mask_opp]]
        rn = [forward_return(close_arr, i, horizon) for i in entry_idx[~mask_opp]]
        mo, wo = summarise(ro)
        mn, wn = summarise(rn)
        d = mo - mn
        t, p = t_test(ro, rn)
        print(f"    {horizon:5d} bars | {opp_kind}_div=YES({len(ro):4d}): mean={mo:+.0f}bps WR={wo:.0%}  |  "
              f"NO({len(rn):4d}): mean={mn:+.0f}bps WR={wn:.0%}  |  Δ={d:+.0f}bps  t={t:+.2f}  p={p:.3f}")


# ── Final summary table ──────────────────────────────────────────────────────
print("\n" + "═" * 90)
print("SUMMARY TABLE — All pairs (240-bar horizon Δ and t-stat)")
print("═" * 90)
print(f"  {'Pair':40s} │ {'n_yes':>6s} │ {'n_no':>6s} │ {'Δ 240-bar':>10s} │ {'t-stat':>7s} │ Notable")
print("  " + "─" * 88)

for r in summary_rows:
    d    = r["delta_240"]
    t    = r["tstat_240"]
    d_s  = f"{d:+.0f}bps" if d is not None else "  n/a"
    t_s  = f"{t:+.2f}"    if t is not None else "  n/a"
    flag = ""
    if d is not None and t is not None and abs(d) > 20 and abs(t) > 1.5:
        flag = "*** NOTABLE ***"
    print(f"  {r['pair']:40s} │ {r['n_yes']:>6d} │ {r['n_no']:>6d} │ {d_s:>10s} │ {t_s:>7s} │ {flag}")

notable = [r for r in summary_rows
           if r["delta_240"] is not None
           and r["tstat_240"] is not None
           and abs(r["delta_240"]) > 20
           and abs(r["tstat_240"]) > 1.5]

print("\n" + "═" * 90)
if notable:
    print("NOTABLE FINDINGS (|Δ| > 20bps at 240-bar horizon AND |t-stat| > 1.5):")
    for r in notable:
        direction = "bullish" if r["delta_240"] > 0 else "bearish"
        print(f"  • {r['pair']:40s}  Δ={r['delta_240']:+.0f}bps  t={r['tstat_240']:+.2f}  "
              f"→ HTF {r['div_kind']} div → {direction} LTF entry edge")
else:
    print("No pairs met NOTABLE threshold (|Δ| > 20bps AND |t-stat| > 1.5 at 240-bar horizon).")
print("═" * 90)
print("\nDone.")
