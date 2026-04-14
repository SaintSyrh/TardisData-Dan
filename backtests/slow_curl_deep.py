"""
slow_curl_deep.py — Deep analysis of Slow OS Bottom Curl as entry signal
BTC/USDT 2021-2026 (5.3-year Tardis 1m data)

Signal definition:
  slow_{tf}m < 35  AND  slow_{tf}m just turned from falling to rising
  = slow < OS_LEVEL AND (slow[i] > slow[i-1]) AND (slow[i-1] <= slow[i-2])

  This slope-based approach matches how curl_backtest.py detects turns,
  avoiding the forward-fill / direction-series edge cases in turn_slow_{tf}m.

  De-duplicated: once in a curl, suppress further fires until slow exits OS zone.

Sections:
  1. Per-TF bar-by-bar backtest with 3 exit types
  2. Forward return profile (raw price, no stop)
  3. Slow curl lead time before fast crosses high_{tf}m
  4. OS depth at curl (quartile buckets)
  5. Multi-TF simultaneous slow curl confluence
  6. Year-by-year breakdown of best config
  7. Comparison to main OS+cross_120m signal
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("/Users/francisbrankin/Desktop/TardisData")))
from fast_mtf import compute_all
from correlate import load_trades

# ── Constants ─────────────────────────────────────────────────────────────────
FEE_BPS   = 8.0
LEVERAGE  = 5.0
N_YEARS   = 5.3
OS_LEVEL  = 35.0
OB_LEVEL  = 65.0
BARS_7D   = 10080
BARS_4H   = 240
BARS_3D   = 4320

ALL_TFS      = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
BACKTEST_TFS = [5, 7, 15, 30, 60, 120, 240, 360]
FORWARD_HORIZONS  = [30, 60, 240, 480, 1440, 4320]
HORIZON_LABELS    = ["30m", "1H", "4H", "8H", "24H", "72H"]
MTF_CURLS_TFS     = [5, 7, 15, 30, 60, 120, 240, 360]

OUT_DIR = "/Users/francisbrankin/Desktop/TardisData/output/slow_curl_deep"
os.makedirs(OUT_DIR, exist_ok=True)

FEE_FRAC = FEE_BPS / 10_000.0

# ── Helpers ───────────────────────────────────────────────────────────────────

def sep(title="", width=72):
    if title:
        pad = (width - len(title) - 2) // 2
        print("\n" + "─"*pad + f" {title} " + "─"*pad)
    else:
        print("\n" + "─"*width)

def annual_pct(total_return, n_years):
    if total_return <= -1:
        return -1.0
    return (1 + total_return) ** (1 / n_years) - 1

# ── Load data ─────────────────────────────────────────────────────────────────

os.chdir("/Users/francisbrankin/Desktop/TardisData")

print("Loading trade data …")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
print("Computing oscillators for all TFs (may take 2-3 minutes) …")
osc = compute_all(raw, ALL_TFS)
close_arr = osc["close"].to_numpy(dtype=float)
n = len(close_arr)
dates = osc.index
print(f"  Total bars: {n:,}  |  {dates.min().date()} → {dates.max().date()}")

# ── Slow curl detection (slope-based) ─────────────────────────────────────────

def compute_slow_curl_signal(slow_arr, os_level=OS_LEVEL):
    """
    Returns boolean array: True on bars where slow curl fires.
    Conditions:
      1. slow[i] < os_level                          — in OS zone
      2. slow[i] > slow[i-1]                         — now rising
      3. slow[i-1] <= slow[i-2]                      — was flat or falling (bottom turn)
    De-duplicated: suppress consecutive curl bars (only first bar of each turn).
    """
    sig = np.zeros(n, dtype=bool)
    in_curl = False
    for i in range(2, n):
        s = slow_arr[i]
        if np.isnan(s) or np.isnan(slow_arr[i-1]) or np.isnan(slow_arr[i-2]):
            continue
        if s >= os_level:
            in_curl = False
            continue
        if s > slow_arr[i-1] and slow_arr[i-1] <= slow_arr[i-2]:
            if not in_curl:
                sig[i] = True
                in_curl = True
        elif s <= slow_arr[i-1]:
            in_curl = False
    return sig


def compute_fast_curl_signal(fast_arr, os_level=OS_LEVEL):
    """Same but for fast oscillator."""
    sig = np.zeros(n, dtype=bool)
    in_curl = False
    for i in range(2, n):
        s = fast_arr[i]
        if np.isnan(s) or np.isnan(fast_arr[i-1]) or np.isnan(fast_arr[i-2]):
            continue
        if s >= os_level:
            in_curl = False
            continue
        if s > fast_arr[i-1] and fast_arr[i-1] <= fast_arr[i-2]:
            if not in_curl:
                sig[i] = True
                in_curl = True
        elif s <= fast_arr[i-1]:
            in_curl = False
    return sig


def get_arrs(tf):
    label = f"{tf}m"
    return {
        "fast" : osc[f"fast_{label}"].to_numpy(dtype=float),
        "slow" : osc[f"slow_{label}"].to_numpy(dtype=float),
        "high" : osc[f"high_{label}"].to_numpy(dtype=float),
    }


# Pre-compute slow curl signals for all TFs
print("Computing slow curl signals for all TFs …")
slow_curl_signals = {}
fast_curl_signals = {}
for tf in BACKTEST_TFS:
    a = get_arrs(tf)
    slow_curl_signals[tf] = compute_slow_curl_signal(a["slow"])
    fast_curl_signals[tf] = compute_fast_curl_signal(a["fast"])
    n_sc = slow_curl_signals[tf].sum()
    n_fc = fast_curl_signals[tf].sum()
    print(f"  {tf:>4}m: slow_curl={n_sc:5d}  fast_curl={n_fc:5d}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Per-TF bar-by-bar backtest, three exit types
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 1 — Per-TF Slow Curl Backtest (3 exit types)")

def run_backtest(tf, exit_type="A"):
    """
    Entry : slow curl fires (slow < OS AND bottom turn, de-duped)
    Exit A: slow crosses ABOVE OS_LEVEL (35)
    Exit B: fast drops below slow (bearish fast/slow cross)
    Exit C: 7-day timeout
    """
    a = get_arrs(tf)
    slow  = a["slow"]
    fast  = a["fast"]
    sig   = slow_curl_signals[tf]

    trades = []
    in_trade    = False
    entry_bar   = -1
    entry_price = 0.0

    for i in range(2, n):
        if np.isnan(slow[i]) or np.isnan(fast[i]):
            continue

        if not in_trade:
            if sig[i]:
                entry_price = close_arr[i]
                entry_bar   = i
                in_trade    = True
        else:
            hold_bars = i - entry_bar
            exit_now  = False

            if exit_type == "A":
                if slow[i] >= OS_LEVEL and slow[i-1] < OS_LEVEL:
                    exit_now = True
                elif hold_bars >= BARS_7D:
                    exit_now = True

            elif exit_type == "B":
                if fast[i] < slow[i] and fast[i-1] >= slow[i-1]:
                    exit_now = True
                elif hold_bars >= BARS_7D:
                    exit_now = True

            elif exit_type == "C":
                if hold_bars >= BARS_7D:
                    exit_now = True

            if exit_now:
                exit_price = close_arr[i]
                raw_ret    = (exit_price - entry_price) / entry_price
                net_ret    = raw_ret * LEVERAGE - FEE_FRAC * LEVERAGE
                trades.append({
                    "entry_bar"    : entry_bar,
                    "exit_bar"     : i,
                    "hold_bars"    : hold_bars,
                    "entry_price"  : entry_price,
                    "exit_price"   : exit_price,
                    "raw_ret"      : raw_ret,
                    "net_ret"      : net_ret,
                    "win"          : net_ret > 0,
                    "year"         : dates[entry_bar].year,
                    "slow_at_entry": slow[entry_bar],
                })
                in_trade = False

    return trades


def summarise(trades, label):
    if not trades:
        return {"label": label, "n": 0, "wr": 0.0, "avg_bps": 0.0,
                "annual_pct": 0.0, "trades_yr": 0.0, "avg_hold_h": 0.0, "total_ret": 0.0}
    df = pd.DataFrame(trades)
    wr      = df["win"].mean()
    avg_net = df["net_ret"].mean()
    total   = (1 + df["net_ret"]).prod() - 1
    ann     = annual_pct(total, N_YEARS)
    tpy     = len(df) / N_YEARS
    avg_bps = avg_net * 10_000
    avg_h   = df["hold_bars"].mean() / 60
    return {
        "label"     : label,
        "n"         : len(df),
        "trades_yr" : tpy,
        "wr"        : wr,
        "avg_bps"   : avg_bps,
        "total_ret" : total,
        "annual_pct": ann,
        "avg_hold_h": avg_h,
    }


results_s1 = {}
print("\nRunning per-TF backtests …")
for tf in BACKTEST_TFS:
    row = {}
    for et in ["A", "B", "C"]:
        trades = run_backtest(tf, et)
        row[et] = summarise(trades, f"{tf}m-{et}")
    results_s1[tf] = row
    print(f"  {tf}m done")

print(f"\n{'TF':>6} | {'Exit':>6} | {'#Tr':>5} | {'Tr/Yr':>6} | {'WR%':>7} | {'AvgBps':>8} | {'Ann%':>8} | {'AvgHold':>8}")
print("-"*72)
for tf in BACKTEST_TFS:
    for et in ["A", "B", "C"]:
        r = results_s1[tf][et]
        print(f"{tf:>5}m | {'Exit '+et:>6} | {r['n']:>5} | {r['trades_yr']:>6.1f} | "
              f"{r['wr']*100:>6.1f}% | {r['avg_bps']:>+8.1f} | {r['annual_pct']*100:>+7.1f}% | "
              f"{r['avg_hold_h']:>7.1f}h")

print("\n--- Best exit per TF (by avg bps) ---")
for tf in BACKTEST_TFS:
    best_et = max(["A", "B", "C"], key=lambda e: results_s1[tf][e]["avg_bps"])
    r = results_s1[tf][best_et]
    print(f"  {tf:>4}m → Exit {best_et}: WR={r['wr']*100:.1f}%  avg={r['avg_bps']:+.1f}bps  "
          f"ann={r['annual_pct']*100:+.1f}%  {r['n']} trades")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Forward return profile
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 2 — Forward Return Profile (raw price, no stop)")

def forward_returns_for_bars(bar_list):
    """Given list of bar indices, compute forward returns at each horizon."""
    bar_list = [i for i in bar_list if i < n - max(FORWARD_HORIZONS)]
    if not bar_list:
        return {}
    results = {}
    for h, label in zip(FORWARD_HORIZONS, HORIZON_LABELS):
        rets = np.array([(close_arr[min(i+h, n-1)] - close_arr[i]) / close_arr[i]
                         for i in bar_list])
        results[label] = {"mean_ret": rets.mean(), "wr": (rets > 0).mean(), "n": len(rets)}
    return results


print(f"\n{'TF':>6} | {'Signal':>10} | {'#Fires':>7} | " +
      " | ".join(f"{h:>8}" for h in HORIZON_LABELS) + " (mean ret%)")
print("-"*110)

fwd_results = {}
for tf in BACKTEST_TFS:
    sc_bars = list(np.where(slow_curl_signals[tf])[0])
    fc_bars = list(np.where(fast_curl_signals[tf])[0])
    fwd_results[tf] = {"slow": forward_returns_for_bars(sc_bars),
                       "fast": forward_returns_for_bars(fc_bars)}
    for sig_name, bars in [("SlowCurl", sc_bars), ("FastCurl", fc_bars)]:
        fwd = fwd_results[tf]["slow" if sig_name == "SlowCurl" else "fast"]
        if not fwd:
            continue
        vals = " | ".join(f"{fwd[h]['mean_ret']*100:>+7.2f}%" for h in HORIZON_LABELS)
        print(f"{tf:>5}m | {sig_name:>10} | {len(bars):>7} | {vals}")

print(f"\n{'TF':>6} | {'Signal':>10} | {'#Fires':>7} | " +
      " | ".join(f"{h:>8}" for h in HORIZON_LABELS) + " (WR%)")
print("-"*110)
for tf in BACKTEST_TFS:
    sc_bars = list(np.where(slow_curl_signals[tf])[0])
    fc_bars = list(np.where(fast_curl_signals[tf])[0])
    for sig_name, bars in [("SlowCurl", sc_bars), ("FastCurl", fc_bars)]:
        fwd = fwd_results[tf]["slow" if sig_name == "SlowCurl" else "fast"]
        if not fwd:
            continue
        vals = " | ".join(f"{fwd[h]['wr']*100:>7.1f}%" for h in HORIZON_LABELS)
        print(f"{tf:>5}m | {sig_name:>10} | {len(bars):>7} | {vals}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Slow curl lead time before fast crosses high_{tf}m
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 3 — Slow Curl Lead Time before Fast Crosses High_{tf}m")

LEAD_LOOKFORWARD = BARS_4H * 6   # up to 24H

def compute_lead_time(tf):
    a       = get_arrs(tf)
    fast    = a["fast"]
    high_ln = a["high"]
    sc_sig  = slow_curl_signals[tf]

    # Pre-compute cross bars: fast crosses above high
    cross_set = set()
    for i in range(1, n):
        if fast[i] > high_ln[i] and fast[i-1] <= high_ln[i-1]:
            cross_set.add(i)

    lags, never_fire, within_4h = [], 0, 0
    curl_bars = list(np.where(sc_sig)[0])

    for ci in curl_bars:
        horizon = min(ci + LEAD_LOOKFORWARD, n - 1)
        found = False
        for j in range(ci + 1, horizon):
            if j in cross_set:
                lag = j - ci
                lags.append(lag)
                if lag <= BARS_4H:
                    within_4h += 1
                found = True
                break
        if not found:
            never_fire += 1

    total = len(curl_bars)
    if not lags:
        return None
    la = np.array(lags)
    return {
        "tf"            : tf,
        "total_curls"   : total,
        "found_cross"   : len(lags),
        "never_fire"    : never_fire,
        "pct_never"     : never_fire / total * 100,
        "pct_within_4h" : within_4h / total * 100,
        "med_lag_h"     : np.median(la) / 60,
        "mean_lag_h"    : np.mean(la) / 60,
        "p25_lag_h"     : np.percentile(la, 25) / 60,
        "p75_lag_h"     : np.percentile(la, 75) / 60,
    }

print(f"\n{'TF':>6} | {'#Curls':>7} | {'NeverFire%':>11} | {'Within4H%':>10} | "
      f"{'Med Lag':>8} | {'Mean Lag':>9} | {'P25→P75':>14}")
print("-"*80)

lead_results = {}
for tf in BACKTEST_TFS:
    r = compute_lead_time(tf)
    if r is None:
        print(f"{tf:>5}m | no curl data")
        continue
    lead_results[tf] = r
    print(f"{tf:>5}m | {r['total_curls']:>7} | {r['pct_never']:>10.1f}% | "
          f"{r['pct_within_4h']:>9.1f}% | {r['med_lag_h']:>6.1f}h | {r['mean_lag_h']:>7.1f}h | "
          f"{r['p25_lag_h']:.1f}h → {r['p75_lag_h']:.1f}h")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — OS depth at curl
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 4 — OS Depth at Curl (Quartile Buckets)")

OS_BUCKETS = [(0, 10), (10, 20), (20, 28), (28, 35)]
OS_LABELS  = ["0-10 (extreme)", "10-20 (deep)", "20-28 (mid-OS)", "28-35 (shallow)"]

print(f"\n{'TF':>6} | {'OS Bucket':>20} | {'#Sig':>6} | {'1H mean%':>9} | "
      f"{'4H mean%':>9} | {'24H mean%':>10} | {'24H WR%':>8}")
print("-"*82)

for tf in BACKTEST_TFS:
    a    = get_arrs(tf)
    slow = a["slow"]
    sig  = slow_curl_signals[tf]

    bucket_data = {lbl: {"r1h": [], "r4h": [], "r24h": []} for lbl in OS_LABELS}

    for i in np.where(sig)[0]:
        sv = slow[i]
        for (lo, hi), lbl in zip(OS_BUCKETS, OS_LABELS):
            if lo <= sv < hi:
                for h, key in [(60, "r1h"), (240, "r4h"), (1440, "r24h")]:
                    j = min(i + h, n - 1)
                    bucket_data[lbl][key].append(
                        (close_arr[j] - close_arr[i]) / close_arr[i])
                break

    for lbl in OS_LABELS:
        d = bucket_data[lbl]
        if not d["r1h"]:
            continue
        r1h  = np.mean(d["r1h"])  * 100
        r4h  = np.mean(d["r4h"])  * 100
        r24h = np.mean(d["r24h"]) * 100
        wr24 = (np.array(d["r24h"]) > 0).mean() * 100
        print(f"{tf:>5}m | {lbl:>20} | {len(d['r1h']):>6} | {r1h:>+8.2f}% | "
              f"{r4h:>+8.2f}% | {r24h:>+9.2f}% | {wr24:>7.1f}%")
    print()

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Multi-TF slow curl confluence
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 5 — Multi-TF Slow Curl Confluence")

# Build count array
curl_count_arr = np.zeros(n, dtype=int)
for tf in MTF_CURLS_TFS:
    curl_count_arr += slow_curl_signals[tf].astype(int)

print("\nSimultaneous slow curl count distribution:")
for cnt in range(0, 9):
    bars_with_cnt = (curl_count_arr == cnt).sum()
    if bars_with_cnt > 0:
        print(f"  {cnt} TFs curling: {bars_with_cnt:,} bars")

FWD_MTF = [60, 240, 1440]

def mtf_confluence_stats(min_count, sep_bars=60):
    bars = np.where(curl_count_arr >= min_count)[0]
    if len(bars) == 0:
        return None
    # De-duplicate with minimum sep_bars separation
    deduped = []
    last = -9999
    for b in bars:
        if b - last >= sep_bars:
            deduped.append(b)
            last = b
    if len(deduped) < 5:
        return None

    r1h, r4h, r24h, net24 = [], [], [], []
    for i in deduped:
        for h, lst in [(60, r1h), (240, r4h), (1440, r24h)]:
            j = min(i + h, n - 1)
            ret = (close_arr[j] - close_arr[i]) / close_arr[i]
            lst.append(ret)
        net24.append(r24h[-1] * LEVERAGE - FEE_FRAC * LEVERAGE)

    wr24  = (np.array(r24h) > 0).mean()
    abps  = np.mean(net24) * 10_000
    tot   = (1 + pd.Series(net24)).prod() - 1
    ann   = annual_pct(tot, N_YEARS) * 100
    return {
        "min_count" : min_count,
        "n_signals" : len(deduped),
        "tpy"       : len(deduped) / N_YEARS,
        "mean_1h"   : np.mean(r1h)  * 100,
        "mean_4h"   : np.mean(r4h)  * 100,
        "mean_24h"  : np.mean(r24h) * 100,
        "wr_24h"    : wr24 * 100,
        "avg_bps"   : abps,
        "annual_pct": ann,
    }

print(f"\n{'MinCurls':>9} | {'#Sig':>6} | {'Sig/Yr':>7} | {'WR24H%':>7} | "
      f"{'Mean1H%':>8} | {'Mean4H%':>8} | {'Mean24H%':>9} | {'AvgBps':>8} | {'Ann%':>7}")
print("-"*88)

mtf_results = {}
for cnt in [1, 2, 3, 4, 5, 6, 7, 8]:
    r = mtf_confluence_stats(cnt)
    if r is None:
        continue
    mtf_results[cnt] = r
    print(f"{cnt:>9} | {r['n_signals']:>6} | {r['tpy']:>7.1f} | {r['wr_24h']:>6.1f}% | "
          f"{r['mean_1h']:>+7.2f}% | {r['mean_4h']:>+7.2f}% | {r['mean_24h']:>+8.2f}% | "
          f"{r['avg_bps']:>+8.1f} | {r['annual_pct']:>+6.1f}%")

# TF pair reliability
print("\n--- TF Pair Co-fire Reliability (24H WR%, sorted best→worst) ---")
pair_results = []
for k1, tf1 in enumerate(MTF_CURLS_TFS):
    for k2 in range(k1 + 1, len(MTF_CURLS_TFS)):
        tf2 = MTF_CURLS_TFS[k2]
        both = np.where(slow_curl_signals[tf1] & slow_curl_signals[tf2])[0]
        if len(both) < 8:
            continue
        r24 = [(close_arr[min(i+1440, n-1)] - close_arr[i]) / close_arr[i] for i in both]
        wr = (np.array(r24) > 0).mean()
        pair_results.append((tf1, tf2, len(both), wr * 100, np.mean(r24) * 100))

pair_results.sort(key=lambda x: -x[3])
print(f"\n{'TF1':>5} | {'TF2':>5} | {'#CoFires':>9} | {'WR24H%':>7} | {'Mean24H%':>10}")
print("-"*46)
for r in pair_results[:20]:
    print(f"{r[0]:>4}m | {r[1]:>4}m | {r[2]:>9} | {r[3]:>6.1f}% | {r[4]:>+9.2f}%")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Year-by-year breakdown
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 6 — Year-by-Year Breakdown")

# Best TF from S1 by annual%
best_tf_s1  = max(BACKTEST_TFS,
                  key=lambda tf: max(results_s1[tf][e]["annual_pct"] for e in ["A","B","C"]))
best_et_s1  = max(["A","B","C"], key=lambda e: results_s1[best_tf_s1][e]["annual_pct"])
print(f"\nBest config from S1: TF={best_tf_s1}m  Exit={best_et_s1}  "
      f"(ann={results_s1[best_tf_s1][best_et_s1]['annual_pct']*100:+.1f}%)")

trades_best = run_backtest(best_tf_s1, best_et_s1)
if trades_best:
    df_best = pd.DataFrame(trades_best)
    print(f"\n{'Year':>5} | {'#Tr':>5} | {'WR%':>7} | {'AvgBps':>8} | {'TotRet%':>10}")
    print("-"*46)
    for yr, grp in df_best.groupby("year"):
        wr   = grp["win"].mean()
        abps = grp["net_ret"].mean() * 10_000
        tot  = (1 + grp["net_ret"]).prod() - 1
        print(f"{yr:>5} | {len(grp):>5} | {wr*100:>6.1f}% | {abps:>+8.1f} | {tot*100:>+9.1f}%")

# Year-by-year for multi-TF ≥ 2
print(f"\n--- Year-by-year: Multi-TF ≥ 2 simultaneous slow curls (24H hold, 5× lev) ---")
yr_series = np.array(dates.year)
print(f"\n{'Year':>5} | {'#Tr':>5} | {'WR%':>7} | {'AvgBps':>8} | {'TotRet%':>10}")
print("-"*46)
for yr in sorted(set(yr_series)):
    mask = (curl_count_arr >= 2) & (yr_series == yr)
    bars = np.where(mask)[0]
    rets, last = [], -999
    for b in bars:
        if b - last < 60:
            continue
        last = b
        j = min(b + 1440, n - 1)
        rets.append((close_arr[j] - close_arr[b]) / close_arr[b])
    if len(rets) < 3:
        continue
    wr   = (np.array(rets) > 0).mean()
    net  = [r * LEVERAGE - FEE_FRAC * LEVERAGE for r in rets]
    abps = np.mean(net) * 10_000
    tot  = (1 + pd.Series(net)).prod() - 1
    print(f"{yr:>5} | {len(rets):>5} | {wr*100:>6.1f}% | {abps:>+8.1f} | {tot*100:>+9.1f}%")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Comparison to main OS+cross_120m signal
# ═══════════════════════════════════════════════════════════════════════════════

sep("SECTION 7 — Slow Curl 120m vs OS+Cross_120m (lead indicator check)")

fast120    = osc["fast_120m"].to_numpy(dtype=float)
high120    = osc["high_120m"].to_numpy(dtype=float)
slow120    = osc["slow_120m"].to_numpy(dtype=float)

# Main signal: fast_120m < 35 AND crosses above high_120m
main_cross_bars = []
for i in range(1, n):
    if fast120[i] < OS_LEVEL and fast120[i] > high120[i] and fast120[i-1] <= high120[i-1]:
        main_cross_bars.append(i)

slow_curl_120_bars = list(np.where(slow_curl_signals[120])[0])
slow_curl_120_set  = set(slow_curl_120_bars)

print(f"\n  OS+cross_120m fires : {len(main_cross_bars):>5}  ({len(main_cross_bars)/N_YEARS:.1f}/yr)")
print(f"  Slow curl 120m fires: {len(slow_curl_120_bars):>5}  ({len(slow_curl_120_bars)/N_YEARS:.1f}/yr)")

# For each main cross: was there a slow curl 120m in the prior 4H?
LOOKBACK_4H = 240
preceded = 0
lead_times = []
for ci in main_cross_bars:
    for j in range(max(0, ci - LOOKBACK_4H), ci):
        if j in slow_curl_120_set:
            preceded += 1
            lead_times.append(ci - j)
            break

pct_pre = preceded / len(main_cross_bars) * 100 if main_cross_bars else 0
print(f"\n  Cross entries preceded by slow_120m curl (within 4H): "
      f"{preceded}/{len(main_cross_bars)} = {pct_pre:.1f}%")
if lead_times:
    lt = np.array(lead_times)
    print(f"  Lead time stats: median={np.median(lt)/60:.1f}h  mean={np.mean(lt)/60:.1f}h  "
          f"P25={np.percentile(lt,25)/60:.1f}h  P75={np.percentile(lt,75)/60:.1f}h")

# Slow curl → does cross follow within 24H?
main_cross_set = set(main_cross_bars)
leads_cross, no_cross = [], 0
for sc in slow_curl_120_bars:
    horizon = min(sc + 1440, n - 1)
    found = False
    for j in range(sc + 1, horizon):
        if j in main_cross_set:
            leads_cross.append(j - sc)
            found = True
            break
    if not found:
        no_cross += 1

total_sc = len(slow_curl_120_bars)
print(f"\n  Slow curl → cross within 24H: {len(leads_cross)}/{total_sc} = "
      f"{len(leads_cross)/total_sc*100:.1f}%")
print(f"  Slow curl → NO cross in 24H : {no_cross}/{total_sc} = "
      f"{no_cross/total_sc*100:.1f}%")
if leads_cross:
    lt2 = np.array(leads_cross)
    print(f"  Lead distribution: median={np.median(lt2)/60:.1f}h  mean={np.mean(lt2)/60:.1f}h  "
          f"P25={np.percentile(lt2,25)/60:.1f}h  P75={np.percentile(lt2,75)/60:.1f}h")

# Forward return comparison
print("\n--- Forward return comparison ---")
fwd_sc120  = forward_returns_for_bars(slow_curl_120_bars)
fwd_cross  = forward_returns_for_bars(main_cross_bars)

print(f"\n{'Signal':>20} | {'#Sig':>5} | " + " | ".join(f"{h:>8}" for h in HORIZON_LABELS) + " (mean ret%)")
print("-"*100)
for sig_name, fwd, n_sig in [("SlowCurl_120m", fwd_sc120, len(slow_curl_120_bars)),
                               ("OSCross_120m",  fwd_cross,  len(main_cross_bars))]:
    if not fwd:
        print(f"{sig_name:>20} | {n_sig:>5} | (no data)")
        continue
    vals = " | ".join(f"{fwd[h]['mean_ret']*100:>+7.2f}%" for h in HORIZON_LABELS)
    print(f"{sig_name:>20} | {n_sig:>5} | {vals}")

print(f"\n{'Signal':>20} | {'#Sig':>5} | " + " | ".join(f"{h:>8}" for h in HORIZON_LABELS) + " (WR%)")
print("-"*100)
for sig_name, fwd, n_sig in [("SlowCurl_120m", fwd_sc120, len(slow_curl_120_bars)),
                               ("OSCross_120m",  fwd_cross,  len(main_cross_bars))]:
    if not fwd:
        print(f"{sig_name:>20} | {n_sig:>5} | (no data)")
        continue
    vals = " | ".join(f"{fwd[h]['wr']*100:>7.1f}%" for h in HORIZON_LABELS)
    print(f"{sig_name:>20} | {n_sig:>5} | {vals}")

# ── Summary banner ─────────────────────────────────────────────────────────────
sep("SUMMARY — Key Findings")

print("\n[S1] Per-TF Backtest — Best Exit Results:")
for tf in BACKTEST_TFS:
    best_et = max(["A", "B", "C"], key=lambda e: results_s1[tf][e]["avg_bps"])
    r = results_s1[tf][best_et]
    print(f"  {tf:>4}m  Exit-{best_et}: {r['n']:>4} trades  WR={r['wr']*100:.1f}%  "
          f"avg={r['avg_bps']:+.0f}bps  ann={r['annual_pct']*100:+.1f}%  "
          f"hold={r['avg_hold_h']:.1f}h")

print("\n[S2] Forward return winners (best 24H WR% per TF):")
for tf in BACKTEST_TFS:
    sc_fwd = fwd_results[tf]["slow"]
    fc_fwd = fwd_results[tf]["fast"]
    if not sc_fwd or not fc_fwd:
        continue
    sc_wr = sc_fwd.get("24H", {}).get("wr", 0) * 100
    fc_wr = fc_fwd.get("24H", {}).get("wr", 0) * 100
    winner = "SlowCurl" if sc_wr >= fc_wr else "FastCurl"
    print(f"  {tf:>4}m: SlowCurl WR24H={sc_wr:.1f}%  FastCurl WR24H={fc_wr:.1f}%  → {winner} wins")

print("\n[S3] Slow curl lead time to fast/high cross:")
for tf, r in lead_results.items():
    print(f"  {tf:>4}m: median={r['med_lag_h']:.1f}h  within4H={r['pct_within_4h']:.0f}%  "
          f"neverFire={r['pct_never']:.0f}%")

if mtf_results:
    best_cnt = max(mtf_results, key=lambda c: mtf_results[c]["avg_bps"])
    r = mtf_results[best_cnt]
    print(f"\n[S5] Best multi-TF curl count: ≥{best_cnt} TFs simultaneous")
    print(f"     WR24H={r['wr_24h']:.1f}%  avg={r['avg_bps']:+.0f}bps  "
          f"ann={r['annual_pct']:+.1f}%  fires={r['tpy']:.1f}/yr")

print(f"\n[S7] Slow curl 120m precedes {pct_pre:.0f}% of OS+cross_120m entries (within 4H)")
if leads_cross:
    print(f"     Slow curl leads cross in {len(leads_cross)/total_sc*100:.0f}% of cases within 24H")

sep()
print("Done.")
