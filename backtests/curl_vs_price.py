"""
curl_vs_price.py — Curl signal vs price action analysis.

For every curl detected on each TF, measure what price does next.
Then layer on the trend filter (Groups C+D extended) to see the delta.

Comparisons:
  1. Raw curl (no filter) vs price — baseline
  2. Curl + Groups C+D in same extreme (trend continuation context)
  3. Curl + partial vs full group alignment (how many TFs needed?)
  4. Fast-slow divergence as quality filter (gap size at curl bar)
  5. Cascade curls — when multiple TFs curl within a window, does price move more?
  6. Curl timing within episode (early 0-40% vs late 60-100%) vs return

Groups (from correlation analysis):
  Entry : 1m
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

OUT_DIR = "./output/curl_vs_price"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
HTF     = [tf for tf in ALL_TFS if tf > 1]

GROUPS = {
    "Entry" : [1],
    "A"     : [3, 5],
    "B"     : [7, 10, 15],
    "C"     : [30, 45, 60],
    "D"     : [120, 180, 240],
    "Macro" : [360],
}

HORIZONS = [5, 15, 30, 60, 120, 240, 480]
OSC_OB   = 65.0
OSC_OS   = 35.0
OSC_MID  = 50.0
N_YEARS  = 5.3
FEE_BPS  = 8.0


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=HTF)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


def add_forward_returns(df):
    close = df["close"]
    for h in HORIZONS:
        df[f"fwd_{h}"] = np.log(close.shift(-h) / close) * 10_000
    return df


# ─── CURL DETECTION ───────────────────────────────────────────────────────────

def build_curl_series(df):
    """
    For each TF build two boolean series:
      curl_os_{tf}m — bar where fast curls UP from OS territory
                      (was falling in OS, now first bar turning up, still in OS)
      curl_ob_{tf}m — bar where fast curls DOWN from OB territory

    Also record fast-slow divergence at curl bar and episode depth.
    """
    curl_cols = {}

    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))

        # Slope: current bar vs 2 bars ago (fast enough to catch the turn)
        slope = fast - fast.shift(2)

        # OS curl: fast < OS threshold AND slope just turned positive
        in_os       = fast < OSC_OS
        slope_up    = slope > 0
        slope_was_dn= slope.shift(1) <= 0
        curl_os     = in_os & slope_up & slope_was_dn
        # Require it wasn't already curling last bar (fresh turn only)
        curl_os     = curl_os & ~curl_os.shift(1, fill_value=False)

        # OB curl: fast > OB threshold AND slope just turned negative
        in_ob       = fast > OSC_OB
        slope_dn    = slope < 0
        slope_was_up= slope.shift(1) >= 0
        curl_ob     = in_ob & slope_dn & slope_was_up
        curl_ob     = curl_ob & ~curl_ob.shift(1, fill_value=False)

        # Fast-slow divergence at curl bar (fast - slow)
        div         = fast - slow

        curl_cols[f"curl_os_{lbl}"] = curl_os.fillna(False)
        curl_cols[f"curl_ob_{lbl}"] = curl_ob.fillna(False)
        curl_cols[f"fast_{lbl}"]    = fast           # already in df but keep ref
        curl_cols[f"div_{lbl}"]     = div

    return curl_cols


def build_group_state(df):
    """
    For each group (C, D, Macro): how many TFs are in OB / OS territory?
    Returns fraction (0.0–1.0) of group TFs that are in each zone.
    """
    state = {}
    for gname, tfs in GROUPS.items():
        ob_cols = [df[f"fast_{tf}m"] > OSC_OB for tf in tfs]
        os_cols = [df[f"fast_{tf}m"] < OSC_OS for tf in tfs]
        state[f"ob_frac_{gname}"] = pd.concat(ob_cols, axis=1).mean(axis=1)
        state[f"os_frac_{gname}"] = pd.concat(os_cols, axis=1).mean(axis=1)
    return state


# ─── RETURN STATS HELPER ──────────────────────────────────────────────────────

def return_stats(df, mask, sign=1):
    """sign=1 for long (positive fwd = win), sign=-1 for short."""
    rows = []
    n    = mask.sum()
    if n < 10:
        return pd.DataFrame()
    for h in HORIZONS:
        col    = f"fwd_{h}"
        rets   = df.loc[mask, col].dropna() * sign
        rows.append({
            "horizon_m": h,
            "n":         len(rets),
            "n_yr":      round(len(rets) / N_YEARS, 1),
            "mean_bps":  round(rets.mean(), 2),
            "median_bps":round(rets.median(), 2),
            "win_rate":  round((rets > 0).mean(), 3),
            "net_bps":   round(rets.mean() - FEE_BPS, 2),
            "p25":       round(rets.quantile(0.25), 1),
            "p75":       round(rets.quantile(0.75), 1),
        })
    return pd.DataFrame(rows)


def print_stats(label, stats, horizons=[15, 60, 240]):
    if stats.empty:
        print(f"  {label}: insufficient data")
        return
    sub = stats[stats["horizon_m"].isin(horizons)]
    parts = []
    for _, r in sub.iterrows():
        net_str = f"net={r['net_bps']:+.0f}"
        parts.append(
            f"  {int(r['horizon_m'])}m: {r['mean_bps']:+.1f}bps  "
            f"WR={r['win_rate']:.0%}  {net_str}  N/yr={r['n_yr']:.0f}"
        )
    print(f"\n  ── {label}")
    for p in parts:
        print(p)


# ─── 1. BASELINE: RAW CURL vs PRICE ───────────────────────────────────────────

def analyse_baseline(df, curl_cols):
    """
    No filter. Just: when a curl fires on each TF, what does price do?
    Long entry on OS curl, short entry on OB curl.
    """
    print("\n" + "=" * 65)
    print("[1] Baseline — raw curl vs price (no trend filter)")
    print("=" * 65)

    all_rows = []
    for tf in [3, 5, 7, 15, 30, 60, 120, 240]:
        lbl    = f"{tf}m"
        for side, sign, label in [
            ("os", +1, "LONG  (OS curl → buy the bounce)"),
            ("ob", -1, "SHORT (OB curl → sell the rejection)"),
        ]:
            mask   = curl_cols[f"curl_{side}_{lbl}"]
            stats  = return_stats(df, mask, sign=sign)
            if stats.empty:
                continue
            print_stats(f"{lbl} {label}", stats)
            for _, r in stats.iterrows():
                r["tf"] = tf; r["side"] = side; r["filter"] = "none"
                all_rows.append(r)

    result = pd.DataFrame(all_rows)
    result.to_csv(f"{OUT_DIR}/baseline_curl.csv", index=False)
    return result


# ─── 2. CURL + TREND FILTER ───────────────────────────────────────────────────

def analyse_with_filter(df, curl_cols, group_state):
    """
    Layer on the trend filter: Groups C+D must be in OB (for OB curl = short)
    or OS (for OS curl = long).

    Test multiple filter thresholds:
      weak   : >= 50% of C+D TFs in extreme
      medium : >= 75% of C+D TFs in extreme
      strong : 100% of C+D TFs in extreme
    """
    print("\n" + "=" * 65)
    print("[2] Curl + trend filter (Groups C+D aligned)")
    print("=" * 65)

    c_ob = group_state["ob_frac_C"]
    d_ob = group_state["ob_frac_D"]
    c_os = group_state["os_frac_C"]
    d_os = group_state["os_frac_D"]

    # Combined C+D fraction
    cd_ob = (c_ob + d_ob) / 2
    cd_os = (c_os + d_os) / 2

    all_rows = []
    for thresh_name, thresh in [("weak≥50%", 0.50), ("medium≥75%", 0.75), ("strong=100%", 1.0)]:
        print(f"\n  Filter: {thresh_name} of Groups C+D in same extreme")
        print(f"  {'TF':<6} {'Side':<6} {'15m bps':>9} {'15m WR':>8} {'60m bps':>9} "
              f"{'60m WR':>8} {'240m bps':>9} {'240m WR':>9} {'N/yr':>6}")
        print(f"  {'-'*6} {'-'*6} {'-'*9} {'-'*8} {'-'*9} {'-'*8} {'-'*9} {'-'*9} {'-'*6}")

        for tf in [3, 5, 7, 15, 30, 60]:
            lbl = f"{tf}m"
            for side, sign, cd_frac in [
                ("os", +1, cd_os),
                ("ob", -1, cd_ob),
            ]:
                base_mask   = curl_cols[f"curl_{side}_{lbl}"]
                filter_mask = cd_frac >= thresh
                combined    = base_mask & filter_mask

                stats = return_stats(df, combined, sign=sign)
                if stats.empty:
                    continue

                r15  = stats[stats["horizon_m"] == 15].iloc[0]  if not stats[stats["horizon_m"] == 15].empty  else None
                r60  = stats[stats["horizon_m"] == 60].iloc[0]  if not stats[stats["horizon_m"] == 60].empty  else None
                r240 = stats[stats["horizon_m"] == 240].iloc[0] if not stats[stats["horizon_m"] == 240].empty else None

                def fmt(r):
                    if r is None: return f"{'n/a':>9} {'n/a':>8}"
                    return f"{r['mean_bps']:>+9.1f} {r['win_rate']:>7.1%}"

                n_yr = r60["n_yr"] if r60 is not None else 0
                print(f"  {lbl:<6} {side:<6} {fmt(r15)} {fmt(r60)} {fmt(r240)} {n_yr:>6.0f}")

                for _, r in stats.iterrows():
                    r2 = r.to_dict()
                    r2.update({"tf": tf, "side": side, "filter": thresh_name})
                    all_rows.append(r2)

    result = pd.DataFrame(all_rows)
    result.to_csv(f"{OUT_DIR}/filtered_curl.csv", index=False)
    return result


# ─── 3. FAST-SLOW DIVERGENCE AS QUALITY FILTER ────────────────────────────────

def analyse_divergence_quality(df, curl_cols, group_state):
    """
    At the curl bar, fast is below slow (OS) or above slow (OB).
    Does the SIZE of this gap predict return quality?
    Hypothesis: wider gap = more stretched = stronger snap-back.
    """
    print("\n" + "=" * 65)
    print("[3] Divergence quality — fast-slow gap at curl bar vs return")
    print("=" * 65)

    cd_ob = (group_state["ob_frac_C"] + group_state["ob_frac_D"]) / 2
    cd_os = (group_state["os_frac_C"] + group_state["os_frac_D"]) / 2

    all_rows = []
    for tf in [5, 15, 60]:
        lbl  = f"{tf}m"
        div  = df.get(f"div_{tf}m", curl_cols.get(f"div_{lbl}"))
        if div is None:
            continue

        for side, sign, cd_frac in [("os", +1, cd_os), ("ob", -1, cd_ob)]:
            base    = curl_cols[f"curl_{side}_{lbl}"]
            trend   = cd_frac >= 0.75     # medium filter
            mask    = base & trend

            if mask.sum() < 30:
                continue

            # Divergence at curl bar: for OS, div = fast - slow < 0 (fast below slow)
            # Larger absolute gap = more stretched
            div_at_curl = div[mask].abs()

            # Quartile split
            q33 = div_at_curl.quantile(0.33)
            q67 = div_at_curl.quantile(0.67)

            print(f"\n  {lbl} {side.upper()} curl (trend filter ≥75%) — gap size vs 60m return")
            print(f"  Gap quartiles: small<{q33:.1f}  mid={q33:.1f}-{q67:.1f}  large>{q67:.1f}")

            for qname, qmask in [
                (f"small gap (<{q33:.0f})",  mask & (div_at_curl <  q33)),
                (f"mid   gap ({q33:.0f}-{q67:.0f})", mask & (div_at_curl >= q33) & (div_at_curl < q67)),
                (f"large gap (>{q67:.0f})",  mask & (div_at_curl >= q67)),
            ]:
                stats = return_stats(df, qmask, sign=sign)
                if stats.empty:
                    continue
                r60 = stats[stats["horizon_m"] == 60]
                if r60.empty:
                    continue
                r60 = r60.iloc[0]
                print(f"    {qname:<25}  N/yr={r60['n_yr']:.0f}  "
                      f"mean={r60['mean_bps']:+.1f}bps  WR={r60['win_rate']:.0%}  "
                      f"net={r60['net_bps']:+.1f}bps")

                for _, r in stats.iterrows():
                    r2 = r.to_dict()
                    r2.update({"tf": tf, "side": side, "gap_group": qname})
                    all_rows.append(r2)

    result = pd.DataFrame(all_rows)
    result.to_csv(f"{OUT_DIR}/divergence_quality.csv", index=False)
    return result


# ─── 4. CASCADE CURLS ─────────────────────────────────────────────────────────

def analyse_cascade(df, curl_cols, group_state):
    """
    When multiple TFs curl in the same direction within a short window,
    does price move more decisively than a single-TF curl?

    Count how many TFs from Groups A+B curl within 30 bars of each other.
    """
    print("\n" + "=" * 65)
    print("[4] Cascade curls — multiple TFs curling together")
    print("=" * 65)

    ab_tfs  = GROUPS["A"] + GROUPS["B"]   # [3,5,7,10,15]
    window  = 30   # bars to count co-occurring curls

    cd_ob = (group_state["ob_frac_C"] + group_state["ob_frac_D"]) / 2
    cd_os = (group_state["os_frac_C"] + group_state["os_frac_D"]) / 2

    all_rows = []
    for side, sign, cd_frac in [("os", +1, cd_os), ("ob", -1, cd_ob)]:
        # Build rolling count of curls across A+B TFs in past `window` bars
        curl_stack = pd.concat(
            [curl_cols[f"curl_{side}_{tf}m"].astype(int) for tf in ab_tfs],
            axis=1
        )
        # Count how many of the 5 TFs have curled within last `window` bars
        rolling_count = curl_stack.rolling(window, min_periods=1).sum().sum(axis=1)

        # Anchor on ANY new curl event (any of A+B TFs just curled)
        any_curl = pd.concat(
            [curl_cols[f"curl_{side}_{tf}m"] for tf in ab_tfs],
            axis=1
        ).any(axis=1)
        trend_ok = cd_frac >= 0.75

        print(f"\n  {side.upper()} curls — cascade count vs 60m price return (trend filter ≥75%)")
        print(f"  {'Cascade N':>12}  {'Events/yr':>10}  {'Mean bps':>9}  {'WR':>6}  {'Net bps':>8}")
        print(f"  {'-'*12}  {'-'*10}  {'-'*9}  {'-'*6}  {'-'*8}")

        for min_count in [1, 2, 3, 4, 5]:
            mask  = any_curl & trend_ok & (rolling_count >= min_count)
            stats = return_stats(df, mask, sign=sign)
            if stats.empty:
                continue
            r60 = stats[stats["horizon_m"] == 60]
            if r60.empty:
                continue
            r60 = r60.iloc[0]
            label = f"≥{min_count} TFs curled"
            print(f"  {label:>12}  {r60['n_yr']:>10.0f}  {r60['mean_bps']:>+9.1f}  "
                  f"{r60['win_rate']:>5.1%}  {r60['net_bps']:>+8.1f}")

            for _, r in stats.iterrows():
                r2 = r.to_dict()
                r2.update({"side": side, "min_cascade": min_count})
                all_rows.append(r2)

    result = pd.DataFrame(all_rows)
    result.to_csv(f"{OUT_DIR}/cascade_curls.csv", index=False)
    return result


# ─── 5. CURL TIMING WITHIN EPISODE ────────────────────────────────────────────

def analyse_curl_timing(df, curl_cols, group_state):
    """
    Curls appear at ~60% through the episode on average.
    Does entering EARLY (first curl in episode, near bottom)
    vs LATE (second curl, near exit of zone) change the return?

    Use 15m as the primary TF.
    """
    print("\n" + "=" * 65)
    print("[5] Curl timing — where in the episode does the curl fire?")
    print("=" * 65)

    cd_os = (group_state["os_frac_C"] + group_state["os_frac_D"]) / 2
    cd_ob = (group_state["ob_frac_C"] + group_state["ob_frac_D"]) / 2

    all_rows = []
    for tf in [5, 15]:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]

        for side, sign, cd_frac, extreme_fn in [
            ("os", +1, cd_os, lambda x: x < OSC_OS),
            ("ob", -1, cd_ob, lambda x: x > OSC_OB),
        ]:
            base_curl = curl_cols[f"curl_{side}_{lbl}"]
            trend_ok  = cd_frac >= 0.75

            # Build episode depth at each curl bar
            # Depth = how far below OS (or above OB) is the current value
            if side == "os":
                depth = OSC_OS - fast    # positive = deeper in OS
            else:
                depth = fast - OSC_OB    # positive = deeper in OB

            # Running max depth since entry into extreme zone
            in_zone = extreme_fn(fast)
            # Reset depth tracking at zone entry
            zone_entry  = in_zone & ~in_zone.shift(1, fill_value=False)
            depth_arr   = depth.values
            in_zone_arr = in_zone.values
            max_depth   = np.zeros(len(df))
            cur_max     = 0.0
            for i in range(len(df)):
                if not in_zone_arr[i]:
                    cur_max = 0.0
                else:
                    cur_max = max(cur_max, depth_arr[i])
                max_depth[i] = cur_max

            max_depth_s = pd.Series(max_depth, index=df.index)

            # At each curl bar: what fraction of the max depth has already been seen?
            # i.e. is this an EARLY curl (current depth ≈ max) or LATE (max was much deeper)?
            cur_depth     = depth
            depth_frac    = cur_depth / max_depth_s.replace(0, np.nan)

            mask      = base_curl & trend_ok
            df_curl   = df[mask].copy()
            frac_curl = depth_frac[mask]

            if len(df_curl) < 20:
                continue

            q50 = frac_curl.quantile(0.50)

            print(f"\n  {lbl} {side.upper()} — curl timing (depth fraction at curl bar, trend ≥75%)")
            print(f"  depth_frac close to 1.0 = curling near current bottom (early)")
            print(f"  depth_frac close to 0.0 = curling well above the bottom (late)")

            for timing_name, timing_mask in [
                ("early (near bottom, frac≥0.7)", mask & (depth_frac >= 0.7)),
                ("late  (bounced off bottom, frac<0.7)", mask & (depth_frac < 0.7)),
            ]:
                stats = return_stats(df, timing_mask, sign=sign)
                if stats.empty:
                    continue
                r60 = stats[stats["horizon_m"] == 60]
                if r60.empty: continue
                r60 = r60.iloc[0]
                r240 = stats[stats["horizon_m"] == 240]
                r240 = r240.iloc[0] if not r240.empty else None
                m240 = f"{r240['mean_bps']:+.1f}" if r240 is not None else "n/a"
                w240 = f"{r240['win_rate']:.0%}" if r240 is not None else "n/a"
                print(f"    {timing_name:<45}  N/yr={r60['n_yr']:.0f}  "
                      f"60m: {r60['mean_bps']:+.1f}bps {r60['win_rate']:.0%}  "
                      f"240m: {m240} {w240}")

                for _, r in stats.iterrows():
                    r2 = r.to_dict()
                    r2.update({"tf": tf, "side": side, "timing": timing_name})
                    all_rows.append(r2)

    result = pd.DataFrame(all_rows)
    result.to_csv(f"{OUT_DIR}/curl_timing.csv", index=False)
    return result


# ─── 6. SUMMARY TABLE ─────────────────────────────────────────────────────────

def print_summary(baseline, filtered):
    print("\n" + "=" * 65)
    print("  SUMMARY — filter effect at 60m horizon")
    print("=" * 65)
    print(f"\n  {'Setup':<40} {'N/yr':>6}  {'Mean':>8}  {'WR':>6}  {'Net':>8}")
    print(f"  {'-'*40}  {'-'*6}  {'-'*8}  {'-'*6}  {'-'*8}")

    at60_base = baseline[(baseline["horizon_m"] == 60)]
    at60_filt = filtered[(filtered["horizon_m"] == 60) & (filtered["filter"] == "strong=100%")]

    for tf in [5, 15]:
        for side, sign in [("os","LONG"), ("ob","SHORT")]:
            b = at60_base[(at60_base["tf"]==tf) & (at60_base["side"]==side)]
            f = at60_filt[(at60_filt["tf"]==tf) & (at60_filt["side"]==side)]
            if b.empty:
                continue
            b = b.iloc[0]; label = f"{tf}m {sign}"
            print(f"  {label+' raw curl':<40} {b['n_yr']:>6.0f}  "
                  f"{b['mean_bps']:>+8.1f}  {b['win_rate']:>5.1%}  {b['net_bps']:>+8.1f}")
            if not f.empty:
                f = f.iloc[0]
                print(f"  {label+' + C+D=100%':<40} {f['n_yr']:>6.0f}  "
                      f"{f['mean_bps']:>+8.1f}  {f['win_rate']:>5.1%}  {f['net_bps']:>+8.1f}")
            print()


# ─── PLOTS ─────────────────────────────────────────────────────────────────────

def plot_filter_effect(filtered, out_path):
    if not HAS_PLOT:
        return
    at60 = filtered[filtered["horizon_m"] == 60].copy()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    tfs   = [3, 5, 7, 15, 30, 60]
    sides = ["os", "ob"]
    filters = ["weak≥50%", "medium≥75%", "strong=100%"]

    for row, side in enumerate(sides):
        sub_s = at60[at60["side"] == side]
        for col, tf in enumerate([5, 15, 60]):
            ax = axes[row][col]
            sub = sub_s[sub_s["tf"] == tf]
            means = [sub[sub["filter"] == f]["mean_bps"].values for f in filters]
            wrs   = [sub[sub["filter"] == f]["win_rate"].values for f in filters]
            colors = ["#5555aa", "#2266cc", "#00aaee"]
            for i, (f_label, mean_vals, color) in enumerate(zip(filters, means, colors)):
                if len(mean_vals) == 0: continue
                bar = ax.bar(i, mean_vals[0], color=color, alpha=0.85, label=f_label)
                ax.text(i, mean_vals[0] + 0.2 if mean_vals[0] >= 0 else mean_vals[0] - 1.5,
                        f"{wrs[0][0]:.0%}" if len(wrs[0]) else "",
                        ha="center", va="bottom", fontsize=8, color="white")
            ax.axhline(0, color="gray", lw=0.8)
            ax.axhline(FEE_BPS, color="orange", lw=1, ls="--", alpha=0.7, label="fee")
            ax.axhline(-FEE_BPS, color="orange", lw=1, ls="--", alpha=0.7)
            ax.set_title(f"{tf}m {'LONG(OS)' if side=='os' else 'SHORT(OB)'} — filter effect",
                         fontsize=9)
            ax.set_xticks(range(len(filters)))
            ax.set_xticklabels(filters, fontsize=7, rotation=20)
            ax.set_ylabel("Mean signed return bps (60m)")
            if row == 0 and col == 0:
                ax.legend(fontsize=7)

    plt.suptitle("Curl signal: effect of C+D trend filter on 60m return", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_horizon_curves(filtered, out_path):
    """Show how mean return evolves across horizons for each filter level."""
    if not HAS_PLOT:
        return
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    configs = [(5,"os","LONG 5m OS"), (5,"ob","SHORT 5m OB"),
               (15,"os","LONG 15m OS"), (15,"ob","SHORT 15m OB")]
    filters = ["none", "weak≥50%", "medium≥75%", "strong=100%"]
    colors  = ["#888888", "#5577cc", "#22aadd", "#00ff88"]

    for ax, (tf, side, title) in zip(axes.flat, configs):
        for f_label, color in zip(filters, colors):
            sub = filtered[(filtered["tf"]==tf) & (filtered["side"]==side) &
                           (filtered["filter"]==f_label)].sort_values("horizon_m")
            if sub.empty: continue
            ax.plot(sub["horizon_m"], sub["mean_bps"], color=color,
                    linewidth=2, marker="o", markersize=4, label=f_label)
        ax.axhline(0, color="gray", lw=0.8)
        ax.axhline(FEE_BPS, color="orange", lw=1, ls="--", alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Forward horizon (minutes)")
        ax.set_ylabel("Mean signed return (bps)")
        ax.legend(fontsize=7)
        ax.set_xscale("log")

    plt.suptitle("Curl + filter: return vs horizon (log scale)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Curl vs Price Action Analysis")
    print("=" * 65)

    df = load()
    df = add_forward_returns(df)

    print("\nBuilding curl and group state series...")
    curl_cols   = build_curl_series(df)

    # Add div columns to df for easy access
    for tf in ALL_TFS:
        key = f"div_{tf}m"
        if key in curl_cols:
            df[key] = curl_cols[key]

    group_state = build_group_state(df)

    # Merge baseline "none" filter into filtered result for plotting
    baseline = analyse_baseline(df, curl_cols)
    filtered = analyse_with_filter(df, curl_cols, group_state)

    # Add baseline to filtered df with filter="none"
    base_tagged = baseline.copy()
    base_tagged["filter"] = "none"
    all_filtered = pd.concat([base_tagged, filtered], ignore_index=True)
    all_filtered.to_csv(f"{OUT_DIR}/all_results.csv", index=False)

    analyse_divergence_quality(df, curl_cols, group_state)
    analyse_cascade(df, curl_cols, group_state)
    analyse_curl_timing(df, curl_cols, group_state)
    print_summary(baseline, filtered)

    if HAS_PLOT:
        print("\nGenerating plots...")
        plot_filter_effect(all_filtered, f"{OUT_DIR}/filter_effect.png")
        plot_horizon_curves(all_filtered, f"{OUT_DIR}/horizon_curves.png")

    print(f"\n  Outputs: {OUT_DIR}/")
    print(f"    baseline_curl.csv      — raw curl vs price, no filter")
    print(f"    filtered_curl.csv      — curl + C+D trend filter")
    print(f"    divergence_quality.csv — gap size at curl vs return")
    print(f"    cascade_curls.csv      — multi-TF curl cascade vs return")
    print(f"    curl_timing.csv        — early vs late curl in episode")
    print(f"    all_results.csv        — combined for plotting")


if __name__ == "__main__":
    main()
