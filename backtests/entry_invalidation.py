"""
entry_invalidation.py — What does the oscillator look like at entry
on each timeframe, and which features separate winning trades from
early stops (invalidations)?

For every entry signal we record at the entry bar:
  - fast oscillator value on each of the 13 TFs
  - OS depth (how far below 35)
  - fast-slow divergence on each TF
  - slope velocity (magnitude of 2-bar slope flip)
  - bars since this TF first entered OS territory
  - fraction of each group in OS

Then split trades into outcome buckets and compare distributions.
Run separately for longs and shorts.
"""

import os, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades

OUT_DIR = "./output/invalidation"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
GROUPS  = {"A":[3,5], "B":[7,10,15], "C":[30,45,60], "D":[120,180,240], "Macro":[360]}
GROUP_ORDER = ["A","B","C","D","Macro"]

OSC_OS  = 35.0
OSC_OB  = 65.0
ATR_LEN = 14
ATR_MULT= 3.0
N_YEARS = 5.3

# Outcome buckets
GOOD    = "good"    # reached D or Macro exit
TIMEOUT = "timeout" # timed out with any positive return
BAD_B   = "bad_B"   # stopped at Group B (earliest failure)
BAD_C   = "bad_C"   # stopped at Group C
BAD_D   = "bad_D"   # stopped at Group D or Macro


def load_data():
    raw = load_trades("./output/BTCUSDT_trades_all.csv")
    osc = compute_all(raw, ALL_TFS)
    return osc


def compute_atr(close, n=ATR_LEN):
    df15 = close.resample("15min", label="right", closed="right").agg(
        high="max", low="min", close="last").dropna()
    prev = df15["close"].shift(1)
    tr   = pd.concat([df15["high"]-df15["low"],
                      (df15["high"]-prev).abs(),
                      (df15["low"] -prev).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean().reindex(close.index, method="ffill")


def detect_curl(fast, direction, slope_n=2):
    slp = fast - fast.shift(slope_n)
    if direction == "up":
        in_zone = fast < OSC_OS
        turning = (slp > 0) & (slp.shift(1) <= 0)
    else:
        in_zone = fast > OSC_OB
        turning = (slp < 0) & (slp.shift(1) >= 0)
    curl = in_zone & turning
    return (curl & ~curl.shift(1, fill_value=False)).fillna(False)


def build_signals(osc):
    os_curls, ob_curls, os_frac = {}, {}, {}
    for g, tfs in GROUPS.items():
        any_os = any_ob = None
        os_list = []
        for tf in tfs:
            col = f"fast_{tf}m"
            if col not in osc.columns:
                continue
            f   = osc[col]
            oc  = detect_curl(f, "up")
            bc  = detect_curl(f, "down")
            any_os = oc if any_os is None else (any_os | oc)
            any_ob = bc if any_ob is None else (any_ob | bc)
            os_list.append((f < OSC_OS).astype(float))
        os_curls[g] = any_os.fillna(False)
        ob_curls[g] = any_ob.fillna(False)
        os_frac[g]  = pd.concat(os_list, axis=1).mean(axis=1)
    return os_curls, ob_curls, os_frac


def classify_outcome(outcome):
    if "Macro_exit" in outcome or ("D" in outcome and "stop" not in outcome and "timeout" not in outcome):
        return GOOD
    if "timeout" in outcome.lower() or "Macro_exit" in outcome:
        return GOOD
    if outcome == "B_stop":
        return BAD_B
    if outcome == "C_stop":
        return BAD_C
    if outcome in ("D_stop", "Macro_stop"):
        return BAD_D
    if "timeout" in outcome:
        return TIMEOUT
    return BAD_D


def get_cascade_outcome(i, close_arr, ob_arrs, atr_arr, n):
    entry = close_arr[i]
    stop  = entry - atr_arr[i] * ATR_MULT if not np.isnan(atr_arr[i]) else entry * 0.97
    target = 1
    timeouts = {1:360, 2:1440, 3:4320, 4:10080}
    target_groups = {1:"B", 2:"C", 3:"D", 4:"Macro"}
    max_bar = min(i + 10080, n - 1)
    for j in range(i+1, max_bar):
        price = close_arr[j]
        hold  = j - i
        if price <= stop:
            return target_groups[target] + "_stop"
        if target <= 4 and ob_arrs[target_groups[target]][j]:
            if target < 4:
                target += 1
            else:
                return "Macro_exit"
        if hold >= timeouts.get(target, 10080):
            return target_groups[target] + "_timeout"
    return "timeout"


def bars_in_zone(fast_series, threshold, above=False):
    """Count consecutive bars the oscillator has been in OS/OB zone."""
    in_zone = fast_series > threshold if above else fast_series < threshold
    counts  = []
    c = 0
    for v in in_zone.values:
        if v:
            c += 1
        else:
            c = 0
        counts.append(c)
    return pd.Series(counts, index=fast_series.index)


def extract_features(osc, side="long"):
    close   = osc["close"]
    atr     = compute_atr(close)
    os_curls, ob_curls, os_frac = build_signals(osc)

    close_arr = close.values
    atr_arr   = atr.values
    n         = len(close_arr)

    # Precompute bars-in-zone for each TF
    biz = {}
    for tf in ALL_TFS:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            continue
        f = osc[col]
        if side == "long":
            biz[tf] = bars_in_zone(f, OSC_OS, above=False)
        else:
            biz[tf] = bars_in_zone(f, OSC_OB, above=True)

    if side == "long":
        grp_frac = {}
        for g, tfs in GROUPS.items():
            cols = [f"fast_{t}m" for t in tfs if f"fast_{t}m" in osc.columns]
            grp_frac[g] = pd.concat([osc[c] < OSC_OS for c in cols], axis=1).mean(axis=1)
        ctx       = (grp_frac["B"] >= 1.0) & (grp_frac["C"] >= 1.0) & \
                    (grp_frac["D"] >= 1.0) & (grp_frac["Macro"] >= 1.0)
        entry_sig = os_curls["A"] & ctx
    else:
        grp_frac = {}
        for g, tfs in GROUPS.items():
            cols = [f"fast_{t}m" for t in tfs if f"fast_{t}m" in osc.columns]
            grp_frac[g] = pd.concat([osc[c] > OSC_OB for c in cols], axis=1).mean(axis=1)
        ctx       = (grp_frac["B"] >= 1.0) & (grp_frac["C"] >= 1.0) & \
                    (grp_frac["D"] >= 1.0) & (grp_frac["Macro"] >= 1.0)
        entry_sig = ob_curls["A"] & ctx

    entry_idx = np.where(entry_sig.values)[0]
    entry_idx = entry_idx[(entry_idx > 200) & (entry_idx < n - 101)]

    ob_arrs = {g: ob_curls[g].values for g in GROUP_ORDER[1:]}

    rows = []
    for i in entry_idx:
        outcome = get_cascade_outcome(i, close_arr, ob_arrs, atr_arr, n)
        bucket  = classify_outcome(outcome)

        row = {"outcome": outcome, "bucket": bucket}

        for tf in ALL_TFS:
            col_f = f"fast_{tf}m"
            col_s = f"slow_{tf}m"
            if col_f not in osc.columns:
                continue
            f_val  = osc[col_f].iloc[i]
            s_val  = osc[col_s].iloc[i] if col_s in osc.columns else np.nan
            slp    = osc[col_f].iloc[i] - osc[col_f].iloc[i-2]  # 2-bar slope now
            slp_p  = osc[col_f].iloc[i-1] - osc[col_f].iloc[i-3]  # prev slope
            depth  = (OSC_OS - f_val) if side == "long" else (f_val - OSC_OB)
            div    = f_val - s_val if not np.isnan(s_val) else np.nan
            b_i_z  = biz[tf].iloc[i] if tf in biz else np.nan

            row[f"fast_{tf}"]  = f_val
            row[f"depth_{tf}"] = depth
            row[f"div_{tf}"]   = div
            row[f"slope_{tf}"] = slp
            row[f"biz_{tf}"]   = b_i_z

        for g in GROUP_ORDER:
            row[f"os_frac_{g}"] = grp_frac[g].iloc[i]

        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  {side.upper():5s}  N={len(df)}  outcomes: {df['bucket'].value_counts().to_dict()}")
    return df


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

BUCKET_COLORS = {
    GOOD   : "#00e676",
    TIMEOUT: "#90caf9",
    BAD_B  : "#ef5350",
    BAD_C  : "#ff7043",
    BAD_D  : "#ff8a65",
}
BUCKET_LABELS = {
    GOOD   : "Good (reached D/Macro)",
    TIMEOUT: "Timeout (positive)",
    BAD_B  : "Stopped at B",
    BAD_C  : "Stopped at C",
    BAD_D  : "Stopped at D/Macro",
}


def plot_tf_comparison(df, side, feature, ylabel, filename, ylim=None):
    """
    For each TF, show violin or box distributions split by outcome bucket.
    One column per TF, grouped bars per bucket.
    """
    tfs = [tf for tf in ALL_TFS if f"{feature}_{tf}" in df.columns]
    buckets = [GOOD, TIMEOUT, BAD_B, BAD_C, BAD_D]
    buckets = [b for b in buckets if b in df["bucket"].values]

    fig, axes = plt.subplots(1, len(tfs), figsize=(max(16, len(tfs)*1.6), 7),
                              sharey=True, facecolor="#0d1117")
    fig.subplots_adjust(wspace=0.05)

    tf_labels = {1:"1m",3:"3m",5:"5m",7:"7m",10:"10m",15:"15m",
                 30:"30m",45:"45m",60:"60m",120:"2H",180:"3H",240:"4H",360:"6H"}
    grp_label = {}
    for g, tfs_g in GROUPS.items():
        for t in tfs_g:
            grp_label[t] = g

    for ax, tf in zip(axes, tfs):
        ax.set_facecolor("#0d1117")
        col = f"{feature}_{tf}"
        data_parts = []
        positions  = []
        colors     = []
        for k, b in enumerate(buckets):
            sub = df[df["bucket"] == b][col].dropna().values
            if len(sub) < 3:
                continue
            data_parts.append(sub)
            positions.append(k)
            colors.append(BUCKET_COLORS[b])

        if data_parts:
            vp = ax.violinplot(data_parts, positions=positions, widths=0.7,
                               showmedians=True, showextrema=False)
            for body, col_v in zip(vp["bodies"], colors):
                body.set_facecolor(col_v)
                body.set_alpha(0.6)
            vp["cmedians"].set_color("#ffffff")
            vp["cmedians"].set_linewidth(1.5)

        # Group label at top
        g = grp_label.get(tf, "")
        ax.set_title(f"{tf_labels[tf]}\n[{g}]", color="#aaaaaa", fontsize=7, pad=3)
        ax.axhline(0, color="#444444", linewidth=0.5)
        ax.tick_params(colors="#555555", labelbottom=False, labelsize=6)
        ax.spines[:].set_color("#333333")
        if ylim:
            ax.set_ylim(*ylim)

    axes[0].set_ylabel(ylabel, color="#aaaaaa", fontsize=9)

    # Legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=BUCKET_COLORS[b], alpha=0.7, label=BUCKET_LABELS[b])
                      for b in buckets if b in df["bucket"].values]
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
               fontsize=8, facecolor="#1a1a2e", labelcolor="white",
               bbox_to_anchor=(0.5, -0.04))

    suptitle = f"{side.upper()} — {ylabel} at entry bar  (by outcome)"
    fig.suptitle(suptitle, color="white", fontsize=11, y=1.01)
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_group_heatmap(df, side, filename):
    """
    Heatmap: rows = outcome buckets, cols = TFs.
    Cell = median fast oscillator value at entry.
    """
    tfs = [tf for tf in ALL_TFS if f"fast_{tf}" in df.columns]
    buckets = [GOOD, TIMEOUT, BAD_B, BAD_C, BAD_D]
    buckets = [b for b in buckets if b in df["bucket"].values]

    tf_labels = ["1m","3m","5m","7m","10m","15m","30m","45m","60m","2H","3H","4H","6H"]
    tf_labels = [l for l, tf in zip(tf_labels, ALL_TFS) if tf in tfs]

    matrix = np.zeros((len(buckets), len(tfs)))
    for r, b in enumerate(buckets):
        sub = df[df["bucket"] == b]
        for c, tf in enumerate(tfs):
            col = f"fast_{tf}"
            if col in sub.columns:
                matrix[r, c] = sub[col].median()

    fig, ax = plt.subplots(figsize=(14, 4), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    cmap = "RdYlGn_r" if side == "long" else "RdYlGn"
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=10, vmax=60)

    ax.set_xticks(range(len(tfs)))
    ax.set_xticklabels(tf_labels, color="#aaaaaa", fontsize=9)
    ax.set_yticks(range(len(buckets)))
    ax.set_yticklabels([BUCKET_LABELS[b] for b in buckets], color="#aaaaaa", fontsize=8)

    for r in range(len(buckets)):
        for c in range(len(tfs)):
            v = matrix[r, c]
            ax.text(c, r, f"{v:.1f}", ha="center", va="center",
                    color="white" if (v < 25 or v > 50) else "#111111", fontsize=7.5)

    plt.colorbar(im, ax=ax, label="Median fast oscillator at entry")
    ax.set_title(f"{side.upper()} — Median oscillator value per TF at entry  (by outcome)",
                 color="white", fontsize=11, pad=8)
    ax.spines[:].set_color("#333333")
    ax.tick_params(colors="#555555")
    fig.tight_layout()
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


def plot_feature_importance(df, side, filename):
    """
    For each numeric feature, compute mean difference between GOOD and BAD_B buckets.
    Shows which features at entry separate winners from early stops.
    """
    good = df[df["bucket"] == GOOD]
    bad  = df[df["bucket"] == BAD_B]
    if len(good) < 5 or len(bad) < 5:
        return

    features = [c for c in df.columns if c not in ("outcome","bucket") and
                df[c].dtype in (float, np.float64, np.float32)]

    diffs = {}
    for feat in features:
        g_med = good[feat].median()
        b_med = bad[feat].median()
        g_std = good[feat].std()
        b_std = bad[feat].std()
        pooled_std = np.sqrt((g_std**2 + b_std**2) / 2 + 1e-9)
        effect_size = (g_med - b_med) / pooled_std  # Cohen's d
        diffs[feat] = {"good_med": g_med, "bad_med": b_med,
                       "diff": g_med - b_med, "effect": effect_size}

    ddf = pd.DataFrame(diffs).T.sort_values("effect", key=abs, ascending=False).head(30)

    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    colors = ["#00e676" if v >= 0 else "#ef5350" for v in ddf["effect"]]
    bars = ax.barh(range(len(ddf)), ddf["effect"].values, color=colors, alpha=0.75)
    ax.set_yticks(range(len(ddf)))
    ax.set_yticklabels(ddf.index, color="#aaaaaa", fontsize=8)
    ax.axvline(0, color="#ffffff", linewidth=0.7, alpha=0.4)
    ax.set_xlabel("Effect size (Cohen's d)  Good vs Early-stop", color="#aaaaaa")
    ax.set_title(f"{side.upper()} — Feature separation: Good trades vs Stopped at B\n"
                 f"(green = GOOD has higher value, red = BAD_B has higher value)",
                 color="white", fontsize=10, pad=8)
    ax.tick_params(colors="#555555")
    ax.spines[:].set_color("#333333")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(filename, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved: {filename}")


def print_separation_table(df, side):
    print(f"\n  {'─'*65}")
    print(f"  {side.upper()} — Median feature values at entry by outcome bucket")
    print(f"  {'─'*65}")

    good    = df[df["bucket"] == GOOD]
    timeout = df[df["bucket"] == TIMEOUT]
    bad_b   = df[df["bucket"] == BAD_B]
    bad_c   = df[df["bucket"] == BAD_C]
    bad_d   = df[df["bucket"] == BAD_D]

    print(f"\n  Oscillator fast value at entry (lower = deeper OS for longs)")
    print(f"  {'TF':<8} {'Good':>8} {'Timeout':>8} {'Stop-B':>8} {'Stop-C':>8} {'Stop-D':>8} {'Sep G-B':>8}")
    print("  " + "-"*60)
    for tf in ALL_TFS:
        col = f"fast_{tf}"
        if col not in df.columns:
            continue
        g  = good[col].median()   if len(good)    > 0 else np.nan
        t  = timeout[col].median()if len(timeout) > 0 else np.nan
        bb = bad_b[col].median()  if len(bad_b)   > 0 else np.nan
        bc = bad_c[col].median()  if len(bad_c)   > 0 else np.nan
        bd = bad_d[col].median()  if len(bad_d)   > 0 else np.nan
        sep = g - bb if not np.isnan(g) and not np.isnan(bb) else np.nan
        lbl = {1:"1m",3:"3m",5:"5m",7:"7m",10:"10m",15:"15m",
               30:"30m",45:"45m",60:"60m",120:"2H",180:"3H",240:"4H",360:"6H"}.get(tf,"?")
        print(f"  {lbl:<8} {g:>8.1f} {t:>8.1f} {bb:>8.1f} {bc:>8.1f} {bd:>8.1f} {sep:>+8.1f}")

    print(f"\n  OS depth (35 - fast) at entry  — bigger = deeper OS")
    print(f"  {'TF':<8} {'Good':>8} {'Stop-B':>8} {'Sep G-B':>8}")
    print("  " + "-"*30)
    for tf in ALL_TFS:
        col = f"depth_{tf}"
        if col not in df.columns:
            continue
        g  = good[col].median()  if len(good)  > 0 else np.nan
        bb = bad_b[col].median() if len(bad_b) > 0 else np.nan
        sep = g - bb if not np.isnan(g) and not np.isnan(bb) else np.nan
        lbl = {1:"1m",3:"3m",5:"5m",7:"7m",10:"10m",15:"15m",
               30:"30m",45:"45m",60:"60m",120:"2H",180:"3H",240:"4H",360:"6H"}.get(tf,"?")
        print(f"  {lbl:<8} {g:>8.1f} {bb:>8.1f} {sep:>+8.1f}")

    print(f"\n  Bars in OS zone at entry  — longer = more entrenched OS")
    print(f"  {'TF':<8} {'Good':>8} {'Stop-B':>8} {'Sep G-B':>8}")
    print("  " + "-"*30)
    for tf in ALL_TFS:
        col = f"biz_{tf}"
        if col not in df.columns:
            continue
        g  = good[col].median()  if len(good)  > 0 else np.nan
        bb = bad_b[col].median() if len(bad_b) > 0 else np.nan
        sep = g - bb if not np.isnan(g) and not np.isnan(bb) else np.nan
        lbl = {1:"1m",3:"3m",5:"5m",7:"7m",10:"10m",15:"15m",
               30:"30m",45:"45m",60:"60m",120:"2H",180:"3H",240:"4H",360:"6H"}.get(tf,"?")
        print(f"  {lbl:<8} {g:>8.1f} {bb:>8.1f} {sep:>+8.1f}")


def main():
    print("="*65)
    print("  Entry Invalidation Analysis")
    print("  Oscillator state at entry — Good vs Early Stop")
    print("="*65)

    print("\nLoading data...")
    osc = load_data()
    print(f"  {len(osc):,} bars  |  {osc.index[0].date()} → {osc.index[-1].date()}")

    for side in ["long", "short"]:
        print(f"\n{'='*65}")
        print(f"  Extracting features — {side.upper()}")
        print(f"{'='*65}")
        df = extract_features(osc, side=side)
        df.to_csv(f"{OUT_DIR}/features_{side}.csv", index=False)

        print(f"\n  Plotting TF oscillator values (fast) ...")
        plot_tf_comparison(df, side, "fast",  "Fast oscillator at entry",
                           f"{OUT_DIR}/tf_fast_{side}.png", ylim=(0, 75))

        print(f"  Plotting TF OS depth ...")
        plot_tf_comparison(df, side, "depth", "OS depth at entry  (35 - fast)",
                           f"{OUT_DIR}/tf_depth_{side}.png", ylim=(-40, 40))

        print(f"  Plotting bars-in-zone ...")
        plot_tf_comparison(df, side, "biz",   "Bars in OS zone at entry",
                           f"{OUT_DIR}/tf_biz_{side}.png", ylim=(0, 300))

        print(f"  Plotting fast-slow divergence ...")
        plot_tf_comparison(df, side, "div",   "Fast-slow divergence at entry",
                           f"{OUT_DIR}/tf_div_{side}.png", ylim=(-30, 10))

        print(f"  Plotting oscillator heatmap ...")
        plot_group_heatmap(df, side, f"{OUT_DIR}/heatmap_{side}.png")

        print(f"  Plotting feature importance ...")
        plot_feature_importance(df, side, f"{OUT_DIR}/feature_importance_{side}.png")

        print_separation_table(df, side)

    print(f"\nOutputs: {OUT_DIR}/")


if __name__ == "__main__":
    main()
