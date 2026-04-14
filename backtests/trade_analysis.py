"""
trade_analysis.py — Deep comparative feature analysis: cascade successes vs failures.

At every trade entry bar we extract every measurable state variable:

  Oscillator (all 13 TFs):
    fast, slow (SMA3 of fast), divergence (fast-slow), OS depth (35-fast),
    2-bar slope, slope acceleration, bars-in-zone, episode age

  Directional / trend (15m, 1H, 4H, 6H):
    ADX(14), +DI(14), -DI(14), DI spread (+DI - -DI)

  Price context (15m, 1H, 4H, 6H):
    Fibonacci position in recent 100-bar range (0=low, 1=high)
    Distance to nearest key Fib level (0.236, 0.382, 0.5, 0.618, 0.786)
    ATR as % of price

  Cross-TF alignment:
    Fraction of each group's TFs currently in OS zone
    Global alignment score (all 13 TFs)
    Average macro depth (D+Macro group)

  Momentum:
    1H / 4H / 1D price return from current close

Outcome buckets:
  MACRO  — reached Macro target (n≈31, the winners)
  MID_D  — reached D target but not Macro (n≈25)
  MID_C  — reached C target but not D (n≈38)
  FAILED — never graduated past B (n≈50, the losers)

Analysis:
  1. Per-feature: Cohen's d + Mann-Whitney U + AUC-ROC (MACRO vs FAILED)
  2. Random Forest (MACRO vs FAILED): 5-fold CV AUC, feature importance
  3. Shallow decision tree: interpretable entry/exit rules
  4. Optimal threshold finder: per feature, threshold maximising MACRO rate
  5. Combined multi-filter: what WR do we get stacking top-3 filters?

Outputs: ./output/trade_analysis/
  feature_importance.png   — Cohen's d + AUC ranked bar chart
  rf_importance.png        — RF multi-variate feature importance
  violin_top20.png         — top-20 feature violin distributions
  scatter_matrix.png       — top-5 feature pair scatter matrix
  heatmap_features.png     — z-scored median heatmap (feature × outcome)
  thresholds.png           — outcome composition at each threshold filter
  decision_rules.txt       — decision tree entry rules
  feature_table.csv        — full stats for every feature
"""

import os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).parent))
from cascade_backtest import (
    load_data, build_group_signals, run_cascade,
    GROUPS, GROUP_ORDER, OSC_OS, OSC_OB, _compute_atr
)

OUT_DIR = "./output/trade_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

ALL_TFS     = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
STRUCT_TFS  = [15, 60, 240, 360]   # 15m, 1H, 4H, 6H — for ADX/DI/Fib

OUTCOME_MAP   = {"B": "FAILED", "C": "MID_C", "D": "MID_D", "Macro": "MACRO"}
OUTCOME_ORDER = ["MACRO", "MID_D", "MID_C", "FAILED"]
COLOURS       = {"MACRO": "#2ecc71", "MID_D": "#3498db", "MID_C": "#e67e22", "FAILED": "#e74c3c"}


# ══════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════

def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    n1, n2 = len(a), len(b)
    sp = np.sqrt(((n1-1)*a.std()**2 + (n2-1)*b.std()**2) / (n1+n2-2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


def auc_single(vals, binary_labels):
    """AUC-ROC for one feature. Returns max(auc, 1-auc) so direction doesn't matter."""
    try:
        from sklearn.metrics import roc_auc_score
        a = roc_auc_score(binary_labels, vals)
        return max(a, 1 - a)
    except Exception:
        return 0.5


def compute_biz(in_zone_bool):
    """Consecutive bars in zone up to current bar (vectorised-ish)."""
    arr = in_zone_bool.values.astype(bool)
    out = np.zeros(len(arr), dtype=float)
    cnt = 0
    for i, v in enumerate(arr):
        cnt = cnt + 1 if v else 0
        out[i] = cnt
    return pd.Series(out, index=in_zone_bool.index)


def resample_ohlc(close_1m, tf_min):
    return close_1m.resample(f"{tf_min}min", label="right", closed="right").agg(
        high="max", low="min", close="last"
    ).dropna()


def compute_adx_di(ohlc, period=14):
    h, l, c = ohlc["high"], ohlc["low"], ohlc["close"]
    pc, ph, pl = c.shift(1), h.shift(1), l.shift(1)
    tr   = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    up   = h - ph
    dn   = pl - l
    pdm  = pd.Series(np.where((up > dn) & (up > 0), up.values, 0.0), index=ohlc.index)
    mdm  = pd.Series(np.where((dn > up) & (dn > 0), dn.values, 0.0), index=ohlc.index)
    atr  = tr.ewm(span=period, adjust=False).mean().clip(lower=1e-9)
    pdi  = 100 * pdm.ewm(span=period, adjust=False).mean() / atr
    mdi  = 100 * mdm.ewm(span=period, adjust=False).mean() / atr
    dx   = 100 * (pdi - mdi).abs() / (pdi + mdi).clip(lower=1e-9)
    adx  = dx.ewm(span=period, adjust=False).mean()
    return adx, pdi, mdi


def tf_label(tf_min):
    return f"{tf_min}m" if tf_min < 60 else f"{tf_min//60}h"


# ══════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════

def build_all_features(close, osc):
    """Pre-compute every feature as a full 1m-indexed Series."""
    feat = {}

    # ── Oscillator features per TF ─────────────────────────
    print("  [1/4] Oscillator features (all 13 TFs)...")
    for tf in ALL_TFS:
        col = f"fast_{tf}m"
        if col not in osc.columns:
            continue
        fast  = osc[col]
        slow  = fast.rolling(3).mean()
        slp   = fast - fast.shift(2)          # 2-bar slope
        accel = slp - slp.shift(1)            # slope acceleration
        in_os = fast < OSC_OS

        feat[f"fast_{tf}m"]        = fast
        feat[f"slow_{tf}m"]        = slow
        feat[f"div_{tf}m"]         = fast - slow           # +ve = fast above slow
        feat[f"depth_{tf}m"]       = OSC_OS - fast         # bigger = deeper oversold
        feat[f"slope_{tf}m"]       = slp
        feat[f"slope_accel_{tf}m"] = accel
        feat[f"biz_{tf}m"]         = compute_biz(in_os)    # bars in OS zone

    # ── ADX / +DI / -DI on structural TFs ──────────────────
    print("  [2/4] ADX / DI features (15m, 1H, 4H, 6H)...")
    for tf_min in STRUCT_TFS:
        ohlc = resample_ohlc(close, tf_min)
        adx, pdi, mdi = compute_adx_di(ohlc)
        lbl = tf_label(tf_min)

        for name, s in [("adx", adx), ("pdi", pdi), ("mdi", mdi)]:
            feat[f"{name}_{lbl}"] = s.reindex(close.index, method="ffill")
        feat[f"di_spread_{lbl}"] = (pdi - mdi).reindex(close.index, method="ffill")
        # DI ratio: how dominant is one side
        feat[f"di_ratio_{lbl}"]  = (pdi / (mdi + 1e-9)).reindex(close.index, method="ffill").clip(0, 10)

    # ── Fibonacci / price context ───────────────────────────
    print("  [3/4] Fibonacci position + price context...")
    FIB_LEVELS = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    for tf_min in STRUCT_TFS:
        ohlc = resample_ohlc(close, tf_min)
        lbl  = tf_label(tf_min)
        lb   = 100  # lookback bars of this TF

        rh = ohlc["high"].rolling(lb).max()
        rl = ohlc["low"].rolling(lb).min()
        rng = (rh - rl).clip(lower=1e-9)
        fib = (ohlc["close"] - rl) / rng   # 0 = at low, 1 = at high

        feat[f"fib_{lbl}"]      = fib.reindex(close.index, method="ffill")
        # Distance to nearest key Fib level
        fib_dist = fib.apply(
            lambda x: min(abs(x - fl) for fl in FIB_LEVELS) if not np.isnan(x) else np.nan
        )
        feat[f"fib_dist_{lbl}"] = fib_dist.reindex(close.index, method="ffill")

    # ATR% (current volatility relative to price)
    atr = _compute_atr(close)
    feat["atr_pct"] = (atr / close * 100).clip(upper=10)

    # Price momentum at different lookbacks
    for lb_min in [60, 240, 1440]:
        feat[f"mom_{lb_min}m"] = (close / close.shift(lb_min) - 1) * 100

    # ── Cross-TF alignment scores ───────────────────────────
    print("  [4/4] Cross-TF alignment scores...")
    for gname, tfs in GROUPS.items():
        cols = [(osc[f"fast_{tf}m"] < OSC_OS).astype(float)
                for tf in tfs if f"fast_{tf}m" in osc.columns]
        if cols:
            feat[f"align_{gname}"] = pd.concat(cols, axis=1).mean(axis=1)

    all_os = [(osc[f"fast_{tf}m"] < OSC_OS).astype(float)
              for tf in ALL_TFS if f"fast_{tf}m" in osc.columns]
    feat["global_align"] = pd.concat(all_os, axis=1).mean(axis=1)

    # Average OS depth across macro-level TFs (D + Macro group)
    macro_tfs   = GROUPS["D"] + GROUPS["Macro"]
    macro_depths = [(OSC_OS - osc[f"fast_{tf}m"]).clip(lower=0)
                    for tf in macro_tfs if f"fast_{tf}m" in osc.columns]
    if macro_depths:
        feat["macro_depth_avg"] = pd.concat(macro_depths, axis=1).mean(axis=1)

    # Average fast across each group (structural position of each group)
    for gname, tfs in GROUPS.items():
        cols = [osc[f"fast_{tf}m"] for tf in tfs if f"fast_{tf}m" in osc.columns]
        if cols:
            feat[f"fast_avg_{gname}"] = pd.concat(cols, axis=1).mean(axis=1)

    return feat


# ══════════════════════════════════════════════
# FEATURE EXTRACTION AT ENTRY BARS
# ══════════════════════════════════════════════

def extract_trade_features(trades_df, features, close):
    print(f"  Extracting {len(features)} features at {len(trades_df)} entry bars...")
    rows = []
    fname_list = list(features.keys())

    for _, tr in trades_df.iterrows():
        i = int(tr["entry_bar"])
        outcome = OUTCOME_MAP.get(tr["final_target"], "FAILED")
        row = {
            "outcome"     : outcome,
            "entry_bar"   : i,
            "hold_bars"   : tr["hold_bars"],
            "net_bps"     : tr["net_bps"],
            "exit_type"   : tr["exit_type"],
            "final_target": tr["final_target"],
        }
        for fn, fs in features.items():
            try:
                row[fn] = float(fs.iloc[i])
            except Exception:
                row[fn] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    return df, fname_list


# ══════════════════════════════════════════════
# STATISTICAL ANALYSIS
# ══════════════════════════════════════════════

def compute_stats(trade_df, fname_list):
    macro  = trade_df[trade_df["outcome"] == "MACRO"]
    failed = trade_df[trade_df["outcome"] == "FAILED"]

    mf = trade_df[trade_df["outcome"].isin(["MACRO","FAILED"])].copy()
    mf["label"] = (mf["outcome"] == "MACRO").astype(int)

    rows = []
    for fn in fname_list:
        mv = macro[fn].dropna().values
        fv = failed[fn].dropna().values
        if len(mv) < 3 or len(fv) < 3:
            continue

        cd = cohens_d(mv, fv)
        try:
            _, pv = sp_stats.mannwhitneyu(mv, fv, alternative="two-sided")
        except Exception:
            pv = 1.0

        mf_sub = mf[[fn, "label"]].dropna()
        auc = auc_single(mf_sub[fn].values, mf_sub["label"].values) if len(mf_sub) > 5 else 0.5

        rows.append({
            "feature"       : fn,
            "cohens_d"      : cd,
            "abs_d"         : abs(cd),
            "p_val"         : pv,
            "auc"           : auc,
            "median_macro"  : np.nanmedian(mv),
            "median_failed" : np.nanmedian(fv),
            "mean_macro"    : np.nanmean(mv),
            "mean_failed"   : np.nanmean(fv),
        })

    return pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════
# MACHINE LEARNING
# ══════════════════════════════════════════════

def run_rf(trade_df, fname_list):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import roc_auc_score
    except ImportError:
        print("  sklearn not available — skipping RF")
        return None, None

    mf = trade_df[trade_df["outcome"].isin(["MACRO","FAILED"])].copy()
    X  = mf[fname_list].fillna(mf[fname_list].median())
    y  = (mf["outcome"] == "MACRO").astype(int)
    if len(y) < 20:
        return None, None

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = []
    for tr_idx, te_idx in cv.split(Xs, y):
        rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3,
                                    class_weight="balanced", random_state=42)
        rf.fit(Xs[tr_idx], y.iloc[tr_idx])
        cv_aucs.append(roc_auc_score(y.iloc[te_idx], rf.predict_proba(Xs[te_idx])[:,1]))

    print(f"    RF 5-fold CV AUC: {np.mean(cv_aucs):.3f} ± {np.std(cv_aucs):.3f}")

    rf_full = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=2,
                                     class_weight="balanced", random_state=42)
    rf_full.fit(Xs, y)
    imp = pd.Series(rf_full.feature_importances_, index=fname_list).sort_values(ascending=False)
    return rf_full, imp


def run_dtree(trade_df, top_features):
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
    except ImportError:
        return
    mf = trade_df[trade_df["outcome"].isin(["MACRO","FAILED"])].copy()
    X  = mf[top_features].fillna(mf[top_features].median())
    y  = (mf["outcome"] == "MACRO").astype(int)
    if len(y) < 15:
        return
    dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=4,
                                 class_weight="balanced", random_state=42)
    dt.fit(X, y)
    rules = export_text(dt, feature_names=list(top_features))
    path  = f"{OUT_DIR}/decision_rules.txt"
    with open(path, "w") as f:
        f.write("Decision Tree — MACRO vs FAILED\n" + "="*50 + "\n")
        f.write(rules)
        f.write("\n\nInterpretation:\n")
        f.write("  Each leaf shows class (0=FAILED, 1=MACRO) and sample counts.\n")
        f.write("  Read top-down: conditions that lead to MACRO nodes are entry filters.\n")
        f.write("  Conditions that lead to FAILED nodes are invalidation signals.\n")
    print(f"    Decision rules → {path}")


# ══════════════════════════════════════════════
# THRESHOLD ANALYSIS
# ══════════════════════════════════════════════

def threshold_analysis(trade_df, top_features):
    """For each feature, find direction + threshold that maximises (MACRO+MID_D) rate."""
    results = []
    for fn in top_features:
        col = trade_df[fn].dropna()
        thresholds = np.percentile(col, np.linspace(10, 90, 17))

        best = {"t": None, "dir": ">", "good_rate": 0, "n": 0}
        for t in thresholds:
            for direction in [">", "<"]:
                mask = (trade_df[fn] >= t) if direction == ">" else (trade_df[fn] <= t)
                sub  = trade_df[mask]
                n    = len(sub)
                if n < 8:
                    continue
                good = sub["outcome"].isin(["MACRO","MID_D"]).mean()
                if good > best["good_rate"]:
                    best = {"t": t, "dir": direction, "good_rate": good, "n": n}

        if best["t"] is None:
            continue

        mask   = (trade_df[fn] >= best["t"]) if best["dir"] == ">" else (trade_df[fn] <= best["t"])
        sub    = trade_df[mask]
        od     = sub["outcome"].value_counts(normalize=True)
        results.append({
            "feature"    : fn,
            "dir"        : best["dir"],
            "threshold"  : best["t"],
            "n"          : best["n"],
            "pct_kept"   : best["n"] / len(trade_df) * 100,
            "macro_rate" : od.get("MACRO", 0) * 100,
            "good_rate"  : best["good_rate"] * 100,
            "failed_rate": od.get("FAILED", 0) * 100,
        })

    return pd.DataFrame(results).sort_values("good_rate", ascending=False).reset_index(drop=True)


def combined_filter_test(trade_df, threshold_df, n_filters=3):
    """Stack the top N threshold filters and show resulting WR."""
    print(f"\n  Combined filter ({n_filters} stacked):")
    mask = pd.Series(True, index=trade_df.index)
    for _, row in threshold_df.head(n_filters).iterrows():
        fn, t, d = row["feature"], row["threshold"], row["dir"]
        m = (trade_df[fn] >= t) if d == ">" else (trade_df[fn] <= t)
        mask = mask & m
    sub = trade_df[mask]
    if len(sub) == 0:
        print("    No trades pass all filters")
        return
    od  = sub["outcome"].value_counts()
    wr  = sub["outcome"].isin(["MACRO","MID_D"]).mean() * 100
    print(f"    Trades remaining: {len(sub)} / {len(trade_df)}")
    print(f"    Outcome: " + "  ".join(f"{o}={od.get(o,0)}" for o in OUTCOME_ORDER))
    print(f"    Good rate (MACRO+D): {wr:.0f}%")


# ══════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════

DARK = "#0d1117"
PANEL = "#161b22"

def _dark_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#ccc", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")


def plot_feature_importance(stats_df, rf_imp=None):
    top25 = stats_df.head(25)
    ncols = 2 if rf_imp is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(10*ncols, 11))
    if ncols == 1:
        axes = [axes]
    fig.patch.set_facecolor(DARK)

    # Cohen's d panel
    ax = axes[0]
    _dark_ax(ax)
    cols = ["#2ecc71" if d > 0 else "#e74c3c" for d in top25["cohens_d"]]
    ax.barh(range(len(top25)), top25["cohens_d"], color=cols, alpha=0.85)
    ax.set_yticks(range(len(top25)))
    ax.set_yticklabels(top25["feature"], fontsize=7, color="#ccc")
    ax.invert_yaxis()
    ax.axvline(0, color="#555", lw=0.7)
    ax.set_xlabel("Cohen's d  (MACRO − FAILED)\n+ve = MACRO has higher value", color="#aaa", fontsize=8)
    ax.set_title("Feature Separation: Cohen's d\n(green=MACRO higher  red=MACRO lower)",
                 color="white", fontsize=10)
    for i, (_, row) in enumerate(top25.iterrows()):
        sig = "***" if row["p_val"] < 0.001 else ("**" if row["p_val"] < 0.01 else
              ("*" if row["p_val"] < 0.05 else ""))
        ax.text(row["cohens_d"] + 0.01*np.sign(row["cohens_d"]), i,
                f'AUC={row["auc"]:.2f}{sig}', va="center", fontsize=5.5, color="#aaa")
    ax.grid(True, alpha=0.12, axis="x")

    # RF importance panel
    if rf_imp is not None:
        ax = axes[1]
        _dark_ax(ax)
        top_rf = rf_imp.head(25)
        cols_rf = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_rf)))[::-1]
        ax.barh(range(len(top_rf)), top_rf.values, color=cols_rf, alpha=0.85)
        ax.set_yticks(range(len(top_rf)))
        ax.set_yticklabels(top_rf.index, fontsize=7, color="#ccc")
        ax.invert_yaxis()
        ax.set_xlabel("Gini importance (500 trees)", color="#aaa", fontsize=8)
        ax.set_title("Random Forest Feature Importance\n(multi-variate, class-balanced)",
                     color="white", fontsize=10)
        ax.grid(True, alpha=0.12, axis="x")

    fig.suptitle("What Separates Cascade Winners from Losers?", color="white", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, "feature_importance.png")


def plot_violin_top(trade_df, feat_list, n=20):
    feats  = feat_list[:n]
    n_cols = 4
    n_rows = (len(feats) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.5*n_rows))
    fig.patch.set_facecolor(DARK)
    axes = np.array(axes).flatten()
    for ax in axes:
        _dark_ax(ax)

    for idx, feat in enumerate(feats):
        ax   = axes[idx]
        data = [trade_df[trade_df["outcome"] == o][feat].dropna().values
                for o in OUTCOME_ORDER]
        pres = [(d, o) for d, o in zip(data, OUTCOME_ORDER) if len(d) >= 2]

        parts = ax.violinplot([d for d,_ in pres], showmedians=True, showextrema=False)
        for pc, (_, o) in zip(parts["bodies"], pres):
            pc.set_facecolor(COLOURS[o])
            pc.set_alpha(0.65)
        parts["cmedians"].set_color("white")
        parts["cmedians"].set_linewidth(1.8)

        ax.set_xticks(range(1, len(pres)+1))
        ax.set_xticklabels([o[:5] for _,o in pres], fontsize=5.5, color="#ccc")
        ax.set_title(feat, fontsize=6.5, color="white", pad=3)
        ax.grid(True, alpha=0.1, lw=0.5)

    for idx in range(len(feats), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Feature Distributions by Cascade Outcome\n"
                 "green=MACRO  blue=MID_D  orange=MID_C  red=FAILED",
                 color="white", fontsize=11, y=1.01)
    plt.tight_layout()
    _save(fig, "violin_top20.png")


def plot_scatter_matrix(trade_df, feat_list, n=5):
    feats = feat_list[:n]
    fig, axes = plt.subplots(n, n, figsize=(14, 14))
    fig.patch.set_facecolor(DARK)

    alpha_m = {"MACRO": 0.85, "MID_D": 0.5, "MID_C": 0.4, "FAILED": 0.65}
    sizes_m = {"MACRO": 35, "MID_D": 15, "MID_C": 12, "FAILED": 20}

    for i, fy in enumerate(feats):
        for j, fx in enumerate(feats):
            ax = axes[i][j]
            ax.set_facecolor("#0a0e14")
            for sp in ax.spines.values():
                sp.set_edgecolor("#222")
            ax.tick_params(colors="#555", labelsize=5)

            if i == j:
                # Diagonal: KDE for MACRO and FAILED
                for o in ["MACRO", "FAILED"]:
                    vals = trade_df[trade_df["outcome"] == o][fx].dropna()
                    if len(vals) > 3:
                        from scipy.stats import gaussian_kde
                        kde = gaussian_kde(vals)
                        xr  = np.linspace(vals.quantile(0.01), vals.quantile(0.99), 200)
                        ax.plot(xr, kde(xr), color=COLOURS[o], lw=1.4, alpha=0.9)
                ax.set_title(fx, color="white", fontsize=5.5)
            else:
                for o in OUTCOME_ORDER:
                    sub = trade_df[trade_df["outcome"] == o]
                    ax.scatter(sub[fx], sub[fy], c=COLOURS[o],
                               alpha=alpha_m[o], s=sizes_m[o], linewidths=0)

            if j == 0:
                ax.set_ylabel(fy, fontsize=5, color="#888")
            if i == n-1:
                ax.set_xlabel(fx, fontsize=5, color="#888")

    fig.suptitle("Top Feature Pair Scatter Matrix\n"
                 "Diagonal: KDE (MACRO vs FAILED)  |  Off-diagonal: all outcomes",
                 color="white", fontsize=10, y=1.01)
    plt.tight_layout()
    _save(fig, "scatter_matrix.png")


def plot_heatmap(trade_df, feat_list, n=30):
    feats = feat_list[:n]
    mat   = np.full((len(feats), len(OUTCOME_ORDER)), np.nan)

    for i, feat in enumerate(feats):
        for j, o in enumerate(OUTCOME_ORDER):
            vals = trade_df[trade_df["outcome"] == o][feat].dropna()
            if len(vals) > 0:
                mat[i, j] = np.nanmedian(vals)

    # Z-score per row (feature)
    rm   = np.nanmean(mat, axis=1, keepdims=True)
    rs   = np.nanstd(mat, axis=1, keepdims=True)
    matz = (mat - rm) / (rs + 1e-9)

    fig, ax = plt.subplots(figsize=(7, 13))
    fig.patch.set_facecolor(DARK)
    ax.set_facecolor(DARK)
    im = ax.imshow(matz, cmap="RdYlGn", aspect="auto", vmin=-2.2, vmax=2.2)

    ax.set_xticks(range(len(OUTCOME_ORDER)))
    ax.set_xticklabels(OUTCOME_ORDER, color="white", fontsize=10)
    ax.set_yticks(range(n))
    ax.set_yticklabels(feats, color="#ccc", fontsize=6.5)

    for i in range(len(feats)):
        for j in range(len(OUTCOME_ORDER)):
            v = mat[i, j]
            if not np.isnan(v):
                txt_col = "black" if abs(matz[i,j]) < 1.2 else "white"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=5, color=txt_col)

    plt.colorbar(im, ax=ax, shrink=0.35, label="Z-score vs row mean")
    ax.set_title("Feature Medians × Outcome  (z-scored)\nGreen = higher  Red = lower",
                 color="white", fontsize=10, pad=8)
    plt.tight_layout()
    _save(fig, "heatmap_features.png")


def plot_thresholds(trade_df, thresh_df, n=12):
    top  = thresh_df.head(n)
    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                             gridspec_kw={"height_ratios": [2.5, 1]})
    fig.patch.set_facecolor(DARK)
    for ax in axes:
        _dark_ax(ax)

    x = np.arange(len(top))
    w = 0.55
    bottoms = np.zeros(len(top))

    for o in OUTCOME_ORDER:
        rates = []
        for _, row in top.iterrows():
            fn, t, d = row["feature"], row["threshold"], row["dir"]
            sub  = trade_df[trade_df[fn] >= t] if d == ">" else trade_df[trade_df[fn] <= t]
            rates.append((sub["outcome"] == o).mean() * 100 if len(sub) > 0 else 0)
        axes[0].bar(x, rates, w, bottom=bottoms, color=COLOURS[o],
                    alpha=0.85, label=o)
        bottoms += np.array(rates)

    # Baseline good rate line
    baseline_good = trade_df["outcome"].isin(["MACRO","MID_D"]).mean() * 100
    axes[0].axhline(baseline_good, color="white", lw=0.9, ls="--", alpha=0.5,
                    label=f"Baseline good {baseline_good:.0f}%")

    labels = [f'{r["feature"]}\n{r["dir"]}{r["threshold"]:.2f}  ({r["pct_kept"]:.0f}% kept)'
              for _, r in top.iterrows()]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=5.5, color="#ccc", rotation=30, ha="right")
    axes[0].set_ylabel("Outcome %", color="#aaa", fontsize=8)
    axes[0].set_title("Outcome Composition Passing Each Threshold Filter",
                      color="white", fontsize=10)
    axes[0].legend(facecolor="#1a1a2e", edgecolor="#333", labelcolor="white", fontsize=7)
    axes[0].set_ylim(0, 115)

    # Good-rate delta vs baseline
    deltas = [row["good_rate"] - baseline_good for _, row in top.iterrows()]
    colours = ["#2ecc71" if d > 0 else "#e74c3c" for d in deltas]
    axes[1].bar(x, deltas, w, color=colours, alpha=0.85)
    axes[1].axhline(0, color="#555", lw=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r["feature"] for _, r in top.iterrows()],
                             fontsize=6, color="#ccc", rotation=30, ha="right")
    axes[1].set_ylabel("Good rate Δ vs baseline", color="#aaa", fontsize=8)
    axes[1].set_title("Lift Over Baseline", color="white", fontsize=9)

    plt.tight_layout()
    _save(fig, "thresholds.png")


def _save(fig, name):
    path = f"{OUT_DIR}/{name}"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  Deep Trade Feature Analysis — Cascade Winners vs Losers")
    print("=" * 70)

    # ── Load + run cascade ──────────────────────────────────
    print("\n[1/7] Loading data + running cascade backtest...")
    close, osc, atr_df = load_data()
    os_curls, ob_curls, os_frac = build_group_signals(osc)
    trades_df = run_cascade(
        "A", close, atr_df, osc, os_curls, ob_curls, os_frac,
        trail_stop=False, upgrade_strictness=0.0,
    )
    print(f"  {len(close):,} bars | {len(trades_df)} trades")
    for o in OUTCOME_ORDER:
        n = (trades_df["final_target"].map(OUTCOME_MAP) == o).sum()
        print(f"    {o}: {n}")

    # ── Feature engineering ─────────────────────────────────
    print("\n[2/7] Building feature library...")
    features = build_all_features(close, osc)
    print(f"  {len(features)} features built")

    # ── Extract at entry bars ───────────────────────────────
    print("\n[3/7] Extracting features at trade entry bars...")
    trade_df, fname_list = extract_trade_features(trades_df, features, close)
    print(trade_df["outcome"].value_counts().to_string())

    # ── Statistical analysis ────────────────────────────────
    print("\n[4/7] Computing per-feature statistics (Cohen's d, AUC, Mann-Whitney)...")
    stats_df = compute_stats(trade_df, fname_list)
    stats_df.to_csv(f"{OUT_DIR}/feature_table.csv", index=False)

    print(f"\n  Top 25 features by |Cohen's d| (MACRO vs FAILED):")
    print(f"  {'Feature':<30} {'d':>7}  {'AUC':>6}  {'p':>9}  "
          f"{'Med MACRO':>10}  {'Med FAILED':>11}")
    print("  " + "─"*78)
    for _, r in stats_df.head(25).iterrows():
        sig = "***" if r["p_val"] < 0.001 else ("**" if r["p_val"] < 0.01 else
              ("*"  if r["p_val"] < 0.05  else "   "))
        print(f"  {r['feature']:<30} {r['cohens_d']:>+7.3f}  {r['auc']:>6.3f}  "
              f"{r['p_val']:>8.4f}{sig}  {r['median_macro']:>10.2f}  {r['median_failed']:>11.2f}")

    # ── Random Forest ───────────────────────────────────────
    print("\n[5/7] Random Forest (MACRO vs FAILED)...")
    _, rf_imp = run_rf(trade_df, fname_list)

    # ── Threshold analysis ──────────────────────────────────
    print("\n[6/7] Threshold analysis...")
    top20 = stats_df["feature"].head(20).tolist()
    thresh_df = threshold_analysis(trade_df, top20)

    print(f"\n  Actionable filters (baseline: MACRO={( trade_df['outcome']=='MACRO').mean()*100:.0f}%  "
          f"Good={trade_df['outcome'].isin(['MACRO','MID_D']).mean()*100:.0f}%  "
          f"Failed={( trade_df['outcome']=='FAILED').mean()*100:.0f}%):")
    print(f"  {'Feature':<30} {'Rule':<22} {'N':>4}  {'Kept%':>6}  "
          f"{'MACRO%':>7}  {'Good%':>6}  {'Failed%':>8}")
    print("  " + "─"*88)
    for _, r in thresh_df.head(12).iterrows():
        print(f"  {r['feature']:<30} {r['dir']}{r['threshold']:>10.3f}          "
              f"{r['n']:>4}  {r['pct_kept']:>5.0f}%  {r['macro_rate']:>6.0f}%  "
              f"{r['good_rate']:>5.0f}%  {r['failed_rate']:>7.0f}%")

    combined_filter_test(trade_df, thresh_df, n_filters=3)

    # Decision tree
    print("\n  Fitting decision tree on top 10 features...")
    run_dtree(trade_df, top20[:10])

    # ── Plots ───────────────────────────────────────────────
    print("\n[7/7] Generating plots...")
    plot_feature_importance(stats_df, rf_imp)
    plot_violin_top(trade_df, stats_df["feature"].tolist())
    plot_scatter_matrix(trade_df, stats_df["feature"].head(5).tolist())
    plot_heatmap(trade_df, stats_df["feature"].head(30).tolist())
    plot_thresholds(trade_df, thresh_df)

    print(f"\nAll outputs → {OUT_DIR}/")
    print("=" * 70)
