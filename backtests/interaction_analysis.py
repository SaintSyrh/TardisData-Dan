"""
Interaction & confluence analysis — finds complex multi-indicator relationships.

Goes beyond marginal IC to discover:
  1. Mutual Information   — non-linear dependency (catches what Spearman misses)
  2. Pairwise Conditional IC — does feature A's edge improve when feature B is also aligned?
  3. Decision Tree Rules  — automatic discovery of 3-4 way combinations with exact thresholds
  4. Interaction Heatmap  — top features × top features: who amplifies who?

Usage:
    python interaction_analysis.py --tf 15,45,60,120,180,240 --horizon 180
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import QuantileTransformer

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

sys.path.insert(0, str(Path(__file__).parent))
from fast_mtf import compute_all
from correlate import load_trades, compute_forward_returns
from deep_compare import build_features


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def spearman_ic(x: pd.Series, y: pd.Series) -> float:
    """Fast Spearman IC via rank → Pearson."""
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 100:
        return np.nan
    rx = valid.iloc[:, 0].rank()
    ry = valid.iloc[:, 1].rank()
    corr = np.corrcoef(rx, ry)[0, 1]
    return float(corr)


def top_features_by_ic(feat_df: pd.DataFrame, ret: pd.Series, n: int = 20) -> list[str]:
    """Return top N features by absolute Spearman IC with ret."""
    aligned = feat_df.join(ret.rename("_ret"), how="inner").dropna(subset=["_ret"])
    ranked = aligned.rank()
    corr = ranked.corr()["_ret"].drop("_ret").dropna()
    return corr.abs().sort_values(ascending=False).head(n).index.tolist()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Mutual Information
# ═══════════════════════════════════════════════════════════════════════════════

def compute_mutual_info(feat_df: pd.DataFrame, ret: pd.Series, top_n: int = 40) -> pd.Series:
    """
    Mutual information between each feature and the forward return.
    MI is non-parametric — it catches non-linear, non-monotonic relationships
    that Spearman rank correlation completely misses.
    """
    aligned = feat_df.join(ret.rename("_ret"), how="inner").dropna()
    X = aligned.drop(columns=["_ret"]).fillna(0)
    y = aligned["_ret"]

    # Discretize continuous features for MI estimation
    mi = mutual_info_regression(X, y, n_neighbors=5, random_state=42)
    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
    return mi_series.head(top_n)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Pairwise Conditional IC
# ═══════════════════════════════════════════════════════════════════════════════

def compute_pairwise_conditional_ic(
    feat_df: pd.DataFrame,
    ret: pd.Series,
    top_features: list[str],
) -> pd.DataFrame:
    """
    For each pair (A, B) of top features:
      - Split rows into B_low (bottom 33%) and B_high (top 33%)
      - Compute IC of A in each half
      - Interaction = IC(A | B_high) - IC(A | B_low)
      - Positive = A's edge improves when B is also aligned (they amplify each other)
      - Negative = A's edge is diluted when B is high (they're redundant or conflicting)

    Returns a square matrix: rows = feature A, cols = conditioning feature B
    Values = IC(A | B_high) [upper triangle] and IC(A | B_low) [lower triangle]
    Diagonal = unconditional IC
    """
    aligned = feat_df[top_features].join(ret.rename("_ret"), how="inner").dropna()
    ret_col = aligned["_ret"]

    # Unconditional IC
    uncond = {}
    for f in top_features:
        uncond[f] = spearman_ic(aligned[f], ret_col)

    # Pairwise: IC(A | B in top/bottom third)
    high_ic  = pd.DataFrame(index=top_features, columns=top_features, dtype=float)
    low_ic   = pd.DataFrame(index=top_features, columns=top_features, dtype=float)
    delta_ic = pd.DataFrame(index=top_features, columns=top_features, dtype=float)

    q33 = aligned[top_features].quantile(0.33)
    q67 = aligned[top_features].quantile(0.67)

    for b in top_features:
        mask_high = aligned[b] >= q67[b]
        mask_low  = aligned[b] <= q33[b]

        for a in top_features:
            if a == b:
                high_ic.loc[a, b]  = uncond[a]
                low_ic.loc[a, b]   = uncond[a]
                delta_ic.loc[a, b] = 0.0
                continue

            ic_high = spearman_ic(aligned.loc[mask_high, a], ret_col[mask_high])
            ic_low  = spearman_ic(aligned.loc[mask_low,  a], ret_col[mask_low])

            high_ic.loc[a, b]  = ic_high
            low_ic.loc[a, b]   = ic_low
            # Delta: does B being high amplify A's IC relative to B being low?
            if not np.isnan(ic_high) and not np.isnan(ic_low):
                delta_ic.loc[a, b] = ic_high - ic_low
            else:
                delta_ic.loc[a, b] = np.nan

    return high_ic.astype(float), low_ic.astype(float), delta_ic.astype(float), uncond


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Decision Tree Rule Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def fit_decision_tree(
    feat_df: pd.DataFrame,
    ret: pd.Series,
    top_features: list[str],
    max_depth: int = 4,
    min_samples_leaf_pct: float = 0.005,
) -> tuple[DecisionTreeRegressor, pd.DataFrame]:
    """
    Fit a shallow decision tree to predict forward returns from top features.
    The tree splits reveal which combinations of indicators matter most,
    and at what exact thresholds.

    min_samples_leaf_pct: minimum fraction of total samples per leaf
    (avoids overfitting to tiny rare conditions)
    """
    aligned = feat_df[top_features].join(ret.rename("_ret"), how="inner").dropna()
    X = aligned[top_features].fillna(aligned[top_features].median())
    y = aligned["_ret"]

    min_leaf = max(50, int(len(y) * min_samples_leaf_pct))

    tree = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        random_state=42,
    )
    tree.fit(X, y)

    # Extract leaf stats
    leaf_ids = tree.apply(X)
    leaf_preds = tree.predict(X)

    rows = []
    for leaf_id in np.unique(leaf_ids):
        mask = leaf_ids == leaf_id
        subset = y[mask]
        rows.append({
            "leaf_id":   leaf_id,
            "n":         int(mask.sum()),
            "pct":       round(mask.mean() * 100, 2),
            "mean_ret":  round(subset.mean(), 6),
            "ret_bps":   round(subset.mean() * 10_000, 2),
            "std_ret":   round(subset.std(), 6),
            "sharpe":    round(subset.mean() / subset.std(), 4) if subset.std() > 0 else np.nan,
            "win_rate":  round((subset > 0).mean(), 4),
        })

    leaf_df = pd.DataFrame(rows).sort_values("ret_bps", ascending=False)
    return tree, leaf_df


def extract_tree_rules(tree: DecisionTreeRegressor, feature_names: list[str],
                       top_n_leaves: int = 10) -> str:
    """Human-readable rule extraction from decision tree."""
    return export_text(tree, feature_names=feature_names, max_depth=4,
                       decimals=3, show_weights=True)


def extract_leaf_paths(tree: DecisionTreeRegressor, feature_names: list[str]) -> list[dict]:
    """
    Extract the decision path (rules) leading to each leaf node.
    Returns list of dicts: {leaf_id, rules (list of strings), n_samples, mean_value}
    """
    children_left  = tree.tree_.children_left
    children_right = tree.tree_.children_right
    feature        = tree.tree_.feature
    threshold      = tree.tree_.threshold
    n_samples      = tree.tree_.n_node_samples
    values         = tree.tree_.value

    leaves = []

    def recurse(node, rules):
        if children_left[node] == children_right[node]:  # leaf
            leaves.append({
                "leaf_id":    node,
                "rules":      list(rules),
                "n_samples":  int(n_samples[node]),
                "mean_ret":   float(values[node][0][0]),
                "ret_bps":    round(float(values[node][0][0]) * 10_000, 2),
            })
            return
        feat_name = feature_names[feature[node]]
        thresh    = round(threshold[node], 3)
        recurse(children_left[node],  rules + [f"{feat_name} <= {thresh}"])
        recurse(children_right[node], rules + [f"{feat_name} >  {thresh}"])

    recurse(0, [])
    return sorted(leaves, key=lambda x: abs(x["ret_bps"]), reverse=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Plots
# ═══════════════════════════════════════════════════════════════════════════════

def plot_mi_bar(mi: pd.Series, out_path: str):
    if not HAS_PLOT:
        return
    fig, ax = plt.subplots(figsize=(10, max(5, len(mi) * 0.4)))
    colors = ["#2ca02c" if v > mi.median() else "#aec7e8" for v in mi.values]
    bars = ax.barh(mi.index[::-1], mi.values[::-1], color=colors[::-1], alpha=0.85)
    ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xlabel("Mutual Information with forward return")
    ax.set_title("Non-linear Feature Dependency (Mutual Information)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_delta_ic_heatmap(delta_ic: pd.DataFrame, uncond: dict, out_path: str):
    """
    Delta IC heatmap: how much does feature B (column) amplify feature A (row)?
    Green = B being high amplifies A's edge.
    Red   = B being high dilutes A's edge (they're redundant or opposed).
    Diagonal = 0 by definition.
    """
    if not HAS_PLOT:
        return

    data   = delta_ic.astype(float).values
    labels = delta_ic.index.tolist()
    n      = len(labels)

    vmax = max(0.01, np.nanpercentile(np.abs(data[data != 0]), 90))

    fig, ax = plt.subplots(figsize=(max(8, n * 0.7), max(7, n * 0.6)))
    im = ax.imshow(data, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.02, label="ΔIC (high B) - IC (low B)")

    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Pairwise Interaction: Does column B amplify row A's edge?\n"
                 "Green = amplifies | Red = dilutes | Diagonal = unconditional IC",
                 fontsize=11)

    for r in range(n):
        for c in range(n):
            v = data[r, c]
            if not np.isnan(v) and r != c:
                ax.text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=5.5,
                        color="black" if abs(v) < vmax * 0.6 else "white")
            elif r == c:
                ic_val = uncond.get(labels[r], 0)
                ax.text(c, r, f"IC={ic_val:+.3f}", ha="center", va="center",
                        fontsize=5, color="navy", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_tree_leaf_returns(leaf_df: pd.DataFrame, out_path: str, top_n: int = 20):
    if not HAS_PLOT:
        return
    top = leaf_df.head(top_n // 2)
    bot = leaf_df.tail(top_n // 2)
    combined = pd.concat([top, bot]).sort_values("ret_bps")

    colors = ["#2ca02c" if v > 0 else "#d62728" for v in combined["ret_bps"]]
    fig, ax = plt.subplots(figsize=(10, max(6, len(combined) * 0.5)))
    bars = ax.barh(range(len(combined)), combined["ret_bps"], color=colors, alpha=0.85)
    ax.set_yticks(range(len(combined)))
    ax.set_yticklabels(
        [f"n={r['n']:,} ({r['pct']:.1f}%)" for _, r in combined.iterrows()],
        fontsize=8
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%.1f bps", fontsize=8, padding=3)
    ax.set_xlabel("Mean forward return (bps)")
    ax.set_title("Decision Tree: Best and Worst Leaf Nodes\n(each bar = one discovered rule combination)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_feature_importance(tree: DecisionTreeRegressor, feature_names: list[str], out_path: str):
    if not HAS_PLOT:
        return
    imp = pd.Series(tree.feature_importances_, index=feature_names)
    imp = imp[imp > 0].sort_values()
    colors = ["#2ca02c" if v > imp.median() else "#aec7e8" for v in imp.values]
    fig, ax = plt.subplots(figsize=(9, max(4, len(imp) * 0.4)))
    bars = ax.barh(imp.index, imp.values, color=colors, alpha=0.85)
    ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xlabel("Feature importance (variance explained in tree splits)")
    ax.set_title("Decision Tree: Which Features Drive the Splits?", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Interaction & confluence analysis")
    parser.add_argument("--symbol",      default="BTCUSDT")
    parser.add_argument("--input",       default="")
    parser.add_argument("--output-dir",  default="./output")
    parser.add_argument("--tf",          default="15,45,60,120,180,240")
    parser.add_argument("--horizon",     type=int, default=180,
                        help="Single forward return horizon in minutes (default: 180)")
    parser.add_argument("--top-n",       type=int, default=15,
                        help="Number of top features for pairwise analysis (default: 15)")
    parser.add_argument("--tree-depth",  type=int, default=4,
                        help="Max decision tree depth (default: 4)")
    parser.add_argument("--context-tf",  default="")
    args = parser.parse_args()

    timeframes  = [int(x) for x in args.tf.split(",")]
    sorted_tfs  = sorted(timeframes)
    mid         = len(sorted_tfs) // 2
    context_tfs = [int(x) for x in args.context_tf.split(",")] if args.context_tf else sorted_tfs[mid:]
    horizon_col = f"ret_{args.horizon}m"

    print(f"Timeframes:  {sorted_tfs}m")
    print(f"Horizon:     {args.horizon}m forward return")
    print(f"Top N:       {args.top_n} features for pairwise analysis")

    # ── Load & compute
    input_path = args.input or os.path.join(args.output_dir, f"{args.symbol}_trades_all.csv")
    raw = load_trades(input_path, args.symbol, args.output_dir)
    print(f"  {len(raw):,} bars  |  {raw.index[0].date()} → {raw.index[-1].date()}")

    print("\nComputing indicators + features...")
    ind_df  = compute_all(raw.reset_index(), timeframes).drop(columns=["close"], errors="ignore")
    feat_df = build_features(ind_df, timeframes)
    ret_all = compute_forward_returns(raw["close_price"], [args.horizon])
    ret     = ret_all[horizon_col]
    print(f"  {len(feat_df.columns)} features built")

    out_dir = os.path.join(args.output_dir, "interactions")
    os.makedirs(out_dir, exist_ok=True)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. Mutual Information
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[1] Mutual Information (non-linear dependency)")
    print(f"{'='*60}")
    print("  Computing MI — this finds non-monotonic relationships Spearman misses...")

    mi = compute_mutual_info(feat_df, ret, top_n=40)
    mi.to_csv(os.path.join(out_dir, "mutual_info.csv"), header=["MI"])
    print(f"\n  Top 20 by MI:")
    for feat, val in mi.head(20).items():
        bar = "█" * int(val * 3000)
        print(f"    {feat:40s}  {val:.5f}  {bar}")

    plot_mi_bar(mi.head(30), os.path.join(out_dir, "mutual_info.png"))

    # Check: do MI rankings differ from Spearman?
    top_by_ic = top_features_by_ic(feat_df, ret, n=20)
    top_by_mi = mi.head(20).index.tolist()
    in_mi_not_ic = [f for f in top_by_mi if f not in top_by_ic]
    in_ic_not_mi = [f for f in top_by_ic if f not in top_by_mi]
    print(f"\n  Features in top-20 MI but NOT in top-20 IC (non-linear edge):")
    for f in in_mi_not_ic:
        print(f"    {f}")
    print(f"\n  Features in top-20 IC but NOT in top-20 MI (linear only):")
    for f in in_ic_not_mi:
        print(f"    {f}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. Pairwise Conditional IC
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[2] Pairwise Conditional IC (top {args.top_n} features)")
    print(f"{'='*60}")
    print("  For each pair: does feature B being high amplify feature A's predictive edge?")

    # Use union of top IC and top MI features
    top_ic = top_features_by_ic(feat_df, ret, n=args.top_n)
    top_mi = mi.head(args.top_n).index.tolist()
    top_features = list(dict.fromkeys(top_ic + [f for f in top_mi if f not in top_ic]))[:args.top_n]

    print(f"  Features selected: {top_features}")

    high_ic, low_ic, delta_ic, uncond = compute_pairwise_conditional_ic(feat_df, ret, top_features)
    delta_ic.to_csv(os.path.join(out_dir, "pairwise_delta_ic.csv"))
    high_ic.to_csv(os.path.join(out_dir,  "pairwise_ic_when_b_high.csv"))
    low_ic.to_csv(os.path.join(out_dir,   "pairwise_ic_when_b_low.csv"))

    # Print the strongest amplification pairs
    delta_flat = delta_ic.stack().dropna()
    delta_flat = delta_flat[delta_flat.index.get_level_values(0) != delta_flat.index.get_level_values(1)]
    delta_sorted = delta_flat.abs().sort_values(ascending=False)

    print(f"\n  Top 15 pairwise interactions (largest |ΔIC|):")
    print(f"  {'Feature A':35s}  {'Conditioned on B':35s}  {'IC|B_low':>9}  {'IC|B_high':>9}  {'Delta':>7}  {'Meaning'}")
    for (a, b), _ in delta_sorted.head(15).items():
        ic_h = high_ic.loc[a, b]
        ic_l = low_ic.loc[a, b]
        delta = delta_ic.loc[a, b]
        if np.isnan(delta):
            continue
        meaning = "AMPLIFIES" if delta > 0 else "DILUTES"
        print(f"  {a:35s}  {b:35s}  {ic_l:>9.4f}  {ic_h:>9.4f}  {delta:>+7.4f}  {meaning}")

    plot_delta_ic_heatmap(delta_ic, uncond, os.path.join(out_dir, "pairwise_delta_ic_heatmap.png"))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. Decision Tree — automatic complex rule discovery
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n{'='*60}")
    print(f"[3] Decision Tree Rule Discovery (depth={args.tree_depth})")
    print(f"{'='*60}")
    print("  Fitting tree to find 3-4 way indicator combinations automatically...")

    # Use top features from IC + some key composites
    key_composites = [c for c in ["os_score_15m", "os_score_240m", "di_spread_15m",
                                   "di_spread_240m", "adx_x_di_spread_15m",
                                   "fast_minus_slow_15m", "fast_short_vs_long",
                                   "di_spread_short_vs_long", "tfs_os_ge5",
                                   "fast_x_inv_adx_15m", "context_fast_avg",
                                   "fast_divergence"]
                      if c in feat_df.columns]

    tree_features = list(dict.fromkeys(top_ic[:12] + key_composites))[:20]
    print(f"  Features used: {tree_features}\n")

    tree, leaf_df = fit_decision_tree(feat_df, ret, tree_features,
                                      max_depth=args.tree_depth)
    leaf_df.to_csv(os.path.join(out_dir, "tree_leaves.csv"), index=False)

    # Print feature importances
    imp = pd.Series(tree.feature_importances_, index=tree_features)
    imp = imp[imp > 0].sort_values(ascending=False)
    print("  Feature importances (which indicators drive the tree splits):")
    for feat, val in imp.items():
        bar = "█" * int(val * 200)
        print(f"    {feat:40s}  {val:.4f}  {bar}")

    # Print decision paths for the best and worst leaves
    paths = extract_leaf_paths(tree, tree_features)
    print(f"\n  Top 5 highest-return rule combinations:")
    for i, p in enumerate(paths[:5]):
        rules = " AND ".join(p["rules"])
        print(f"\n  [{i+1}] n={p['n_samples']:,} bars  |  {p['ret_bps']:+.2f} bps")
        for rule in p["rules"]:
            print(f"       {rule}")

    print(f"\n  Top 5 lowest-return rule combinations (short setups):")
    worst = sorted(paths, key=lambda x: x["ret_bps"])[:5]
    for i, p in enumerate(worst):
        rules = " AND ".join(p["rules"])
        print(f"\n  [{i+1}] n={p['n_samples']:,} bars  |  {p['ret_bps']:+.2f} bps")
        for rule in p["rules"]:
            print(f"       {rule}")

    # Save full tree text
    tree_text = extract_tree_rules(tree, tree_features)
    with open(os.path.join(out_dir, "tree_rules.txt"), "w") as f:
        f.write(f"Decision Tree — {args.symbol} — {args.horizon}m forward return\n")
        f.write(f"Features: {tree_features}\n\n")
        f.write(tree_text)
    print(f"\n  Full tree saved: tree_rules.txt")

    plot_tree_leaf_returns(leaf_df, os.path.join(out_dir, "tree_leaf_returns.png"))
    plot_feature_importance(tree, tree_features, os.path.join(out_dir, "tree_feature_importance.png"))

    print(f"\n{'='*60}")
    print(f"Done. Outputs in: {out_dir}/")
    print(f"  mutual_info.csv/png          — Non-linear feature dependency")
    print(f"  pairwise_delta_ic_heatmap.png— Which features amplify each other")
    print(f"  pairwise_delta_ic.csv        — Full pairwise ΔIC table")
    print(f"  tree_rules.txt               — Full decision tree in plain English")
    print(f"  tree_leaves.csv              — All leaf node stats")
    print(f"  tree_leaf_returns.png        — Best/worst rule combinations")
    print(f"  tree_feature_importance.png  — Which features drive the tree")


if __name__ == "__main__":
    main()
