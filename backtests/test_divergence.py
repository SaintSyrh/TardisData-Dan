"""
test_divergence.py — Verify divergence detection in fast_mtf.py

Loads the standard BTC 1-min dataset, runs compute_all() with ALL_TFS,
then prints summary stats and example bars for divergence signals.
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/Users/francisbrankin/Desktop/TardisData")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "backtests"))
os.chdir(str(BASE))

from fast_mtf import compute_all
from correlate import load_trades

# ── Standard constants from CLAUDE.md ──────────────────────────────────────────
ALL_TFS = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]

print("Loading data ...")
raw = load_trades("./output/BTCUSDT_trades_all.csv")
raw = raw.drop(columns=["close"], errors="ignore")

print("Running compute_all() ...")
df = compute_all(raw, ALL_TFS)
print(f"  {len(df)} rows, {len(df.columns)} columns")

all_tf_labels = ["1m"] + [f"{m}m" for m in ALL_TFS[1:]]

# ── 1. Count of bullish and bearish divergence bars per TF ─────────────────────
print("\n── Divergence signal counts per timeframe ────────────────────────────")
print(f"{'TF':>8}  {'Bull div (+1)':>15}  {'Bear div (-1)':>15}")
for tf in all_tf_labels:
    bcol = f"bull_div_{tf}"
    dcol = f"bear_div_{tf}"
    if bcol in df.columns and dcol in df.columns:
        b_count = (df[bcol] == 1).sum()
        d_count = (df[dcol] == -1).sum()
        print(f"{tf:>8}  {b_count:>15,}  {d_count:>15,}")
    else:
        print(f"{tf:>8}  MISSING COLUMNS")

# ── 2. bullDivCount and bearDivCount distributions ─────────────────────────────
print("\n── bullDivCount distribution (# TFs simultaneously showing bull div) ──")
if "bullDivCount" in df.columns:
    vc = df["bullDivCount"].value_counts().sort_index()
    for val, cnt in vc.items():
        print(f"  {val} TFs: {cnt:,} bars ({cnt / len(df) * 100:.3f}%)")
else:
    print("  bullDivCount column MISSING")

print("\n── bearDivCount distribution ──────────────────────────────────────────")
if "bearDivCount" in df.columns:
    vc = df["bearDivCount"].value_counts().sort_index()
    for val, cnt in vc.items():
        print(f"  {val} TFs: {cnt:,} bars ({cnt / len(df) * 100:.3f}%)")
else:
    print("  bearDivCount column MISSING")

# ── 3. Example bars where bull_div_360m == 1 ──────────────────────────────────
print("\n── Example bars where bull_div_360m == 1 ─────────────────────────────")
if "bull_div_360m" in df.columns and "fast_360m" in df.columns:
    bull_360 = df[df["bull_div_360m"] == 1]
    if len(bull_360) == 0:
        print("  No bullish divergence detected on 360m (may need more data)")
    else:
        sample = bull_360[["close", "fast_360m", "bull_div_360m"]].head(10)
        print(sample.to_string())
        print(f"  (Total 360m bullish divergence bars: {len(bull_360):,})")
else:
    print("  bull_div_360m or fast_360m column MISSING")

print("\n── Example bars where bear_div_360m == -1 ────────────────────────────")
if "bear_div_360m" in df.columns and "fast_360m" in df.columns:
    bear_360 = df[df["bear_div_360m"] == -1]
    if len(bear_360) == 0:
        print("  No bearish divergence detected on 360m")
    else:
        sample = bear_360[["close", "fast_360m", "bear_div_360m"]].head(10)
        print(sample.to_string())
        print(f"  (Total 360m bearish divergence bars: {len(bear_360):,})")
else:
    print("  bear_div_360m or fast_360m column MISSING")

# ── 4. NaN check across all divergence columns ────────────────────────────────
print("\n── NaN check across all divergence columns ───────────────────────────")
div_cols = (
    [f"bull_div_{tf}" for tf in all_tf_labels]
    + [f"bear_div_{tf}" for tf in all_tf_labels]
    + ["bullDivCount", "bearDivCount"]
)
all_ok = True
for col in div_cols:
    if col not in df.columns:
        print(f"  MISSING: {col}")
        all_ok = False
        continue
    nan_count = df[col].isna().sum()
    if nan_count > 0:
        print(f"  {col}: {nan_count:,} NaN values — FAIL")
        all_ok = False

if all_ok:
    print("  All divergence columns present and NaN-free.")

print("\n── Done ──────────────────────────────────────────────────────────────")
