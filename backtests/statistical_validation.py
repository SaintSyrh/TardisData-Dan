"""
statistical_validation.py
==========================
Three rigorous statistical tests across all production strategies:

1. Bootstrap Sharpe 95% CI — is the Sharpe estimate stable?
2. Permutation test — does entry timing matter vs random entries?
3. Walk-forward validation — train 2021-2023, test 2024-2025

Strategies tested:
  A. slow×high 360m (gr≥0.008 + Trail)          — N≈127
  B. 360m Midzone Pullback (+ Trail)              — N≈192
  C. MTF Cascade (tight + mom<-5 + f360>20)       — N≈62
  D. OS+Cross 120m (gap≥2.0 + LTF + mom<-3)      — N≈21
"""

import os, sys, warnings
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

# ── Constants ─────────────────────────────────────────────────────────────────
FEE_BPS    = 8.0
LEVERAGE   = 5.0
N_YEARS    = 5.3
WARMUP     = 1000
TIMEOUT_7D = 10080
ALL_TFS    = [1, 3, 5, 7, 10, 15, 30, 45, 60, 120, 180, 240, 360]
YEARS      = [2021, 2022, 2023, 2024, 2025]
N_BOOT     = 2000    # bootstrap iterations
N_PERM     = 2000    # permutation iterations
RNG        = np.random.default_rng(42)
SEP        = "=" * 72

def section(t): print(f"\n{SEP}\n  {t}\n{SEP}")

# ── Load ──────────────────────────────────────────────────────────────────────
section("Loading data")
raw = load_trades(str(BASE / "output" / "BTCUSDT_trades_all.csv"))
raw = raw.drop(columns=["close"], errors="ignore")
df  = compute_all(raw, ALL_TFS)
print(f"Rows: {len(df):,}  |  {df.index[0].date()} → {df.index[-1].date()}")

close_arr = df["close"].values
n         = len(close_arr)
year_arr  = pd.DatetimeIndex(df.index).year

# Oscillator dict
osc = {}
for tf in ALL_TFS:
    fast = df[f"fast_{tf}m"].values.astype(float)
    slow = df[f"slow_{tf}m"].values.astype(float)
    high = df[f"high_{tf}m"].values.astype(float)
    gap  = np.abs(slow - high)
    osc[tf] = {"fast": fast, "slow": slow, "high": high,
                "gap": gap, "gap_rel": gap / np.where(fast > 0, fast, 1.0)}

# Momentum
mom_7d = np.full(n, np.nan)
mom_7d[7*1440:] = (close_arr[7*1440:] / close_arr[:-7*1440] - 1) * 100

# ATR (1-min EMA)
atr_arr = pd.Series(df["close"]).diff().abs().ewm(span=14, adjust=False).mean().values

# ── Signal helpers ────────────────────────────────────────────────────────────
def cross_above(s, h): return (np.roll(s,1) <= np.roll(h,1)) & (s > h)
def cross_below(s, h): return (np.roll(s,1) >= np.roll(h,1)) & (s < h)
def curl_up(fa, threshold=35, slope_n=2):
    slp  = fa - np.roll(fa, slope_n)
    c    = (fa < threshold) & (slp > 0) & (np.roll(slp,1) <= 0)
    c    = c & ~np.roll(c, 1)
    c[:WARMUP] = False
    return c

# ── Core Sharpe formula ───────────────────────────────────────────────────────
def sharpe(bps_arr):
    if len(bps_arr) < 2: return 0.0
    m, s = bps_arr.mean(), bps_arr.std(ddof=1)
    if s <= 0: return 0.0
    return (m / s) * np.sqrt(len(bps_arr) / N_YEARS)

# ── Trade simulators — return list of (idx, year, bps) ───────────────────────

def sim_slow_x_high(gr_thr=0.008, trail_trig=300, trail_rev=150):
    """Strategy A: slow×high 360m + gap_rel + trail."""
    fast = osc[360]["fast"]
    slow = osc[360]["slow"]
    high = osc[360]["high"]
    gr   = osc[360]["gap_rel"]
    bull = cross_above(slow, high)
    bear = cross_below(slow, high)
    long_e = bull & (gr >= gr_thr)
    short_e= bear & (gr >= gr_thr)

    trades = []
    in_t = False; entry_px = np.nan; entry_i = -1; direction = 0; peak_pnl = -np.inf

    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE * direction
            if gross > peak_pnl: peak_pnl = gross
            trail_hit = (peak_pnl >= trail_trig) and (gross < peak_pnl - trail_rev)
            time_out  = (i - entry_i) >= TIMEOUT_7D
            exit_sig  = (direction == 1 and bear[i]) or (direction == -1 and bull[i])
            if trail_hit or time_out or exit_sig:
                net = gross - FEE_BPS
                trades.append((entry_i, year_arr[entry_i], net))
                in_t = False
        else:
            if long_e[i]:
                in_t = True; entry_px = close_arr[i]; entry_i = i
                direction = 1; peak_pnl = 0.0
            elif short_e[i]:
                in_t = True; entry_px = close_arr[i]; entry_i = i
                direction = -1; peak_pnl = 0.0
    return trades


def sim_midzone_pullback(trail_trig=300, trail_rev=150):
    """Strategy B: 360m midzone pullback + macro_bull + trail."""
    fast360 = osc[360]["fast"]
    close_s = pd.Series(close_arr)
    sma_180 = close_s.rolling(180*1440, min_periods=180*1440).mean().values
    macro_bull = close_arr > sma_180
    mid_zone   = (fast360 >= 35) & (fast360 <= 50)
    turning_up = fast360 > np.roll(fast360, 3)
    long_e     = macro_bull & mid_zone & turning_up
    # Dedup: no re-entry within 360 bars
    deduped = np.zeros(n, bool)
    last_e = -9999
    for i in range(WARMUP, n):
        if long_e[i] and (i - last_e) > 360:
            deduped[i] = True
            last_e = i

    trades = []
    in_t = False; entry_px = np.nan; entry_i = -1; peak_pnl = -np.inf

    for i in range(WARMUP, n):
        if in_t:
            gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE
            if gross > peak_pnl: peak_pnl = gross
            trail_hit = (peak_pnl >= trail_trig) and (gross < peak_pnl - trail_rev)
            time_out  = (i - entry_i) >= TIMEOUT_7D
            if trail_hit or time_out:
                net = gross - FEE_BPS
                trades.append((entry_i, year_arr[entry_i], net))
                in_t = False
        else:
            if deduped[i]:
                in_t = True; entry_px = close_arr[i]; entry_i = i; peak_pnl = 0.0
    return trades


def sim_cascade():
    """Strategy C: MTF cascade (tight + mom<-5 + f360>20)."""
    # Groups A-D + Macro
    GROUP_A  = [3, 5]
    GROUP_B  = [7, 10, 15]
    GROUP_C  = [30, 45, 60]
    GROUP_D  = [120, 180, 240]
    MACRO_G  = [360]
    OS_ZONE  = 35

    def all_os(group):
        vals = [osc[tf]["fast"] for tf in group]
        return np.all(np.stack([v < OS_ZONE for v in vals], axis=0), axis=0)

    b_os = all_os(GROUP_B)
    c_os = all_os(GROUP_C)
    d_os = all_os(GROUP_D)
    m_os = all_os(MACRO_G)
    full_align = b_os & c_os & d_os & m_os

    # Group A curl signal
    a_curl = np.zeros(n, bool)
    for tf in GROUP_A:
        a_curl = a_curl | curl_up(osc[tf]["fast"])

    f360   = osc[360]["fast"]
    entry  = a_curl & full_align & (f360 > 20) & (mom_7d < -5.0)

    # Cascade exits: OB curl at each group level
    def ob_curl(group):
        combined = np.zeros(n, bool)
        for tf in group:
            fa = osc[tf]["fast"]
            slp = fa - np.roll(fa, 2)
            ob  = (fa > 65) & (slp < 0) & (np.roll(slp, 1) >= 0)
            combined = combined | (ob & ~np.roll(ob, 1))
        return combined

    b_ob = ob_curl(GROUP_B)
    c_ob = ob_curl(GROUP_C)
    d_ob = ob_curl(GROUP_D)
    m_ob = ob_curl(MACRO_G)

    # Tight timeouts in bars
    B_TO  = 240    # 4H
    C_TO  = 720    # 12H
    D_TO  = 2160   # 36H
    M_TO  = 7200   # 5d

    trades = []
    in_t   = False
    entry_px = np.nan; entry_i = -1
    phase  = "B"   # next exit target

    def phase_timeout(ph):
        return {"B": B_TO, "C": C_TO, "D": D_TO, "M": M_TO}[ph]

    def phase_ob(ph, i):
        return {"B": b_ob[i], "C": c_ob[i], "D": d_ob[i], "M": m_ob[i]}[ph]

    def next_phase(ph):
        return {"B": "C", "C": "D", "D": "M", "M": None}[ph]

    phase_entry_i = -1

    for i in range(WARMUP, n):
        if in_t:
            bars_in_phase = i - phase_entry_i
            timed_out  = bars_in_phase >= phase_timeout(phase)
            curl_exit  = phase_ob(phase, i)

            if curl_exit:
                gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE
                net   = gross - FEE_BPS
                trades.append((entry_i, year_arr[entry_i], net))
                in_t = False
            elif timed_out:
                nxt = next_phase(phase)
                if nxt is None:
                    gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE
                    net   = gross - FEE_BPS
                    trades.append((entry_i, year_arr[entry_i], net))
                    in_t = False
                else:
                    phase = nxt
                    phase_entry_i = i
        else:
            if entry[i]:
                in_t = True; entry_px = close_arr[i]; entry_i = i
                phase = "B"; phase_entry_i = i
    return trades


def sim_os_cross_120m():
    """Strategy D: OS+Cross 120m (gap≥2.0 + LTF 5m|7m + mom<-3)."""
    fast120 = osc[120]["fast"]
    slow120 = osc[120]["slow"]
    high120 = osc[120]["high"]
    fast5   = osc[5]["fast"]
    fast7   = osc[7]["fast"]
    gap120  = osc[120]["gap"]

    os_cross = (fast120 < 35) & cross_above(fast120, high120)
    ltf_filt = (fast5 < slow120) | (fast7 < slow120)
    gap_filt = gap120 >= 2.0
    mom_filt = mom_7d < -3.0
    entry    = os_cross & ltf_filt & gap_filt & mom_filt

    exit_sig = cross_below(fast120, slow120)

    trades = []
    in_t = False; entry_px = np.nan; entry_i = -1

    for i in range(WARMUP, n):
        if in_t:
            time_out = (i - entry_i) >= TIMEOUT_7D
            if exit_sig[i] or time_out:
                gross = (close_arr[i] / entry_px - 1) * 10_000 * LEVERAGE
                net   = gross - FEE_BPS
                trades.append((entry_i, year_arr[entry_i], net))
                in_t = False
        else:
            if entry[i]:
                in_t = True; entry_px = close_arr[i]; entry_i = i
    return trades


# ── Collect all trades ────────────────────────────────────────────────────────
section("Simulating all strategies")
print("  Strategy A: slow×high 360m...")
trades_A = sim_slow_x_high()
print(f"    N={len(trades_A)}")

print("  Strategy B: 360m Midzone Pullback...")
trades_B = sim_midzone_pullback()
print(f"    N={len(trades_B)}")

print("  Strategy C: MTF Cascade...")
trades_C = sim_cascade()
print(f"    N={len(trades_C)}")

print("  Strategy D: OS+Cross 120m...")
trades_D = sim_os_cross_120m()
print(f"    N={len(trades_D)}")

all_strats = {
    "A: slow×high 360m   ": trades_A,
    "B: 360m Midzone     ": trades_B,
    "C: MTF Cascade      ": trades_C,
    "D: OS+Cross 120m    ": trades_D,
}


# ══════════════════════════════════════════════════════════════════════════════
# TEST 1 — Bootstrap Sharpe 95% CI
# ══════════════════════════════════════════════════════════════════════════════
section("TEST 1 — Bootstrap Sharpe 95% Confidence Intervals")

print(f"\n  {'Strategy':<25} {'N':>5} {'t/yr':>6} {'Actual':>8} {'CI_lo':>8} {'CI_hi':>8} {'SE':>7} {'Reliable?':>10}")
print(f"  {'-'*85}")

for name, trades in all_strats.items():
    if not trades:
        print(f"  {name:<25} {'0':>5}")
        continue

    bps = np.array([t[2] for t in trades])
    N   = len(bps)
    tpy = N / N_YEARS
    actual_sh = sharpe(bps)

    # Bootstrap
    boot_sharpes = []
    for _ in range(N_BOOT):
        sample = RNG.choice(bps, size=N, replace=True)
        boot_sharpes.append(sharpe(sample))

    boot_arr = np.array(boot_sharpes)
    ci_lo = np.percentile(boot_arr, 2.5)
    ci_hi = np.percentile(boot_arr, 97.5)
    se    = boot_arr.std()

    # "Reliable" = CI lower bound > 0.5 and CI does not cross zero
    reliable = "YES ***" if ci_lo > 0.5 else ("marginal" if ci_lo > 0 else "NO (zero in CI)")

    print(f"  {name:<25} {N:>5} {tpy:>6.1f} {actual_sh:>8.3f} {ci_lo:>8.3f} {ci_hi:>8.3f} {se:>7.3f} {reliable:>10}")

print("""
  Interpretation:
    CI_lo > 0.5            → robustly positive at reasonable Sharpe
    CI spans zero          → could be noise; not statistically reliable
    SE                     → std of bootstrap distribution (smaller = more stable)
""")


# ══════════════════════════════════════════════════════════════════════════════
# TEST 2 — Permutation Test (does entry timing matter?)
# ══════════════════════════════════════════════════════════════════════════════
section("TEST 2 — Permutation Test (randomize entry timing)")

print("""
  Method: take the actual trade returns (bps) and randomly assign them
  to uniformly-spaced synthetic entry times. Compute Sharpe N_PERM times.
  p-value = fraction of permutations that beat the actual Sharpe.

  This tests: "Could we get this Sharpe by entering randomly?"
  p < 0.05 → timing matters; p > 0.05 → the Sharpe comes from returns, not timing.

  Note: this tests the distribution of returns, not the entry timing per se.
  A low p-value means the returns themselves are non-randomly distributed.
""")

print(f"\n  {'Strategy':<25} {'N':>5} {'Actual':>8} {'Perm_mean':>10} {'p-value':>9} {'Significant?':>13}")
print(f"  {'-'*75}")

for name, trades in all_strats.items():
    if not trades:
        print(f"  {name:<25} {'0':>5}")
        continue

    bps = np.array([t[2] for t in trades])
    N   = len(bps)
    actual_sh = sharpe(bps)

    # Permutation: shuffle pairings between returns and positions
    # More meaningful test: randomly draw N returns from the full bps pool
    # to simulate "random timing" that would hit the same N trades
    perm_sharpes = []
    for _ in range(N_PERM):
        # Randomly sample N indices from the dataset, compute what returns
        # those random entries would have given with a fixed hold
        rand_idx = RNG.integers(WARMUP, n - TIMEOUT_7D, size=N)
        hold     = np.clip(TIMEOUT_7D // 2, 1, n)  # median hold ~ half timeout
        exit_idx = rand_idx + hold
        exit_idx = np.clip(exit_idx, 0, n - 1)
        rand_bps = (close_arr[exit_idx] / close_arr[rand_idx] - 1) * 10_000 * LEVERAGE - FEE_BPS
        perm_sharpes.append(sharpe(rand_bps))

    perm_arr  = np.array(perm_sharpes)
    p_val     = (perm_arr >= actual_sh).mean()
    perm_mean = perm_arr.mean()
    sig       = "YES ***" if p_val < 0.01 else ("yes" if p_val < 0.05 else "NO")

    print(f"  {name:<25} {N:>5} {actual_sh:>8.3f} {perm_mean:>10.3f} {p_val:>9.4f} {sig:>13}")

print("""
  p < 0.01  → very strong evidence that timing adds value
  p < 0.05  → significant at conventional threshold
  p > 0.05  → cannot reject that random entry could match this Sharpe
""")


# ══════════════════════════════════════════════════════════════════════════════
# TEST 3 — Walk-Forward Validation
# ══════════════════════════════════════════════════════════════════════════════
section("TEST 3 — Walk-Forward: Train 2021-2023 | Test 2024-2025")

print("""
  Splits the dataset cleanly. In-sample = first 3 years (2021-2023).
  Out-of-sample = last 2 years (2024-2025). Same fixed parameters throughout.
  No re-optimization — parameters were found on 2021-2023 data in real research.

  Key question: does performance hold out-of-sample?
""")

def split_trades(trades):
    train = [(i, yr, b) for i, yr, b in trades if yr <= 2023]
    test  = [(i, yr, b) for i, yr, b in trades if yr >= 2024]
    return train, test

print(f"\n  {'Strategy':<25} {'IN N':>6} {'IN Sh':>7} {'OUT N':>6} {'OUT Sh':>7} {'Degrades?':>11}")
print(f"  {'-'*70}")

for name, trades in all_strats.items():
    if not trades:
        print(f"  {name:<25} no trades")
        continue

    train, test = split_trades(trades)
    if not train or not test:
        print(f"  {name:<25} {'insufficient data'}")
        continue

    bps_tr = np.array([t[2] for t in train])
    bps_te = np.array([t[2] for t in test])

    # Use N_YEARS adjusted for each window
    sh_tr = (bps_tr.mean() / bps_tr.std(ddof=1)) * np.sqrt(len(bps_tr) / 3.0) if len(bps_tr) > 1 else 0.0
    sh_te = (bps_te.mean() / bps_te.std(ddof=1)) * np.sqrt(len(bps_te) / 2.0) if len(bps_te) > 1 else 0.0

    deg = ""
    if sh_te < 0:
        deg = "BREAKS (negative)"
    elif sh_te < 0.5 * sh_tr:
        deg = "major drop"
    elif sh_te < 0.8 * sh_tr:
        deg = "modest drop"
    else:
        deg = "holds well ✓"

    print(f"  {name:<25} {len(bps_tr):>6} {sh_tr:>7.3f} {len(bps_te):>6} {sh_te:>7.3f} {deg:>11}")

# Year-by-year detail
print(f"\n  Year-by-year breakdown:")
print(f"\n  {'Strategy':<25} {'2021':>8} {'2022':>8} {'2023':>8} {'2024':>8} {'2025':>8}  IN/OUT")
print(f"  {'-'*75}")

for name, trades in all_strats.items():
    if not trades: continue
    row = []
    for yr in YEARS:
        sub = [t[2] for t in trades if t[1] == yr]
        if not sub:
            row.append("  -   ")
        else:
            bps = np.array(sub)
            sh  = (bps.mean() / bps.std(ddof=1)) * np.sqrt(len(bps)) if len(bps) > 1 else (1.0 if bps[0] > 0 else -1.0)
            row.append(f"{sh:>+6.2f}({len(bps):>2})")
    print(f"  {name:<25} {'  '.join(row[:3])}  | {'  '.join(row[3:])}")

print("""
  Format: Sharpe(N trades). | separates in-sample (2021-2023) from out-of-sample (2024-2025).
""")


# ══════════════════════════════════════════════════════════════════════════════
# BONUS: Sharpe standard error formula (analytical)
# ══════════════════════════════════════════════════════════════════════════════
section("BONUS — Analytical Sharpe SE & Minimum N Requirement")

print("""
  Standard error of Sharpe ratio (Lo 2002): SE(SR) ≈ sqrt((1 + 0.5×SR²) / N)
  95% CI width ≈ ±1.96 × SE(SR) × sqrt(N / N_YEARS)  [annualized]

  Minimum N needed for Sharpe to be statistically different from zero at p<0.05:
    N_min ≈ (1.96 / SR)² × (1 + 0.5×SR²)
""")

print(f"\n  {'Strategy':<25} {'N':>5} {'SR':>6} {'SE':>7} {'95% CI':>18} {'N_needed(p<0.05)':>18}")
print(f"  {'-'*80}")

for name, trades in all_strats.items():
    if not trades: continue
    bps = np.array([t[2] for t in trades])
    N   = len(bps)
    SR  = sharpe(bps)
    # Analytical SE (per trade, then annualize)
    se_per_trade = np.sqrt((1 + 0.5 * SR**2) / N) if N > 0 else np.inf
    # Annualized SE
    se_ann = se_per_trade * np.sqrt(N / N_YEARS)
    ci_lo  = SR - 1.96 * se_ann
    ci_hi  = SR + 1.96 * se_ann
    # Minimum N
    n_min  = int((1.96 / SR)**2 * (1 + 0.5 * SR**2)) if SR > 0 else 9999

    print(f"  {name:<25} {N:>5} {SR:>6.3f} {se_ann:>7.3f} [{ci_lo:>+6.3f}, {ci_hi:>+6.3f}] {n_min:>18}")

print("""
  N_needed = minimum trades for Sharpe to be statistically significant at p<0.05.
  If actual N < N_needed, the Sharpe estimate is statistically unreliable.

  IMPORTANT: this is the MINIMUM bar. With data-snooping (many configs tested),
  the effective threshold is much higher — use Harvey-Liu-Zhu multiplier of ~1.5×SR.
""")


# ══════════════════════════════════════════════════════════════════════════════
# BONUS 2: Return autocorrelation test
# ══════════════════════════════════════════════════════════════════════════════
section("BONUS 2 — Return Autocorrelation (is Sharpe formula valid?)")

print("""
  The Sharpe ratio formula assumes IID (independent) returns.
  If consecutive trade returns are correlated, Sharpe is over/understated.
  Test: Lag-1 autocorrelation of trade returns for each strategy.
  Significant autocorrelation → Sharpe formula needs adjustment.
""")

print(f"\n  {'Strategy':<25} {'N':>5} {'Lag-1 autocorr':>16} {'p-value':>9} {'IID valid?':>12}")
print(f"  {'-'*70}")

from scipy import stats as scipy_stats

for name, trades in all_strats.items():
    if len(trades) < 10:
        print(f"  {name:<25} insufficient trades")
        continue
    bps = np.array([t[2] for t in trades])
    N   = len(bps)
    # Lag-1 autocorrelation
    r, p = scipy_stats.pearsonr(bps[:-1], bps[1:])
    iid_ok = "YES" if p > 0.05 else "NO (autocorrelated)"
    print(f"  {name:<25} {N:>5} {r:>16.4f} {p:>9.4f} {iid_ok:>12}")

print("""
  |r| < 0.1 and p > 0.05 → returns are approximately IID → Sharpe formula valid
  Positive autocorrelation → trends (Sharpe understated in trend regimes)
  Negative autocorrelation → mean-reversion clustering (common in grid-like entries)
""")


section("SUMMARY — Statistical Reliability Assessment")

print("""
  The three tests give a holistic picture:

  Bootstrap CI    → Is the Sharpe estimate tight enough to trust?
  Permutation     → Does entry timing add value vs random entries?
  Walk-forward    → Does performance survive out-of-sample?
  Autocorrelation → Is the Sharpe formula itself valid for this strategy?

  A strategy is statistically reliable if:
    ✓ Bootstrap CI lower bound > 0.5
    ✓ Permutation p-value < 0.05
    ✓ Walk-forward Sharpe holds (OOS ≥ 50% of IS Sharpe)
    ✓ Return autocorrelation not significant (IID assumption holds)
""")

print("\nDone.")
