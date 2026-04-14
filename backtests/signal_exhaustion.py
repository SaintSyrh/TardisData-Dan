"""
signal_exhaustion.py — How does the oscillator itself exhaust before flipping?

Not price. The signal.

For each oversold/overbought episode on each timeframe, we measure:

  1. Episode profile
       — How long does the oscillator stay in the extreme zone (OS/OB)?
       — How deep does it go (min/max value)?
       — How fast did it enter the zone (velocity at breach)?

  2. Deceleration pattern
       — When does the oscillator stop making new extremes?
       — How many bars between peak depth and the flip back through 50?
       — What is the slope at the point of peak depth vs at entry?

  3. Curl detection
       — Fast line starts turning while slow line is still falling (or vice versa)
       — How common is this pattern, and how does it precede the flip?

  4. Fast vs slow divergence within the episode
       — Does the fast line diverge from the slow line before the flip?
       — i.e. fast making higher lows while slow still at the bottom

  5. Cross-TF exhaustion cascade
       — When the short TFs (1m, 3m, 5m) exhaust and curl first,
         how long until the medium TFs (15m, 30m) also exhaust?
       — What does the stack of curls look like before a real flip?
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

OUT_DIR = "./output/signal_exhaustion"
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

OSC_OB  = 65.0
OSC_OS  = 35.0
OSC_MID = 50.0
N_YEARS = 5.3


# ─── LOAD ─────────────────────────────────────────────────────────────────────

def load():
    print("Loading data...")
    raw = load_trades("./output/BTCUSDT_trades_all.csv", "BTCUSDT", "./output")
    df  = compute_all(raw, timeframes=HTF)
    print(f"  {len(df):,} bars  |  {df.index.min().date()} → {df.index.max().date()}")
    return df


# ─── EPISODE EXTRACTION ───────────────────────────────────────────────────────

def extract_episodes(fast: pd.Series, slow: pd.Series, side: str) -> list[dict]:
    """
    Extract all continuous episodes where fast oscillator is in extreme territory.
    side: "os" (fast < 35) or "ob" (fast > 65)

    For each episode returns:
      start_idx, end_idx     — integer positions in series
      duration_bars          — bars spent in zone
      peak_val               — most extreme value reached (min for OS, max for OB)
      peak_bar               — bar index of peak (relative to episode start)
      entry_val              — value at first bar in zone
      exit_val               — value at last bar in zone
      entry_slope            — slope (fast[start] - fast[start-3]) at entry
      peak_slope             — slope at the bar of peak depth
      post_peak_bars         — bars from peak to end of episode
      fast_vals              — array of fast values through episode
      slow_vals              — array of slow values through episode
      curl_bar               — bar (rel to start) where fast first turns back toward 50
                               while still in zone (None if no curl)
      fast_slow_div          — at curl bar: fast - slow (positive = fast higher than slow)
      flip_bar               — bar where fast crosses back through 50 (end of episode)
    """
    fast_arr = fast.values
    slow_arr = slow.values if slow is not None else np.full(len(fast_arr), np.nan)
    n        = len(fast_arr)

    in_zone = (fast_arr < OSC_OS) if side == "os" else (fast_arr > OSC_OB)
    episodes = []

    i = 0
    while i < n:
        if not in_zone[i]:
            i += 1
            continue

        # Found start of episode
        start = i
        while i < n and in_zone[i]:
            i += 1
        end = i - 1   # last bar still in zone

        if end - start < 1:
            continue

        fv = fast_arr[start:end+1]
        sv = slow_arr[start:end+1]

        # Peak
        peak_rel = int(np.argmin(fv)) if side == "os" else int(np.argmax(fv))
        peak_val = fv[peak_rel]

        # Slopes
        entry_slope = fast_arr[start] - fast_arr[max(0, start-3)]
        peak_slope  = (fast_arr[start+peak_rel] -
                       fast_arr[max(0, start+peak_rel-3)])

        # Curl: first bar AFTER the peak where fast moves back toward 50
        curl_rel = None
        if side == "os":
            # curl = fast starts rising after the bottom
            for j in range(peak_rel + 1, len(fv)):
                if fv[j] > fv[j-1]:
                    curl_rel = j
                    break
        else:
            # curl = fast starts falling after the top
            for j in range(peak_rel + 1, len(fv)):
                if fv[j] < fv[j-1]:
                    curl_rel = j
                    break

        fast_slow_div = np.nan
        if curl_rel is not None and not np.isnan(sv[curl_rel]):
            fast_slow_div = fv[curl_rel] - sv[curl_rel]

        # How many bars from peak to end of zone
        post_peak_bars = end - (start + peak_rel)

        # Flip bar: first bar where fast crosses back through 50
        flip_rel = None
        threshold = OSC_MID
        for j in range(end + 1, min(end + 200, n)):
            if side == "os" and fast_arr[j] >= threshold:
                flip_rel = j - start
                break
            if side == "ob" and fast_arr[j] <= threshold:
                flip_rel = j - start
                break

        episodes.append({
            "start_idx":       start,
            "end_idx":         end,
            "duration_bars":   end - start + 1,
            "peak_val":        round(float(peak_val), 2),
            "peak_bar":        peak_rel,
            "entry_val":       round(float(fv[0]), 2),
            "exit_val":        round(float(fv[-1]), 2),
            "entry_slope":     round(float(entry_slope), 3),
            "peak_slope":      round(float(peak_slope), 3),
            "post_peak_bars":  post_peak_bars,
            "curl_bar":        curl_rel,
            "fast_slow_div":   round(float(fast_slow_div), 2) if not np.isnan(fast_slow_div) else np.nan,
            "flip_bar":        flip_rel,
            "fast_vals":       fv,
            "slow_vals":       sv,
        })

    return episodes


# ─── 1. EPISODE PROFILES PER TF ───────────────────────────────────────────────

def analyse_episode_profiles(df):
    """
    For each TF: summary stats on OS/OB episodes.
    Duration, depth, post-peak bars, curl rate, flip time.
    """
    print("\n[1] Episode profiles — how does each TF exhaust?")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))

        for side, label in [("os", "oversold"), ("ob", "overbought")]:
            eps = extract_episodes(fast, slow, side)
            if len(eps) < 5:
                continue

            durs        = [e["duration_bars"] for e in eps]
            peaks       = [e["peak_val"] for e in eps]
            post_peaks  = [e["post_peak_bars"] for e in eps]
            entry_slopes= [e["entry_slope"] for e in eps]
            peak_slopes = [e["peak_slope"] for e in eps]
            curl_rate   = sum(1 for e in eps if e["curl_bar"] is not None) / len(eps)
            flip_bars   = [e["flip_bar"] for e in eps if e["flip_bar"] is not None]
            divs        = [e["fast_slow_div"] for e in eps
                           if not np.isnan(e["fast_slow_div"] if e["fast_slow_div"] is not None else np.nan)]

            rows.append({
                "tf":               tf,
                "side":             side,
                "n_episodes":       len(eps),
                "n_yr":             round(len(eps) / N_YEARS, 1),
                "dur_median":       round(np.median(durs), 1),
                "dur_mean":         round(np.mean(durs), 1),
                "dur_p90":          round(np.percentile(durs, 90), 1),
                "peak_median":      round(np.median(peaks), 1),
                "peak_p10":         round(np.percentile(peaks, 10), 1),
                "post_peak_median": round(np.median(post_peaks), 1),
                "entry_slope_med":  round(np.median(entry_slopes), 3),
                "peak_slope_med":   round(np.median(peak_slopes), 3),
                "curl_rate":        round(curl_rate, 3),
                "flip_bars_median": round(np.median(flip_bars), 1) if flip_bars else np.nan,
                "fast_slow_div_med":round(np.median(divs), 2) if divs else np.nan,
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/episode_profiles.csv", index=False)

    for side, label in [("os", "OVERSOLD episodes"), ("ob", "OVERBOUGHT episodes")]:
        print(f"\n  ── {label} ──")
        print(f"  {'TF':<6} {'N/yr':>5}  {'Dur med':>8}  {'Dur p90':>8}  "
              f"{'Peak med':>9}  {'Post-peak':>10}  {'Curl%':>6}  "
              f"{'Flip(bars)':>10}  {'EntrySlope':>11}  {'PeakSlope':>10}")
        print(f"  {'-'*6}  {'-'*5}  {'-'*8}  {'-'*8}  {'-'*9}  {'-'*10}  "
              f"{'-'*6}  {'-'*10}  {'-'*11}  {'-'*10}")

        sub = result[result["side"] == side]
        prev_grp = None
        for _, r in sub.iterrows():
            grp = next(g for g, tfs in GROUPS.items() if r["tf"] in tfs)
            if grp != prev_grp:
                print(f"  ── {grp}")
                prev_grp = grp
            flip_str = f"{r['flip_bars_median']:.0f}" if not np.isnan(r['flip_bars_median']) else "  n/a"
            print(f"  {r['tf']}m{'':<3}  {r['n_yr']:>5.0f}  "
                  f"{r['dur_median']:>8.1f}  {r['dur_p90']:>8.1f}  "
                  f"{r['peak_median']:>9.1f}  {r['post_peak_median']:>10.1f}  "
                  f"{r['curl_rate']:>5.0%}  {flip_str:>10}  "
                  f"{r['entry_slope_med']:>+11.3f}  {r['peak_slope_med']:>+10.3f}")

    return result


# ─── 2. DECELERATION PATTERNS ─────────────────────────────────────────────────

def analyse_deceleration(df):
    """
    Within each OS/OB episode, look at the velocity profile of the fast oscillator.
    Key question: does the velocity (slope) slow and reverse BEFORE the oscillator
    exits the extreme zone?

    Classify episodes:
      Sharp entry + gradual exit   — strong exhaustion, clean curl
      Gradual entry + sharp exit   — flushed out, less orderly
      Monotonic (no curl)          — straight shot through zone
    """
    print("\n[2] Deceleration patterns within episodes")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))

        for side in ["os", "ob"]:
            eps = extract_episodes(fast, slow, side)
            if len(eps) < 5:
                continue

            for e in eps:
                fv = e["fast_vals"]
                if len(fv) < 4:
                    continue

                # Compute slope at each bar within episode (3-bar diff)
                slopes = np.array([fv[i] - fv[max(0, i-3)] for i in range(len(fv))])

                # Entry momentum: slope in first 3 bars
                entry_mom = slopes[min(3, len(slopes)-1)]

                # Peak momentum: slope at peak
                pk = e["peak_bar"]
                peak_mom  = slopes[pk]

                # Post-peak: does slope reverse?
                if pk < len(slopes) - 2:
                    post_slopes = slopes[pk+1:]
                    if side == "os":
                        reversed_ = any(s > 0 for s in post_slopes)
                    else:
                        reversed_ = any(s < 0 for s in post_slopes)
                else:
                    reversed_ = False

                # Classify
                if side == "os":
                    sharp_entry = entry_mom < -1.0
                else:
                    sharp_entry = entry_mom > 1.0

                has_curl   = e["curl_bar"] is not None

                rows.append({
                    "tf":           tf,
                    "side":         side,
                    "duration":     e["duration_bars"],
                    "peak_val":     e["peak_val"],
                    "entry_mom":    round(float(entry_mom), 3),
                    "peak_mom":     round(float(peak_mom), 3),
                    "reversed":     reversed_,
                    "sharp_entry":  sharp_entry,
                    "has_curl":     has_curl,
                    "post_peak":    e["post_peak_bars"],
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/deceleration.csv", index=False)

    print(f"\n  Episode classification by TF — OS side")
    print(f"  {'TF':<6}  {'N eps':>6}  {'Has curl':>9}  {'Sharp entry':>12}  "
          f"{'Curl+Sharp':>11}  {'Monotonic':>10}  {'Avg post-peak':>14}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*9}  {'-'*12}  {'-'*11}  {'-'*10}  {'-'*14}")

    prev_grp = None
    for tf in ALL_TFS:
        grp = next(g for g, tfs in GROUPS.items() if tf in tfs)
        if grp != prev_grp:
            print(f"  ── {grp}")
            prev_grp = grp
        sub = result[(result["tf"] == tf) & (result["side"] == "os")]
        if len(sub) < 5:
            continue
        n         = len(sub)
        curl_pct  = sub["has_curl"].mean()
        sharp_pct = sub["sharp_entry"].mean()
        both_pct  = (sub["has_curl"] & sub["sharp_entry"]).mean()
        mono_pct  = (~sub["has_curl"]).mean()
        avg_pp    = sub["post_peak"].mean()
        print(f"  {tf}m{'':<3}  {n:>6}  {curl_pct:>8.0%}  {sharp_pct:>11.0%}  "
              f"{both_pct:>10.0%}  {mono_pct:>9.0%}  {avg_pp:>14.1f}")

    return result


# ─── 3. CURL DETECTION ────────────────────────────────────────────────────────

def analyse_curl(df):
    """
    The curl: fast line turns back toward 50 while slow line is still moving
    deeper into the extreme zone. Classic early exhaustion signal.

    Measure:
      - How early in the episode does the curl appear?
      - At the curl bar, where is fast vs slow?
      - After the curl, how many bars until the oscillator exits the zone?
      - Is the curl reliable? (does it always lead to exit, or does it fake out?)
    """
    print("\n[3] Curl analysis — fast turns while slow still extreme")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))

        for side in ["os", "ob"]:
            eps = extract_episodes(fast, slow, side)
            if len(eps) < 5:
                continue

            for e in eps:
                if e["curl_bar"] is None:
                    continue

                fv = e["fast_vals"]
                sv = e["slow_vals"]
                cb = e["curl_bar"]

                # At curl: where is fast relative to slow?
                fast_at_curl = fv[cb]
                slow_at_curl = sv[cb] if not np.isnan(sv[cb]) else np.nan

                # How early is the curl? (fraction through episode)
                curl_timing  = cb / max(e["duration_bars"] - 1, 1)

                # After curl: how many more bars in zone?
                bars_after_curl = e["duration_bars"] - cb - 1

                # Did it actually flip (exit zone) after curl, or return to extreme?
                if len(fv) > cb + 1:
                    # Did fast go back to new extreme after curl?
                    if side == "os":
                        new_extreme = min(fv[cb:]) < e["peak_val"]
                    else:
                        new_extreme = max(fv[cb:]) > e["peak_val"]
                else:
                    new_extreme = False

                rows.append({
                    "tf":              tf,
                    "side":            side,
                    "duration":        e["duration_bars"],
                    "peak_val":        e["peak_val"],
                    "curl_timing":     round(curl_timing, 3),  # 0=very early, 1=very late
                    "fast_at_curl":    round(float(fast_at_curl), 2),
                    "slow_at_curl":    round(float(slow_at_curl), 2) if not np.isnan(slow_at_curl) else np.nan,
                    "divergence":      round(float(fast_at_curl - slow_at_curl), 2) if not np.isnan(slow_at_curl) else np.nan,
                    "bars_after_curl": bars_after_curl,
                    "fake_out":        new_extreme,   # True = curl was a fake, went deeper
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/curl_analysis.csv", index=False)

    print(f"\n  Curl behaviour by TF — OS side (fast turns up while slow may still fall)")
    print(f"  {'TF':<6}  {'Curls':>6}  {'Timing':>7}  {'Fast@curl':>10}  "
          f"{'Slow@curl':>10}  {'Diverge':>8}  {'AfterCurl':>10}  {'Fake%':>7}")
    print(f"  {'':6}  {'':6}  {'early=0':>7}  {'':10}  "
          f"{'':10}  {'f-s':>8}  {'bars':>10}  {'':7}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*7}")

    prev_grp = None
    for tf in ALL_TFS:
        grp = next(g for g, tfs in GROUPS.items() if tf in tfs)
        if grp != prev_grp:
            print(f"  ── {grp}")
            prev_grp = grp
        sub = result[(result["tf"] == tf) & (result["side"] == "os")].dropna(subset=["divergence"])
        if len(sub) < 5:
            sub2 = result[(result["tf"] == tf) & (result["side"] == "os")]
            if len(sub2) < 5:
                continue
            sub = sub2

        timing  = sub["curl_timing"].median()
        fast_c  = sub["fast_at_curl"].median()
        slow_c  = sub["slow_at_curl"].median() if "slow_at_curl" in sub else np.nan
        div     = sub["divergence"].median() if "divergence" in sub else np.nan
        after   = sub["bars_after_curl"].median()
        fake    = sub["fake_out"].mean()

        slow_str = f"{slow_c:>10.1f}" if not np.isnan(slow_c) else "       n/a"
        div_str  = f"{div:>+8.1f}"    if not (div is None or np.isnan(div)) else "     n/a"
        print(f"  {tf}m{'':<3}  {len(sub):>6}  {timing:>7.2f}  {fast_c:>10.1f}  "
              f"{slow_str}  {div_str}  {after:>10.1f}  {fake:>6.0%}")

    return result


# ─── 4. FAST vs SLOW DIVERGENCE ───────────────────────────────────────────────

def analyse_fast_slow_divergence(df):
    """
    Within OS episodes: does the fast line make a higher low while slow still falling?
    This is a classic bullish divergence within the oscillator itself —
    momentum slowing before the exit.

    Also: at the peak of each episode, what is the spread between fast and slow?
    Wide spread = fast is moving faster than slow → momentum exhausting.
    """
    print("\n[4] Fast vs slow divergence within episodes")

    rows = []
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))

        if slow.isna().all():
            continue

        for side in ["os", "ob"]:
            eps = extract_episodes(fast, slow, side)
            for e in eps:
                fv = e["fast_vals"]
                sv = e["slow_vals"]
                if len(fv) < 4 or np.isnan(sv).all():
                    continue

                pk = e["peak_bar"]

                # Spread at peak
                spread_at_peak = fv[pk] - sv[pk] if not np.isnan(sv[pk]) else np.nan

                # Max spread at any point in episode
                spreads    = fv - sv
                max_spread = float(np.nanmin(spreads)) if side == "os" else float(np.nanmax(spreads))

                # After peak: does fast make a higher low while slow makes lower low?
                # (Only meaningful if there are enough bars after peak)
                internal_div = False
                if pk < len(fv) - 3 and side == "os":
                    fast_after = fv[pk:]
                    slow_after = sv[pk:]
                    # Fast makes a higher low = second trough higher than first
                    if len(fast_after) >= 3:
                        f_min2 = min(fast_after[1:])
                        s_min2 = min(slow_after[1:]) if not np.isnan(slow_after[1:]).all() else np.nan
                        internal_div = (f_min2 > fv[pk]) and (not np.isnan(s_min2) and s_min2 < sv[pk])

                rows.append({
                    "tf":             tf,
                    "side":           side,
                    "duration":       e["duration_bars"],
                    "spread_at_peak": round(float(spread_at_peak), 2) if not np.isnan(spread_at_peak) else np.nan,
                    "max_spread":     round(max_spread, 2),
                    "internal_div":   internal_div,
                })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/fast_slow_divergence.csv", index=False)

    print(f"\n  Fast-slow spread at peak of OS episode (negative = fast below slow)")
    print(f"  Wider spread = fast moved faster → momentum more stretched")
    print(f"\n  {'TF':<6}  {'Episodes':>9}  {'Spread median':>14}  "
          f"{'Spread p10':>11}  {'Spread p90':>11}  {'InternalDiv%':>13}")
    print(f"  {'-'*6}  {'-'*9}  {'-'*14}  {'-'*11}  {'-'*11}  {'-'*13}")

    prev_grp = None
    for tf in ALL_TFS:
        grp = next(g for g, tfs in GROUPS.items() if tf in tfs)
        if grp != prev_grp:
            print(f"  ── {grp}")
            prev_grp = grp
        sub = result[(result["tf"] == tf) & (result["side"] == "os")].dropna(subset=["spread_at_peak"])
        if len(sub) < 5:
            continue
        sp_med = sub["spread_at_peak"].median()
        sp_p10 = sub["spread_at_peak"].quantile(0.10)
        sp_p90 = sub["spread_at_peak"].quantile(0.90)
        div_rt = sub["internal_div"].mean()
        print(f"  {tf}m{'':<3}  {len(sub):>9}  {sp_med:>+14.2f}  "
              f"{sp_p10:>+11.2f}  {sp_p90:>+11.2f}  {div_rt:>12.0%}")

    return result


# ─── 5. CROSS-TF EXHAUSTION CASCADE ───────────────────────────────────────────

def analyse_cross_tf_cascade(df):
    """
    When the short TFs (1m, 3m, 5m) show a curl (fast turns in OS zone),
    how long until the medium TFs (15m, 30m) also show a curl?
    And when does the curl propagate all the way to Group C (30m/45m/60m)?

    This maps the exhaustion cascade — the sequence of curls across TFs
    before a real flip occurs.
    """
    print("\n[5] Cross-TF exhaustion cascade — when does the curl propagate?")

    # Build curl event series for each TF
    curl_events = {}
    for tf in ALL_TFS:
        lbl  = f"{tf}m"
        fast = df[f"fast_{lbl}"]
        slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))
        eps  = extract_episodes(fast, slow, "os")
        # Record the bar index of each curl
        events = []
        for e in eps:
            if e["curl_bar"] is not None:
                events.append(e["start_idx"] + e["curl_bar"])
        curl_events[tf] = sorted(events)

    # Anchor on 5m curls, measure lag to 15m, 30m, 60m curls
    anchor_tf   = 5
    target_tfs  = [15, 30, 60, 120]
    max_lag     = 120   # bars

    rows = []
    for anchor_bar in curl_events.get(anchor_tf, []):
        for target_tf in target_tfs:
            # Find nearest curl in target_tf within max_lag bars after anchor
            t_events = curl_events.get(target_tf, [])
            # Binary search
            lo, hi = 0, len(t_events)
            while lo < hi:
                mid = (lo + hi) // 2
                if t_events[mid] < anchor_bar:
                    lo = mid + 1
                else:
                    hi = mid
            # lo = first event >= anchor_bar
            lag = np.nan
            if lo < len(t_events):
                candidate = t_events[lo]
                if candidate - anchor_bar <= max_lag:
                    lag = candidate - anchor_bar
            rows.append({
                "anchor_tf":  anchor_tf,
                "target_tf":  target_tf,
                "anchor_bar": anchor_bar,
                "lag_bars":   lag,
            })

    result = pd.DataFrame(rows)
    result.to_csv(f"{OUT_DIR}/cross_tf_cascade.csv", index=False)

    print(f"\n  After 5m curl (OS), lag until target TF also shows a curl:")
    print(f"  (within {max_lag} bar window — nan = no curl in window)")
    print(f"\n  {'Target TF':<11}  {'Found%':>7}  {'Lag median':>11}  {'Lag mean':>9}  {'Lag p25':>8}  {'Lag p75':>8}")
    print(f"  {'-'*11}  {'-'*7}  {'-'*11}  {'-'*9}  {'-'*8}  {'-'*8}")
    for t_tf in target_tfs:
        sub  = result[result["target_tf"] == t_tf]
        found = sub["lag_bars"].notna().mean()
        valid = sub.dropna(subset=["lag_bars"])
        if valid.empty:
            print(f"  {t_tf}m{'':<7}  {found:>6.0%}  {'n/a':>11}")
            continue
        print(f"  {t_tf}m{'':<7}  {found:>6.0%}  "
              f"{valid['lag_bars'].median():>10.0f}b  "
              f"{valid['lag_bars'].mean():>8.0f}b  "
              f"{valid['lag_bars'].quantile(0.25):>7.0f}b  "
              f"{valid['lag_bars'].quantile(0.75):>7.0f}b")

    return result


# ─── PLOT: TYPICAL EPISODE SHAPE ──────────────────────────────────────────────

def plot_episode_shapes(df, out_path, tf=15, side="os", n_sample=200):
    """
    Overlay the fast oscillator curves from N random OS episodes on one chart.
    Shows the typical shape: entry slope, peak, curl, exit.
    """
    if not HAS_PLOT:
        return

    lbl  = f"{tf}m"
    fast = df[f"fast_{lbl}"]
    slow = df.get(f"slow_{lbl}", pd.Series(np.nan, index=df.index))
    eps  = extract_episodes(fast, slow, side)

    # Only episodes with a curl, at least 5 bars
    eps  = [e for e in eps if e["curl_bar"] is not None and e["duration_bars"] >= 5]
    if not eps:
        return
    rng  = np.random.default_rng(42)
    samp = rng.choice(eps, size=min(n_sample, len(eps)), replace=False)

    # Normalise all to same length by padding/aligning at peak
    max_pre  = 20
    max_post = 40
    fig, ax  = plt.subplots(figsize=(12, 5))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")

    for e in samp:
        fv = e["fast_vals"]
        pk = e["peak_bar"]
        # Align at peak: pre-peak and post-peak windows
        pre  = fv[max(0, pk - max_pre):pk+1]
        post = fv[pk:min(len(fv), pk + max_post + 1)]
        x_pre  = list(range(-len(pre)+1, 1))
        x_post = list(range(0, len(post)))
        ax.plot(x_pre,  pre,  color="#4a9eda", alpha=0.08, linewidth=0.8)
        ax.plot(x_post, post, color="#e07b4a", alpha=0.08, linewidth=0.8)

    ax.axvline(0, color="white", linewidth=1, linestyle="--", label="Peak depth")
    ax.axhline(OSC_OS if side=="os" else OSC_OB, color="yellow",
               linewidth=1, linestyle=":", label="Zone threshold")
    ax.axhline(OSC_MID, color="gray", linewidth=0.8, linestyle="--", label="Midpoint (50)")
    ax.set_title(f"{tf}m — {'Oversold' if side=='os' else 'Overbought'} episode shapes "
                 f"(aligned at peak, {len(samp)} episodes sampled)", color="white")
    ax.set_xlabel("Bars from peak depth", color="white")
    ax.set_ylabel("Fast oscillator value", color="white")
    ax.tick_params(colors="white")
    ax.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out_path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  Signal Exhaustion Analysis")
    print("  Focus: the oscillator itself, not price")
    print("=" * 65)

    df = load()

    profiles   = analyse_episode_profiles(df)
    decel      = analyse_deceleration(df)
    curl       = analyse_curl(df)
    div        = analyse_fast_slow_divergence(df)
    cascade    = analyse_cross_tf_cascade(df)

    if HAS_PLOT:
        print("\nGenerating plots...")
        for tf in [5, 15, 60]:
            plot_episode_shapes(df, f"{OUT_DIR}/episode_shape_{tf}m_os.png", tf=tf, side="os")
            plot_episode_shapes(df, f"{OUT_DIR}/episode_shape_{tf}m_ob.png", tf=tf, side="ob")

    print(f"\n  Outputs in: {OUT_DIR}/")
    print(f"    episode_profiles.csv     — duration, depth, curl rate, flip time per TF")
    print(f"    deceleration.csv         — velocity profile classification per episode")
    print(f"    curl_analysis.csv        — curl timing, fast/slow divergence, fake-out rate")
    print(f"    fast_slow_divergence.csv — fast vs slow spread at peak of each episode")
    print(f"    cross_tf_cascade.csv     — lag from 5m curl to 15m/30m/60m curl")


if __name__ == "__main__":
    main()
