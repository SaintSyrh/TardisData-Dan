# BTCUSDT 4H Strategy — Jewel Clone V3 + DI Confluence
*Derived from 5.3 years of 1-min data (2021–2026), decision tree + interaction analysis*

---

## Core Framework

The 4H DI spread (DI+ minus DI-) is the primary regime classifier.
Everything else is a secondary trigger layered on top of it.

```
4H DI Spread > +33      →  Strong Bull regime
4H DI Spread +28 to +33 →  Moderate Bull regime
4H DI Spread -29 to +28 →  Ranging / Neutral regime
4H DI Spread -29 to -32 →  Slight Bear band
4H DI Spread < -32      →  Strong Bear regime
```

The regime determines which playbook applies. You do not trade against the regime classification.

---

## Setup 1 — Bullish Continuation
**Expected return: +39.6 bps | 34 signals/year | avg duration 1.3 hrs**

### Conditions (all must be true)
| TF | Indicator | Condition | Meaning |
|---|---|---|---|
| 4H | DI spread | between +27.9 and +33.1 | Buyers in control, not overextended |
| 45m | Fib oscillator | ≤ 84 | 45m has not blown off to overbought |
| 15m | DI+ | > 24 | Short-term buying pressure still active |

### Logic
The 4H is bullish but sitting in the moderate zone — not so extended that a reversal is imminent.
The 45m Fib filter removes entries where the short-term move has already peaked.
The 15m DI+ confirms buyers are still active at the entry point rather than fading.

### Entry
Long on the 15m bar where all three conditions are simultaneously met.

### Exit
Data measured 180m (3H) forward returns. Close or reduce at 3H from entry,
or on loss of 4H DI spread above +27.9, whichever comes first.

---

## Setup 2 — Strong Trend Continuation
**Expected return: +21.3 bps | 24 signals/year | avg duration 1.8 hrs**

### Conditions (all must be true)
| TF | Indicator | Condition | Meaning |
|---|---|---|---|
| 4H | DI spread | > +33.1 | 4H is in a strong uptrend |
| 15m | DI ratio (DI+ / (DI+ + DI-)) | > 0.712 | 15m buyers clearly dominant (>71% of directional flow) |

### Logic
The strongest bull regime. No oscillator oversold filter needed —
this is pure momentum continuation. The 15m DI ratio threshold of 0.71
filters out periods where short-term momentum has rotated despite the strong 4H trend.

### Entry
Long on the 15m bar where both conditions are met.

### Exit
Trail — hold while 4H DI spread stays above +33 and 15m DI ratio stays above 0.6.
Exit on 4H regime drop below +28 (regime change) or DI ratio collapse.

---

## Setup 3 — Counter-Trend Bounce
**Expected return: +27.5 bps | 43 signals/year | avg duration 1.0 hr**

### Conditions (all must be true)
| TF | Indicator | Condition | Meaning |
|---|---|---|---|
| 4H | DI spread | ≤ +27.9 | 4H is neutral to bearish (not in bull regime) |
| 15m | ADX × DI spread | ≤ −20.5 | Strong bearish directional move on 15m — exhaustion signal |

### Logic
The 4H is not in a bull regime (ranging or bear). The 15m has a strong bearish
directional move underway (ADX high + DI- dominant). The combination signals
exhaustion of the short-term move — a bounce back toward equilibrium.

This is the counter-trend / mean-reversion play. Works because the 4H is not
in a strong downtrend — if it were, this same 15m exhaustion would be a short, not a long.

### Entry
Long on the 15m bar where both conditions are met.

### Exit
Short duration — average 1 hour. Exit at 4H DI spread crossing back above +28
(regime flip) or 2H time stop, whichever comes first.

---

## Setup 4 — Bear Band Mean Reversion
**Expected return: +27.4 bps | 16 signals/year | avg duration 4.8 hrs**

### Conditions (all must be true)
| TF | Indicator | Condition | Meaning |
|---|---|---|---|
| 4H | DI spread | between −31.6 and −29.2 | 4H in a specific slight-bear band |
| 15m | ADX × DI spread | > −20.5 | 15m does NOT have a strong bearish trend |

### Logic
The 4H is mildly bearish but sitting in a specific DI band (−31.6 to −29.2).
This narrow band appears to be a transitional zone where the downtrend is losing
conviction. Combined with the absence of a strong 15m bearish move, price tends
to mean-revert upward.

Note: this setup fires only 16 times per year and lasts nearly 5 hours on average.
It is better suited to a 4H entry and hold rather than a 15m scalp.

### Entry
Long on the 4H bar where conditions are met. Check 15m for a clean entry within the 4H bar.

### Exit
Hold until 4H DI spread exits the band (above −29.2 or below −31.6).
If it breaks below −31.6 the setup is invalidated — this is now Setup 2 SHORT territory.

---

## Setup 5 — The Oversold Trap (SHORT)
**Expected return: −31.3 bps on long / +31.3 bps on short | 135 signals/year | avg 34 min**

### Conditions (all must be true)
| TF | Indicator | Condition | Meaning |
|---|---|---|---|
| 4H | DI spread | < −31.6 | 4H in a strong downtrend |
| 15m | ADX × DI spread | > −20.5 | 15m does NOT have strong bearish momentum |
| All TFs | Composite OS score | ≥ 6 of 7 | Nearly all TFs show oversold readings |

### Logic
**This is the most important finding in the entire analysis.**

When the 4H is in a strong downtrend AND most timeframes are showing oversold readings —
that is NOT a bounce signal. It is a continuation short. The oversold reading
is a symptom of a strong trending market, not exhaustion.

The naive approach (osCount = 7, go long) produces the +26 bps we saw earlier
in aggregate — but that was masking this rule, which fires 135 times/year and
produces −31 bps. Most of the aggregate "oversold bounce" signal is actually
composed of Setups 1, 3, and 4 above where the 4H is not strongly bearish.

### Entry
**Short** (or do not go long) on the 15m bar where all three conditions are met.

### Exit
Fast — average duration 34 minutes. Exit at first 15m close with DI spread improving
or at 1H time stop. These are sharp, brief continuation moves, not extended trends.

---

## Decision Flow

```
Check 4H DI spread first — every bar

         DI spread > +33  ──────────►  Setup 2: Strong continuation long
                                        (confirm 15m DI ratio > 0.71)

  +28 < DI spread ≤ +33  ──────────►  Setup 1: Moderate continuation long
                                        (confirm 45m Fib ≤ 84 AND 15m DI+ > 24)

 −29 < DI spread ≤ +28   ──────────►  Setup 3: Counter-trend bounce long
                                        (confirm 15m ADX×DI ≤ −20.5)
                                        Otherwise: no trade

−31.6 < DI spread ≤ −29  ──────────►  Setup 4: Bear band mean reversion long
                                        (confirm 15m ADX×DI > −20.5)

        DI spread < −31.6 ──────────►  Setup 5: Oversold trap SHORT
                                        (confirm TF composite OS ≥ 6)
                                        Otherwise: no trade — strong bear, stand aside
```

---

## What the Data Doesn't Tell You

The analysis measured 180m forward returns from the bar the condition was met.
The following still need to be defined through further testing:

- **Stop loss placement** — the data shows expected return but not drawdown profile
- **Position sizing** — all signals treated equally; some likely have better risk-adjusted returns
- **Slippage model** — Binance perps taker fee ~0.05% = 5 bps round trip, which eats into the smaller setups significantly
- **Signal overlap handling** — what to do if Setup 1 and Setup 3 fire simultaneously
- **Regime transition management** — what happens to an open Setup 1 trade if 4H DI spread drops below +27.9 mid-trade

---

## Signal Frequencies Summary

| Setup | Direction | Signals/year | Signals/month | Avg hold | Expected bps |
|---|---|---|---|---|---|
| 1 — Moderate bull continuation | Long | 34 | 2.9 | 1.3H | +39.6 |
| 2 — Strong bull continuation | Long | 24 | 2.0 | 1.8H | +21.3 |
| 3 — Counter-trend bounce | Long | 43 | 3.6 | 1.0H | +27.5 |
| 4 — Bear band reversion | Long | 16 | 1.3 | 4.8H | +27.4 |
| 5 — Oversold trap | Short | 135 | 11.2 | 0.6H | +31.3 |
| **All combined** | Both | **252** | **21** | — | — |
