# Vibration Trend Classification and Onset Estimation (v2)

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): classify a vibration amplitude time series and estimate the onset time of a lasting change.

## What it does

Given a series of timestamps and amplitude values, `main.py` returns one of five labels:

- `no_change` — no lasting change
- `step_stable` — a single persistent step to a new level
- `sustained_rise` — a gradual lasting rise
- `spike_recovery` — a brief spike that returns to baseline
- `insufficient_data` — not enough evidence to decide

The onset time is the estimated start of the lasting change, in the same time units as the input timestamps.

## Method

All classification works on log10 amplitude:

1. **Floor detection.** The inactive floor is found from the largest log gap in the sorted values. Readings above the floor are active; an isolated floor reading inside a long active stretch is treated as a glitch.
2. **Noise.** The noise level is estimated from the median absolute deviation of successive log differences.
3. **Spike first.** A sharp central peak that recovers to baseline within a few days is classified as `spike_recovery`.
4. **Lasting change.** A best 21-day split (median of the 21 days before vs after) finds the largest sustained shift. The onset is refined by a fraction-of-change crossing, with a robust tangent extrapolation for rises and a midpoint crossing for steps. A separation test guards the tangent: it is accepted only if the 21-day windows after and before it are clearly separated.
5. **v2 change (the only difference from v1).** For slow rises, the strict separation test used the 10th percentile of the post window, which a slow rise cannot pass inside 21 days, so a good tangent onset was rejected and the onset landed late. When that test fails, the tangent is now accepted if the *median* of the post window still exceeds the 75th percentile of the pre window, provided the tangent onset is at least 5 days earlier than the fraction onset. The median test still rejects pure noise, and the 5-day guard keeps accurate fraction onsets untouched on clean data.

## Usage

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads `<stem>.in` (JSON with `timestamps` and `values`, 4 to 30,000 readings) and writes `<stem>.out` (JSON with `label` and `onset_time`).

Python 3.13, standard library only. Runs in well under the 1.2 s per-case cap (30,000 readings in ~0.4 s).

## Results

- Dev examples: 8/8 pass (onsets within 0.1 days of the reference).
- Synthetic benchmark (800 series, same generator and seeds as v1): **576/800** vs v1's 571/800 — the improvement comes from slow-rise onsets landing earlier, with no seed regressing by more than 1.
- Deterministic: byte-identical outputs on repeat runs. Malformed or truncated inputs yield a valid `insufficient_data` answer.
