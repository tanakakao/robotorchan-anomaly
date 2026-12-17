# Temporal monitoring

Use the public time-series functions with the existing scores, calibration and
EventTracker APIs. Install the signal and time-series extras to run the
[notebook](../examples/temporal_monitoring.ipynb) or
[Python replay](../examples/temporal_monitoring.py).

| Operation | Contract |
| --- | --- |
| `welch_features` | RMS followed by integrated Welch band powers. Supply a complete window, sampling rate, segment size and half-open frequency bands. A missing observation yields missing features. Use the right edge of the acquired window as the earliest decision time. |
| `past_subsequence_scores` | STUMPY MASS measures the nearest nonoverlapping past window in a bounded lookback. Scores align to the query's right edge. Warm-up, missing queries and absence of finite matches yield NaN. Normalized distance emphasizes shape. Raw distance includes amplitude. |
| `offline_changepoints` | L2 PELT returns internal zero-based boundaries as the start indices of new segments. Supply finite observations and a penalty chosen outside evaluation. A boundary uses the complete series and is retrospective. |
| `online_mean_changes` | ADWIN obtains observations in arrival order and returns the original indices of notifications. Missing values do not advance the detector's observation count. A shift in mean supports investigation of a regime change. |
| `ConfirmedNormalCalibrator` | Use a bounded rolling normal reference. Score first. Call `confirm` when an external label arrives, identifying the sample ID and observation time. Only confirmed normal, finite observations within support or with unknown support enter the reference. Unavailable or expired samples leave it intact. |

The rolling past reference can include earlier faults. Use independently
verified normal history when that contamination would confound interpretation.
Rank p-values in an adaptive or dependent stream are operational rarity scores.
Measure recurrent alerts and missed faults on independent chronological streams.

The adaptive calibrator updates score references in memory. Models and their
training remain caller-owned. The Phase 2 checkpoint API continues to save
the fixed RankCalibrator and EventTracker. Use one adaptive calibrator per
stream, process arrivals in order, and choose a pending capacity sufficient
for the actual confirmation delay.

[SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) ·
[STUMPY MASS](https://stumpy.readthedocs.io/en/latest/api.html) ·
[ruptures PELT](https://centre-borelli.github.io/ruptures-docs/code-reference/detection/pelt-reference/) ·
[River ADWIN](https://riverml.xyz/latest/api/drift/ADWIN/)

## Synthetic replay

- The waveform example uses 256-sample windows at 1,024 Hz, a clean fit
  period, an independent normal calibration period and a fault in the
  320 Hz band. With the default event tracker it detects the injected event
  after 0.25 s from the first faulty window's right edge. It reports zero
  false alarm events and one abstention.
- The change begins at sample 128. PELT estimates boundary 128. ADWIN
  issues its first notification at sample 142 with seven missing
  observations before the change.
- The adaptive comparison uses the same four-step label delay for both update
  policies. The unconditional comparator treats every available score as
  eligible for the normal reference. The confirmed-normal comparator uses
  the simulator's labels when they become available.

| Policy | Normal points alerted after the condition change | Fault points alerted / 40 |
| --- | ---: | ---: |
| Fixed | 107 | 40 |
| Unconditional update | 14 | 10 |
| Confirmed-normal update | 16 | 40 |

The comparison uses known simulated labels and one fixed seed. The counts
describe point decisions. On real equipment, both confirmation accuracy and
latency affect what enters the normal reference.
