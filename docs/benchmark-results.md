# Phase 4 reference benchmark

The reference run completed 364 of 368 requested comparisons with no execution
failures. Four configured comparisons had no threshold that met the selection
budget. Each case is retained in the run records.

## Synthetic monitoring

Each regime has 30 faults and 68 simulated hours of labeled normal exposure
across ten test seeds. The table uses thresholds selected with the 0.5-event
per normal hour cap on the independent selection streams. Rates in the table
are measured on test. The median delay counts detected faults.

| Method | Known conditions detected / faults | Known false alarms per hour | Known median delay | High-speed conditions detected / faults |
| --- | ---: | ---: | ---: | ---: |
| MAD | 11/27 | 0.408 | 420 s | 7/30 |
| Isolation Forest | 12/30 | 0.191 | 870 s | 8/30 |
| PCA SPE | 30/30 | 0.074 | 90 s | 20/30 |
| PCA T² | 7/24 | 0.313 | 540 s | 7/30 |
| Quadratic Ridge | 30/30 | 0.132 | 60 s | 19/30 |
| GP absolute standardized residual | 30/30 | 0.059 | 60 s | 20/30 |
| GP NLPD | 30/30 | 0.059 | 60 s | 20/30 |
| Physics-mean GP | 30/30 | 0.044 | 60 s | 20/30 |
| Physics-mean GP with extrapolation bias | 30/30 | 0.044 | 60 s | 20/30 |

The 27 and 24 denominators for MAD and PCA T² reflect one and two known-condition
seeds without feasible selection operating points. The high-speed policy holds
143 unsupported points and 8 missing points per test stream, a 31.46% overall
abstention rate. One injected fault per seed lies entirely within the held
high-speed region. Physics-mean GP scores still rank faults more effectively
than the biased extrapolation in this fixture. The mean raw point AP is 0.918
against 0.426, while the shared hold rule yields identical event counts.

The known-condition GP recall difference against MAD averaged +0.593 across
nine eligible paired seeds. The descriptive percentile interval was
[+0.370, +0.815]. Quadratic Ridge had the same paired recall in this fixture.

## SECOM quality data

There were 17 rejected and 297 accepted products in the test interval. Under
the selection budget of 20 alerts per 1,000 accepted products, none of the
three feasible methods detected a rejected product. Isolation Forest had no
feasible selection threshold. PCA SPE and T² each flagged five accepted
products in test (16.84 per 1,000); MAD flagged eight (26.94 per 1,000).
At fixed alpha 0.02, both PCA scores flagged 2 of 17 rejects with 123 and 125
accepted-product alerts respectively. The product labels provide a difficult
quality-ranking example on this time split. [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom)

## Waveform inference on development CPU

A separate process timed 1,000 windows after 20 warm-up calls. For the
512-sample, 2,048 Hz waveform, the feature-to-decision p50 was 0.704 ms,
p95 was 4.821 ms and p99 was 7.284 ms. The first model-ready call was 0.827 ms
and the process peak RSS was about 137 MiB. The timing includes Welch features,
MAD inference, calibration and the event tracker. It excludes window
acquisition, transport and process startup. A target Edge device remains a
separate measurement.

## Reference records

[Manifest and source hashes](reference/manifest.json) ·
[Summary](reference/summary.csv) ·
[Seed-paired differences](reference/paired.csv) ·
[Paired bootstrap intervals](reference/paired_intervals.csv) ·
[Per-run records](reference/runs.jsonl.gz) ·
[Standalone waveform timing](reference/wave-resource.json)
