# Version 0.2.0 release candidate

## Changes since the initial 0.1.0 implementation

- Public predictive scoring adapters for Gaussian, heteroskedastic, robust and joint GP models.
- Classification scores, label-request ranking and normal-reference calibration.
- Physics calibration, parameter shifts and causal mechanism diagnosis.
- Forecast scoring, state innovations and finite-horizon threshold crossing risk.
- Nonlinear fidelity scoring and monitoring design evaluation.
- Extended SECOM, CWRU and synthetic monitoring comparisons.
- Public export regression test (48 exports at candidate preparation).

## Installation and compatibility

Python 3.11 or newer; CI covers 3.11–3.13 on Windows and Ubuntu.
NumPy remains the only required runtime dependency. Classical, signal and
timeseries extras are unchanged. GP integration is optional; use the pinned
robotorchan revision and CPU Torch environment documented in the [README](../README.md).
No unverified minimum robotorchan release version is declared.

## Evidence and limitations

- [Tabular benchmark](benchmark.md): exploratory chronological SECOM comparison;
  improved ranking does not establish useful constrained detection performance.
- [Vibration benchmark](cwru-benchmark.md): four held-out loads, not independent
  machines; low-fidelity data are an analytic training-derived surrogate.
- [Monitoring design](monitoring-design.md): three synthetic seeds, no
  demonstrated statistical superiority of BO over random search.

The project remains pre-alpha. No production-readiness, hardware latency,
independent machine generalization or calibrated causal attribution guarantee
is claimed. Historical 0.1.0 benchmark artifacts retain their original labels.

## Release gate

Before tagging or publishing, verify the final candidate commit's CI, wheel
and sdist metadata and installed public exports. Confirm the GP and temporal
integration jobs and CWRU benchmark. Publication requires maintainer approval.
This document describes a candidate, not an already published release.
