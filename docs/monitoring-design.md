# Sensor layout and monitoring policy optimization

A candidate configuration specifies sensors, sample interval, and alarm
policy. The anomaly library measures event-level performance; robotorchan
and BoTorch fit the surrogate and select the next configuration. No
application-specific BO optimizer is needed.

Run the synthetic example in the pinned GP environment from
[State and equipment transfer](state-and-transfer.md):

```bash
python examples/monitoring_design.py
```

The three-sensor example uses binary placement indicators, a discrete
sampling stride and a discrete rank threshold. Known constraints on sensor
count and sampling throughput filter the finite design pool. Each candidate
fits a MAD detector on the same independent normal training set and calibrates
on separate normal data. Fault campaigns are shared across candidates so
differences reflect the monitoring design rather than newly generated noise.
Each campaign preserves its full labelled time exposure, even when sampled
more sparsely. Use the same convention for simulator or measured streams.

The objective is maximize event recall, subject to observed false alarms
per normal hour <= 2 and point abstention rate <= 0.12. The candidate
evaluation uses an alarm event tracker and a 600-second detection deadline.
The default sample-count tracker policy means its physical window length
varies with stride. Precision and conditional detected delay are reported
as secondary metrics; a low delay alone can hide missed faults.

The example fits robotorchan SingleTaskGP to the three observed metrics and
uses native constrained qLogNoisyExpectedImprovement with finite-pool
optimize_acqf_discrete. Its three BO iterations use only development
campaigns. The final chosen configuration must satisfy the *observed*
development constraints; if none does, it returns no recommendation.
The final independent campaign is evaluated once after selection. Predicted
feasibility and observed development feasibility do not guarantee final
feasibility. The synthetic example is an integration demonstration, not
a comparative benchmark or a validated sensor layout.

For an external digital twin, replace the fixture with a configuration-
dependent simulator or previously collected sensor measurements, preserving
sensor units, physical time, independent runs and label availability.
Known installation, power and bandwidth constraints belong in the design
space; unknown detection performance constraints belong in the acquisition.
Use mixed/continuous or combinatorial optimizers in robotorchan when a
finite candidate pool is unsuitable. Real deployment must validate on
independent equipment and fault scenarios, including unsupported conditions.

## Reuse the evaluation API

```python
from robotorchan_anomaly import MonitoringStream, evaluate_monitoring_design

stream = MonitoringStream(timestamps, scores, normal_intervals, fault_intervals)
metrics = evaluate_monitoring_design(calibrator, [stream], max_delay_seconds=600)
```

The calibrator is already fitted on a separate normal reference, with
candidate-specific score semantics. Each stream starts a fresh event tracker.
Metrics aggregate counts/exposure across streams, rather than averaging
per-run ratios. Missing or out-of-support decisions count as abstentions.
Undefined metrics remain None; the application must choose how to handle
them before fitting a BO surrogate. Point abstention does not measure
wall-clock coverage of unsampled periods.
