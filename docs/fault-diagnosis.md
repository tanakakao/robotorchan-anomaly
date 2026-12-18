# Fault diagnosis and active observation

This example works with independent rows of operating conditions and sensor
measurements. It uses robotorchan's public `GPStructuralCausalModel` for
conditional predictions, and `BALD` to choose among candidate observations.

## Reproduce

In the environment from the [GP and state transfer guide](state-and-transfer.md):

```bash
python examples/fault_diagnosis.py
python -m jupyter lab examples/fault_diagnosis.ipynb
```

## From detection to candidate mechanisms

Use an existing process graph to specify which observed inputs predict each
sensor. In the synthetic example, load affects pressure, pressure affects flow,
and flow affects quality. Each mechanism GP uses 90 complete normal fit rows.
An independent set of 240 normal rows calibrates the absolute standardized
residual, with a separate reference per mechanism. The example uses a nominal
per-row alert budget of 0.05, divided across three prespecified mechanisms by
Bonferroni. The interpretation of the rank threshold requires exchangeability
with the matching normal reference.

A marginal score measures the rarity of a reading under normal operations.
A mechanism score measures the discrepancy after conditioning on its observed
parents. A large marginal flow reading can reflect upstream pressure. A large
conditional flow residual suggests examining the flow mechanism. An alarm
returns ranked hypotheses, which depend on the graph, the model, measured
conditioning variables, and support. Use experimental or inspection evidence
for a confirmed diagnosis.

The example abstains for a missing node or parent or for parent values outside
the training range. The range check is a simple screening rule. Correlated or
higher dimensional inputs can require a more specific support check. A
misspecified graph can misattribute propagation as a local failure. Multiple
mechanisms can exceed their thresholds at once.

### Reusable mechanism diagnosis API

```python
from robotorchan_anomaly import causal_mechanism_scores, diagnose_causal_mechanisms

# scm is a fitted robotorchan GPStructuralCausalModel trained on normal records.
normal = causal_mechanism_scores(scm, normal_calibration, columns=column_names)
current = causal_mechanism_scores(scm, current_rows, columns=column_names)
diagnosis = diagnose_causal_mechanisms(normal, current, alpha=0.05)
diagnosis.hypotheses  # ordered candidate local discrepancies, one tuple per row
diagnosis.decision    # normal / alert / abstain, one column per mechanism
diagnosis.reason      # missing / unsupported / insufficient calibration reasons
```

The scorer uses each native GP's observation posterior and its own complete
training support, excluding records intervened on that node. It accepts
independent observational tables with named columns; missing columns or NaN
measurements cause abstention where required. It excludes root nodes because
the upstream SCM uses empirical root distributions rather than GP mechanisms.
Root monitoring can use a separately calibrated marginal detector.

The diagnosis API uses independent normal scores from the same fixed model.
The Bonferroni allocation includes all specified mechanisms even if some are
missing. A mechanism with too few normal scores to attain its allocated
threshold abstains. Rank p-values are not probabilities of root cause.
The hypotheses are local deviations conditional on measured parents; hidden
confounding, incorrect graph structure, measurement error and extrapolation
can invalidate the interpretation. Multiple flagged mechanisms can coexist.
Use Phase 5's native acquisition/ranking interface for additional labelled
observations; an intervention should be selected and validated separately.

### Seeded evaluation

There are 60 independent evaluation rows for each of five conditions
(normal, pressure, flow, quality, and simultaneous pressure and quality).
For incorrect attribution, count rows where at least one flagged mechanism
is absent from the injected fault set. The known and misspecified graphs differ
only in the declared parent of flow.

| Score and graph | Pressure is top cause out of 60 | Pressure-fault rows with any incorrect attribution | Both faults in top two out of 60 |
|---|---:|---:|---:|
| Marginal scores | 8 | 22 | 6 |
| Conditional, known graph | 58 | 2 | 51 |
| Conditional, misspecified graph | 58 | 57 | 51 |
| Conditional, known graph with one in three pressure readings missing | 39 | 2 | 33 |

The script also reports alerts and incorrect attributions for the other fault
types and for healthy rows. These counts describe the specified simulation.

## Select a next observation

Use `ObservationCandidate(request_id, score, cost, delay)` for a request
such as a repeat reading, a sensor reading at a later slot, or an operator's
label. Call `rank_observations` with the remaining budget, maximum wait and
IDs of unresolved requests. Feasible positive-score candidates are ranked
by score divided by cost, then by shorter delay and request ID. Choose one
alternative and account for its cost in the calling application. The example
shows the starting hypothesis prior and the belief after a requested answer
arrives.

The BALD example scores a simulated binary test by the mutual information
between its result and a finite set of hypotheses. It integrates binary
entropy exactly using the assumed test error rates and a uniform hypothesis
prior. The score-policy baseline orders tests by the current node-wise rank
score per unit of cost. It can skip a request when all eligible scores are
zero. A rank p-value is a normal-reference tail rank and does not define a
hypothesis probability.

The three policies use the same remaining per-row budget of two units,
same maximum wait of two time units and same simulated outcomes for each
row/request combination. They can spend different amounts within those
limits. Mean cost and delay include rows where a policy made no request.

| Policy | Mean hypothesis log loss (lower is better) | Mean cost | Mean delay | Requests |
|---|---:|---:|---:|---:|
| Random feasible request | 1.253 | 1.378 | 1.520 | 300 |
| Current score per cost | 1.020 | 1.165 | 1.390 | 282 |
| BALD per cost | 1.042 | 1.500 | 2.000 | 300 |

The score policy uses the readings of the current row and has the lowest
log loss in this run. The BALD policy uses a fixed prior across rows, and its
test likelihoods match the synthetic outcome generator. In applications,
estimate test accuracy from reference inspections and choose a prior for
the incident population. The example selects observations only.
