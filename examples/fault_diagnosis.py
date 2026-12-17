"""Reproduce diagnosis and active observation for independent process records."""

import numpy as np
import torch
from robotorchan.acquisition.active_learning.classification import BALD
from robotorchan.causal import CausalGraph, CausalObservation, GPStructuralCausalModel

from robotorchan_anomaly import (
    ObservationCandidate,
    RankCalibrator,
    gaussian_observation_score,
    rank_observations,
)

NODES = ("load", "pressure", "flow", "quality")
SENSORS = NODES[1:]
HYPOTHESES = ((), ("pressure",), ("flow",), ("quality",), ("pressure", "quality"))
REQUESTS = (
    ("pressure-now", "pressure", 1.0, 1.0, 0.11),
    ("flow-now", "flow", 1.0, 1.0, 0.08),
    ("quality-repeat", "quality", 1.5, 2.0, 0.03),
    ("operator-label", "any", 2.0, 2.0, 0.12),
    ("pressure-pending", "pressure", 1.0, 1.0, 0.04),
    ("quality-lab", "quality", 1.5, 5.0, 0.02),
    ("flow-reference", "flow", 3.0, 1.0, 0.02),
)
PENDING = ("pressure-pending",)


def sample(generator, faults):
    """Generate observations with propagated changes and known local faults."""
    n = len(faults)
    load = generator.uniform(0.08, 0.92, n)
    pressure = 0.15 + 0.70 * load + generator.normal(0, 0.023, n)
    pressure += 0.17 * np.array(["pressure" in HYPOTHESES[i] for i in faults])
    flow = 0.12 + 0.82 * pressure + generator.normal(0, 0.026, n)
    flow += 0.18 * np.array(["flow" in HYPOTHESES[i] for i in faults])
    quality = 0.13 + 0.86 * flow + generator.normal(0, 0.031, n)
    quality += 0.22 * np.array(["quality" in HYPOTHESES[i] for i in faults])
    return np.column_stack((load, pressure, flow, quality))


def fit_mechanisms(training, *, misspecified=False):
    edges = [
        ("load", "pressure"),
        ("load" if misspecified else "pressure", "flow"),
        ("flow", "quality"),
    ]
    graph = CausalGraph.from_edges(edges, nodes=NODES)
    rows = [CausalObservation(dict(zip(NODES, map(float, row), strict=True))) for row in training]
    model = GPStructuralCausalModel(graph, rows)
    model.fit(optimizer_kwargs={"options": {"maxiter": 55}})
    return model


@torch.no_grad()
def mechanism_scores(model, training, rows):
    """Score each observed node given observed, in-range values of its parents."""
    scores = np.full((len(rows), len(SENSORS)), np.nan)
    reason = np.full(scores.shape, "missing_node_or_parent", dtype=object)
    for j, node in enumerate(SENSORS):
        parents = [NODES.index(parent) for parent in model.graph.parents_of(node)]
        x = rows[:, parents]
        y = rows[:, NODES.index(node)]
        complete = np.isfinite(y) & np.isfinite(x).all(axis=1)
        training_parents = training[:, parents]
        bounds = np.quantile(training_parents, [0, 1], axis=0)
        in_support = ((x >= bounds[0]) & (x <= bounds[1])).all(axis=1)
        use = complete & in_support
        reason[complete & ~in_support, j] = "parent_out_of_range"
        reason[use, j] = ""
        if use.any():
            posterior = model.mechanism_posterior(
                node, torch.as_tensor(x[use], dtype=model.dtype), observation_noise=True
            )
            scores[use, j] = gaussian_observation_score(
                y[use], mean=posterior.mean[:, 0].numpy(), variance=posterior.variance[:, 0].numpy()
            )
    return scores, reason


def detect(calibration, evaluation):
    """Return nodewise rank p-values and ranked candidate names per incident."""
    p_values = np.full_like(evaluation, np.nan)
    # Bonferroni across the three prespecified mechanisms, including missing ones.
    alpha = 0.05 / len(SENSORS)
    for j, node in enumerate(SENSORS):
        rank = RankCalibrator(alpha=alpha, score_id="absolute-z", profile_id=node)
        reference = calibration[:, j]
        p_values[:, j] = rank.fit(reference[np.isfinite(reference)]).p_values(evaluation[:, j])
    return p_values, [
        [SENSORS[j] for j in sorted(np.flatnonzero(p <= alpha), key=lambda j: (p[j], -row[j], j))]
        for p, row in zip(p_values, evaluation, strict=True)
    ]


def diagnosis_summary(ranks, faults):
    output = []
    for index, truth in enumerate(HYPOTHESES):
        subset = [rank for rank, label in zip(ranks, faults, strict=True) if label == index]
        cause = set(truth)
        output.append(
            {
                "true_faults": "+".join(truth) or "normal",
                "rows": len(subset),
                "alerts": sum(bool(rank) for rank in subset),
                "top1_correct": sum(bool(rank) and rank[0] in cause for rank in subset),
                "all_truth_in_top2": sum(
                    bool(cause) and cause.issubset(rank[:2]) for rank in subset
                ),
                "any_false_attribution": sum(bool(set(rank) - cause) for rank in subset),
            }
        )
    return output


class BinaryTestEvidence(torch.nn.Module):
    """Exact binary test information for a specified prior over fault hypotheses."""

    def __init__(self, positive_chance, prior):
        super().__init__()
        self.register_buffer("positive_chance", torch.as_tensor(positive_chance))
        self.register_buffer("prior", torch.as_tensor(prior))

    def mutual_information(self, x, *, num_samples):
        # Integrate the finite hypothesized mechanisms exactly.
        chance = self.positive_chance[x[..., 0].long()]
        marginal = chance @ self.prior

        def entropy(p):
            return -torch.special.xlogy(p, p) - torch.special.xlogy(1 - p, 1 - p)

        return (entropy(marginal) - entropy(chance) @ self.prior).clamp_min(0)


def observation_demo(faults, p_values, *, example_row):
    rng = np.random.default_rng(183)
    model_chances = np.asarray(
        [
            [
                1 - error if (bool(hypothesis) if node == "any" else node in hypothesis) else error
                for hypothesis in HYPOTHESES
            ]
            for _, node, _, _, error in REQUESTS
        ]
    )
    prior = np.full(len(HYPOTHESES), 1 / len(HYPOTHESES))
    index = np.arange(len(REQUESTS))
    positions = {request[0]: j for j, request in enumerate(REQUESTS)}
    # Use the upstream acquisition against a finite binary-outcome prediction model.
    acquisition = BALD(BinaryTestEvidence(model_chances, prior))
    values = acquisition(torch.as_tensor(index[:, None, None])).numpy()
    draws = rng.random((len(faults), len(REQUESTS)))
    records = {method: [] for method in ("random", "score", "BALD")}
    example = None
    for i, (truth, p) in enumerate(zip(faults, p_values, strict=True)):
        strength = -np.log(np.where(np.isfinite(p), p, 1))
        scores = [
            strength[SENSORS.index(node)] if node in SENSORS else strength.max()
            for _, node, _, _, _ in REQUESTS
        ]
        policies = {"random": np.ones(len(REQUESTS)), "score": scores, "BALD": values}
        # All policies receive the same budget remaining after reserving pending work.
        for method, policy in policies.items():
            feasible = rank_observations(
                [
                    ObservationCandidate(name, score, cost, delay)
                    for (name, _, cost, delay, _), score in zip(REQUESTS, policy, strict=True)
                ],
                budget=2,
                max_delay=2,
                pending_ids=PENDING,
            )
            chosen = rng.choice(feasible) if method == "random" else next(iter(feasible), None)
            posterior = prior
            outcome = None
            if chosen is not None:
                j = positions[chosen.request_id]
                outcome = bool(draws[i, j] < model_chances[j, truth])
                likelihood = model_chances[j] if outcome else 1 - model_chances[j]
                posterior = prior * likelihood
                posterior /= posterior.sum()
            # A policy that orders no additional measurement retains its initial belief.
            records[method].append(
                (
                    -np.log(posterior[truth]),
                    chosen.cost if chosen else 0,
                    chosen.delay if chosen else 0,
                    int(chosen is not None),
                )
            )
            if method == "BALD" and i == example_row:
                example = {
                    "request": chosen.request_id if chosen else None,
                    "delay": chosen.delay if chosen else None,
                    "result_at_arrival": outcome,
                    "hypothesis_prior": prior.tolist(),
                    "hypothesis_posterior_after_arrival": posterior.round(3).tolist(),
                }
    metrics = {}
    for method, data in records.items():
        loss, cost, delay, requested = np.asarray(data).T
        metrics[method] = {
            "mean_log_loss": round(float(loss.mean()), 3),
            "mean_cost": round(float(cost.mean()), 3),
            "mean_delay": round(float(delay.mean()), 3),
            "requests": int(requested.sum()),
        }
    return metrics, example


def run_demo():
    rng = np.random.default_rng(29)
    train = sample(rng, np.zeros(90, dtype=int))
    calibration = sample(rng, np.zeros(240, dtype=int))
    faults = np.tile(np.arange(len(HYPOTHESES)), 60)
    evaluation = sample(rng, faults)
    hidden = evaluation.copy()
    hidden[::3, 1] = np.nan
    correct = fit_mechanisms(train)
    wrong = fit_mechanisms(train, misspecified=True)

    def marginal(rows):
        return gaussian_observation_score(
            rows[:, 1:],
            mean=np.broadcast_to(train[:, 1:].mean(axis=0), rows[:, 1:].shape),
            variance=np.broadcast_to(train[:, 1:].var(axis=0, ddof=1), rows[:, 1:].shape),
        )

    normal_scores, _ = mechanism_scores(correct, train, calibration)
    diagnosis = {}
    for label, ref, test in [
        ("marginal", marginal(calibration), marginal(evaluation)),
        ("known DAG", normal_scores, mechanism_scores(correct, train, evaluation)[0]),
        (
            "wrong DAG",
            mechanism_scores(wrong, train, calibration)[0],
            mechanism_scores(wrong, train, evaluation)[0],
        ),
        ("missing pressure", normal_scores, mechanism_scores(correct, train, hidden)[0]),
    ]:
        _, ranked = detect(ref, test)
        diagnosis[label] = diagnosis_summary(ranked, faults)

    miss_scores, reason = mechanism_scores(correct, train, hidden)
    assert np.isnan(miss_scores[::3, :2]).all()
    p_values, ranked = detect(normal_scores, miss_scores)
    row = int(np.flatnonzero((faults == 1) & np.isnan(hidden[:, 1]))[0])
    selection, example = observation_demo(faults, p_values, example_row=row)
    example.update({"conditional_alerts": ranked[row], "score_status": reason[row].tolist()})
    return diagnosis, selection, example


if __name__ == "__main__":
    torch.set_num_threads(1)
    diagnostics, observations, incident = run_demo()
    for name, report in diagnostics.items():
        print(name, *report, sep="\n")
    print("Observation policies:", observations)
    print("Example incident:", incident)
