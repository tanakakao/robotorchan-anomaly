"""Optimize a synthetic sensor layout and monitoring policy with native BO."""

from itertools import product

import numpy as np
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.objective import GenericMCObjective
from botorch.optim import optimize_acqf_discrete
from robotorchan.models import SingleTaskGP

from robotorchan_anomaly import (
    MADDetector,
    MonitoringStream,
    RankCalibrator,
    TimeInterval,
    evaluate_monitoring_design,
)

FAR_LIMIT = 2.0
ABSTAIN_LIMIT = 0.12
STRIDES = (1, 2, 4)
ALPHAS = (0.02, 0.05, 0.10)
N = 180


def campaigns(seed):
    """Independent synthetic fault campaigns; one fault type per stream."""
    rng = np.random.default_rng(seed)
    signals = []
    effects = np.array([[3.0, 0.8, 1.4], [0.8, 3.0, 1.4], [1.3, 0.8, 3.0]])
    for effect in effects:
        y = rng.normal(size=(N, 3))
        y[60:120] += effect
        y[rng.random(y.shape) < 0.04] = np.nan
        signals.append(y)
    return signals


def design_pool():
    """Known installation and sample-throughput limits, before BO."""
    return [
        (mask, stride, alpha)
        for mask, stride, alpha in product(product((0, 1), repeat=3), STRIDES, ALPHAS)
        if 1 <= sum(mask) <= 2 and sum(mask) / stride <= 1.5
    ]


def encode(design):
    mask, stride, alpha = design
    return [*mask, np.log2(stride) / 2, (alpha - min(ALPHAS)) / (max(ALPHAS) - min(ALPHAS))]


def evaluate(design, training, calibration, signals):
    mask, stride, alpha = design
    columns = np.flatnonzero(mask)
    detector = MADDetector().fit(training[:, columns])
    normal = detector.score_samples(calibration[:, columns])
    rank = RankCalibrator(alpha=alpha, score_id="mad", profile_id=str(design))
    rank.fit(normal[np.isfinite(normal)])
    streams = [
        MonitoringStream(
            np.arange(0, N, stride) * 30,
            detector.score_samples(y[::stride, columns]),
            [TimeInterval(0, 1800), TimeInterval(3600, 5400)],
            [TimeInterval(1800, 3600)],
        )
        for y in signals
    ]
    metrics = evaluate_monitoring_design(rank, streams, max_delay_seconds=600)
    return metrics


def run_demo(seed=19):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training, calibration = rng.normal(size=(240, 3)), rng.normal(size=(400, 3))
    development = campaigns(seed + 2)
    designs = design_pool()
    pool = torch.tensor([encode(design) for design in designs], dtype=torch.double)
    evaluated = []
    metrics = []

    def measure(index):
        evaluated.append(index)
        m = evaluate(designs[index], training, calibration, development)
        metrics.append(m)
        return [m.recall, m.false_alarms_per_hour, m.abstention_rate]

    initial = rng.choice(len(designs), size=6, replace=False).tolist()
    outcomes = torch.tensor([measure(i) for i in initial], dtype=pool.dtype)
    for _ in range(3):
        # Independent GP outputs: recall, false alarm rate, abstention rate.
        # The small fixed variance is numerical regularization for this fixture,
        # not an estimate of deployment uncertainty.
        model = SingleTaskGP(
            pool[evaluated], outcomes, train_Yvar=torch.full_like(outcomes, 1e-4)
        )
        model.fit(optimizer_kwargs={"options": {"maxiter": 25}})
        model.eval()
        acquisition = qLogNoisyExpectedImprovement(
            model, X_baseline=pool[evaluated],
            objective=GenericMCObjective(lambda samples, X=None: samples[..., 0]),
            constraints=[
                lambda samples: samples[..., 1] - FAR_LIMIT,
                lambda samples: samples[..., 2] - ABSTAIN_LIMIT,
            ],
            prune_baseline=False, cache_root=False,
        )
        remaining = [i for i in range(len(designs)) if i not in evaluated]
        candidate, _ = optimize_acqf_discrete(
            acquisition, q=1, choices=pool[remaining], max_batch_size=32
        )
        index = int(torch.where((pool == candidate).all(dim=-1))[0].item())
        assert index in remaining
        outcomes = torch.cat((outcomes, pool.new_tensor([measure(index)])))
    # Equal-budget random baseline with the same initial configurations.
    remaining = [i for i in range(len(designs)) if i not in initial]
    random_indices = initial + rng.choice(remaining, size=3, replace=False).tolist()
    random_metrics = [
        evaluate(designs[i], training, calibration, development) for i in random_indices
    ]
    random_feasible = [
        i for i, m in enumerate(random_metrics)
        if m.false_alarms_per_hour <= FAR_LIMIT and m.abstention_rate <= ABSTAIN_LIMIT
    ]
    if random_feasible:
        random_best = max(
            random_feasible,
            key=lambda i: (random_metrics[i].recall, -random_metrics[i].false_alarms_per_hour),
        )
        random_chosen = designs[random_indices[random_best]]
        random_final = evaluate(random_chosen, training, calibration, campaigns(seed + 3))
        print("Random baseline design:", random_chosen)
        print("Random baseline held-out:", {
            "recall": random_final.recall,
            "false_alarms_per_hour": random_final.false_alarms_per_hour,
            "abstention_rate": random_final.abstention_rate,
            "feasible": random_final.false_alarms_per_hour <= FAR_LIMIT
            and random_final.abstention_rate <= ABSTAIN_LIMIT,
        })
    else:
        print("Random baseline: no empirically feasible design.")
    feasible = [
        i for i, m in enumerate(metrics)
        if m.false_alarms_per_hour <= FAR_LIMIT and m.abstention_rate <= ABSTAIN_LIMIT
    ]
    print(f"Evaluated {len(evaluated)} of {len(designs)} legal configurations.")
    if not feasible:
        print("No empirically feasible design found; no deployment recommendation.")
        return
    best = max(feasible, key=lambda i: (metrics[i].recall, -metrics[i].false_alarms_per_hour))
    chosen = designs[evaluated[best]]
    # Only now generate and evaluate the independent final campaign.
    final = evaluate(chosen, training, calibration, campaigns(seed + 3))
    print("Chosen (sensor mask, stride, alpha):", chosen)
    for name, result in (("development", metrics[best]), ("held-out", final)):
        print(name, {
            "recall": result.recall, "false_alarms_per_hour": result.false_alarms_per_hour,
            "abstention_rate": result.abstention_rate, "precision": result.precision,
            "mean_detected_delay_seconds": result.mean_detection_delay,
        })
    print("Held-out feasibility:", (
        final.false_alarms_per_hour <= FAR_LIMIT and final.abstention_rate <= ABSTAIN_LIMIT
    ))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (19, 29, 39):
        print(f"Monitoring comparison seed={seed}")
        run_demo(seed)
