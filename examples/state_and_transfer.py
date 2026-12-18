"""Reproduce state-space and tabular equipment-transfer monitoring on CPU."""

import numpy as np
import torch
from robotorchan.models.standard.single_task import SingleTaskGP
from robotorchan.physics import PhysicsMean, extended_kalman_filter, fit_calibration_map
from robotorchan.temporal import LinearStateSpace, joint_forecast, multivariate_kalman_filter
from scipy.stats import chi2

from robotorchan_anomaly import (
    EventTracker,
    RankCalibrator,
    TimeInterval,
    evaluate_events,
    gaussian_observation_score,
    state_innovation_scores,
)

DTYPE = torch.float64
STATE_FAULT = slice(140, 170)
STATE_SHAPE = (240, 2)


def observe_heat_flow(state, time):
    """Nonlinear sensor response in centered physical units."""
    return torch.stack((state[0], state[1] + 0.15 * state[0].square()))


def state_demo():
    rng = np.random.default_rng(26)
    times = torch.arange(STATE_SHAPE[0], dtype=DTYPE)
    decay = torch.tensor([0.91, 0.87], dtype=DTYPE)
    stationary = torch.tensor([[0.30, 0.10], [0.10, 0.20]], dtype=DTYPE)
    q = stationary - decay[:, None] * stationary * decay[None, :]
    noise = torch.tensor([[0.15, 0.055], [0.055, 0.11]], dtype=DTYPE)
    h = torch.eye(2, dtype=DTYPE)
    missing = rng.random(STATE_SHAPE) < 0.13
    missing[60] = True

    def linear(state, time):
        return state

    def transition(previous, start, end):
        return previous * decay.pow(end - start)

    def sample(seed, observation, fault=None):
        generator = np.random.default_rng(seed)
        state = generator.multivariate_normal(np.zeros(2), stationary.numpy())
        latent = []
        for index in range(STATE_SHAPE[0]):
            if index:
                state = decay.numpy() * state + generator.multivariate_normal(
                    np.zeros(2), q.numpy()
                )
            if fault == "state" and index in range(STATE_FAULT.start, STATE_FAULT.stop):
                state = state + np.array([0.9, -0.45])
            latent.append(observation(torch.as_tensor(state), times[index]).numpy())
        y = np.asarray(latent) + generator.multivariate_normal(
            np.zeros(2), noise.numpy(), STATE_SHAPE[0]
        )
        if fault == "sensor":
            y[STATE_FAULT, 0] += 2.5
        y[missing] = np.nan
        return torch.as_tensor(y)

    def result(y, mode):
        if mode == "EKF":
            fit = extended_kalman_filter(
                times,
                y,
                times.new_zeros(2),
                stationary,
                transition=transition,
                observation=observe_heat_flow,
                process_covariance=lambda state, start, end: q,
                observation_covariance=noise,
            )
            mean = torch.vmap(observe_heat_flow)(fit.predicted_mean, times)
            jacobian = torch.vmap(torch.func.jacrev(observe_heat_flow))(fit.predicted_mean, times)
            offset = mean - (jacobian @ fit.predicted_mean.unsqueeze(-1)).squeeze(-1)
            observation_matrix = jacobian
        else:
            system = LinearStateSpace(decay.log().diag(), stationary, h)
            fit = multivariate_kalman_filter(
                system,
                times,
                y,
                times.new_full((2,), 0.04),
                noise_covariance=noise - 0.04 * h,
                innovation_df=4 if mode == "robust KF" else None,
            )
            offset = None
            observation_matrix = h
        scores = state_innovation_scores(
            fit, y, observation_matrix=observation_matrix,
            observation_covariance=noise, observation_offset=offset,
        )
        observed = scores.observed_count > 0
        # Normalize for the varying number of available sensor channels.
        tail = np.full(len(y), np.nan)
        tail[observed] = -chi2.logsf(scores.nis[observed], scores.observed_count[observed])
        return tail, scores, fit

    output = []
    for mode, observation in [
        ("KF", linear),
        ("robust KF", linear),
        ("EKF", observe_heat_flow),
        ("misspecified KF", observe_heat_flow),
    ]:
        reference, _, _ = result(sample(42, observation), mode)
        cal = RankCalibrator(alpha=0.05, score_id="nis-tail", profile_id=mode).fit(
            reference[np.isfinite(reference)]
        )
        for fault in ("sensor", "state"):
            test = sample(41, observation, fault=fault)
            tail, scores, fit = result(test, mode)
            decisions = cal.detect(tail).decision
            tracker = EventTracker()
            events = []
            for index, decision in enumerate(decisions):
                update = tracker.step(str(index), decision, timestamp=float(index))
                if update.transition == "opened":
                    events.append(update.event)
            evaluation = evaluate_events(
                events,
                normal_intervals=[TimeInterval(0, 140), TimeInterval(170, len(test))],
                fault_intervals=[TimeInterval(140, 170)],
            )
            output.append(
                {
                    "model": mode,
                    "fault": fault,
                    "false_events": len(evaluation.false_alarm_ids),
                    "delay": evaluation.matches[0].delay_seconds if evaluation.matches else None,
                    "fault_points": int(np.count_nonzero(decisions[STATE_FAULT] == "alert")),
                    "abstentions": int(np.count_nonzero(decisions == "abstain")),
                }
            )
            assert scores.observed_count[60] == 0 and decisions[60] == "abstain"
            if mode != "robust KF":
                np.testing.assert_allclose(np.nansum(scores.nlpd), -fit.log_likelihood.item())
    return output


def transfer_demo():
    """Compare ordinary GP and physical/residual models with equal target data."""
    rng = np.random.default_rng(12)

    def x_rows(n):
        return torch.as_tensor(rng.uniform(0.05, 0.95, (n, 2)))

    def physical(x):
        return 0.7 + 1.5 * x[..., 0].square() + 0.4 * x[..., 1]

    def discrepancy(x):
        return 0.37 * torch.sin(2 * torch.pi * x[..., 0]) * (0.4 + x[..., 1])

    def measured(x, *, sign=1, offset=0.0):
        return (
            physical(x)
            + sign * discrepancy(x)
            + offset
            + torch.as_tensor(rng.normal(0, 0.055, len(x)))
        )

    def fit_gp(x, y, mean=None):
        kwargs = (
            {} if mean is None else {"mean_module": PhysicsMean(mean), "outcome_transform": None}
        )
        gp = SingleTaskGP(x, y[:, None], **kwargs)
        gp.fit(optimizer_kwargs={"options": {"maxiter": 70}})
        return gp.eval()

    x_target, x_cal, x_test = x_rows(15), x_rows(200), x_rows(300)
    y_target, y_cal, y_test = [measured(x, offset=0.20) for x in (x_target, x_cal, x_test)]
    injected = np.arange(len(x_test)) % 3 == 0
    observed = y_test.clone()
    observed[injected] += 0.22

    x_source = x_rows(75)

    sources = {
        label: fit_gp(x_source, measured(x_source, sign=sign) - physical(x_source))
        for label, sign in [("related", 1), ("opposite", -1)]
    }

    def shared(x, source):
        shape = x.shape[:-1]
        with torch.no_grad():
            return joint_forecast(sources[source], x.reshape(-1, 2)).mean.reshape(shape)

    def calibrated_mean(baseline):
        residual = y_target - baseline(x_target)
        # Fit one equipment offset using only the common target training set.
        result = fit_calibration_map(
            lambda theta: (
                -0.5 * (((residual - theta[0]) / 0.15).square().sum() + theta.square().sum())
            ),
            x_target.new_zeros(1),
        )
        offset = result.mode.item()
        return lambda x: baseline(x) + offset

    configurations = [
        ("ordinary GP, target only", None),
        ("physical GP, target only", physical),
        ("misspecified physical GP", lambda x: 0.7 - 1.5 * x[..., 0].square()),
        *[
            (f"shared residual, {name}", lambda x, name=name: physical(x) + shared(x, name))
            for name in sources
        ],
    ]
    output = []
    for label, baseline in configurations:
        model = fit_gp(x_target, y_target, None if baseline is None else calibrated_mean(baseline))

        def scores(x, y, model):
            with torch.no_grad():
                prediction = joint_forecast(model, x, observation_noise=True)
                return (
                    gaussian_observation_score(
                        y[:, None],
                        mean=prediction.mean,
                        variance=prediction.variance,
                    )
                    .squeeze(1)
                    .numpy()
                )

        rank = RankCalibrator(alpha=0.05, score_id="absolute-z", profile_id=label)
        rank.fit(scores(x_cal, y_cal, model))
        alerts = rank.detect(scores(x_test, observed, model)).decision == "alert"
        with torch.no_grad():
            mean = joint_forecast(model, x_test).mean[:, 0]
            rmse = (mean - y_test).square().mean().sqrt().item()
        output.append(
            {
                "model": label,
                "clean_rmse": round(rmse, 4),
                "false_alerts": int(np.count_nonzero(alerts & ~injected)),
                "fault_alerts": int(np.count_nonzero(alerts & injected)),
            }
        )
    return output


if __name__ == "__main__":
    torch.set_num_threads(1)
    for row in [*state_demo(), *transfer_demo()]:
        print(row)
