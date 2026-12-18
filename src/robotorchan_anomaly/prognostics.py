"""Forecast scoring, state innovations, and pathwise threshold-crossing risk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .innovations import InnovationScores, gaussian_innovation_scores
from .scoring import gaussian_observation_score

if TYPE_CHECKING:
    from robotorchan.temporal import ForecastResult, KalmanResult
    from torch import Tensor


def forecast_observation_scores(
    forecast: ForecastResult,
    y: Tensor,
    *,
    method: Literal["absolute_residual", "absolute_z", "nlpd"] = "absolute_z",
) -> Tensor:
    """Score aligned observations against previously issued forecast moments.

    Supports (horizon, channels) and leading origin dimensions, including
    native rolling_forecast_backtest results. Forecast variance must include
    observation noise exactly once. The caller controls forecast issuance,
    availability and alignment; future labels must not enter the predictor.
    For non-Gaussian forecasts NLPD is a moment-matched Gaussian score.
    Calibrate separately by horizon/channel or a fixed aggregation.
    """
    return gaussian_observation_score(
        y, mean=forecast.mean, variance=forecast.variance, method=method
    )


def state_innovation_scores(
    result: KalmanResult,
    observations: Tensor,
    *,
    observation_matrix: Tensor,
    observation_covariance: Tensor,
    observation_offset: Tensor | None = None,
) -> InnovationScores:
    """Score the pre-update observation predictions from an upstream filter.

    Accepts full retained Kalman history (not a smoother or final-state-only
    result), observations (n, m), shared H (m, d) or per-row H (n, m, d),
    and total observation noise R (m, m) or (n, m, m). The optional offset
    is (m,) or (n, m). For EKF supply the linearized observation map H and
    offset h(x_pred) - H x_pred. Use physical, not reweighted, measurement
    noise when monitoring robust filters. These are Gaussian working scores,
    not the likelihood of a non-Gaussian or reweighted filter.
    Missing channels are handled by the existing innovation scorer.
    Returns CPU NumPy arrays. No filtering or smoothing is performed here.
    """
    import torch

    mean, covariance = result.predicted_mean, result.predicted_covariance
    if observations.ndim != 2 or mean.ndim != 2 or not all(observations.shape):
        raise ValueError("Expected full state history and observations (n, m).")
    n, m = observations.shape
    d = mean.shape[1]
    if (
        not d
        or mean.shape != (n, d)
        or covariance.shape != (n, d, d)
        or observation_matrix.shape not in ((m, d), (n, m, d))
        or observation_covariance.shape not in ((m, m), (n, m, m))
        or (
            observation_offset is not None
            and observation_offset.shape not in ((m,), (n, m))
        )
    ):
        raise ValueError("State and observation dimensions must align.")
    inputs = (mean, covariance, observation_matrix, observation_covariance)
    if observation_offset is not None:
        inputs = (*inputs, observation_offset)
    if not observations.is_floating_point() or any(
        t.dtype != observations.dtype
        or t.device != observations.device
        or not torch.isfinite(t).all()
        for t in inputs
    ):
        raise ValueError("State and observation tensors must share finite floating dtype/device.")
    if not torch.allclose(observation_covariance, observation_covariance.mT):
        raise ValueError("Observation noise covariance must be symmetric.")
    if (torch.linalg.eigvalsh(observation_covariance) < 0).any():
        raise ValueError("Observation noise covariance must be positive semidefinite.")
    with torch.no_grad():
        prediction = (observation_matrix @ mean.unsqueeze(-1)).squeeze(-1)
        if observation_offset is not None:
            prediction = prediction + observation_offset
        total = (
            observation_matrix @ covariance @ observation_matrix.mT + observation_covariance
        )

    def cpu(t: Tensor):
        return t.detach().to(dtype=torch.float64).cpu().numpy()

    return gaussian_innovation_scores(
        cpu(observations), mean=cpu(prediction), covariance=cpu(total)
    )


@dataclass(frozen=True)
class ThresholdCrossingRisk:
    """Pathwise probability of a limit violation at sampled future times.

    first_crossing_probability and cumulative_probability have shape (horizon,).
    marginal_probability has shape (horizon, channels). no_crossing_probability
    is the probability mass right-censored beyond the forecast horizon.
    """

    marginal_probability: Tensor
    first_crossing_probability: Tensor
    cumulative_probability: Tensor
    no_crossing_probability: Tensor


def forecast_threshold_risk(
    forecast: ForecastResult,
    *,
    lower: float | Tensor | None = None,
    upper: float | Tensor | None = None,
) -> ThresholdCrossingRisk:
    """Estimate future limit-crossing risk from native joint trajectory draws.

    Accept a single origin's samples (draws, horizon, channels); select an
    origin explicitly for batched/direct forecasts. Supply at least one
    inclusive limit, scalar or per-channel vector. A path crosses at the
    first sampled time any channel reaches/exceeds its upper limit or
    reaches/falls below its lower limit. The same draws are used throughout,
    preserving represented temporal and channel dependence. No independent
    marginal approximation or new forecasting model is used.

    Use latent degradation trajectories for physical life limits, or noisy
    observation trajectories for measured-value limits. This is a finite
    horizon, discrete-time Monte Carlo estimate, not a guaranteed failure
    probability or extrapolated mean remaining useful life. Paths that do
    not cross are right-censored. The supplied forecasts must be appropriate
    for actual degradation, not merely a stationary normal-reference model.
    """
    import torch

    samples = forecast.samples
    if samples is None:
        raise ValueError("Joint forecast trajectory samples are required.")
    if (
        samples.ndim != 3
        or not all(samples.shape)
        or not samples.is_floating_point()
        or not torch.isfinite(samples).all()
        or forecast.mean.shape != samples.shape[1:]
        or forecast.variance.shape != samples.shape[1:]
    ):
        raise ValueError("Expected finite single-origin samples (draws, horizon, channels).")
    if lower is None and upper is None:
        raise ValueError("At least one threshold is required.")

    def limit(value: float | Tensor) -> Tensor:
        if isinstance(value, torch.Tensor) and (
            value.dtype != samples.dtype or value.device != samples.device
        ):
            raise ValueError("Threshold tensor must match sample dtype and device.")
        tensor = torch.as_tensor(value, dtype=samples.dtype, device=samples.device)
        if tensor.shape not in ((), (samples.shape[-1],)) or not torch.isfinite(tensor).all():
            raise ValueError("Threshold must be finite scalar or per-channel vector.")
        return tensor

    low = None if lower is None else limit(lower)
    high = None if upper is None else limit(upper)
    if low is not None and high is not None and (low >= high).any():
        raise ValueError("Lower threshold must be strictly below upper threshold.")
    with torch.no_grad():
        crossing = torch.zeros_like(samples, dtype=torch.bool)
        if low is not None:
            crossing |= samples <= low
        if high is not None:
            crossing |= samples >= high
        cumulative = crossing.any(dim=-1).to(torch.int64).cummax(dim=-1).values.bool()
        first = cumulative & ~torch.cat(
            (torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), dim=-1
        )
        return ThresholdCrossingRisk(
            crossing.to(samples.dtype).mean(dim=0),
            first.to(samples.dtype).mean(dim=0),
            cumulative.to(samples.dtype).mean(dim=0),
            (~cumulative[:, -1]).to(samples.dtype).mean(),
        )
