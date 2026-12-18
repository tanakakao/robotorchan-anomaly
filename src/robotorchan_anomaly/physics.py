"""Monitoring adapters for calibrated physical response models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .innovations import gaussian_innovation_scores
from .scoring import gaussian_observation_score

if TYPE_CHECKING:
    from robotorchan.physics import GaussianCalibration
    from torch import Tensor
    from torch.distributions import MultivariateNormal


def calibrated_physics_scores(
    calibration: GaussianCalibration,
    parameter_samples: Tensor,
    X: Tensor,
    y: Tensor,
    *,
    observation_variance: float | Tensor,
    method: Literal["absolute_residual", "absolute_z", "nlpd"] = "absolute_z",
    jitter: float = 0.0,
) -> Tensor:
    """Score scalar observations against a frozen normal physical calibration.

    Uses robotorchan's conditional_prediction and calibration_predictive_moments
    to include both conditional discrepancy uncertainty and parameter
    uncertainty. The calibration and parameter draws must use only normal
    training observations, not the current observations being scored.

    X is (rows, features), y is (rows, 1); all tensors share floating dtype
    and device. Observation variance is scalar or shaped like y, in squared
    original output units. The upstream conditional prediction is latent,
    so new measurement variance is added once. Jitter is explicit and passed
    to the upstream conditional prediction, never estimated from y.

    The predictive mixture is represented by its first two moments; NLPD
    is a Gaussian approximation, not the exact mixture log density.
    The upstream moment routine forms full test covariance for each draw.
    Use caller-controlled chunks for large tables. Missing y remains NaN.
    """
    import torch
    from robotorchan.physics import calibration_predictive_moments

    if (
        not isinstance(X, torch.Tensor)
        or not isinstance(y, torch.Tensor)
        or X.ndim != 2
        or not all(X.shape)
        or y.shape != (X.shape[0], 1)
        or not X.is_floating_point()
        or X.dtype != y.dtype
        or X.device != y.device
        or not torch.isfinite(X).all()
        or torch.isinf(y).any()
    ):
        raise ValueError("Expected finite floating X and scalar observation rows (n, 1).")
    if (
        not isinstance(parameter_samples, torch.Tensor)
        or parameter_samples.ndim < 2
        or not parameter_samples.numel()
        or parameter_samples.dtype != X.dtype
        or parameter_samples.device != X.device
        or not torch.isfinite(parameter_samples).all()
    ):
        raise ValueError("Parameter draws must be finite and match X dtype and device.")
    if not isfinite(jitter) or jitter < 0:
        raise ValueError("Jitter must be finite and nonnegative.")
    if isinstance(observation_variance, torch.Tensor) and (
        observation_variance.dtype != X.dtype or observation_variance.device != X.device
    ):
        raise ValueError("Observation variance must match X dtype and device.")
    noise = torch.as_tensor(observation_variance, dtype=X.dtype, device=X.device)
    if noise.ndim == 0:
        noise = noise.expand_as(y)
    if noise.shape != y.shape or not (torch.isfinite(noise) & (noise > 0)).all():
        raise ValueError("Observation variance must be finite, positive and scalar or match y.")
    with torch.no_grad():
        moments = calibration_predictive_moments(
            lambda theta: calibration.conditional_prediction(X, theta, jitter=jitter),
            parameter_samples,
        )
        mean = moments.mean.unsqueeze(-1)
        variance = moments.covariance_matrix.diagonal().unsqueeze(-1) + noise
        return gaussian_observation_score(y, mean=mean, variance=variance, method=method)


@dataclass(frozen=True)
class PhysicalParameterShift:
    """Difference of posterior means, marginal absolute z scores and joint NIS."""

    delta: NDArray[np.float64]
    absolute_z: NDArray[np.float64]
    nis: float


def physical_parameter_shift_scores(
    reference: MultivariateNormal,
    current: MultivariateNormal,
) -> PhysicalParameterShift:
    """Compare normal and current Gaussian parameter posterior distributions.

    Use compatible unbatched parameter vectors in the same inference
    coordinates and ordering. For independent posterior draws, the covariance
    of their difference is the sum of posterior covariances. The returned
    score is a standardized discrepancy, not a calibrated change-test p-value
    or a posterior probability of failure. Correlated draws need a different
    covariance calculation and are not supported by this adapter.

    Prefer independent, similarly sized observation windows with comparable
    operating conditions and the same calibration model and prior. Exclude
    poorly identifiable parameters or abstain; robotorchan's public
    calibration_identifiability can check local mean sensitivity. A shift
    can reflect model error, sensor bias, or operating changes as well as a
    physical fault. Validate thresholds using independent normal windows.

    Returns CPU NumPy float64 marginal arrays and a joint scalar NIS.
    """
    import torch
    from torch.distributions import MultivariateNormal

    if not isinstance(reference, MultivariateNormal) or not isinstance(
        current, MultivariateNormal
    ):
        raise TypeError("Expected Gaussian parameter posteriors.")
    left, right = reference.mean, current.mean
    if (
        left.ndim != 1
        or not left.numel()
        or left.shape != right.shape
        or left.dtype != right.dtype
        or left.device != right.device
        or not torch.isfinite(left).all()
        or not torch.isfinite(right).all()
    ):
        raise ValueError("Expected compatible finite unbatched parameter vectors.")
    with torch.no_grad():
        delta = (right - left).to(dtype=torch.float64).cpu().numpy()
        covariance = (
            (reference.covariance_matrix + current.covariance_matrix)
            .to(dtype=torch.float64)
            .cpu()
            .numpy()
        )
    zero = np.zeros_like(delta)
    joint = gaussian_innovation_scores(delta[None, :], mean=zero[None, :], covariance=covariance)
    marginal = gaussian_observation_score(delta, mean=zero, variance=np.diag(covariance))
    return PhysicalParameterShift(delta, marginal, float(joint.nis[0]))
