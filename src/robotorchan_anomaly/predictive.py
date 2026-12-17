"""Thin, optional integration with fitted BoTorch-compatible Gaussian models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .scoring import gaussian_observation_score

if TYPE_CHECKING:
    from botorch.models.model import Model
    from torch import Tensor


def gaussian_model_scores(
    model: Model,
    X: Tensor,
    y: Tensor,
    *,
    observation_noise: bool | Tensor = True,
    method: Literal["absolute_residual", "absolute_z", "nlpd"] = "absolute_z",
) -> Tensor:
    """Score observed rows using a fitted Gaussian observation model.

    X has shape (rows, features), y has shape (rows, outputs). The return
    value has y's shape, dtype and device. Select an output or use an
    independently calibrated aggregation before passing it to RankCalibrator.

    Use a model whose public posterior provides Gaussian observation
    predictions, not a classifier's latent posterior or a non-Gaussian
    likelihood. The caller fits the model and supplies evaluation inputs
    without using current or future responses. Observation noise must be
    included once: True requests the native model noise; a tensor supplies
    variances in the model's outcome-transformed units (as in BoTorch).
    This function cannot verify that a custom model honors that contract.

    Missing observations may be NaN. Inputs must be finite. Support screening
    and reference selection remain caller-owned. No model fitting, update,
    device transfer or conversion to NumPy is performed.
    """
    import torch
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    if not isinstance(X, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("X and y must be Torch tensors.")
    if (
        X.ndim != 2
        or y.ndim != 2
        or not X.shape[0]
        or not X.shape[1]
        or not y.shape[1]
        or X.shape[0] != y.shape[0]
        or not X.is_floating_point()
        or not y.is_floating_point()
        or X.dtype != y.dtype
        or X.device != y.device
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite floating X and matching two-dimensional y.")
    if observation_noise is not True:
        if not isinstance(observation_noise, torch.Tensor):
            raise ValueError("Request observation noise with True or a variance tensor.")
        if (
            observation_noise.shape != y.shape
            or observation_noise.dtype != y.dtype
            or observation_noise.device != y.device
            or not torch.isfinite(observation_noise).all()
            or (observation_noise < 0).any()
        ):
            raise ValueError("Observation noise must be finite, nonnegative and match y.")
    if model.training:
        raise ValueError("Put the fitted model in evaluation mode before scoring.")
    with torch.no_grad():
        posterior = model.posterior(X, observation_noise=observation_noise)
        if not isinstance(posterior, GPyTorchPosterior) or not isinstance(
            posterior.distribution, MultivariateNormal
        ):
            raise TypeError("Expected a Gaussian GPyTorch observation posterior.")
        return gaussian_observation_score(
            y, mean=posterior.mean, variance=posterior.variance, method=method
        )
