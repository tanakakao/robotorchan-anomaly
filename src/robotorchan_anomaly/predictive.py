"""Thin, optional integration with fitted BoTorch-compatible Gaussian models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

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
    from gpytorch.likelihoods import StudentTLikelihood

    _validate_rows(model, X, y)
    if callable(getattr(model, "predicted_noise", None)):
        raise ValueError("Use heteroskedastic_model_scores for input-dependent noise.")
    if callable(getattr(model, "contamination_diagnostic", None)) or isinstance(
        getattr(model, "likelihood", None), StudentTLikelihood
    ) or callable(getattr(model, "predict_proba", None)):
        raise TypeError("Expected a Gaussian regression observation model.")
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
    with torch.no_grad():
        posterior = model.posterior(X, observation_noise=observation_noise)
        if not isinstance(posterior, GPyTorchPosterior) or not isinstance(
            posterior.distribution, MultivariateNormal
        ):
            raise TypeError("Expected a Gaussian GPyTorch observation posterior.")
        return gaussian_observation_score(
            y, mean=posterior.mean, variance=posterior.variance, method=method
        )


def _validate_rows(model: Model, X: Tensor, y: Tensor) -> None:
    import torch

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
    if torch.isinf(y).any():
        raise ValueError("Observations may be NaN but cannot be infinite.")
    if model.training:
        raise ValueError("Put the fitted model in evaluation mode before scoring.")


def _latent_moments(model: Model, X: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    import torch
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    posterior = model.posterior(X, observation_noise=False)
    if not isinstance(posterior, GPyTorchPosterior) or not isinstance(
        posterior.distribution, MultivariateNormal
    ):
        raise TypeError("Expected a Gaussian latent response posterior.")
    mean, variance = posterior.mean, posterior.variance
    if any(
        value.shape != y.shape or value.dtype != y.dtype or value.device != y.device
        for value in (mean, variance)
    ):
        raise ValueError("Latent moments must match observation shape, dtype and device.")
    if not torch.isfinite(mean).all() or not (
        torch.isfinite(variance) & (variance >= 0)
    ).all():
        raise ValueError("Invalid latent predictive moments.")
    return mean, variance


def heteroskedastic_model_scores(
    model: Model,
    X: Tensor,
    y: Tensor,
    *,
    method: Literal["absolute_residual", "absolute_z", "nlpd"] = "absolute_z",
) -> Tensor:
    """Score a fitted model with a public predicted_noise(X) variance in original units.

    Add the input-dependent observation variance exactly once to the latent
    variance. For a random log-noise process this is a moment-based Gaussian
    approximation, not its exact marginal density. Calibrate separately from
    fixed-noise scores. The caller owns fitting, support and calibration.
    """
    import torch

    _validate_rows(model, X, y)
    if not callable(getattr(model, "predicted_noise", None)):
        raise TypeError("Model must provide predicted_noise(X) in original observation units.")
    with torch.no_grad():
        mean, variance = _latent_moments(model, X, y)
        noise = model.predicted_noise(X)
        if (
            noise.shape != y.shape
            or noise.dtype != y.dtype
            or noise.device != y.device
            or not (torch.isfinite(noise) & (noise > 0)).all()
        ):
            raise ValueError("Predicted observation noise must be positive and match y.")
        return gaussian_observation_score(y, mean=mean, variance=variance + noise, method=method)


def robust_model_scores(
    model: Model,
    X: Tensor,
    y: Tensor,
    *,
    method: Literal["nlpd", "contamination_probability"] = "nlpd",
    quadrature_points: int = 64,
) -> Tensor:
    """Score fitted robotorchan Student-t or contamination-mixture regression models.

    NLPD integrates observation likelihood over each Gaussian latent marginal:
    a two-Gaussian convolution for the mixture, Gauss-Hermite quadrature for
    Student-t. The latter is numerical and may require convergence checks.
    The optional contamination diagnostic delegates to robotorchan's plug-in
    latent-mean diagnostic; it is not the probability of equipment failure.
    Only scalar outputs are supported here. Missing y entries remain NaN.
    """
    import torch
    from gpytorch.likelihoods import StudentTLikelihood
    from robotorchan.models.robust.contaminated import ContaminatedSingleTaskGP
    from robotorchan.models.robust.student_t import StudentTSingleTaskGP

    _validate_rows(model, X, y)
    if y.shape[1] != 1:
        raise ValueError("Robust scoring currently requires one output per row.")
    if method not in ("nlpd", "contamination_probability"):
        raise ValueError("Unknown robust score method.")
    if type(quadrature_points) is not int or not 8 <= quadrature_points <= 128:
        raise ValueError("quadrature_points must be an integer in [8, 128].")
    mixture = isinstance(model, ContaminatedSingleTaskGP)
    student = isinstance(model, StudentTSingleTaskGP) and isinstance(
        model.likelihood, StudentTLikelihood
    )
    if not mixture and not student:
        raise TypeError("Expected a robotorchan Student-t or contamination SingleTaskGP.")
    if method == "contamination_probability" and not mixture:
        raise ValueError("Contamination probability requires a contamination-mixture model.")
    with torch.no_grad():
        mean, variance = _latent_moments(model, X, y)
        missing = torch.isnan(y)
        observed = torch.where(missing, mean, y)
        if method == "contamination_probability":
            score = model.contamination_diagnostic(X, observed)
        elif mixture:
            # Independent Gaussian observation noise convolved with the latent marginal.
            components = []
            for probability, scale in (
                (1 - model.contamination_probability, model.inlier_scale),
                (model.contamination_probability, model.outlier_scale),
            ):
                nlpd = gaussian_observation_score(
                    observed, mean=mean, variance=variance + scale**2, method="nlpd"
                )
                components.append(mean.new_tensor(probability).log() - nlpd)
            score = -torch.logsumexp(torch.stack(components), dim=0)
        else:
            # E_f[p(y|f)], not E_f[log p(y|f)] as used for training.
            nodes, weights = np.polynomial.hermite.hermgauss(quadrature_points)
            nodes = mean.new_tensor(nodes).reshape(-1, 1, 1)
            log_weights = mean.new_tensor(np.log(weights / np.sqrt(np.pi))).reshape(-1, 1, 1)
            latent = mean.unsqueeze(0) + (2 * variance).sqrt().unsqueeze(0) * nodes
            likelihood = model.likelihood
            distribution = torch.distributions.StudentT(
                likelihood.deg_free, loc=latent, scale=likelihood.noise.sqrt()
            )
            score = -torch.logsumexp(
                log_weights + distribution.log_prob(observed.unsqueeze(0)), dim=0
            )
        if score.shape != y.shape or not torch.isfinite(score[~missing]).all():
            raise ValueError("Robust score must be finite for observed rows and match y.")
        return score.masked_fill(missing, float("nan"))
