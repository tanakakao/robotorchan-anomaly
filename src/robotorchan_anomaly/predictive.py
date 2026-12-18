"""Thin, optional integration with fitted BoTorch-compatible Gaussian models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from .innovations import InnovationScores, gaussian_innovation_scores
from .scoring import gaussian_observation_score

if TYPE_CHECKING:
    from botorch.models.model import Model
    from robotorchan.physics import NonlinearFidelityPredictor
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

    _validate_gaussian_model(model, X, y, observation_noise)
    with torch.no_grad():
        posterior = _gaussian_posterior(model, X, observation_noise)
        return gaussian_observation_score(
            y, mean=posterior.mean, variance=posterior.variance, method=method
        )


def _validate_gaussian_model(
    model: Model, X: Tensor, y: Tensor, observation_noise: bool | Tensor
) -> None:
    import torch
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


def _gaussian_posterior(model: Model, X: Tensor, observation_noise: bool | Tensor):
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    posterior = model.posterior(X, observation_noise=observation_noise)
    if not isinstance(posterior, GPyTorchPosterior) or not isinstance(
        posterior.distribution, MultivariateNormal
    ):
        raise TypeError("Expected a Gaussian GPyTorch observation posterior.")
    return posterior


def joint_gaussian_model_scores(
    model: Model,
    X: Tensor,
    y: Tensor,
    *,
    observation_noise: bool | Tensor = True,
) -> InnovationScores:
    """Return per-row NIS and joint Gaussian NLPD using native task covariance.

    Pass an unbatched fitted regression model and X of shape (rows, features).
    For a long-format MultiTaskGP omit the task column at prediction time,
    and order y's output columns exactly as the model's configured outputs.
    One posterior per row avoids forming a dense covariance across test rows.
    This is row-wise monitoring, not a joint trajectory likelihood.

    The supported posterior is an ordinary GPyTorchPosterior with full
    within-row observation covariance; specialized structured or ensemble
    posteriors are deliberately not accepted. Observation noise must follow
    the same contract as gaussian_model_scores, including explicit tensor
    noise in outcome-transformed units when required by the model.

    Missing channels are marginalized by the existing innovation scorer.
    Return values are NumPy float64 arrays (including when using a GPU
    model); calibrate each missing-channel pattern separately or use a
    justified dimension-adjusted score. No model fitting is performed.
    """
    import torch
    from botorch.posteriors.gpytorch import GPyTorchPosterior

    _validate_gaussian_model(model, X, y, observation_noise)
    means = []
    covariances = []
    outputs = y.shape[1]
    with torch.no_grad():
        for index, row in enumerate(X):
            noise = (
                observation_noise
                if observation_noise is True
                else observation_noise[index : index + 1]
            )
            posterior = _gaussian_posterior(model, row.unsqueeze(0), noise)
            # Some structured posterior subclasses expose only marginal
            # variances in their distribution. Never mistake those for full covariance.
            if type(posterior) is not GPyTorchPosterior:
                raise TypeError("Joint scoring requires an ordinary full Gaussian posterior.")
            mean = posterior.mean
            covariance = posterior.distribution.covariance_matrix
            if mean.shape != (1, outputs) or covariance.shape != (outputs, outputs):
                raise ValueError("Posterior must provide one unbatched full output covariance.")
            if any(
                value.dtype != y.dtype or value.device != y.device
                for value in (mean, covariance)
            ):
                raise ValueError("Observation and posterior must share dtype and device.")
            means.append(mean.squeeze(0))
            covariances.append(covariance)
    return gaussian_innovation_scores(
        y.detach().to(dtype=torch.float64).cpu().numpy(),
        mean=torch.stack(means).to(dtype=torch.float64).cpu().numpy(),
        covariance=torch.stack(covariances).to(dtype=torch.float64).cpu().numpy(),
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


def nonlinear_fidelity_scores(
    predictor: NonlinearFidelityPredictor,
    X: Tensor,
    y: Tensor,
    *,
    observation_variance: float | Tensor,
    target_level: int | None = None,
    num_samples: int = 128,
    base_samples: Tensor | None = None,
    method: Literal["absolute_z", "nlpd"] = "nlpd",
) -> Tensor:
    """Score scalar observations at a selected nonlinear fidelity level.

    Reuse native sample_paths to propagate lower-level uncertainty into
    target latent draws. Add independent Gaussian measurement variance
    exactly once, in original target observation units. NLPD integrates the
    equally weighted empirical Gaussian mixture using logsumexp; absolute_z
    uses its first two moments. Both are finite-sample approximations to the
    underlying predictive distribution, not fault probabilities.

    X contains design coordinates only, y is (rows, 1). The default target
    is the highest predictor level. The caller specifies the level that
    actually generated y, the measurement noise, and an independent
    normal reference for that level. All stages must be in eval mode.
    Missing y remains NaN. Base samples follow the upstream shape contract;
    keep the predictive sampling policy and batch layout consistent between
    calibration and evaluation. No fitting or simulator execution occurs.
    """
    import torch

    _validate_rows(predictor, X, y)
    if y.shape[1] != 1:
        raise ValueError("Nonlinear fidelity scoring requires a scalar output.")
    if method not in ("absolute_z", "nlpd"):
        raise ValueError("method must be absolute_z or nlpd.")
    if type(num_samples) is not int or num_samples < 2:
        raise ValueError("Require at least two predictive samples.")
    if any(stage.training for stage in predictor.models):
        raise ValueError("Put all fitted fidelity stages in evaluation mode.")
    if isinstance(observation_variance, torch.Tensor) and (
        observation_variance.dtype != y.dtype or observation_variance.device != y.device
    ):
        raise ValueError("Observation variance must match y dtype and device.")
    noise = torch.as_tensor(observation_variance, dtype=y.dtype, device=y.device)
    if noise.ndim == 0:
        noise = noise.expand_as(y)
    if noise.shape != y.shape or not (torch.isfinite(noise) & (noise > 0)).all():
        raise ValueError("Observation variance must be positive and scalar or match y.")
    with torch.no_grad():
        draws = predictor.sample_paths(
            X, num_samples=num_samples, target_level=target_level, base_samples=base_samples
        )
        if (
            draws.shape != (num_samples, *y.shape)
            or draws.dtype != y.dtype
            or draws.device != y.device
            or not torch.isfinite(draws).all()
        ):
            raise ValueError("Expected finite latent draws aligned with observation rows.")
        mean = draws.mean(dim=0)
        if method == "absolute_z":
            return gaussian_observation_score(
                y, mean=mean, variance=draws.var(dim=0, unbiased=False) + noise
            )
        missing = torch.isnan(y)
        observed = torch.where(missing, mean, y)
        components = torch.distributions.Normal(draws, noise.sqrt()).log_prob(observed)
        result = -(torch.logsumexp(components, dim=0) - np.log(num_samples))
        if not torch.isfinite(result[~missing]).all():
            raise ValueError("Predictive mixture score exceeds floating-point range.")
        return result.masked_fill(missing, float("nan"))
