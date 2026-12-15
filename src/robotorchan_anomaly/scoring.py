"""Tabular anomaly scores, oriented so larger values are more anomalous."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from sklearn.decomposition import PCA


def _as_matrix(X: ArrayLike) -> NDArray[np.float64]:
    data = np.asarray(X)
    if data.ndim != 2 or data.shape[1] == 0 or data.dtype.kind not in "iuf":
        raise ValueError("X must be a real numeric array of shape (n_samples, n_features).")
    data = data.astype(np.float64, copy=False)
    if np.isinf(data).any():
        raise ValueError("X may contain NaN for missing values, but infinity is invalid.")
    return data


class MADDetector:
    """Maximum absolute modified Z-score across available features.

    Each feature is centered at the training median. Features with zero MAD
    are unavailable unless a positive scale_floor in feature units is given.
    Features with wholly missing training data are always unavailable.
    """

    def __init__(self, *, scale_floor: float | None = None) -> None:
        if scale_floor is not None and (not np.isfinite(scale_floor) or scale_floor <= 0):
            raise ValueError("scale_floor must be finite and positive.")
        self._scale_floor = scale_floor
        self._reference: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    def fit(self, X: ArrayLike) -> Self:
        """Fit feature medians and scales on a normal training reference."""
        data = _as_matrix(X)
        observed = ~np.isnan(data).all(axis=0)
        if not observed.any():
            raise ValueError("X must contain at least one observed training feature.")
        center = np.full(data.shape[1], np.nan)
        scale = np.full_like(center, np.nan)
        samples = data[:, observed]
        with np.errstate(over="ignore", invalid="ignore"):
            center[observed] = np.nanmedian(samples, axis=0)
            scale[observed] = np.nanmedian(np.abs(samples - center[observed]), axis=0)
        if not (np.isfinite(center[observed]).all() and np.isfinite(scale[observed]).all()):
            raise ValueError("Training medians and MAD scales must be finite.")
        if self._scale_floor is not None:
            scale[observed] = np.maximum(scale[observed], self._scale_floor)
        scale[scale == 0] = np.nan
        self._reference = center, scale
        return self

    def score_features(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return feature scores, with NaN for missing or unavailable features."""
        reference = self._reference
        if reference is None:
            raise RuntimeError("Fit the detector before scoring.")
        center, scale = reference
        data = _as_matrix(X)
        if data.shape[1] != center.size:
            raise ValueError("X must have the same features as the training reference.")
        with np.errstate(over="ignore", invalid="ignore"):
            scores = (0.6744897501960817 * np.abs(data - center)) / scale
        if np.isinf(scores).any():
            raise ValueError("A feature score exceeds the floating-point range.")
        return scores

    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return one maximum score per row, or NaN if no score is available."""
        scores = self.score_features(X)
        result = np.max(scores, axis=1, where=~np.isnan(scores), initial=-np.inf)
        result[result == -np.inf] = np.nan
        return result


def pca_scores(pca: PCA, X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Hotelling T² and squared prediction error from a fitted PCA.

    T² uses the retained component variances. SPE uses squared residuals in
    the input feature space of the fitted PCA. Fit any preprocessing separately
    on training data and apply it consistently to new samples.
    """
    data = _as_matrix(X)
    if np.isnan(data).any():
        raise ValueError("PCA scoring requires complete data or explicit preprocessing.")
    if not hasattr(pca, "explained_variance_"):
        raise ValueError("Fit PCA before scoring.")
    variances = pca.explained_variance_
    if not variances.size or not np.all(np.isfinite(variances) & (variances > 0)):
        raise ValueError("PCA must retain components with finite, positive variances.")
    if pca.whiten:
        # Recover the original projection even when sklearn clips small whitening scales.
        coordinates = (data - pca.mean_) @ pca.components_.T
        reconstructed = coordinates @ pca.components_ + pca.mean_
    else:
        coordinates = pca.transform(data)
        reconstructed = pca.inverse_transform(coordinates)
    t_squared = np.sum(coordinates**2 / variances, axis=1)
    spe = np.sum((data - reconstructed) ** 2, axis=1)
    if not (np.isfinite(t_squared).all() and np.isfinite(spe).all()):
        raise ValueError("PCA scores must be finite.")
    return t_squared, spe
