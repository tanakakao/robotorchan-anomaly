"""Joint Gaussian scores for partially observed sensor vectors."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class InnovationScores:
    """One NIS, joint negative log density and observed count per row."""

    nis: NDArray[np.float64]
    nlpd: NDArray[np.float64]
    observed_count: NDArray[np.intp]


def gaussian_innovation_scores(
    observations: ArrayLike, *, mean: ArrayLike, covariance: ArrayLike
) -> InnovationScores:
    """Score observation predictions before assimilating each observation.

    Observations and mean have shape (rows, channels). Covariance is the
    full predictive observation covariance, including noise once, and has
    shape (channels, channels) or (rows, channels, channels). NaN observations
    remove their channels from the residual and both covariance axes. Rows
    with no observations yield NaN scores and an observed count of zero.
    Each observed covariance submatrix must be finite, symmetric and
    positive definite. Scores from different observed dimensions generally
    require separate calibration or conversion to a comparable tail score.
    """
    raw = [np.asarray(value) for value in (observations, mean, covariance)]
    if any(value.dtype.kind not in "fiu" for value in raw):
        raise ValueError("inputs must be real numeric arrays")
    y, prediction, cov = (value.astype(np.float64, copy=False) for value in raw)
    if y.ndim != 2 or not y.shape[1] or prediction.shape != y.shape:
        raise ValueError("observations and mean must share shape (rows, channels)")
    rows, channels = y.shape
    if cov.shape not in ((channels, channels), (rows, channels, channels)):
        raise ValueError("covariance must be shared or have one square matrix per row")
    if np.isinf(y).any():
        raise ValueError("observations may be NaN but cannot be infinite")

    cov = np.broadcast_to(cov, (rows, channels, channels))
    observed = ~np.isnan(y)
    counts = observed.sum(axis=1)
    nis = np.full(rows, np.nan)
    nlpd = np.full(rows, np.nan)
    for row in np.flatnonzero(counts):
        mask = observed[row]
        location = prediction[row, mask]
        block = cov[row][np.ix_(mask, mask)]
        if not np.isfinite(location).all() or not np.isfinite(block).all():
            raise ValueError(f"observed mean and covariance must be finite at row {row}")
        scale = np.max(np.abs(block))
        if scale == 0 or not np.allclose(block / scale, block.T / scale, rtol=1e-7, atol=1e-12):
            raise ValueError(
                f"observed covariance must be symmetric and positive definite at row {row}"
            )
        try:
            chol = np.linalg.cholesky(block * 0.5 + block.T * 0.5)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"observed covariance must be positive definite at row {row}") from exc
        whitened = np.linalg.solve(chol, y[row, mask] - location)
        distance = whitened @ whitened
        density_score = 0.5 * (
            distance + 2 * np.log(chol.diagonal()).sum() + counts[row] * np.log(2 * np.pi)
        )
        if not np.isfinite([distance, density_score]).all():
            raise ValueError(f"innovation score exceeds floating-point range at row {row}")
        nis[row], nlpd[row] = distance, density_score
    return InnovationScores(nis, nlpd, counts)
