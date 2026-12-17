"""Supervised fault scores from existing predictive classification probabilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from robotorchan.models.classification import ClassificationModelMixin
    from torch import Tensor


def classification_model_scores(
    model: ClassificationModelMixin,
    X: Tensor,
    *,
    anomaly_labels: Sequence[object],
    severity_weights: Mapping[object, float] | None = None,
    **prediction_kwargs: object,
) -> Tensor:
    """Return one fault probability or expected severity score per input row.

    The fitted classifier must provide class_labels, num_classes and
    predict_proba(X), following robotorchan's public classification contract.
    X is a finite floating tensor of shape (rows, features). The caller
    explicitly identifies the fault labels; all remaining labels are normal.
    Without weights the score is the sum of probabilities of fault classes.
    With weights, each fault class has a finite positive severity supplied
    by the caller; normal classes have severity zero. No ordinal spacing
    is inferred from the numeric class indices.

    Scores preserve the returned probability tensor's dtype and device.
    Prediction kwargs are forwarded to the classifier (e.g. num_samples for
    multiclass GP). Models and probability calibrators are fitted separately.
    No latent posterior, probability calibration, classification training or
    label inference is implemented here. A classifier may be overconfident
    outside training support or on unseen faults: a low score is not proof
    of normality. Use held-out normal data for RankCalibrator if a rarity
    decision is required, and keep that p-value distinct from fault probability.
    """
    import torch

    if (
        not isinstance(X, torch.Tensor)
        or X.ndim != 2
        or not all(X.shape)
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite floating X of shape (rows, features).")
    if getattr(model, "training", False):
        raise ValueError("Put the fitted classifier in evaluation mode before scoring.")
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("Model must provide predict_proba(X).")
    labels = tuple(getattr(model, "class_labels", ()))
    if len(labels) < 2 or len(labels) != getattr(model, "num_classes", None):
        raise ValueError("Classifier must expose ordered class labels and class count.")
    if isinstance(anomaly_labels, (str, bytes)):
        raise TypeError("anomaly_labels must be a sequence of labels, not a string.")
    faults = tuple(anomaly_labels)
    if len(set(labels)) != len(labels):
        raise ValueError("Classifier class labels must be unique.")
    if (
        not faults
        or len(set(faults)) != len(faults)
        or not set(faults) < set(labels)
    ):
        raise ValueError("Specify distinct known fault labels and at least one normal label.")
    if severity_weights is not None and set(severity_weights) != set(faults):
        raise ValueError("Severity weights must specify exactly the fault labels.")
    with torch.no_grad():
        probabilities = model.predict_proba(X, **prediction_kwargs)
        if not isinstance(probabilities, torch.Tensor) or not probabilities.is_floating_point():
            raise TypeError("predict_proba must return a floating Torch tensor.")
        if probabilities.ndim == 1 and X.shape[0] == 1:
            probabilities = probabilities.unsqueeze(0)
        if probabilities.shape != (X.shape[0], len(labels)):
            raise ValueError("Expected one predictive probability vector per input row.")
        if not (torch.isfinite(probabilities) & (probabilities >= 0)).all() or (
            probabilities > 1
        ).any():
            raise ValueError("Class probabilities must be finite and within [0, 1].")
        if not torch.allclose(
            probabilities.sum(dim=-1), probabilities.new_ones(X.shape[0]),
            atol=1e-6, rtol=1e-5,
        ):
            raise ValueError("Class probabilities must sum to one per row.")
        indices = [labels.index(label) for label in faults]
        selected = probabilities[:, indices]
        if severity_weights is None:
            return selected.sum(dim=-1)
        weights = probabilities.new_tensor([severity_weights[label] for label in faults])
        if not (torch.isfinite(weights) & (weights > 0)).all():
            raise ValueError("Severity weights must be finite and strictly positive.")
        score = (selected * weights).sum(dim=-1)
        if not torch.isfinite(score).all():
            raise ValueError("Expected severity exceeds floating-point range.")
        return score
