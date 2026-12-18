"""Conditional mechanism monitoring on an existing, fitted causal DAG."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .calibration import RankCalibrator
from .predictive import gaussian_model_scores

if TYPE_CHECKING:
    from robotorchan.causal import GPStructuralCausalModel


@dataclass(frozen=True)
class CausalMechanismScores:
    """Aligned node names, absolute-z scores and per-row scoring status."""

    nodes: tuple[str, ...]
    score: NDArray[np.float64]
    status: NDArray[np.str_]


@dataclass(frozen=True)
class CausalDiagnosis:
    """Per-mechanism rank p-values, decisions and ranked alert hypotheses."""

    nodes: tuple[str, ...]
    p_value: NDArray[np.float64]
    decision: NDArray[np.str_]
    reason: NDArray[np.str_]
    hypotheses: tuple[tuple[str, ...], ...]


def causal_mechanism_scores(
    model: GPStructuralCausalModel,
    rows: ArrayLike,
    *,
    columns: Sequence[str],
    nodes: Sequence[str] | None = None,
) -> CausalMechanismScores:
    """Score observed non-root nodes conditional on their observed parents.

    The fitted upstream SCM and its training observations must represent
    normal mechanisms. Input is a real table, with explicit graph column
    names; NaN or omitted columns denote missing measurements. The rows
    are observational, not interventions. The selected non-root nodes
    default to all fitted GP mechanisms in graph topological order.

    Screen each mechanism against the coordinate-wise range of its actual
    complete training records, excluding interventions on that mechanism.
    This is a coarse support check, not a high-dimensional density test.
    Missing nodes/parents and unsupported parents yield NaN and a reason.
    No imputation, graph discovery, intervention or model fitting occurs.
    """
    import torch

    mechanisms = model.mechanisms
    graph = model.graph
    if isinstance(columns, (str, bytes)) or isinstance(nodes, (str, bytes)):
        raise TypeError("columns and nodes must be sequences of node names.")
    names = tuple(columns)
    selected = (
        tuple(node for node in graph.topological_order if node in mechanisms)
        if nodes is None
        else tuple(nodes)
    )
    if not names or len(set(names)) != len(names) or set(names) - set(graph.nodes):
        raise ValueError("columns must contain distinct known graph nodes.")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(mechanisms)
    ):
        raise ValueError("nodes must contain distinct fitted non-root mechanisms.")
    values = np.asarray(rows)
    if values.dtype.kind not in "fiu" or values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError("rows must be a real numeric table aligned with columns.")
    values = values.astype(np.float64, copy=False)
    if np.isinf(values).any():
        raise ValueError("Missing observations must be NaN, not infinite.")
    position = {name: i for i, name in enumerate(names)}
    scores = np.full((len(values), len(selected)), np.nan)
    status = np.full(scores.shape, "missing_node_or_parent", dtype="<U24")
    for j, node in enumerate(selected):
        parents = graph.parents_of(node)
        required = (*parents, node)
        if any(name not in position for name in required):
            continue
        x = values[:, [position[parent] for parent in parents]]
        y = values[:, position[node]]
        complete = np.isfinite(y) & np.isfinite(x).all(axis=1)
        training = np.asarray(
            [
                [record.values[parent] for parent in parents]
                for record in model.observations
                if all(name in record.values for name in required)
                and (record.intervention is None or node not in record.intervention.values)
            ],
            dtype=np.float64,
        )
        if not len(training):
            raise ValueError(f"No usable training support for mechanism {node!r}.")
        lower, upper = training.min(axis=0), training.max(axis=0)
        supported = ((x >= lower) & (x <= upper)).all(axis=1)
        status[complete & ~supported, j] = "parent_out_of_range"
        use = complete & supported
        if use.any():
            inputs = torch.as_tensor(x[use], dtype=model.dtype, device=model.device)
            observed = torch.as_tensor(y[use, None], dtype=model.dtype, device=model.device)
            result = gaussian_model_scores(mechanisms[node], inputs, observed)
            scores[use, j] = result[:, 0].detach().to(dtype=torch.float64).cpu().numpy()
            status[use, j] = "scored"
    return CausalMechanismScores(selected, scores, status)


def diagnose_causal_mechanisms(
    reference: CausalMechanismScores,
    evaluation: CausalMechanismScores,
    *,
    alpha: float = 0.05,
) -> CausalDiagnosis:
    """Rank alerted mechanisms using held-out normal scores and Bonferroni.

    Reference and evaluation must come from the same frozen SCM, node
    ordering and scoring procedure. Allocate alpha across all prespecified
    nodes, including missing/unsupported nodes. Use RankCalibrator separately
    per node; insufficient or absent normal scores cause abstention.
    Hypotheses are ordered by increasing p-value, with ties resolved by
    the supplied node order. These are candidate local discrepancies, not
    causal-effect estimates, proof of root cause or fault probabilities.
    """
    nodes = reference.nodes
    if (
        not nodes
        or len(set(nodes)) != len(nodes)
        or nodes != evaluation.nodes
    ):
        raise ValueError("Reference and evaluation must share distinct ordered nodes.")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between zero and one.")
    for result in (reference, evaluation):
        if (
            result.score.ndim != 2
            or result.score.shape[1] != len(nodes)
            or result.status.shape != result.score.shape
            or not np.isin(
                result.status, ("scored", "missing_node_or_parent", "parent_out_of_range")
            ).all()
            or not np.array_equal(np.isfinite(result.score), result.status == "scored")
            or np.isinf(result.score).any()
            or (result.score[result.status == "scored"] < 0).any()
        ):
            raise ValueError("Invalid mechanism score/status alignment.")
    p_values = np.full(evaluation.score.shape, np.nan)
    decisions = np.full(evaluation.score.shape, "abstain", dtype="<U7")
    reasons = evaluation.status.astype("<U24", copy=True)
    threshold = alpha / len(nodes)
    for j, node in enumerate(nodes):
        normal = reference.score[reference.status[:, j] == "scored", j]
        use = evaluation.status[:, j] == "scored"
        if not normal.size:
            reasons[use, j] = "insufficient_calibration"
            continue
        calibrator = RankCalibrator(
            alpha=threshold, score_id="causal-absolute-z", profile_id=node
        ).fit(normal)
        result = calibrator.detect(evaluation.score[use, j])
        p_values[use, j] = result.p_value
        decisions[use, j] = result.decision
        reasons[use, j] = result.reason
    hypotheses = tuple(
        tuple(nodes[j] for j in sorted(np.flatnonzero(d == "alert"), key=lambda j: (p[j], j)))
        for p, d in zip(p_values, decisions, strict=True)
    )
    return CausalDiagnosis(nodes, p_values, decisions, reasons, hypotheses)
