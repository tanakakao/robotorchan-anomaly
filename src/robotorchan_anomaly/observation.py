"""Budget and availability checks for choosing the next observation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from botorch.acquisition import AcquisitionFunction
    from torch import Tensor


@dataclass(frozen=True)
class ObservationCandidate:
    """One observation request with an externally computed acquisition score.

    IDs identify individual requests. Use the same ID while a request is
    pending. Costs and delays must use consistent units across the pool.
    """

    request_id: str
    score: float
    cost: float
    delay: float


def rank_observations(
    candidates: Sequence[ObservationCandidate],
    *,
    budget: float,
    max_delay: float,
    pending_ids: Sequence[str] = (),
) -> list[ObservationCandidate]:
    """Rank feasible requests by acquisition score per unit cost.

    The result is an ordered set of alternatives for one next observation.
    Pass remaining budget after reserving costs for pending work, and supply
    its IDs to prevent duplicate requests. Delay is an eligibility limit and
    a tie-breaker. Ties then use the request ID for reproducibility.
    """
    if not isfinite(budget) or budget < 0 or not isfinite(max_delay) or max_delay < 0:
        raise ValueError("budget and max_delay must be finite and nonnegative")
    ids = set()
    eligible = []
    pending = set(pending_ids)
    for request in candidates:
        if not isinstance(request.request_id, str) or not request.request_id:
            raise ValueError("request IDs must be nonempty strings")
        if request.request_id in ids:
            raise ValueError("request IDs must be unique")
        ids.add(request.request_id)
        if (
            not isfinite(request.score)
            or request.score < 0
            or not isfinite(request.cost)
            or request.cost <= 0
            or not isfinite(request.delay)
            or request.delay < 0
        ):
            raise ValueError("scores and delays must be nonnegative, and costs strictly positive")
        if (
            request.request_id not in pending
            and request.score > 0
            and request.cost <= budget
            and request.delay <= max_delay
        ):
            utility = request.score / request.cost
            if not isfinite(utility):
                raise ValueError("score per unit cost must be finite")
            eligible.append((utility, request))
    eligible.sort(key=lambda item: (-item[0], item[1].delay, item[1].request_id))
    return [request for _, request in eligible]


def rank_label_requests(
    acquisition: AcquisitionFunction,
    X: Tensor,
    *,
    request_ids: Sequence[str],
    costs: Sequence[float],
    delays: Sequence[float],
    budget: float,
    max_delay: float,
    pending_ids: Sequence[str] = (),
) -> list[ObservationCandidate]:
    """Rank a finite pool for one next label request using a native acquisition.

    X contains one feature row per request (already in the classifier's
    input representation). The acquisition receives (eligible rows, 1, d)
    and returns one finite nonnegative utility per row. Use e.g. robotorchan
    BALD or PredictiveEntropy, not a signed acquisition without an explicit
    utility mapping. The model must already be fitted and in eval mode.

    Reuse rank_observations for validation, feasibility and utility/cost.
    Pending IDs exclude duplicate requests; they do not condition the
    acquisition on pending labels. Budget excludes reserved pending costs.
    The caller obtains the label, updates the training set and refits.
    No pseudo-labels, batch optimization or model mutation is performed.
    """
    import torch

    if (
        not isinstance(X, torch.Tensor)
        or X.ndim != 2
        or not X.shape[1]
        or not X.is_floating_point()
        or not torch.isfinite(X).all()
    ):
        raise ValueError("Expected finite floating X of shape (rows, features).")
    if not len(request_ids) == len(costs) == len(delays) == len(X):
        raise ValueError("Request IDs, costs and delays must align with X rows.")
    model = getattr(acquisition, "model", None)
    if getattr(model, "training", False):
        raise ValueError("Put the fitted acquisition model in evaluation mode.")
    metadata = [
        ObservationCandidate(identifier, 1.0, cost, delay)
        for identifier, cost, delay in zip(request_ids, costs, delays, strict=True)
    ]
    # A constant positive utility validates all metadata before inference.
    feasible = rank_observations(
        metadata, budget=budget, max_delay=max_delay, pending_ids=pending_ids
    )
    if not feasible:
        return []
    eligible_ids = {request.request_id for request in feasible}
    indices = [i for i, identifier in enumerate(request_ids) if identifier in eligible_ids]
    with torch.no_grad():
        values = acquisition(X[indices].unsqueeze(-2))
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("Acquisition must return floating Torch utilities.")
    if values.ndim == 0 and len(indices) == 1:
        values = values.unsqueeze(0)
    if values.shape != (len(indices),):
        raise ValueError("Acquisition must return one utility per eligible row (q=1).")
    candidates = [
        ObservationCandidate(
            metadata[i].request_id, float(score), metadata[i].cost, metadata[i].delay
        )
        for i, score in zip(indices, values.detach().cpu().tolist(), strict=True)
    ]
    return rank_observations(
        candidates, budget=budget, max_delay=max_delay, pending_ids=pending_ids
    )
