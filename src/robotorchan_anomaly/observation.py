"""Budget and availability checks for choosing the next observation."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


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
