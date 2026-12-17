import pytest

from robotorchan_anomaly import ObservationCandidate, rank_observations


def test_ranking_uses_remaining_budget_delay_and_pending():
    candidates = [
        ObservationCandidate("pressure", 4, 2, 1),
        ObservationCandidate("flow-later", 8, 2, 3),
        ObservationCandidate("label", 3, 1, 2),
        ObservationCandidate("pending", 8, 1, 1),
        ObservationCandidate("expensive", 10, 4, 0),
        ObservationCandidate("uninformative", 0, 1, 0),
    ]
    result = rank_observations(candidates, budget=2, max_delay=2, pending_ids=["pending"])
    assert [candidate.request_id for candidate in result] == ["label", "pressure"]
    assert rank_observations(candidates, budget=0, max_delay=2) == []


def test_deterministic_ties_and_zero_delay():
    a = ObservationCandidate("a", 4, 2, 1)
    b = ObservationCandidate("b", 2, 1, 1)
    c = ObservationCandidate("c", 2, 1, 0)
    assert rank_observations([b, a, c], budget=2, max_delay=1) == [c, a, b]


@pytest.mark.parametrize(
    "candidates, budget, max_delay",
    [
        ([ObservationCandidate("a", 1, 0, 0)], 1, 2),
        ([ObservationCandidate("a", 1, 1, float("inf"))], 1, 2),
        ([ObservationCandidate("a", -1, 1, 0)], 1, 2),
        ([ObservationCandidate("a", 1, 1, 0)] * 2, 1, 2),
        ([], -1, 1),
        ([], 1, float("nan")),
    ],
)
def test_invalid_observation_inputs(candidates, budget, max_delay):
    with pytest.raises(ValueError):
        rank_observations(candidates, budget=budget, max_delay=max_delay)
