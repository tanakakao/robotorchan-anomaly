"""Sequential alert grouping for a single stream."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Literal

Decision = Literal["normal", "alert", "abstain"]
_DECISIONS = ("normal", "alert", "abstain")


@dataclass(frozen=True)
class AlarmEvent:
    """An alarm interval, with seconds on the caller's time axis."""

    event_id: int
    opened_at: float
    closed_at: float | None = None

    def __post_init__(self) -> None:
        if type(self.event_id) is not int or self.event_id < 1:
            raise ValueError("event_id must be a positive integer.")
        if not isfinite(self.opened_at):
            raise ValueError("Event time must be finite.")
        if self.closed_at is not None and (
            not isfinite(self.closed_at) or self.closed_at <= self.opened_at
        ):
            raise ValueError("Closing time must be finite and later than opening time.")


@dataclass(frozen=True)
class EventUpdate:
    """The transition, if any, and whether the latest sample was replayed."""

    transition: Literal["opened", "closed"] | None = None
    event: AlarmEvent | None = None
    replayed: bool = False


@dataclass(frozen=True)
class _Sample:
    sample_id: str
    timestamp: float
    decision: Decision

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string.")
        if not isfinite(self.timestamp):
            raise ValueError("timestamp must be finite.")
        if self.decision not in _DECISIONS:
            raise ValueError("decision must be normal, alert, or abstain.")


class EventTracker:
    """Open after enough recent alerts and close after consecutive normal points.

    Abstentions occupy a window slot and reset the count of consecutive normal
    points. Use one tracker per stream and serialize calls within that stream.
    """

    def __init__(self, *, window: int = 3, required: int = 2, clear_after: int = 3) -> None:
        if (
            any(type(value) is not int or value < 1 for value in (window, required, clear_after))
            or required > window
        ):
            raise ValueError("Require positive integer settings with required <= window.")
        self._window = window
        self._required = required
        self._clear_after = clear_after
        self._recent: deque[_Sample] = deque(maxlen=window)
        self._normal_run = 0
        self._active: AlarmEvent | None = None
        self._next_id = 1
        self._last_update = EventUpdate()

    @property
    def active_event(self) -> AlarmEvent | None:
        """Return the open event, including at the end of a stream."""
        return self._active

    def step(self, sample_id: str, decision: Decision, *, timestamp: float) -> EventUpdate:
        """Apply a decision in increasing time order, with a latest-sample replay marker."""
        sample = _Sample(sample_id, float(timestamp), decision)
        if self._recent:
            previous = self._recent[-1]
            if sample_id == previous.sample_id:
                if sample != previous:
                    raise ValueError("The latest sample ID was replayed with different contents.")
                return EventUpdate(self._last_update.transition, self._last_update.event, True)
            if sample.timestamp <= previous.timestamp:
                raise ValueError("Samples must arrive in strictly increasing timestamp order.")
            if any(old.sample_id == sample_id for old in self._recent):
                raise ValueError("sample_id has already been used in the recent window.")

        self._recent.append(sample)
        update = EventUpdate()
        if self._active is not None:
            self._normal_run = self._normal_run + 1 if decision == "normal" else 0
            if self._normal_run == self._clear_after:
                closed = AlarmEvent(self._active.event_id, self._active.opened_at, sample.timestamp)
                update = EventUpdate("closed", closed)
                self._active = None
                self._normal_run = 0
                self._recent.clear()
                self._recent.append(sample)
        elif (
            decision == "alert"
            and sum(s.decision == "alert" for s in self._recent) >= self._required
        ):
            self._active = AlarmEvent(self._next_id, sample.timestamp)
            self._next_id += 1
            update = EventUpdate("opened", self._active)
        self._last_update = update
        return update
