"""Typed session state.

Streamlit's `st.session_state` is a string-keyed dict, which in a UI of any size
degenerates into typos that fail silently — `ss["histroy"]` is a new empty key,
not an error. This wraps it so every access goes through a named property.

The class holds a `MutableMapping` rather than reaching for `st.session_state`
directly, so tests construct one over a plain `dict` and exercise every
transition without an app context. That is why the state logic here is actually
tested rather than merely written.

**The invalidation rule.** Any change to the library must clear the cached
response. A stale recommendation list rendered next to a library that no longer
matches it is the single easiest bug to ship in a UI like this, and it looks
exactly like a working app. `_invalidate()` is called from every mutator, and
there is a test asserting each one does it.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from recsys.contracts import FeedbackEvent, LaneId, RecItem, RecResponse, Verdict


class Stage(StrEnum):
    """Where the user is in the onboarding flow (spec §2)."""

    GENRES = "genres"  # pick up to 3 genres — no history exists yet
    PICKS = "picks"  # pick a few games — builds the starting library
    APP = "app"  # the main product


DEFAULTS: dict[str, Any] = {
    "stage": Stage.GENRES,
    "genres": [],
    "platforms": [],
    "library": [],  # catalog row indices, oldest -> newest
    "last_response": None,
    "chat_log": [],
    "events": [],
    "top_k": 10,
    "grid_offset": 0,
}


@dataclass
class AppState:
    """A named-property view over a session store."""

    store: MutableMapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key, value in DEFAULTS.items():
            if key not in self.store:
                self.store[key] = list(value) if isinstance(value, list) else value

    @classmethod
    def bind(cls) -> AppState:
        """Bind to the live Streamlit session.

        `st.session_state` is a `SessionStateProxy`. It implements the mapping
        protocol but is not declared as one, hence the cast — the alternative is
        a Protocol of our own for a stdlib-shaped object, which buys nothing.
        """
        import streamlit as st

        return cls(cast(MutableMapping[str, Any], st.session_state))

    # -- onboarding ----------------------------------------------------------

    @property
    def stage(self) -> Stage:
        return Stage(self.store["stage"])

    @stage.setter
    def stage(self, value: Stage) -> None:
        self.store["stage"] = value

    @property
    def genres(self) -> list[str]:
        return list(self.store["genres"])

    def set_genres(self, genres: list[str], max_picks: int) -> list[str]:
        """Set genres, capped at `max_picks` (spec §2: 'pick up to 3 genres').

        The cap is enforced here rather than trusted to the widget, because the
        backend's `Facets.max_genre_picks` is the authority and a multiselect
        cannot express 'at most N' on its own.
        """
        chosen = list(dict.fromkeys(genres))[:max_picks]
        self.store["genres"] = chosen
        self._invalidate()
        return chosen

    @property
    def platforms(self) -> list[str]:
        return list(self.store["platforms"])

    @platforms.setter
    def platforms(self, value: list[str]) -> None:
        self.store["platforms"] = list(dict.fromkeys(value))
        self._invalidate()

    @property
    def grid_offset(self) -> int:
        return int(self.store["grid_offset"])

    @grid_offset.setter
    def grid_offset(self, value: int) -> None:
        self.store["grid_offset"] = max(0, value)

    # -- library -------------------------------------------------------------

    @property
    def library(self) -> list[int]:
        return list(self.store["library"])

    @property
    def has_library(self) -> bool:
        return bool(self.store["library"])

    def add_to_library(self, idx: int) -> bool:
        """Append if absent. Returns whether anything changed."""
        if idx in self.store["library"]:
            return False
        self.store["library"].append(idx)
        self._invalidate()
        return True

    def remove_from_library(self, idx: int) -> bool:
        if idx not in self.store["library"]:
            return False
        self.store["library"].remove(idx)
        self._invalidate()
        return True

    def clear_library(self) -> None:
        self.store["library"] = []
        self._invalidate()

    # -- cached response -----------------------------------------------------

    @property
    def last_response(self) -> RecResponse | None:
        return cast(RecResponse | None, self.store["last_response"])

    @last_response.setter
    def last_response(self, value: RecResponse | None) -> None:
        self.store["last_response"] = value

    def _invalidate(self) -> None:
        """Anything that changes what a recommendation depends on lands here."""
        self.store["last_response"] = None

    # -- results / chat ------------------------------------------------------

    @property
    def top_k(self) -> int:
        return int(self.store["top_k"])

    @top_k.setter
    def top_k(self, value: int) -> None:
        self.store["top_k"] = max(1, int(value))
        self._invalidate()

    @property
    def chat_log(self) -> list[dict[str, Any]]:
        return list(self.store["chat_log"])

    def append_chat(self, role: str, content: str, **extra: Any) -> None:
        self.store["chat_log"].append({"role": role, "content": content, **extra})

    # -- feedback ------------------------------------------------------------

    @property
    def events(self) -> list[FeedbackEvent]:
        return list(self.store["events"])

    def record_feedback(self, event: FeedbackEvent) -> None:
        self.store["events"].append(event)

    def accept_rates(self) -> dict[LaneId, tuple[int, int]]:
        """Session-local rates. The service keeps the durable log."""
        out: dict[LaneId, tuple[int, int]] = {}
        for ev in self.store["events"]:
            accepts, rated = out.get(ev.lane, (0, 0))
            out[ev.lane] = (accepts + (ev.verdict == Verdict.ACCEPT), rated + 1)
        return out

    # -- lifecycle -----------------------------------------------------------

    def reset(self) -> None:
        """Back to a fresh session, keeping nothing."""
        for key, value in DEFAULTS.items():
            self.store[key] = list(value) if isinstance(value, list) else value


def feedback_event(
    lane: LaneId, item: RecItem, verdict: Verdict, flow: str, timestamp: str = ""
) -> FeedbackEvent:
    """Build a log entry from a card the user reacted to.

    Records `item_id`, never `idx` — row indices change whenever the catalog is
    re-filtered, and a log that stops meaning anything after a rebuild is worse
    than no log.
    """
    return FeedbackEvent(
        lane=lane,
        item_id=item.item_id,
        title=item.title,
        rank=item.rank,
        verdict=verdict,
        flow=flow,  # type: ignore[arg-type]
        timestamp=timestamp,
    )
