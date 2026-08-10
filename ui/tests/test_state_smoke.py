"""Smoke tests for session state and backend selection.

`AppState` holds a plain `MutableMapping`, so all of this runs over a `dict` with
no Streamlit involved. That is the whole reason the state transitions are tested
rather than merely written.
"""

from __future__ import annotations

import pytest

from recsys.contracts import Dataset, Flow, LaneId, RecItem, RecResponse, Verdict
from ui.backend import DEFAULT_BACKEND, available_backends, build_service
from ui.state import AppState, Stage, feedback_event

pytestmark = pytest.mark.smoke


@pytest.fixture
def state() -> AppState:
    return AppState({})


def _response() -> RecResponse:
    return RecResponse(flow=Flow.SEQUENTIAL, dataset=Dataset.AMAZON)


def _item(idx: int = 3) -> RecItem:
    return RecItem(idx=idx, item_id=f"ID{idx}", title=f"Game {idx}", rank=1)


# --- defaults ---------------------------------------------------------------


def test_fresh_state_starts_at_onboarding(state: AppState):
    assert state.stage is Stage.GENRES
    assert state.library == [] and not state.has_library
    assert state.last_response is None


def test_binding_over_an_existing_store_preserves_it():
    store = {"library": [1, 2, 3]}
    assert AppState(store).library == [1, 2, 3]


def test_defaults_are_not_shared_between_instances():
    """A mutable default leaking across sessions would be a nasty, invisible bug."""
    a, b = AppState({}), AppState({})
    a.add_to_library(1)
    assert b.library == []


# --- library ----------------------------------------------------------------


def test_add_is_idempotent(state: AppState):
    assert state.add_to_library(5) is True
    assert state.add_to_library(5) is False
    assert state.library == [5]


def test_library_preserves_insertion_order(state: AppState):
    for idx in (9, 2, 7):
        state.add_to_library(idx)
    assert state.library == [9, 2, 7], "order is the sequence the models condition on"


def test_remove_reports_whether_anything_changed(state: AppState):
    state.add_to_library(4)
    assert state.remove_from_library(4) is True
    assert state.remove_from_library(4) is False


def test_library_property_returns_a_copy(state: AppState):
    state.add_to_library(1)
    state.library.append(999)
    assert state.library == [1], "callers must not be able to mutate state by accident"


# --- invalidation -----------------------------------------------------------
# A cached list rendered next to a library that no longer matches it is the
# easiest bug to ship here, and it looks exactly like a working app.


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda s: s.add_to_library(1), id="add"),
        pytest.param(lambda s: s.remove_from_library(0), id="remove"),
        pytest.param(lambda s: s.clear_library(), id="clear"),
        pytest.param(lambda s: s.set_genres(["RPG"], 3), id="genres"),
        pytest.param(lambda s: setattr(s, "platforms", ["PC"]), id="platforms"),
        pytest.param(lambda s: setattr(s, "top_k", 15), id="top_k"),
    ],
)
def test_every_mutator_invalidates_the_cached_response(mutate):
    state = AppState({})
    state.add_to_library(0)
    state.last_response = _response()
    mutate(state)
    assert state.last_response is None


def test_recording_feedback_does_not_invalidate(state: AppState):
    """A 👍 that also adds to the library invalidates via `add_to_library`; the
    log entry itself must not, or every reaction would trigger a re-rank."""
    state.last_response = _response()
    state.record_feedback(feedback_event(LaneId.SID_LLM, _item(), Verdict.REJECT, Flow.SEQUENTIAL))
    assert state.last_response is not None


# --- genre cap (spec §2: "pick up to 3 genres") ------------------------------


def test_genres_are_capped_by_the_backend_authority(state: AppState):
    assert state.set_genres(["a", "b", "c", "d", "e"], max_picks=3) == ["a", "b", "c"]


def test_duplicate_genres_collapse_before_the_cap_applies(state: AppState):
    assert state.set_genres(["a", "a", "b"], max_picks=3) == ["a", "b"]


# --- feedback ---------------------------------------------------------------


def test_feedback_event_logs_the_stable_id_not_the_row_index():
    """Row indices change on every catalog re-filter; item_id survives a rebuild."""
    ev = feedback_event(LaneId.SID_LLM, _item(idx=42), Verdict.ACCEPT, Flow.SEQUENTIAL)
    assert ev.item_id == "ID42"
    assert not hasattr(ev, "idx")


def test_accept_rates_aggregate_per_lane(state: AppState):
    for verdict in (Verdict.ACCEPT, Verdict.ACCEPT, Verdict.REJECT):
        state.record_feedback(feedback_event(LaneId.SID_LLM, _item(), verdict, Flow.SEQUENTIAL))
    state.record_feedback(feedback_event(LaneId.SASREC, _item(), Verdict.REJECT, Flow.SEQUENTIAL))
    rates = state.accept_rates()
    assert rates[LaneId.SID_LLM] == (2, 3)
    assert rates[LaneId.SASREC] == (0, 1)


# --- lifecycle --------------------------------------------------------------


def test_reset_clears_everything(state: AppState):
    state.add_to_library(1)
    state.set_genres(["a"], 3)
    state.append_chat("user", "hi")
    state.stage = Stage.APP
    state.reset()
    assert state.library == [] and state.genres == [] and state.chat_log == []
    assert state.stage is Stage.GENRES


# --- backend selection ------------------------------------------------------


def test_default_backend_is_the_stub():
    """A missing checkpoint must not stop the UI from starting during the build."""
    assert DEFAULT_BACKEND == "stub"
    assert build_service().health().catalog_size > 0


def test_engine_backend_fails_with_a_pointer_not_a_traceback():
    with pytest.raises(NotImplementedError, match="C11"):
        build_service("engine")


def test_unknown_backend_lists_what_is_available():
    with pytest.raises(ValueError, match="stub"):
        build_service("nonsense")


def test_backend_names_are_documented():
    assert set(available_backends()) == {"stub", "engine"}
