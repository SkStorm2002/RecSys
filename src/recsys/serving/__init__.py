"""Implementations of `RecommenderService`.

    StubService  synthetic catalog — the UI's development backend, and the only
                 backend until C11
    Engine       (C11) the real v2 cascade: SID-LLM + SASRec + popularity

Both pass the same conformance suite in recsys.contracts.conformance.
"""

from recsys.serving.stub import StubService

__all__ = ["StubService"]
