"""Generative game recommender over semantic IDs.

Package layout mirrors the pipeline stages in docs/PROBLEM_STATEMENT.md §9:

    contracts/   the seam — dataclasses + the RecommenderService Protocol.
                 Depends on NOTHING. Everything else depends on it.
    serving/     implementations of RecommenderService (stub, v1 adapter, v2 engine)
    data/        stage 01 — dataset adapters + the shared protocol (Amazon, Steam)
    embed/       stage 02 — canonical short text -> frozen encoder
    quantize/    stage 03 — RQ-VAE -> semantic IDs
    models/      stage 04 — item-ID SASRec baseline, popularity floor
    sidllm/      stage 06 — SFT data builder, trie, constrained beam search
    retrieval/   FAISS + co-visitation + LIGER-style dense fusion
    explain/     stage E — evidence contract + grounded explainer
    rag/         stage F — tier-1 evidence, tier-2 day-zero ingestion
    evaluation/  full-catalog metrics, splits, bootstrap CIs

Every component owns a tests/ folder next to it.
"""

__version__ = "0.1.0"
