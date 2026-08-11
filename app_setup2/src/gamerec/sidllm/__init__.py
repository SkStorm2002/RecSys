"""Stage 05 — the primary recommender.

Sliding-window SFT over every sequence position, Qwen3-0.6B + LoRA with SID
tokens added to the vocabulary, and trie-constrained beam search for a genuine
ranked top-k.
"""
