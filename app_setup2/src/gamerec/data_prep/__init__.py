"""Stage 01 — Steam corpus to per-user sequences.

5-core filter, consecutive-repeat dedupe, chronological leave-one-out and
temporal splits, and the day-zero item holdout carved out *before* anything is
embedded.
"""
