"""One number seeds everything.

torch is imported lazily so this module works without the `[ml]` extras — the
smoke suite seeds and asserts determinism without pulling in a GPU stack.
"""

from __future__ import annotations

import os
import random

import numpy as np

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, deterministic: bool = False) -> int:
    """Seed python, numpy and (if installed) torch. Returns the seed.

    `deterministic=True` also pins cuDNN to deterministic kernels, which is
    slower. Worth it when chasing a reproduction; not worth it during training,
    which is why it is off by default.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return seed
