"""
Tiện ích khóa ngẫu nhiên toàn cục (Global Reproducibility) cho toàn dự án.

Áp dụng `RANDOM_SEED = 42` đồng nhất cho Python stdlib, NumPy, PyTorch (CPU & CUDA)
và PyTorch DataLoader workers.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

from .config import RANDOM_SEED


def seed_everything(seed: int = RANDOM_SEED, deterministic: bool = True) -> None:
    """Khóa seed cho Python, NumPy và PyTorch (nếu đã cài đặt)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def seed_worker(worker_id: int) -> None:
    """Hàm `worker_init_fn` chuẩn cho PyTorch DataLoader nhằm đảm bảo tái lập."""
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_torch_generator(seed: int = RANDOM_SEED) -> Any:
    """Trả về `torch.Generator` đã khóa seed cho DataLoader shuffle."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
