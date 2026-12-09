import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Cố định seed của random, numpy và torch để tái lập kết quả."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed: {seed}")
