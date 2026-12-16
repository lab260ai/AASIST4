import random
import os
import numpy as np
import torch


def seed_everything(seed):
    """
    Set random seeds for reproducibility across different libraries.

    Args:
        seed (int): Seed value to use
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
