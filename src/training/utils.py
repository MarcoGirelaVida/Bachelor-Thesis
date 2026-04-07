import os
import random
import torch
import numpy as np

def set_seed(seed=42):
    """
    Sets the random seed for Python, NumPy, and PyTorch.
    Ensures reproducibility of experiments.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # For strict reproducibility (may impact performance slightly)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    """
    Ensures different random states for each DataLoader worker.
    """
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)
