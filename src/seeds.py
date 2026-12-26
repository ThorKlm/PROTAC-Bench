"""Canonical seed list: the only seed declaration in this repository. 42
followed by 0 through 8. Import CANONICAL; declare no other seed set."""
CANONICAL = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]


STUDY = (0, 1)
"""The two hyperparameter-search studies, identified by the seed each is run
under. Both the search and its analysis read these seeds from here, not a private
constant; the per-study trial budget is declared once in experiments/script_15_hpo_search.py
(N_TRIALS, N_RANDOM)."""


def seed_torch(seed):
    import os
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
