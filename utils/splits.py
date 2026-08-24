# splits.py
"""Reproducible, subject-level train/validation splitting.

Subjects live at <base_path>/<release>/sub-XXXX/, so splitting on release
directories is both coarse (there are only a handful of releases) and
irreproducible when the shuffle is unseeded. These helpers split on subject
IDs instead, drawn from a sorted list under an explicit seed, so a subject
never lands on both sides and the same seed always yields the same split.
"""
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

SUBJECT_PREFIX = 'sub-'


def find_release_dirs(base_path: str, prefix: str = 'R') -> List[str]:
    """Return the release directories under base_path, sorted for determinism."""
    return sorted(
        os.path.join(base_path, d) for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d)) and d.startswith(prefix)
    )


def list_subjects(root_dirs: Sequence[str]) -> List[str]:
    """Return every unique subject ID across root_dirs, sorted.

    Sorting matters: os.listdir order is filesystem-dependent, so without it
    the same seed would produce a different split on a different machine.
    """
    subjects = set()
    for root_dir in root_dirs:
        if not os.path.isdir(root_dir):
            continue
        subjects.update(d for d in os.listdir(root_dir) if d.startswith(SUBJECT_PREFIX))
    return sorted(subjects)


def subject_level_split(root_dirs: Sequence[str], val_frac: float = 0.2,
                        seed: int = 42) -> Tuple[List[str], List[str]]:
    """Split subject IDs into (train_subjects, val_subjects)."""
    subjects = list_subjects(root_dirs)
    if not subjects:
        raise RuntimeError(f"No {SUBJECT_PREFIX}* directories found under {list(root_dirs)}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subjects))
    n_val = max(1, int(round(val_frac * len(subjects))))
    val_idx = set(order[:n_val].tolist())

    train = [s for i, s in enumerate(subjects) if i not in val_idx]
    val = [s for i, s in enumerate(subjects) if i in val_idx]
    return train, val
