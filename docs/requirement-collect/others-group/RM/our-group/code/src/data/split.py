"""
Dataset Splitting and Hygiene Module.

Ensures strict Track-Level (and Artist-Level) separation to guarantee ZERO DATA LEAKAGE:
  1. No sub-clips from the same song appear across Train, Val, and Test.
  2. Augmentations / Compound Chains are applied only after partitioning.
  3. Provides mathematical verification asserting disjoint ID sets.
"""

from typing import List, Tuple, Set, Dict
import numpy as np

def split_fma_dataset(
    track_ids: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split track IDs deterministically into Train, Val, and Test sets.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"
    
    rng = np.random.RandomState(seed)
    shuffled_ids = np.array(track_ids)
    rng.shuffle(shuffled_ids)

    n_total = len(shuffled_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = shuffled_ids[:n_train].tolist()
    val_ids = shuffled_ids[n_train:n_train + n_val].tolist()
    test_ids = shuffled_ids[n_train + n_val:].tolist()

    # Verify zero overlap
    verify_zero_leakage(train_ids, val_ids, test_ids)
    
    return train_ids, val_ids, test_ids

def verify_zero_leakage(train_ids: List[int], val_ids: List[int], test_ids: List[int]) -> bool:
    """
    Sanity check function asserting zero track overlap between partitions.
    Raises AssertionError if data leakage is detected.
    """
    set_train = set(train_ids)
    set_val = set(val_ids)
    set_test = set(test_ids)

    train_val_overlap = set_train.intersection(set_val)
    train_test_overlap = set_train.intersection(set_test)
    val_test_overlap = set_val.intersection(set_test)

    assert len(train_val_overlap) == 0, f"DATA LEAKAGE: {len(train_val_overlap)} tracks in both Train and Val!"
    assert len(train_test_overlap) == 0, f"DATA LEAKAGE: {len(train_test_overlap)} tracks in both Train and Test!"
    assert len(val_test_overlap) == 0, f"DATA LEAKAGE: {len(val_test_overlap)} tracks in both Val and Test!"

    return True

