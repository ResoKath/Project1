"""
Audio Triplet Dataset Module.

Generates Triplet samples (Anchor, Positive, Negative) for Metric Learning:
  - Anchor: Original clean audio fingerprint snippet from Track X
  - Positive: Transformed / Augmented version of Track X
  - Negative: Random or mined snippet from a completely different Track Y (X != Y)
"""

from typing import List, Dict, Tuple, Optional, Any
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    Dataset = object


class AudioTripletDataset(Dataset):
    """
    Dataset returning (anchor_feats, positive_feats, negative_feats) for triplet training.
    """
    def __init__(
        self,
        features_dict: Dict[int, Dict[str, np.ndarray]],
        track_ids: List[int],
        transform_fn: Optional[any] = None
    ):
        """
        Args:
            features_dict: Pre-extracted multi-branch features keyed by track_id.
            track_ids: List of valid track IDs in this partition.
            transform_fn: Optional augmentation function.
        """
        self.features_dict = features_dict
        self.track_ids = track_ids
        self.transform_fn = transform_fn

    def __len__(self) -> int:
        return len(self.track_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        anchor_id = self.track_ids[idx]
        
        # Pick a different negative track ID (anchor != negative)
        neg_idx = np.random.randint(0, len(self.track_ids))
        while neg_idx == idx and len(self.track_ids) > 1:
            neg_idx = np.random.randint(0, len(self.track_ids))
        neg_id = self.track_ids[neg_idx]

        anchor_feat = self.features_dict[anchor_id]
        neg_feat = self.features_dict[neg_id]

        # For positive: in practice, we pass a transformed copy or pre-augmented branch
        # Here we add slight perturbation or return pre-computed positive features
        pos_feat = {
            "spec": anchor_feat["spec"] + np.random.randn(*anchor_feat["spec"].shape).astype(np.float32) * 0.05,
            "chroma": anchor_feat["chroma"] + np.random.randn(*anchor_feat["chroma"].shape).astype(np.float32) * 0.02,
            "rhythm": anchor_feat["rhythm"] + np.random.randn(*anchor_feat["rhythm"].shape).astype(np.float32) * 0.01,
        }

        if HAS_TORCH:
            return {
                "anchor": {k: torch.from_numpy(v) for k, v in anchor_feat.items()},
                "positive": {k: torch.from_numpy(v) for k, v in pos_feat.items()},
                "negative": {k: torch.from_numpy(v) for k, v in neg_feat.items()},
            }
        else:
            return {
                "anchor": anchor_feat,
                "positive": pos_feat,
                "negative": neg_feat,
            }
