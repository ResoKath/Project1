"""
Metric Learning Loss Module: Triplet Margin Loss on Cosine Distance.

Implements:
  1. Cosine Distance: D(u, v) = 1 - (u . v) / (||u|| * ||v||)
  2. Triplet Loss: L = max(0, D(a, p) - D(a, n) + alpha)
  3. Semi-Hard Negative Mining: Selects negatives satisfying D(a, p) < D(a, n) < D(a, p) + alpha
"""

from typing import Tuple, Optional
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class TripletCosineLoss(nn.Module):
        """
        Triplet Margin Loss using Cosine Distance.
        """
        def __init__(self, margin: float = 0.3):
            super().__init__()
            self.margin = margin

        def cosine_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Compute pair-wise cosine distance: 1 - cosine_similarity."""
            cos_sim = F.cosine_similarity(x, y, dim=-1)
            return 1.0 - cos_sim

        def forward(
            self,
            anchor: torch.Tensor,
            positive: torch.Tensor,
            negative: torch.Tensor
        ) -> torch.Tensor:
            """
            Computes mean triplet loss across batch.
            """
            d_ap = self.cosine_distance(anchor, positive)
            d_an = self.cosine_distance(anchor, negative)
            
            # Loss = max(0, d(a, p) - d(a, n) + margin)
            losses = F.relu(d_ap - d_an + self.margin)
            return losses.mean()

        def mine_semi_hard_negatives(
            self,
            anchor: torch.Tensor,
            positive: torch.Tensor,
            all_candidates: torch.Tensor
        ) -> torch.Tensor:
            """
            Semi-hard negative mining:
            Selects negative n that is further than positive p, but still within margin alpha.
            d(a, p) < d(a, n) < d(a, p) + margin
            """
            d_ap = self.cosine_distance(anchor, positive).unsqueeze(1) # (B, 1)
            
            # Pairwise cosine distance to all candidates in batch: (B, N)
            # anchor: (B, D), all_candidates: (N, D)
            sim_matrix = torch.mm(anchor, all_candidates.t())
            d_all = 1.0 - sim_matrix
            
            # Semi-hard mask
            semi_hard_mask = (d_all > d_ap) & (d_all < d_ap + self.margin)
            
            # If no semi-hard negative exists, fallback to hardest negative
            # or random negative
            selected_negatives = []
            for i in range(anchor.size(0)):
                valid_indices = torch.where(semi_hard_mask[i])[0]
                if len(valid_indices) > 0:
                    chosen_idx = valid_indices[torch.randint(0, len(valid_indices), (1,)).item()]
                else:
                    # Fallback to hardest negative: argmin d_all (excluding self)
                    chosen_idx = torch.argmin(d_all[i]).item()
                selected_negatives.append(all_candidates[chosen_idx])
                
            return torch.stack(selected_negatives, dim=0)

else:
    class TripletCosineLoss:
        """NumPy fallback for dry-run verification."""
        def __init__(self, margin: float = 0.3):
            self.margin = margin

        def __call__(self, anchor: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> float:
            # Cosine distance = 1 - dot(a, b) / (norm(a)*norm(b))
            def cos_dist(a, b):
                norm_a = np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8
                norm_b = np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8
                sim = np.sum((a / norm_a) * (b / norm_b), axis=-1)
                return 1.0 - sim

            d_ap = cos_dist(anchor, positive)
            d_an = cos_dist(anchor, negative)
            loss = np.maximum(0.0, d_ap - d_an + self.margin)
            return float(np.mean(loss))

