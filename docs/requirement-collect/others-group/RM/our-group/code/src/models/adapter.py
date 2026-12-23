"""
Reliability-Gated Multi-Branch Adapter Module.

Implements the novel contribution:
  1. Multi-branch projection (Spectrogram, Chroma, Onset Envelope).
  2. Gating Network estimating condition-dependent reliability weights (gamma_1, gamma_2, gamma_3).
  3. Modality Dropout (p=0.2) to prevent co-adaptation / modality collapse.
  4. L2 Normalization onto the unit hypersphere.
"""

from typing import Tuple, Dict, Optional
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class ReliabilityGatedAdapter(nn.Module):
        """
        PyTorch implementation of the Reliability-Gated Adapter.
        """
        def __init__(
            self,
            dim_spec: int = 128,
            dim_chroma: int = 64,
            dim_rhythm: int = 64,
            embedding_dim: int = 128,
            modality_dropout: float = 0.2,
            temperature: float = 1.0
        ):
            super().__init__()
            self.temperature = temperature
            self.modality_dropout = modality_dropout
            self.embedding_dim = embedding_dim

            # 1. Independent Branch Linear Projections
            self.proj_spec = nn.Sequential(
                nn.Linear(dim_spec, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU()
            )
            self.proj_chroma = nn.Sequential(
                nn.Linear(dim_chroma, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU()
            )
            self.proj_rhythm = nn.Sequential(
                nn.Linear(dim_rhythm, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU()
            )

            # 2. Reliability Gating Network (MLP -> 3-way Softmax)
            total_input_dim = dim_spec + dim_chroma + dim_rhythm
            self.gating_net = nn.Sequential(
                nn.Linear(total_input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 3)  # Outputs logits for [spec, chroma, rhythm]
            )

            # 3. Final Fusion Projection
            self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        def forward(
            self,
            f_spec: torch.Tensor,
            f_chroma: torch.Tensor,
            f_rhythm: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                f_spec: (B, dim_spec)
                f_chroma: (B, dim_chroma)
                f_rhythm: (B, dim_rhythm)
                
            Returns:
                z_norm: (B, embedding_dim) L2-normalized embedding
                weights: (B, 3) Gating reliability weights [gamma_spec, gamma_chroma, gamma_rhythm]
            """
            batch_size = f_spec.size(0)

            # Project each branch
            h_spec = self.proj_spec(f_spec)       # (B, D)
            h_chroma = self.proj_chroma(f_chroma) # (B, D)
            h_rhythm = self.proj_rhythm(f_rhythm) # (B, D)

            # Compute Gating Reliability Weights
            concat_feats = torch.cat([f_spec, f_chroma, f_rhythm], dim=-1) # (B, total_dim)
            gate_logits = self.gating_net(concat_feats) / self.temperature   # (B, 3)
            weights = F.softmax(gate_logits, dim=-1)                         # (B, 3), sum=1.0

            gamma_spec = weights[:, 0:1]    # (B, 1)
            gamma_chroma = weights[:, 1:2]  # (B, 1)
            gamma_rhythm = weights[:, 2:3]  # (B, 1)

            # Modality Dropout during training (prevents over-reliance on a single branch)
            if self.training and self.modality_dropout > 0:
                mask = (torch.rand(batch_size, 3, device=f_spec.device) > self.modality_dropout).float()
                # Ensure at least one modality is kept active
                all_zero = (mask.sum(dim=-1, keepdim=True) == 0)
                mask = torch.where(all_zero, torch.ones_like(mask), mask)
                
                gamma_spec = gamma_spec * mask[:, 0:1]
                gamma_chroma = gamma_chroma * mask[:, 1:2]
                gamma_rhythm = gamma_rhythm * mask[:, 2:3]
                
                # Re-normalize weights
                weight_sum = gamma_spec + gamma_chroma + gamma_rhythm + 1e-8
                gamma_spec = gamma_spec / weight_sum
                gamma_chroma = gamma_chroma / weight_sum
                gamma_rhythm = gamma_rhythm / weight_sum

            # Dynamic Gated Fusion
            fused = (
                gamma_spec * h_spec +
                gamma_chroma * h_chroma +
                gamma_rhythm * h_rhythm
            ) # (B, D)

            # Output projection and L2 normalization onto unit hypersphere
            z = self.out_proj(fused)
            z_norm = F.normalize(z, p=2, dim=-1)

            return z_norm, weights

else:
    class ReliabilityGatedAdapter:
        """
        NumPy Mock implementation of Reliability-Gated Adapter.
        Allows instant testing, debugging, and mock execution without PyTorch.
        """
        def __init__(
            self,
            dim_spec: int = 128,
            dim_chroma: int = 64,
            dim_rhythm: int = 64,
            embedding_dim: int = 128,
            modality_dropout: float = 0.2,
            temperature: float = 1.0
        ):
            self.embedding_dim = embedding_dim
            self.temperature = temperature
            self.training = False

        def __call__(
            self,
            f_spec: np.ndarray,
            f_chroma: np.ndarray,
            f_rhythm: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
            return self.forward(f_spec, f_chroma, f_rhythm)

        def forward(
            self,
            f_spec: np.ndarray,
            f_chroma: np.ndarray,
            f_rhythm: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
            batch_size = f_spec.shape[0] if f_spec.ndim > 1 else 1
            if f_spec.ndim == 1:
                f_spec = f_spec[np.newaxis, :]
                f_chroma = f_chroma[np.newaxis, :]
                f_rhythm = f_rhythm[np.newaxis, :]

            # Simulated gating weights via softmax of spectral/harmonic properties
            # Higher energy in rhythm -> higher rhythm weight
            spec_eng = np.mean(np.abs(f_spec), axis=-1, keepdims=True)
            chroma_eng = np.mean(np.abs(f_chroma), axis=-1, keepdims=True)
            rhythm_eng = np.mean(np.abs(f_rhythm), axis=-1, keepdims=True)
            
            raw_scores = np.concatenate([spec_eng, chroma_eng, rhythm_eng], axis=-1)
            exp_scores = np.exp(raw_scores - np.max(raw_scores, axis=-1, keepdims=True))
            weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

            # Mock fused embedding
            np.random.seed(42)
            z_mock = np.random.randn(batch_size, self.embedding_dim).astype(np.float32)
            # Normalize to unit length (L2 norm)
            norm = np.linalg.norm(z_mock, axis=-1, keepdims=True) + 1e-8
            z_norm = z_mock / norm

            return z_norm, weights

