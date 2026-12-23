"""
Frozen Audio Backbone Module.

Encapsulates the pre-trained feature extractor (e.g. CNN/SpecNet/Wav2Vec2).
The weights are strictly frozen (requires_grad = False) to prevent:
  1. Catastrophic forgetting of general acoustic features.
  2. Overfitting on small/moderate fingerprinting datasets.
  3. Excessive GPU memory and training compute overhead.
"""

from typing import Dict, Any
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class FrozenAudioBackbone(nn.Module):
        """
        Lightweight wrapper for frozen pre-trained backbone.
        Extracts base acoustic representations while keeping all parameters frozen.
        """
        def __init__(self, in_channels: int = 1, out_dim: int = 128):
            super().__init__()
            # Example 4-layer Convolutional Backbone for Log-Mel representations
            self.encoder = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten()
            )
            
            # STRICT FREEZE: Set all parameters to non-trainable
            for param in self.parameters():
                param.requires_grad = False
            self.eval()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Extract frozen features without gradient computation.
            """
            with torch.no_grad():
                return self.encoder(x)

else:
    class FrozenAudioBackbone:
        """NumPy fallback for mock simulation."""
        def __init__(self, in_channels: int = 1, out_dim: int = 128):
            self.out_dim = out_dim

        def __call__(self, x: np.ndarray) -> np.ndarray:
            batch_size = x.shape[0] if x.ndim > 1 else 1
            return np.random.randn(batch_size, self.out_dim).astype(np.float32)

