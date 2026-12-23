"""
Configuration module for Robust Audio Fingerprinting with Musical Structure.
Contains all experimental hyperparameters, model configurations, and paths.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

# Base Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "input" / "fma_small"
METADATA_DIR = BASE_DIR / "input" / "fma_metadata"
OUTPUT_DIR = BASE_DIR / "output"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

@dataclass
class AudioConfig:
    """Audio preprocessing and representation settings."""
    sample_rate: int = 22050
    duration: float = 3.0  # Fingerprint snippet duration in seconds
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    n_chroma: int = 12  # 12 pitch classes for CQT Chroma
    fmin: float = 32.7  # C1 note for CQT

@dataclass
class ModelConfig:
    """Architecture hyperparameters for Reliability-Gated Adapter."""
    # Input feature dimensions from 3 branches
    dim_spec: int = 128      # Branch 1: Acoustic / Timbral representation
    dim_chroma: int = 64     # Branch 2A: Harmonic (CQT Chroma projection)
    dim_rhythm: int = 64     # Branch 2B: Temporal (Onset envelope projection)
    
    # Adapter output dimension (compact fingerprint embedding)
    embedding_dim: int = 128
    
    # Regularization
    modality_dropout: float = 0.2  # p=0.2 to prevent co-adaptation / modality collapse
    temperature: float = 1.0       # Softmax temperature for gating logits
    l2_normalize: bool = True      # Embeddings projected onto unit hypersphere

@dataclass
class TrainConfig:
    """Optimization and metric learning loss settings."""
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 20
    
    # Triplet Margin Loss parameters
    triplet_margin: float = 0.3    # alpha margin for cosine distance
    mining_strategy: str = "semi_hard"  # semi-hard negative mining
    
    # Multi-seed validation (Addressing Asst. Prof. Dr. Prisan's Low SD requirement)
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 2026])

@dataclass
class EvalConfig:
    """Evaluation metrics, chains, and FAISS indexing settings."""
    top_k: int = 1
    target_fpr: float = 1e-4       # Fixed False Positive Rate target
    num_query_repeats: int = 5     # For computing variance across query samples
    
    # Transformation Chains
    chain_names: List[str] = field(default_factory=lambda: ["Clean", "Chain_A", "Chain_B", "Chain_C"])

