"""
Variant: give the model both the raw 12-bin chroma and the shift-invariant DFT magnitude of chroma.
The gate and adapter see 24 chroma dims, so they can use the invariant part for key changes
and the raw part where key-specific detail matters.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_fma as p

ROOT = p.ROOT
OUT = ROOT / "output" / "pilot_fma_variant_hybrid"
OUT.mkdir(parents=True, exist_ok=True)

d = dict(np.load(ROOT / "output" / "pilot_fma_diag" / "features_diag.npz", allow_pickle=True))
raw = d["zh"].astype(np.float32)
mag = np.zeros_like(raw)
m = np.abs(np.fft.rfft(raw, axis=1))
mag[:, :m.shape[1]] = m
mag = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-8)
d["zh"] = np.concatenate([raw, mag], axis=1).astype(np.float32)

path = OUT / "features_hybrid.npz"
np.savez(path, **d)

p.ZH_DIM = 24
p.FEAT_PATH = path
p.OUT = OUT
p.CHAINS = ["clean", "pitch_test", "eq_test", "chainA", "chainB", "chainC"]
p.stage_train()
