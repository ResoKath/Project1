"""
Variant: make the chroma branch shift-invariant over pitch classes.
The 12-bin chroma is replaced by the magnitude of its 12-point DFT (7 unique bins, zero-padded to 12).
A cyclic shift of the 12 pitch classes (a whole-semitone key change) leaves DFT magnitudes unchanged.
All other features and the training / evaluation code are unchanged, so Clean, EQ, Chain B and Chain C
are re-run on the same data for a direct comparison.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_fma as p

ROOT = p.ROOT
OUT = ROOT / "output" / "pilot_fma_variant_chroma"
OUT.mkdir(parents=True, exist_ok=True)

d = dict(np.load(ROOT / "output" / "pilot_fma_diag" / "features_diag.npz", allow_pickle=True))
mag = np.abs(np.fft.rfft(d["zh"], axis=1))            # (N, 7)
zh_new = np.zeros_like(d["zh"], dtype=np.float32)
zh_new[:, :mag.shape[1]] = mag
zh_new = zh_new / (np.linalg.norm(zh_new, axis=1, keepdims=True) + 1e-8)
d["zh"] = zh_new.astype(np.float32)

path = OUT / "features_variant.npz"
np.savez(path, **d)

p.FEAT_PATH = path
p.OUT = OUT
p.CHAINS = ["clean", "pitch_test", "eq_test", "chainA", "chainB", "chainC"]
p.stage_train()
