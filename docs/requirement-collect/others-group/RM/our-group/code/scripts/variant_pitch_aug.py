"""
Variant: widen the pitch augmentation used for training (still single transformations only).
Train tracks get extra pitch-shifted queries at -2, -1, +1 and +2 semitones (kind 'pitch_ml').
No test or validation data is used. Chain A (pitch + EQ, unseen compound) stays unseen.
"""
import sys
from pathlib import Path
import numpy as np
import librosa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_fma as p

ROOT = p.ROOT
OUT = ROOT / "output" / "pilot_fma_variant_pitchaug"
OUT.mkdir(parents=True, exist_ok=True)

d = dict(np.load(ROOT / "output" / "pilot_fma_diag" / "features_diag.npz", allow_pickle=True))
ids = np.load(ROOT / "input" / "fma" / "subset_track_ids.npy")[: int(d["track"].max()) + 1]
split = p.split_ids(ids)

new = {k: [] for k in ["track", "kind", "split", "za", "zh", "zr", "snr", "H"]}
for k, tid in enumerate(ids):
    if split[k] != "train":
        continue
    y = p.load_clip(tid)
    q = y[int(p.Q_OFF * p.SR): int((p.Q_OFF + p.Q_LEN) * p.SR)]
    for step in [-2, -1, 1, 2]:
        yy = librosa.effects.pitch_shift(q, sr=p.SR, n_steps=float(step))
        za, zh, zr, snr, H = p.features(yy)
        for key, v in zip(new, [k, "pitch_ml", "train", za, zh, zr, snr, H]):
            new[key].append(v)
    print(f"pitch_ml features track {k}", flush=True)

out = {}
for key in d:
    out[key] = np.concatenate([d[key], np.array(new[key])]) if key in new else d[key]
path = OUT / "features_pitchaug.npz"
np.savez(path, **out)

p.SINGLES = ["pitch", "eq", "noise", "pitch_ml"]
p.FEAT_PATH = path
p.OUT = OUT
p.CHAINS = ["clean", "pitch_test", "eq_test", "chainA", "chainB", "chainC"]
p.stage_train()
