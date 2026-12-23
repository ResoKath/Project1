"""
Diagnose why Chain A (pitch + EQ, unseen compound) collapses.
Adds test-split Pitch-only and EQ-only queries to the cached features, then
re-runs the same M4/M5 training and evaluation with those conditions included.
Results go to output/pilot_fma_diag/.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_fma as p

ROOT = p.ROOT
DIAG = ROOT / "output" / "pilot_fma_diag"
DIAG.mkdir(parents=True, exist_ok=True)


def extend_features():
    d = dict(np.load(p.FEAT_PATH, allow_pickle=True))
    ids = np.load(ROOT / "input" / "fma" / "subset_track_ids.npy")[: int(d["track"].max()) + 1]
    split = p.split_ids(ids)
    new = {k: [] for k in ["track", "kind", "split", "za", "zh", "zr", "snr", "H"]}
    for k, tid in enumerate(ids):
        if split[k] != "test":
            continue
        y = p.load_clip(tid)
        q = y[int(p.Q_OFF * p.SR): int((p.Q_OFF + p.Q_LEN) * p.SR)]
        for kind in ["pitch", "eq"]:
            rng = np.random.default_rng(5000 + k + (0 if kind == "pitch" else 10000))
            za, zh, zr, snr, H = p.features(p.apply(kind, q, rng))
            for key, v in zip(["track", "kind", "split", "za", "zh", "zr", "snr", "H"],
                              [k, kind + "_test", "test", za, zh, zr, snr, H]):
                new[key].append(v)
        print(f"diag features {k + 1}/{len(ids)}", flush=True)
    out = {}
    for key in d:
        extra = np.array(new[key]) if key in ("za", "zh", "zr") else np.array(new[key])
        out[key] = np.concatenate([d[key], extra]) if key in new else d[key]
    path = DIAG / "features_diag.npz"
    np.savez(path, **out)
    return path


if __name__ == "__main__":
    path = extend_features()
    p.FEAT_PATH = path
    p.OUT = DIAG
    p.CHAINS = ["clean", "pitch_test", "eq_test", "chainA", "chainB", "chainC"]
    p.stage_train()
