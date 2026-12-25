"""Decode part of FMA-small and LibriSpeech dev-clean straight from the archives to 16 kHz int16 arrays.
No recording and no speaker is in both dev and test."""
import io, sys, tarfile, zipfile
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly

D = Path(__file__).resolve().parent.parent / "data"
SR, L = 16000, 29 * 16000


def mono16(raw):
    y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g).astype("float32")
    return y


def music(split):
    """dev = the first 750 downloaded files (lowest track ids), test = all the others: disjoint folders of the dataset"""
    names = sorted((D / ("fma_new" if split == "hold" else "fma")).glob("*.mp3"))      # hold = 20 folders downloaded after dev and test were used up
    if split != "hold": names = names[:750] if split == "dev" else names[750:]
    out, ids = [], []
    for n in names:
        try: y = mono16(n.read_bytes())
        except Exception as e: print("skip", n.name, str(e)[:60]); continue
        if len(y) < L or np.sqrt(np.mean(y[:L] ** 2)) < 0.005: continue
        y = y[:L]; y = y / (np.abs(y).max() + 1e-9) * 0.9
        out.append((y * 32767).astype("int16")); ids.append(int(n.stem))
    np.save(D / f"music_{split}.npy", np.stack(out)); np.save(D / f"ids_{split}.npy", np.array(ids)); print(split, len(out), "tracks")

def speech(hold=False):
    by = {}
    with tarfile.open(D / "speech" / ("test-clean.tar.gz" if hold else "dev-clean.tar.gz")) as t:
        for m in t:
            if m.name.endswith(".flac"):
                spk = m.name.split("/")[-3]
                y = mono16(t.extractfile(m).read())
                by.setdefault(spk, []).append((y / (np.abs(y).max() + 1e-9) * 0.9 * 32767).astype("int16"))
    spk = sorted(by)
    half = len(spk) // 2
    for name, s in ((("hold", spk),) if hold else (("dev", spk[:half]), ("test", spk[half:]))):
        np.save(D / f"speech_{name}.npy", np.concatenate([u for k in s for u in by[k]]))
        print(name, len(s), "speakers")


music(sys.argv[2]) if sys.argv[1] == "music" else speech(len(sys.argv) > 2)
