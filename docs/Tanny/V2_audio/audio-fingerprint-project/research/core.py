"""Audio edits, stream builder, and an edit-searching spectrogram matcher that keeps one trace per frequency band."""
import io, os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "1")
from pathlib import Path
import numpy as np, soundfile as sf
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample, sosfiltfilt

D = Path(__file__).resolve().parent.parent / "data"
SR, HOP, NFFT = 16000, 1024, 2048
F, BPO, FMIN = 120, 24, 200.0          # 200..6400 Hz, quarter-tone bins
NB = 6                                 # frequency bands
FPS = SR / HOP


# ------------------------------------------------------------------ edits
def rms(x): return float(np.sqrt(np.mean(np.asarray(x, "float64") ** 2)) + 1e-9)


def lowpass(x, fc):
    return sosfiltfilt(butter(8, fc / (SR / 2), output="sos"), x).astype("float32")


def stretch(x, rate, n=1024, hs=256):
    """phase vocoder, rate<1 = slower, pitch kept"""
    w = np.hanning(n + 1)[:-1]
    m = int((len(x) / rate) // hs)
    pos = np.round(np.arange(m) * hs * rate).astype(int)
    xp = np.pad(x, (n, 2 * n))
    A = np.fft.rfft(xp[(pos + n // 2)[:, None] + np.arange(n)] * w, axis=1)
    B = np.fft.rfft(xp[(pos + n // 2 - hs)[:, None] + np.arange(n)] * w, axis=1)
    dph = np.angle(A) - np.angle(B)
    ph = np.cumsum(np.vstack([np.angle(A[:1]), dph[1:]]), axis=0)
    fr = np.fft.irfft(np.abs(A) * np.exp(1j * ph), n, axis=1) * w
    y = np.zeros(m * hs + n); nrm = np.zeros_like(y)
    for i in range(m):
        y[i * hs:i * hs + n] += fr[i]; nrm[i * hs:i * hs + n] += w * w
    y = (y / np.maximum(nrm, 1e-3))[n // 2:]
    return y[:int(len(x) / rate)].astype("float32")


def pitch(x, semi):
    p = 2 ** (semi / 12)
    return resample(stretch(x, 1 / p), len(x)).astype("float32")


def eq(x, g):
    lo = lowpass(x, 300); hi = x - lowpass(x, 3000); mid = x - lo - hi
    a = 10 ** (np.asarray(g) / 20)
    return (a[0] * lo + a[1] * mid + a[2] * hi).astype("float32")


def mp3(x, level=0.0):   # ~48 kbps mono, i.e. ~96 kbps stereo
    b = io.BytesIO(); m = np.abs(x).max() + 1e-9
    sf.write(b, x / m * 0.9, SR, format="MP3", subtype="MPEG_LAYER_III", compression_level=level); b.seek(0)
    y = sf.read(b, dtype="float32")[0]
    y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    return y * m / 0.9


def edit(x, kind, rng):
    if kind == "A": return mp3(eq(pitch(x, rng.choice([-1.5, 1.5])), rng.uniform(-6, 6, 3)))
    if kind == "B": return mp3(lowpass(stretch(x, 0.85), 4000))
    if kind == "C":
        y = lowpass(x, 3900); y = np.clip(2 * y / (np.abs(y).max() + 1e-9), -0.5, 0.5)
        return (y + rng.normal(0, rms(y) / 10 ** 0.5, len(y))).astype("float32")
    if kind == "cut": return x[:int(len(x) * 0.6)]
    return x


CONDS = {                      # (edit of the spot, speech level over the spot in dB; None = no speech)
    "clean": ("none", None), "talk0": ("none", 0), "talk5": ("none", 5), "talk10": ("none", 10),
    "A": ("A", None), "B": ("B", None), "C": ("C", None),
    "A+talk5": ("A", 5), "B+talk5": ("B", 5), "C+talk5": ("C", 5)}


def speech_cut(sp, n, rng):
    i = rng.integers(0, len(sp) - n); return sp[i:i + n].astype("float32") / 32768


def build(split, cond, seed, minutes=40, n_spots=40, n_present=20, spot_sec=15):
    """one recording. returns audio, list of spot audio, events [(spot, start_s, end_s)]. Half the catalogue never airs."""
    rng = np.random.default_rng([seed, 7 if split == "dev" else 11, 3])   # same material for every condition
    M = np.load(D / f"music_{split}.npy", mmap_mode="r"); S = np.load(D / f"speech_{split}.npy", mmap_mode="r")
    pick = rng.permutation(len(M)); spots = []; starts = []
    for k in pick[:n_spots]:
        o = int(rng.integers(0, M.shape[1] - spot_sec * SR)); starts.append(o); spots.append(M[k, o:o + spot_sec * SR].astype("float32") / 32768)
    # programme: segments of other music, speech, or speech over music
    pool = iter(pick[n_spots:]); seg = []; tot = 0
    while tot < minutes * 60 * SR:
        n = int(rng.uniform(12, 28) * SR); kind = rng.choice(3, p=[.4, .25, .35])
        y = np.zeros(n, "float32")
        if kind != 1:
            m = M[next(pool), :n].astype("float32") / 32768; y += m / rms(m) * 0.08
        if kind != 0:
            s = speech_cut(S, n, rng); y += s / rms(s) * 0.08
        seg.append(y); tot += n
    if cond == "sib":           # trap: another part of 10 songs whose spot never airs
        for k in range(n_present, n_present + 10):
            o = starts[k]; m = M[pick[k]].astype("float32") / 32768; e = o + spot_sec * SR; n = 10 * SR
            y = m[e:e + n] if len(m) - e >= o else m[max(0, o - n):o]; seg.insert(1 + (k - n_present) * 7, y / rms(y) * 0.08)
    where = sorted(rng.choice(np.arange(1, len(seg)), n_present, replace=False)); air = rng.permutation(n_present)
    kind, talk = CONDS[cond]; erng = np.random.default_rng([seed, 99, sum(map(ord, cond))])
    out, events, t = [], [], 0; j = 0
    for i, y in enumerate(seg):
        if j < n_present and i == where[j]:
            k = int(air[j]); z = edit(spots[k], kind, erng); z = z / rms(z) * 0.08
            if talk is not None:
                s = speech_cut(S, len(z), erng); z = z + s / rms(s) * 0.08 * 10 ** (talk / 20)
            out.append(z.astype("float32")); events.append((k, t / SR, (t + len(z)) / SR)); t += len(z); j += 1
        out.append(y); t += len(y)
    x = np.concatenate(out)
    return x + np.random.default_rng(seed).normal(0, 1e-4, len(x)).astype("float32"), spots, events


# ------------------------------------------------------------------ features
_k = FMIN * 2 ** ((np.arange(F)[:, None] + (np.arange(4) + .5) / 4 - .5) / BPO) * NFFT / SR
_w = np.hanning(NFFT + 1)[:-1].astype("float32")


def spec(x):
    """log-frequency log-power [F, T]"""
    n = (len(x) - NFFT) // HOP + 1; out = np.empty((F, n), "float32")
    j = _k.astype(int); a = (_k - j).astype("float32")
    for s in range(0, n, 4096):
        idx = (np.arange(s, min(n, s + 4096)) * HOP)[:, None] + np.arange(NFFT)
        P = np.abs(sfft.rfft(x[idx] * _w, axis=1)) ** 2
        out[:, s:s + len(idx)] = np.log((P[:, j] * (1 - a) + P[:, j + 1] * a).mean(2) + 1e-5).T
    return out


def white(L, w=19):
    """remove local spectral level and contrast: EQ-, volume- and mostly codec-proof, and commutes with pitch shifts"""
    m = uniform_filter1d(L, w, axis=0, mode="nearest"); v = uniform_filter1d((L - m) ** 2, w, axis=0, mode="nearest")
    return np.clip((L - m) / np.sqrt(v + 0.05), -2.5, 2.5).astype("float32")


def warp(L, rate):
    """spectrogram of the spot as it looks when played at `rate`"""
    T = int(L.shape[1] / rate); u = np.minimum(np.arange(T) * rate, L.shape[1] - 1.001); j = u.astype(int); a = (u - j).astype("float32")
    return L[:, j] * (1 - a) + L[:, j + 1] * a


SHIFTS = np.arange(-4, 5)
RATES = np.round(np.arange(0.80, 1.201, 0.025), 3)


def band_traces(Sf, W, nfft, T, shifts=SHIFTS):
    """correlation of stream (rfft Sf) with whitened template W for every pitch shift: [shifts, bands, T], unit-variance-ish"""
    Wf = np.conj(sfft.rfft(W, nfft, axis=1)); e = F // NB
    acc = np.zeros((len(shifts), NB, nfft // 2 + 1), "complex64")
    for a, p in enumerate(shifts):
        for b in range(NB):
            lo, hi = max(b * e, p, 0), min((b + 1) * e, F + p, F)
            if hi > lo: acc[a, b] = np.einsum("ij,ij->j", Sf[lo:hi], Wf[lo - p:hi - p])
    return sfft.irfft(acc, nfft, axis=2)[:, :, :T].astype("float32") / np.sqrt(W.size / NB)
