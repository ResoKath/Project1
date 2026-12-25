"""Forward / backward evidence + a landmark (Shazam-type) baseline with the same pitch and speed search.
python exp2.py <split> <cond> <seed>     cond may end in @6 for 6-second spots"""
import sys, time
import core as C, numpy as np
from scipy import fft as sfft
from scipy.ndimage import maximum_filter

C.CONDS.update({"talk15": ("none", 15), "talk20": ("none", 20), "A+talk10": ("A", 10), "B+talk10": ("B", 10), "C+talk10": ("C", 10), "cut": ("cut", None), "cut+talk10": ("cut", 10), "sib": ("none", None)})
HARD = ["clean", "talk10", "talk15", "talk20", "A", "B", "C", "A+talk10", "B+talk10", "C+talk10"]; EXTRA = ["cut", "cut+talk10", "sib"]
DEC = 4


# ---- landmark baseline
def landmarks(L, per_sec=30):
    W = C.white(L); pk = (W == maximum_filter(W, (7, 7))) & (W > 0.8); f, t = np.nonzero(pk)
    keep = []
    sec = (t / C.FPS).astype(int); v = W[f, t]
    for s in np.unique(sec):
        i = np.flatnonzero(sec == s); keep.append(i[np.argsort(-v[i])[:per_sec]])
    i = np.concatenate(keep) if keep else np.zeros(0, int); i = i[np.argsort(t[i], kind="stable")]
    return f[i], t[i].astype("float64")


def pairs(f, t, fan=8, tmax=48):
    a, b = [], []
    for d in range(1, 60):                      # nearest following peaks in time
        i = np.arange(len(t) - d) if len(t) > d else np.zeros(0, int)
        ok = (t[i + d] - t[i] >= 2) & (t[i + d] - t[i] <= tmax) & (np.abs(f[i + d] - f[i]) <= 40); a.append(i[ok]); b.append(i[ok] + d)
    a, b = np.concatenate(a), np.concatenate(b); o = np.lexsort((b, a)); a, b = a[o], b[o]
    first = np.searchsorted(a, a, "left"); k = np.arange(len(a)) - first < fan
    return a[k], b[k]


def lm_index(L):
    f, t = landmarks(L); a, b = pairs(f, t)
    h = (f[a] * 128 + f[b] - f[a] + 64) * 64 + (t[b] - t[a]).astype(int); o = np.argsort(h, kind="stable"); return h[o], t[a][o].astype(int)


def lm_trace(ix, L, T):
    H, TT = ix; f, t = landmarks(L); a, b = pairs(f, t); best = np.zeros(T, "float32")
    for rate in C.RATES:
        dt = np.round((t[b] - t[a]) / rate).astype(int); t0 = np.round(t[a] / rate).astype(int)
        for p in C.SHIFTS:
            fa = f[a] + p; votes = np.zeros(T + 2)
            for e in (-1, 0, 1):
                h = (fa * 128 + f[b] - f[a] + 64) * 64 + np.clip(dt + e, 0, 63)
                lo, hi = np.searchsorted(H, h, "left"), np.searchsorted(H, h, "right"); n = hi - lo
                if n.sum() == 0: continue
                j = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum()); off = TT[j] - np.repeat(t0, n)
                votes += np.bincount(off[(off >= 0) & (off < T)] + 1, minlength=T + 2)
            np.maximum(best, votes[:-2] + votes[1:-1] + votes[2:], out=best)
    return best


def pk(a): n = a.shape[-1] // DEC; return a[..., :n * DEC].reshape(*a.shape[:-1], n, DEC).max(-1)


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@")
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec or 15))
    LS = C.spec(x); S = C.white(LS); T = S.shape[1]; nfft = sfft.next_fast_len(T + 320, real=True); Sf = sfft.rfft(S, nfft, axis=1)
    fw, bw, lm = [], [], []; tm = [0, 0, 0]; ix = lm_index(LS)
    for sp in spots:
        L = C.spec(sp); a = np.full((2, T // DEC), -99, "float32")
        for rate in C.RATES:
            W = C.white(C.warp(L, rate))
            for i, M in enumerate((W, W[:, ::-1])):
                q = time.time(); np.maximum(a[i], pk(C.band_traces(Sf, M, nfft, T).sum(1).max(0) / np.sqrt(C.NB)), out=a[i]); tm[i] += time.time() - q
        fw.append(a[0]); bw.append(a[1]); q = time.time(); lm.append(pk(lm_trace(ix, L, T))); tm[2] += time.time() - q
    out = C.D / "exp2"; out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{split}_{cond}_{seed}.npz", fwd=fw, rev=bw, lm=lm, events=np.array(ev), dt=DEC / C.FPS, hours=T / C.FPS / 3600, tm=tm)
    print(split, cond, seed, f"{time.time() - t0:.0f}s", np.round(tm, 1), flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
