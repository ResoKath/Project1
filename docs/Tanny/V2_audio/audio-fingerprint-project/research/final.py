"""All methods on one recording, every method searching the same 17 speeds x 9 pitch shifts.
python final.py <split> <cond[@seconds]> <seed>"""
import sys, time
import core as C, numpy as np
from scipy import fft as sfft
from exp2 import lm_index, lm_trace, pk, DEC
from exp4 import search
from ana1 import peaks

B, PAD = 4, 8                      # 0.26 s blocks, 8 s of context (locked on dev)


def evidence(K, x0, b=B, guard=4):
    """K [spot frames, recording frames]; spot frame i belongs at column x0+i.
    order   : right order vs every other placement, rows and columns centred   <- proposed
    rowonly : without removing 'this moment fits every block'
    raw     : no centring at all
    lagz    : ordinary local z-norm: the whole-spot score vs the whole-spot score at neighbouring times"""
    G = K.shape[0] // b; nS = K.shape[1] - b + 1; g = np.arange(G); M = np.zeros((G, nS), "float32")
    for i in range(b): M += K[g * b + i, i:i + nS]
    home = x0 + g * b; ok = home < nS; M, home = M[ok], home[ok]; G = len(M); g = np.arange(G)
    w = np.abs(np.arange(nS)[None] - home[:, None]) >= max(b, guard); n = w.sum()
    z = lambda d: float(d[g, home].sum() / (np.sqrt(G) * np.sqrt((d ** 2 * w).sum() / n) + 1e-9))
    row = M - ((M * w).sum(1) / w.sum(1))[:, None]; both = row - (row * w).sum(0) / np.maximum(w.sum(0), 1)
    raw = M - (M * w).sum() / n
    lag = np.arange(-x0, nS - home[-1]); tot = np.array([M[g, home + l].sum() for l in lag]) if len(lag) > 20 else np.zeros(1)
    far = np.abs(lag) >= 8 if len(lag) > 20 else np.ones(1, bool); at = tot[lag == 0][0] if len(lag) > 20 else 0
    return z(both), z(row), z(raw), float((at - tot[far].mean()) / (tot[far].std() + 1e-9))


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); sec = int(sec or 15)
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=sec); LS = C.spec(x); S = C.white(LS); T = S.shape[1]
    nfft = sfft.next_fast_len(T + 320, real=True); Sf = sfft.rfft(S, nfft, axis=1); ix = lm_index(LS); P = int(PAD * C.FPS)
    rows, fw, lm, tm = [], [], [], np.zeros(4)
    for k, sp in enumerate(spots):
        q = time.time(); L = C.spec(sp); best, arg = search(Sf, L, nfft, T); tm[0] += time.time() - q; q = time.time(); cache = {}
        for sc, tt in zip(*peaks(best, 1 / C.FPS)):
            s0 = int(round(tt * C.FPS)); r, p = divmod(int(arg[s0]), 16); p = int(C.SHIFTS[p])
            if r not in cache: cache[r] = C.white(C.warp(L, C.RATES[r]))
            W = cache[r]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
            if T - s0 < W.shape[1] // 2: continue
            rows.append([k, tt, sc, C.RATES[r], p, *evidence(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a)])
        tm[1] += time.time() - q; fw.append(pk(best))
        q = time.time(); lm.append(pk(lm_trace(ix, L, T))); tm[3] += time.time() - q
    d = C.D / "final"; d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", cand=np.array(rows, "float32"), fwd=np.array(fw), lm=np.array(lm),
                        events=np.array(ev), hours=T / C.FPS / 3600, dt=DEC / C.FPS, tm=tm)
    print(split, cond, seed, f"{time.time() - t0:.0f}s  search {tm[0]:.1f} order {tm[1]:.1f} landmark {tm[3]:.1f}", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
