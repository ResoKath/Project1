"""Order evidence. Cut the spot into G blocks. M[g,h] = how well block g of the spot fits slot h of the candidate stretch.
A real airing puts every block in its own slot, so only the diagonal is high. Sound-alikes raise whole rows, columns or
everything. Over ALL G! orders the diagonal sum has a closed-form mean and variance, so 'is the order right?' becomes a
z-score that needs no other spots, no training, no random sampling.
python exp4.py <split> <cond> <seed>"""
import os, sys, time
import core as C, numpy as np
from scipy import fft as sfft
import exp2
from ana1 import peaks

BLOCKS = (4, 8, 16)


def order_z(K, b):
    """K [Tq, Tq] frame similarity -> (closed-form permutation z, z with spread taken from the off-diagonal only, plain diagonal)"""
    G = len(K) // b; i = np.arange(G * b).reshape(G, b)
    M = K[i[:, None, :], i[None, :, :]].sum(2)                                   # diagonal sums inside each block pair
    d = M - M.mean(0) - M.mean(1, keepdims=True) + M.mean(); t = np.trace(d)
    off = d[~np.eye(G, dtype=bool)]
    return t / np.sqrt((d ** 2).sum() / (G - 1) + 1e-9), t / (np.sqrt(G) * off.std() + 1e-9), np.trace(M)


def search(Sf, L, nfft, T, tf=lambda W: W):
    best = np.full(T, -99, "float32"); arg = np.zeros(T, "int32")
    for r, rate in enumerate(C.RATES):
        v = C.band_traces(Sf, tf(C.white(C.warp(L, rate))), nfft, T).sum(1) / np.sqrt(C.NB); a = v.argmax(0); m = v[a, np.arange(T)]; u = m > best
        best[u] = m[u]; arg[u] = (r * 16 + a)[u]
    return best, arg


def rescore(S, L, best, arg, tf=lambda W: W):
    rows = []
    s, t = peaks(best, 1 / C.FPS)
    for sc, tt in zip(s, t):
        t0 = int(round(tt * C.FPS)); r, p = divmod(int(arg[t0]), 16); p = C.SHIFTS[p]
        W = tf(C.white(C.warp(L, C.RATES[r]))); n = min(W.shape[1], S.shape[1] - t0); lo, hi = max(p, 0), min(C.F, C.F + p)
        if n < W.shape[1] // 2: continue
        K = W[lo - p:hi - p, :n].T @ S[lo:hi, t0:t0 + n] / np.sqrt(hi - lo)
        rows.append([sc, tt, C.RATES[r], p] + [v for b in BLOCKS for v in order_z(K, b)])
    return np.array(rows, "float32")


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@")
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec or 15))
    S = C.white(C.spec(x)); T = S.shape[1]; nfft = sfft.next_fast_len(T + 320, real=True); Sf = sfft.rfft(S, nfft, axis=1)
    F_, R_, tr, tm = [], [], [], [0, 0]
    for k, sp in enumerate(spots):
        L = C.spec(sp); q = time.time(); b, a = search(Sf, L, nfft, T); tm[0] += time.time() - q; q = time.time()
        z = rescore(S, L, b, a); tm[1] += time.time() - q; F_.append(np.c_[np.full(len(z), k), z]); tr.append(exp2.pk(b))
        if not os.environ.get("NULL"): R_.append(np.zeros((1, len(F_[-1][0])), "float32")); continue
        rv = lambda W: W[:, ::-1]                                                # reversed spot, only to check the null distribution
        b, a = search(Sf, L, nfft, T, rv); z = rescore(S, L, b, a, rv); R_.append(np.c_[np.full(len(z), k), z])
    d = C.D / "exp4"; d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", cand=np.vstack(F_), null=np.vstack(R_), fwd=np.array(tr), events=np.array(ev), hours=T / C.FPS / 3600, dt=exp2.DEC / C.FPS)
    print(split, cond, seed, f"{time.time() - t0:.0f}s search {tm[0]:.1f} order {tm[1]:.1f}", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
