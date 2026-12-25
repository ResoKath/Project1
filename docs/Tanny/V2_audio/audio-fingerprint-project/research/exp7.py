"""Finite-sample correction of the statistic.  z = (diagonal sum) / (estimated long-run spread).  The spread is estimated from few independent
placements, so under the null z follows Student's t, not the normal.  Degrees of freedom come from the data, nothing is tuned:
   nu = G*S / ( R * D )     G*S = cells of the table
   R = sum_l rho(l)^2       rho = autocorrelation of the cells along time (neighbouring placements are not independent), 32 frames each way
   D = 1 + 2 sum_k w_k^2 (1-k/G)    price of adding the K Bartlett-weighted lag covariances
   (from Var(spread)/spread^2 = 2/nu, the usual variance of a lag-window estimate)
   z* = (8nu+1)/(8nu+3) * sqrt(nu * ln(1 + z^2/nu))      Wallace's normal score of a t value, so the formula threshold stays the same
python exp7.py <split> <cond@sec> <seed>    re-scores the candidates cached by final.py -> data/exp7"""
import sys, time
import core as C, numpy as np
import exp2, exp6


def dof(d, w, b=exp6.B, K=8):
    G, nS = d.shape; e = d * w; v = (e ** 2).sum() / w.sum(); R = 1.0
    for l in range(1, K * b + 1):
        m = (w[:, :-l] & w[:, l:]).sum(); r = (e[:, :-l] * e[:, l:]).sum() / m / v; R += 2 * max(r * r - 1 / m, 0)
    k = np.arange(1, min(K, G - 1) + 1); D = 1 + 2 * ((1 - k / (K + 1)) ** 2 * (1 - k / G)).sum(); return max(w.sum() / (R * D), 5.0)


def wallace(z, nu): return np.sign(z) * (8 * nu + 1) / (8 * nu + 3) * np.sqrt(nu * np.log1p(z * z / nu))


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); z = np.load(C.D / "final" / f"{split}_{cond}_{seed}.npz"); cand = z["cand"]
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec)); S = C.white(C.spec(x)); T = S.shape[1]; Ls = [C.spec(s) for s in spots]; out = np.zeros((len(cand), 3), "float32"); P = int(exp6.PAD * C.FPS); cache = {}
    for i, r in enumerate(cand):
        k, rate, p, s0 = int(r[0]), round(float(r[3]), 3), int(r[4]), int(round(r[1] * C.FPS))
        if (k, rate) not in cache: cache[k, rate] = C.white(C.warp(Ls[k], rate))
        W = cache[k, rate]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
        M, home, w = exp6.table(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a); d = exp6.centre(M, w); G = len(M); q = d[np.arange(G), home].sum() / np.sqrt(G * exp6.lrv(d, w, exp6.B)); nu = dof(d, w); out[i] = q, nu, wallace(q, nu)
    o = C.D / "exp7"; o.mkdir(exist_ok=True); np.savez_compressed(o / f"{split}_{cond}_{seed}.npz", v=out, cand=cand, events=np.array(ev))
    print(split, cond, seed, len(cand), f"{time.time() - t0:.0f}s  nu median {np.median(out[:, 1]):.0f}", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))