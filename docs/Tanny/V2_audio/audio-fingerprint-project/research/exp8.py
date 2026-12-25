"""Unequal noise: the chance spread of THIS placement, not of the average placement.  Working model Var(cell) = s2 * R_g * C_s (block level x moment level)
   v = mean_g R_g * C_home(g)      z -> z / sqrt(v)
python exp8.py <folder> <split> <cond@sec> <seed> <front>      re-scores cached candidates, prints how often wrong clips exceed what the normal law allows"""
import sys, time
import core as C, numpy as np
import exp2, exp6, exp7, final3
from calib import thr, N
from report import truth
from scipy.stats import norm
NAMES = ["t", "v two-sided", "v one-sided", "v two-sided+dof", "v one-sided+dof", "v1 (moments only)", "v1 one-sided+dof"]


def stats(M, home, w):
    d = exp6.centre(M, w); G = len(M); g = np.arange(G); z = d[g, home].sum() / np.sqrt(G * exp6.lrv(d, w, exp6.B)); nu = exp7.dof(d, w); s2 = (d ** 2 * w).sum() / w.sum(); W = exp7.wallace
    R = (d ** 2 * w).sum(1) / w.sum(1) / s2; cs = (d ** 2 * w).sum(0) / np.maximum(w.sum(0), 1) / s2; c = cs[home]; v = (R * c).mean(); v1 = c.mean(); n2 = G * (G - 1); nd = 1 / (1 / nu + 1 / n2)
    return [W(z, nu), W(z / np.sqrt(v), nu), W(z / np.sqrt(max(v, 1)), nu), W(z / np.sqrt(v), nd), W(z / np.sqrt(max(v, 1)), nd if v > 1 else nu), W(z / np.sqrt(v1), nu), W(z / np.sqrt(max(v1, 1)), nd if v1 > 1 else nu)]


def main(folder, split, cond, seed, front):
    c, _, sec = cond.partition("@"); q = np.load(C.D / folder / f"{split}_{cond}_{seed}.npz"); cand = q[front + "_cand"]; x, spots, ev = C.build(split, c, int(seed), 30, spot_sec=int(sec)); g = final3.front(front); S = g(C.spec(x)); T = S.shape[1]; P = final3.P
    out = np.zeros((len(cand), len(NAMES))); cache = {}; Ls = [C.spec(s) for s in spots]
    for i, r in enumerate(cand):
        k, rate, p, s0 = int(r[0]), round(float(r[3]), 3), int(r[4]), int(round(r[1] * C.FPS))
        if (k, rate) not in cache: cache[k, rate] = g(C.warp(Ls[k], rate))
        W = cache[k, rate]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P); out[i] = stats(*exp6.table(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a))
    ev = {int(k): a for k, a, _ in ev}; print(f"{front} {cond} {seed}: allowed above 5|5.5|6.09 = " + " | ".join(f"{N * norm.sf(c):.1f}" for c in (5, 5.5, 6.09)))
    for j, n in enumerate(NAMES):
        y = truth(cand[:, 0], cand[:, 1], out[:, j], ev); f = out[~y, j]; m = np.sort(f)[-1]; print(f"   {n:20s} wrong {(f > 5).sum():4d} | {(f > 5.5).sum():3d} | {(f > thr(.1)).sum():3d}   true accepted {(out[y, j] > thr(.1)).sum():2d}/20, above every wrong {(out[y, j] > m).sum():2d}")


if __name__ == "__main__": main(*sys.argv[1:])