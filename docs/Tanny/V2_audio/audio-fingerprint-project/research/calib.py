"""Threshold from a formula, no tuning:  t(a) = Phi^-1(1 - a/N),  N = spots x start times x speeds x pitch shifts  (union bound)
a = expected false hits per recording.  Does the promise hold?   python calib.py <split> [folder]"""
import sys
import numpy as np
from scipy.stats import norm
import exp6
from ana6 import pool

N = 40 * 30 * 60 * 15.625 * 17 * 9


def thr(a, n=N): return float(norm.isf(a / n))


if __name__ == "__main__":
    D = pool(*sys.argv[1:]); seeds = sorted({k[2] for k in D}); print(f"{len(D)} recordings; N = {N:.2e}; " + ", ".join(f"t({a}) = {thr(a):.2f}" for a in (10, 1, .1)))
    for sec in ("@6", "@3"):
        ks = [k for k in D if k[0] == sec]
        if not ks: continue
        print(f"\n{sec}: promised false hits per recording 10 | 1 | 0.1  ->  measured;  recall and false share at a = 0.1 and 1;  recall SD over conditions at a = 1")
        for n in exp6.NAMES:
            f = [np.mean([(D[k][n][0][~D[k][n][1]] >= thr(a)).sum() for k in ks]) for a in (10, 1, .1)]; o = []
            for a in (.1, 1):
                tp = [(D[k][n][0][D[k][n][1]] >= thr(a)).sum() for k in ks]; fp = sum((D[k][n][0][~D[k][n][1]] >= thr(a)).sum() for k in ks); o += [np.mean(tp) / 20, fp / max(1, fp + sum(tp))]
            co = [np.mean([(D[k][n][0][D[k][n][1]] >= thr(1)).sum() / 20 for k in ks if k[1] == c]) for c in sorted({k[1] for k in ks})]
            ps = [np.mean([(D[k][n][0][~D[k][n][1]] >= thr(1)).sum() for k in ks if k[2] == s]) for s in seeds]
            print(f"  {n:10s} {f[0]:7.2f} | {f[1]:6.2f} | {f[2]:6.3f}     {o[0]:.3f} ({o[1]:.1%})   {o[2]:.3f} ({o[3]:.1%})   SD {np.std(co):.3f}   per song set at a=1: " + " ".join(f"{v:.2f}" for v in ps))
