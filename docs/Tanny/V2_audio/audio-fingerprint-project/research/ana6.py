"""python ana6.py <split> [folder]: recall at equal false share, and how much the needed threshold drifts between song sets"""
import sys, glob, collections
import numpy as np, core as C
from exp2 import HARD
from report import truth
import exp6


def pool(split, folder="exp6"):
    D = {}
    for sec in ("@6", "@3"):
        for c in HARD:
            for f in glob.glob(str(C.D / folder / f"{split}_{c}{sec}_*.npz")):
                z = np.load(f); ev = {int(k): a for k, a, _ in z["events"]}; k, t = z["cand"][:, 0], z["cand"][:, 1]
                D[sec, c, int(f[:-4].split("_")[-1])] = {n: (z["v"][:, i], truth(k, t, z["v"][:, i], ev)) for i, n in enumerate(exp6.NAMES)}
    return D


def at(keys, D, n, q):
    s = np.concatenate([D[k][n][0] for k in keys]); y = np.concatenate([D[k][n][1] for k in keys]); o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o])
    g = np.flatnonzero(fp / (tp + fp) <= q); return s[o][g[-1]] if len(g) else np.inf


if __name__ == "__main__":
    D = pool(*sys.argv[1:]); seeds = sorted({k[2] for k in D}); print(len(D), "recordings, seeds", seeds)
    for sec in ("@6", "@3"):
        print(f"\n{sec}  recall at false share 1% / 5% (threshold per seed), SD over conditions, worst | same threshold for all: false share per seed | strongest false hits per seed")
        for n in exp6.NAMES:
            R = []
            for q in (.01, .05):
                rec = {k: np.mean(D[k][n][0][D[k][n][1]] >= at([j for j in D if j[0] == sec and j[2] == k[2]], D, n, q)) * D[k][n][1].sum() / 20 for k in D if k[0] == sec}
                R.append(rec)
            co = [np.mean([v for k, v in R[1].items() if k[1] == c]) for c in HARD if any(k[1] == c for k in R[1])]
            th = at(list(D), D, n, .05); sh = []
            for s in seeds:
                ks = [k for k in D if k[0] == sec and k[2] == s]; tp = sum((D[k][n][0][D[k][n][1]] >= th).sum() for k in ks); fp = sum((D[k][n][0][~D[k][n][1]] >= th).sum() for k in ks); sh.append(fp / max(1, tp + fp))
            mx = [np.mean([np.sort(D[k][n][0][~D[k][n][1]])[-3] for k in D if k[0] == sec and k[2] == s]) for s in seeds]
            print(f"  {n:10s} {np.mean(list(R[0].values())):.3f} / {np.mean(list(R[1].values())):.3f}  {np.std(co):.3f}  {min(co):.2f} | thr {th:5.2f}: " + " ".join(f"{v:.2f}" for v in sh) + " | " + " ".join(f"{v:.1f}" for v in mx))
