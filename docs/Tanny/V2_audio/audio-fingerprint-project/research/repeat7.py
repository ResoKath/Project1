"""DEV ONLY, exploratory: a real livestream airs the same spot many times.  The self rule reads ranks 41-400 as wrong clips, so repeats contaminate it.
Repeats are simulated on cached scores: every aired spot gets m airings, the extra scores drawn from the true scores of the same recording (+ small noise).
old  : ranks 41-400 of all scores        trim : first set aside every score above the formula threshold 6.09, then ranks 41-400 of the rest"""
import glob, sys
import numpy as np, core as C
from scipy.stats import norm
from report import truth
from calib import thr, N

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"      # hold = after the fact, not part of the locked test
Q = norm.isf(np.arange(41, 401) / N)


def fit(z, a=.1):
    z = np.sort(z)[::-1]
    if len(z) < 400: return thr(a)
    b, c = np.polyfit(Q, z[40:400], 1); return max(thr(a), c + max(b, 1) * norm.isf(a / N))


R = {"old": fit, "trim": lambda z: fit(z[z < thr(.1)])}
if __name__ == "__main__":
    F = []
    for r in (0, 1, 2):
        for f in sorted(glob.glob(str(C.D / f"final6_{r}" / f"{SPLIT}_*.npz"))):
            z = np.load(f); q = z[f"npc_{r}_cand"]; ev = {int(k): a for k, a, _ in z["events"]}; v = q[:, 6]; y = truth(q[:, 0], q[:, 1], v, ev); c = f[:-4].split("_")[-2]; F.append((c.split("@")[1], c.split("@")[0], v[y], v[~y], len(ev)))
    print(len(F), "results; scores per recording", int(np.median([len(a[2]) + len(a[3]) for a in F])))
    for sec in "63":
        for m in (1, 2, 5, 10, 20):
            o = {k: ([], [], {}) for k in R}
            for i, (s, c, t, w, n) in enumerate(F):
                if s != sec: continue
                g = np.random.default_rng(i); x = np.r_[t, g.choice(t, (m - 1) * len(t)) + g.normal(0, .3, (m - 1) * len(t))]
                for k, rule in R.items(): h = rule(np.r_[x, w]); rec = (x >= h).sum() / (m * n); o[k][0].append(rec); o[k][1].append((w >= h).sum()); o[k][2].setdefault(c, []).append(rec)
            print(f"{sec} s, {m:2d} airings each: " + "   ".join(f"{k}: recall {np.mean(a):.3f} SD {np.std([np.mean(u) for u in d.values()]):.3f} false/rec {np.mean(b):.2f}" for k, (a, b, d) in o.items()))