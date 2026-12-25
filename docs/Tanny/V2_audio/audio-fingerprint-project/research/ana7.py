"""python ana7.py <split>  : does the promise hold with the normal and with the t law?"""
import sys, glob
import numpy as np, core as C
from exp2 import HARD
from report import truth
from calib import thr
for s in ("@6", "@3"):
    F = [(c, f) for c in HARD for f in sorted(glob.glob(str(C.D / "exp7" / f"{sys.argv[1]}_{c}{s}_*.npz")))]
    if not F: continue
    A = []
    for c, f in F:
        z = np.load(f); k, t = z["cand"][:, 0], z["cand"][:, 1]; ev = {int(a): b for a, b, _ in z["events"]}; A.append((c, z["v"], [truth(k, t, z["v"][:, j], ev) for j in (0, 2)]))
    print(s, len(A), "recordings, nu of candidates 10/50/90%:", np.round(np.quantile(np.concatenate([v[:, 1] for _, v, _ in A]), [.1, .5, .9])))
    for n, j, y in (("normal", 0, 0), ("student-t", 2, 1)):
        for a in (10, 1, .1):
            r = np.array([(v[Y[y], j] >= thr(a)).sum() / 20 for _, v, Y in A]); f = np.array([(v[~Y[y], j] >= thr(a)).sum() for _, v, Y in A]); co = [r[[c == h for c, _, _ in A]].mean() for h in HARD if any(c == h for c, _, _ in A)]
            print(f"  {n:10s} promised {a:<4} measured {f.mean():6.2f}   recall {r.mean():.3f}  SD {np.std(co):.3f}  worst {min(co):.2f}  false share {f.sum() / (f.sum() + 20 * r.sum()):.1%}")