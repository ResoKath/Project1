"""Are the false hits of the tuned competitors many different events or a few repeated ones?  (repeat 0, tuned at 1% on dev)"""
import collections, glob, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, core as C
from ana1 import peaks
from ana4 import tnorm
from report import truth
from report6 import frozen


def one(a):
    f, n = a; z = np.load(f); ev = {int(k): t for k, t, _ in z["events"]}; k, s, b = [], [], []; dt = float(z["dt"])
    for i, t in enumerate(z[n + "_fwd"]): p, u = peaks(t, dt); k += [i] * len(p); s += p; b += u
    k, s, b = map(np.array, (k, s, b)); w = tnorm({"fwd": z[n + "_fwd"], "dt": dt}, np.c_[k, s, b], 39); c, q = f[:-4].split("_")[-2:]; return c, q, k, b, {"sim": (s, truth(k, b, s, ev)), "tnorm": (w, truth(k, b, w, ev))}


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for n in ("trip_0", "nce_0"):
            R = {p: list(ex.map(one, [(f, n) for f in glob.glob(str(C.D / "final6_0" / f"{p}_*.npz"))])) for p in ("dev", "hold")}
            for u in ("sim", "tnorm"):
                for sec in "63":
                    t = frozen([r[4][u] for r in R["dev"] if r[0][-1] == sec], .01); E = collections.Counter(); m = 0
                    for c, q, k, b, S in R["hold"]:
                        if c[-1] != sec: continue
                        s, y = S[u]
                        for i in np.flatnonzero(~y & (s >= t)): E[q, int(k[i])] += 1; m += 1
                    print(n, u, sec, f"s threshold {t:.2f}: {m} false in 50 recordings from {len(E)} different clips in {len({q for q, _ in E})} of 5 song sets; largest shares {[v for _, v in E.most_common(5)]}")