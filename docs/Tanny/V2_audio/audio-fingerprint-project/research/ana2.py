"""Arrow-of-time score: forward evidence minus backward evidence for the same stretch of the recording.
python ana2.py <split> [folder]"""
import sys, glob, collections
import numpy as np, core as C
from scipy.ndimage import maximum_filter1d
from ana1 import peaks, cut


def variants(f, r):
    """f, r: [spots, T] best forward / backward evidence. Each variant returns (score, mirrored score)."""
    m = lambda a: maximum_filter1d(a, 3, axis=1)          # +-0.5 s: both directions get the same freedom
    f2, r2 = m(f), m(r)
    yield "fwd (rev as null)", f, r
    yield "arrow f-r", f - r2, r - f2
    yield "arrow f^2-r^2", np.sign(f) * f ** 2 - r2 ** 2, r ** 2 * np.sign(r) - f2 ** 2
    yield "arrow ratio", (f - r2) / np.sqrt(np.maximum(f + r2, 5)), (r - f2) / np.sqrt(np.maximum(r + f2, 5))


def evalu(S, N, ev, dt, q=0.05):
    s, y, n = [], [], []
    for k in range(len(S)):
        hit = False
        for a, b in zip(*peaks(S[k], dt)):
            ok = k in ev and abs(b - ev[k][0]) < 2 and not hit; hit |= ok; s.append(a); y.append(ok)
        n += peaks(N[k], dt)[0]
    s, y, n = map(np.array, (s, y, n)); o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o]); good = fp / (tp + fp) <= q
    orc = tp[good].max() / len(ev) if good.any() else 0
    th = cut(s, n, 1, q); sel = s >= th; fs = np.sort(s[~y])[::-1]
    sep = (np.median(s[y]) - fs[0]) / (fs[0] - np.median(s[~y])) if y.any() else 0     # margin over the worst false peak
    return orc, y[sel].sum() / len(ev), (~y[sel]).sum() / max(1, sel.sum()), sep, (n >= fs[9]).sum() / 10


def main(split, folder="exp1"):
    tab = collections.defaultdict(dict)
    for c in C.CONDS:
        R = collections.defaultdict(list)
        for f in sorted(glob.glob(str(C.D / folder / f"{split}_{c}_*.npz"))):
            z = np.load(f); X = z["sum"]; ev = {int(k): (a, b) for k, a, b in z["events"]}
            for n, S, N in variants(X[:, 0], X[:, 1]): R[n].append(evalu(S, N, ev, float(z["dt"])))
        for n, v in R.items(): tab[n][c] = np.mean(v, 0)
    for n, d in tab.items():
        print(f"\n{n}\n  cond      oracleR  selfR  selfFDP  margin  pred/actual")
        for c, v in d.items(): print(f"  {c:9s} {v[0]:.2f}     {v[1]:.2f}   {v[2]:.2f}     {v[3]:5.2f}   {v[4]:.2f}")


if __name__ == "__main__": main(*sys.argv[1:])
