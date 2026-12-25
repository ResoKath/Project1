"""Compare scores and ways of choosing the threshold.  python ana3.py <split> [suffix, e.g. @6] [q]
Fixed thresholds are tuned with labels on dev/clean; self-calibrated ones never see a label."""
import sys, glob, collections, json
import numpy as np, core as C
from scipy.ndimage import maximum_filter1d
from exp2 import HARD
from ana1 import peaks


def cands(S, ev, dt):
    s, y, k_ = [], [], []
    for k in range(len(S)):
        hit = False
        for a, b in zip(*peaks(S[k], dt)):
            ok = k in ev and abs(b - ev[k][0]) < 2 and not hit; hit |= ok; s.append(a); y.append(ok); k_.append(k)
    return np.array(s), np.array(y, bool), np.array(k_)


def self_cut(s, n, q):
    """lowest threshold t with (mirror wins >= t, plus one) / (real wins >= t) <= q"""
    th = np.inf
    for t in np.sort(s)[::-1]:
        if t <= 0: break
        if ((n >= t).sum() + 1) / (s >= t).sum() <= q: th = t
    return th


def evt_cut(s, q):
    """no labels, no mirror: exponential tail fitted to the bulk of the candidate scores"""
    a, b = np.quantile(s, [.5, .9]); lam = np.log(5) / max(b - a, 1e-6); th = np.inf
    for t in np.sort(s)[::-1]:
        if len(s) * .5 * np.exp(-lam * (t - a)) / (s >= t).sum() <= q: th = t
    return th


def scores(z):
    f, r = z["fwd"], z["rev"]; w = 2 * round(0.5 / float(z["dt"])) + 1; m = lambda a: maximum_filter1d(a, w, axis=1)
    f2, r2 = m(f), m(r)
    rob = lambda a, ax: (a - np.median(a, ax, keepdims=True)) / (np.median(np.abs(a - np.median(a, ax, keepdims=True)), ax, keepdims=True) + 1)
    out = {"landmark": (z["lm"], None), "dense": (f, r), "znorm": (rob(f, 1), rob(r, 1)), "tnorm": (rob(f, 0), rob(r, 0)),
           "ztnorm": (rob(rob(f, 1), 0), rob(rob(r, 1), 0)), "arrow": (f - r2, r - f2)}
    for n in z.files:
        if n.startswith("alt_"): out["f-" + n[4:]] = (f - m(z[n]), z[n] - f2)
    return out


def rec_at(s, y, ne, q):
    o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o]); g = fp / (tp + fp) <= q
    return (tp[g].max() / ne, s[o][np.flatnonzero(g)[-1]]) if g.any() else (0, np.inf)


def fixed(q, suf):
    th = collections.defaultdict(list)
    for f in glob.glob(str(C.D / "exp2" / f"dev_clean{suf}_*.npz")):
        z = np.load(f); ev = {int(k): (a, b) for k, a, b in z["events"]}
        for n, (S, _) in scores(z).items():
            s, y, _k = cands(S, ev, float(z["dt"])); fs = np.sort(s[~y])[::-1]; th[n].append(fs[max(0, int(q * len(ev)))])   # just above the allowed number of false hits
    return {n: np.mean(v) for n, v in th.items()}


def main(split, suf="", q=0.1):
    q = float(q); T = fixed(q, suf); res = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in HARD:
        for f in sorted(glob.glob(str(C.D / "exp2" / f"{split}_{c}{suf}_*.npz"))):
            z = np.load(f); ev = {int(k): (a, b) for k, a, b in z["events"]}; dt = float(z["dt"]); ne = len(ev)
            for n, (S, N) in scores(z).items():
                s, y, _ = cands(S, ev, dt); res[n, "oracle"][c].append((rec_at(s, y, ne, q)[0], 0, 0))
                cuts = {"fixed": T[n], "evt": evt_cut(s, q)}
                if N is not None: cuts["mirror"] = self_cut(s, np.concatenate([peaks(v, dt)[0] for v in N]), q)
                for m, t in cuts.items():
                    g = s >= t; res[n, m][c].append((y[g].sum() / ne, (~y[g]).sum() / max(1, g.sum()), (~y[g]).sum() / float(z["hours"])))
    print(f"{split}{suf}  allowed false share q={q}   cells: recall / false share")
    print(" " * 18 + " ".join(f"{c:>10s}" for c in HARD) + "   |  mean R   SD R   mean F  worst F")
    for (n, m), d in res.items():
        A = {c: np.mean(v, 0) for c, v in d.items()}; R = np.array([a[0] for a in A.values()]); F = np.array([a[1] for a in A.values()])
        print(f"{n:9s}{m:8s} " + " ".join(f"{A[c][0]:.2f}/{A[c][1]:.2f} " if c in A else " " * 10 for c in HARD) + f"  |  {R.mean():.3f}   {R.std():.3f}  {F.mean():.3f}   {F.max():.2f}")
    return res


if __name__ == "__main__": main(*sys.argv[1:])
