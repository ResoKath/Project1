"""Which null predicts the real false alarms? python ana1.py <split> [folder]"""
import sys, glob, collections
import numpy as np, core as C


def peaks(tr, dt, sec=15):
    """greedy peaks of one trace, at least `sec` apart -> scores, times"""
    w = int(sec / dt); tr = tr.copy(); s, t = [], []
    for _ in range(len(tr) // w):
        i = int(tr.argmax()); s.append(tr[i]); t.append(i * dt); tr[max(0, i - w):i + w + 1] = -99
        if tr.max() < -50: break
    return s, t


def load(f, stat):
    z = np.load(f); X = z[stat]; dt = float(z["dt"]); ev = {int(k): (a, b) for k, a, b in z["events"]}; names = list(z["names"])
    S, Y, K = [], [], []; N = {n: [] for n in names[1:]}; NK = {n: [] for n in names[1:]}
    for k in range(len(X)):
        s, t = peaks(X[k, 0], dt); hit = False
        for a, b in zip(s, t):
            y = k in ev and abs(b - ev[k][0]) < 2 and not hit; hit |= y
            S.append(a); Y.append(y); K.append(k)
        for j, n in enumerate(names[1:], 1): q = peaks(X[k, j], dt)[0]; N[n] += q; NK[n] += [k] * len(q)
    return np.array(S), np.array(Y), np.array(K), {n: np.array(v) for n, v in N.items()}, {n: np.array(v) for n, v in NK.items()}, len(ev), float(z["T"]) / C.FPS / 3600


def cut(s, null, J, q=0.05):
    """lowest threshold whose estimated false share is <= q"""
    best = np.inf
    for t in np.sort(s)[::-1]:
        if ((null >= t).sum() / J + 1 / J) / max(1, (s >= t).sum()) <= q: best = t
    return best


def main(split, folder="exp1"):
    conds = list(C.CONDS)
    for stat in ("sum", "root"):
        print(f"\n== {stat} ==  oracle recall@FDP5 | per null: ratio predicted/actual false peaks at the level where 10 real false peaks remain")
        for c in conds:
            R = collections.defaultdict(list)
            for f in sorted(glob.glob(str(C.D / folder / f"{split}_{c}_*.npz"))):
                s, y, k, N, NK, ne, hr = load(f, stat)
                o = np.argsort(-s); tp = np.cumsum(y[o]); fp = np.cumsum(~y[o]); ok = fp / (tp + fp) <= 0.05
                R["rec"].append(tp[ok].max() / ne if ok.any() else 0)
                fs = np.sort(s[~y])[::-1]; t = fs[9]; R["maxfalse"].append(fs[0]); R["medtrue"].append(np.median(s[y]) if y.any() else 0)
                sl = np.concatenate([v for n, v in N.items() if n.startswith("slip")]); J = sum(n.startswith("slip") for n in N)
                for n, v, j in (("rev", N["rev"], 1), ("flip", N["flip"], 1), ("slip", sl, J)):
                    R[n].append((v >= t).sum() / j / 10); th = cut(s, v, j)
                    R[n + "_R"].append(y[s >= th].sum() / ne); R[n + "_F"].append((~y[s >= th]).sum() / max(1, (s >= th).sum()))
            if R: m = {a: np.mean(b) for a, b in R.items()}; print(f"{c:9s} rec {m['rec']:.2f} true {m['medtrue']:5.1f} maxfalse {m['maxfalse']:4.1f} | " + "  ".join(f"{n}: x{m[n]:.2f} R{m[n + '_R']:.2f} F{m[n + '_F']:.2f}" for n in ("rev", "flip", "slip")))


if __name__ == "__main__": main(*sys.argv[1:])
