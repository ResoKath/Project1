"""python ana4.py <split> <suffix> [folder]   order evidence vs dense vs t-norm (with different cohort sizes)"""
import sys, glob, collections
import numpy as np, core as C
from exp2 import HARD
from ana3 import rec_at

COL = ["spot", "dense", "time", "rate", "pitch"] + [f"{n}{b}" for b in (4, 8, 16) for n in ("perm", "off", "diag")]


def label(z):
    c = z["cand"]; ev = {int(k): a for k, a, _ in z["events"]}; y = np.zeros(len(c), bool); seen = set()
    for i in np.argsort(-c[:, 1]):
        k = int(c[i, 0])
        if k in ev and k not in seen and abs(c[i, 2] - ev[k]) < 2: y[i] = True; seen.add(k)
    return c, y, len(ev)


def tnorm(z, c, n, seed=0):
    """score relative to n other spots at the same moment"""
    f = z["fwd"]; j = np.minimum((c[:, 2] / float(z["dt"])).astype(int), f.shape[1] - 1); rng = np.random.default_rng(seed); out = np.empty(len(c))
    lo = np.maximum(j - 2, 0)
    coh = {k: rng.permutation(np.delete(np.arange(len(f)), k))[:n] for k in range(len(f))}
    for i in range(len(c)):
        v = f[coh[int(c[i, 0])], lo[i]:j[i] + 3].max(1)
        out[i] = c[i, 1] - v[0] if n == 1 else (c[i, 1] - np.median(v)) / (np.median(np.abs(v - np.median(v))) + 1)
    return out


def variants(z, c):
    d = {n: c[:, i] for i, n in enumerate(COL)}
    v = {"dense": d["dense"]}
    for n in (1, 4, 39): v[f"tnorm{n}"] = tnorm(z, c, n)
    if "ctx" in z.files:
        from exp5 import VAR
        for j, (b, p) in enumerate(VAR): v[f"b{b}p{p}"] = z["ctx"][:, j]
    v["off4"] = d["off4"]
    return v


def main(split, suf="", folder="exp4"):
    R = collections.defaultdict(dict); X = collections.defaultdict(dict); used = []
    for c in HARD:
        fs = sorted(glob.glob(str(C.D / folder / f"{split}_{c}{suf}_*.npz")))
        if not fs: continue
        used.append(c); acc = collections.defaultdict(list); mx = collections.defaultdict(list)
        for f in fs:
            z = np.load(f); cc, y, ne = label(z)
            for n, s in variants(z, cc).items(): acc[n].append(rec_at(s, y, ne, 0.05)[0]); mx[n].append((np.sort(s[~y])[-1], np.quantile(s[~y], .99), np.quantile(s[y], .1) if y.any() else 0))
        for n in acc: R[n][c] = np.mean(acc[n]); X[n][c] = np.mean(mx[n], 0)
    print(f"{split}{suf}: recall with at most 5% false (best possible threshold)\n{'':9s}" + " ".join(f"{c:>9s}" for c in used) + "    mean    SD | worst false per condition: min..max; weakest-10% true")
    for n in R:
        r = np.array([R[n][c] for c in used]); w = np.array([X[n][c] for c in used])
        print(f"{n:9s}" + " ".join(f"{v:9.2f}" for v in r) + f"   {r.mean():.3f} {r.std():.3f} | {w[:, 0].min():.1f}..{w[:, 0].max():.1f};  {w[:, 2].min():.1f}")


if __name__ == "__main__": main(*sys.argv[1:])
