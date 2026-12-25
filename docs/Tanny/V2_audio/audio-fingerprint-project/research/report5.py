"""python report5.py <split> <folder>[,<folder>...] [json]
formula : z* >= t(0.1), the normal law with the search size N
self    : the recording is its own null.  Its r-th largest score z(r) is compared with the normal quantile q(r) = Phi^-1(1 - r/N); a straight line
          z = a + b q through ranks 41..400 (above rank 40 there may be true airings: at most one per clip) is carried on to q(0.1/N).  No labels, nothing tuned on dev.
best1%  : the best threshold in hindsight with at most 1% false (how well true and false are separated, not a usable rule)"""
import sys, glob, json
import numpy as np, core as C
from scipy.stats import norm
from exp2 import HARD
from report import truth
from calib import thr, N

R = np.arange(41, 401); Q = norm.isf(R / N)


def self_thr(s, a=.1):
    z = np.sort(s)[::-1]
    if len(z) < 400: return thr(a)
    b, c = np.polyfit(Q, z[R - 1], 1); return max(thr(a), c + max(b, 1) * norm.isf(a / N))


def pool(split, folders):
    D = {}
    for d in folders.split(","):
        for f in sorted(glob.glob(str(C.D / d / f"{split}_*.npz"))):
            c, s = f[:-4].split("_")[-2:]; z = np.load(f); ev = {int(k): a for k, a, _ in z["events"]}
            if c.split("@")[0] not in HARD: continue
            for n in z["fronts"]:
                q = z[n + "_cand"]; v = q[:, 6]; D.setdefault((c.split("@")[1], c.split("@")[0], s), {})[str(n)] = (v, truth(q[:, 0], q[:, 1], v, ev), self_thr(v))
    return D


def best(P, q=.01):
    s = np.concatenate([p[0] for p in P]); y = np.concatenate([p[1] for p in P]); o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o]); g = np.flatnonzero(fp <= q * (tp + fp)); return tp[g[-1]] / (20 * len(P)) if len(g) else 0


def main(split, folders, js=None):
    D = pool(split, folders); out = {}; fr = sorted({n for d in D.values() for n in d}, key=lambda n: (n != "white", n))
    for sec in ("6", "3"):
        ks = [k for k in D if k[0] == sec]; cs = [c for c in HARD if any(k[1] == c for k in ks)]; ss = sorted({k[2] for k in ks})
        if not ks: continue
        print(f"\n{split} {sec} s, {len(ks)} recordings: rule | recall (SD, worst condition) | false per recording, false share | median recall of song sets [Q1-Q3]")
        for n in fr:
            K = [k for k in ks if n in D[k]]
            if not K: continue
            for rule in ("formula", "self"):
                t = {k: thr(.1) if rule == "formula" else D[k][n][2] for k in K}; r = {k: (D[k][n][0][D[k][n][1]] >= t[k]).sum() / 20 for k in K}; f = {k: int((D[k][n][0][~D[k][n][1]] >= t[k]).sum()) for k in K}
                co = [np.mean([r[k] for k in K if k[1] == c]) for c in cs if any(k[1] == c for k in K)]; ps = [np.mean([r[k] for k in K if k[2] == s]) for s in ss if any(k[2] == s for k in K)]; F = sum(f.values()); sh = F / max(1, F + 20 * sum(r.values()))
                print(f"{n:9s} {rule:8s} {np.mean(co):.3f} (SD {np.std(co):.3f}, {min(co):.2f}) | {F / len(K):6.2f} {sh:6.1%} | {np.median(ps):.3f} [{np.quantile(ps, .25):.3f}-{np.quantile(ps, .75):.3f}]" + (f" | thresholds {min(t.values()):.2f}-{max(t.values()):.2f}, best1% {best([D[k][n] for k in K]):.3f} (n={len(K)})" if rule == "self" else ""))
                out[f"{n}|{rule}|{sec}"] = dict(mean=float(np.mean(co)), sd=float(np.std(co)), worst=float(min(co)), cond=dict(zip(cs, map(float, co))), false_per_recording=F / len(K), false_share=float(sh), per_set=list(map(float, ps)))
    if js: json.dump(out, open(js, "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])