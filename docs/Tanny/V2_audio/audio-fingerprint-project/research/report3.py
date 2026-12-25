"""front-end (hand-made / network with each loss)  x  decision rule.   python report3.py <split> [json]
sim   : plain similarity, threshold frozen on dev at 5% false share
tnorm : normalised by the 39 other clips, threshold frozen on dev at 5% false share
order : our test statistic, threshold from the formula (0.1 expected false hits per recording), nothing tuned"""
import os, sys, glob, json, collections
import numpy as np, core as C
from exp2 import HARD
from ana4 import tnorm
from report import truth
from calib import thr

RULES = ["sim", "tnorm", "order"]


def load(f):
    z = np.load(f); ev = {int(k): a for k, a, _ in z["events"]}; o = {}
    for n in z["fronts"]:
        c = z[n + "_cand"]; k, t = c[:, 0], c[:, 1]; w = {"fwd": z[n + "_fwd"], "dt": z["dt"]}
        for r, s in zip(RULES, (c[:, 2], tnorm(w, np.c_[k, c[:, 2], t], 39), c[:, 6])): o[n, r] = (s, truth(k, t, s, ev))
    return o


def pool(split):
    """env FOLDERS=final3,final3_np : front-ends scored in separate runs are put side by side, only for recordings present in every folder"""
    P = [{(s, c, f[:-4].split("_")[-1]): load(f) for s in ("@6", "@3") for c in HARD for f in sorted(glob.glob(str(C.D / d / f"{split}_{c}{s}_*.npz")))} for d in os.environ.get("FOLDERS", "final3").split(",")]
    return {k: {m: v for p in P for m, v in p[k].items()} for k in P[0] if all(k in p for p in P)}


def frozen(D, m, q=.05):
    s = np.concatenate([D[k][m][0] for k in D]); y = np.concatenate([D[k][m][1] for k in D]); o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o]); g = np.flatnonzero(fp / (tp + fp) <= q)
    return float(s[o][g[-1]]) if len(g) else float(s.max()) + 1          # no threshold reaches this false share: nothing is accepted


def main(split, js=None):
    dev = pool("dev"); D = dev if split == "dev" else pool(split); ms = list(next(iter(D.values()))); out = {}
    T = {m: thr(.1) if m[1] == "order" else frozen(dev, m) for m in ms}
    for sec in ("@6", "@3"):
        ks = [k for k in D if k[0] == sec]; cs = [c for c in HARD if any(k[1] == c for k in ks)]; sd = sorted({k[2] for k in ks})
        if not ks: continue
        print(f"\n=== {split} {sec[1:]} s, {len(ks)} recordings, song sets {sd} ===\n{'':16s}" + " ".join(f"{c:>8s}" for c in cs) + " |  mean    SD  worst | false share, false/recording | median [Q1-Q3] over song sets | recall at 1% false share")
        for m in ms:
            R = {k: (D[k][m][0][D[k][m][1]] >= T[m]).sum() / 20 for k in ks}; fp = {k: int((D[k][m][0][~D[k][m][1]] >= T[m]).sum()) for k in ks}
            co = np.array([np.mean([R[k] for k in ks if k[1] == c]) for c in cs]); ps = np.array([np.mean([R[k] for k in ks if k[2] == s]) for s in sd]); F = sum(fp.values()); share = F / max(1, F + 20 * sum(R.values()))
            eq = np.mean([(D[k][m][0][D[k][m][1]] >= t).sum() / 20 for s in sd for t in [frozen({k: D[k] for k in ks if k[2] == s}, m, .01)] for k in ks if k[2] == s])
            print(f"{m[0]:9s}{m[1]:7s}" + " ".join(f"{v:8.2f}" for v in co) + f" | {co.mean():.3f} {co.std():.3f}  {co.min():.2f} | {share:6.1%} {F / len(ks):6.2f} | {np.median(ps):.3f} [{np.quantile(ps, .25):.3f}-{np.quantile(ps, .75):.3f}] | {eq:.3f}")
            out["|".join((*m, sec))] = dict(threshold=T[m], cond=dict(zip(cs, map(float, co))), mean=float(co.mean()), sd=float(co.std()), worst=float(co.min()), false_share=share, false_per_recording=F / len(ks), per_set=list(map(float, ps)), recall_at_1pct=float(eq))
    if js: json.dump(out, open(js, "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
