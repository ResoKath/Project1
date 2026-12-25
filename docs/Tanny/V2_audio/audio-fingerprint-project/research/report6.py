"""python report6.py <dev|hold> [json]          every system on the same recordings
ours    : network trained with npc (3 training repeats), decision statistic, threshold from the recording's own chance level (report5.self_thr); nothing tuned
order   : same decision with a network trained by triplet / InfoNCE, or no training (white)
formula : same statistic, threshold from the normal law alone
sim     : what neural fingerprints do: similarity + one threshold; tnorm: the same normalised by the 39 other clips.  Threshold frozen on dev at 5% (or 1%) false share
audfprint: the real program at its best density, threshold on the hash count frozen on dev in the same way"""
import sys, os, glob, json, re, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, core as C
from exp2 import HARD
from ana1 import peaks
from ana4 import tnorm
from report import truth
from report5 import self_thr
from calib import thr
FA = "audfp200"


def nets(f):
    """scores of every network and rule in one result file, kept on disk so the next report is quick"""
    c = C.D / "rep6" / f"{Path(f).parent.name}_{Path(f).stem}.pkl"
    if c.exists() and c.stat().st_mtime > os.path.getmtime(f): return pickle.load(open(c, "rb"))
    z = np.load(f); ev = {int(k): a for k, a, _ in z["events"]}; o = {}; dt = float(z["dt"])
    for n in map(str, z["fronts"]):
        q = z[n + "_cand"]; F = z[n + "_fwd"]; v = q[:, 6]; y = truth(q[:, 0], q[:, 1], v, ev); o[n, "self"] = (v, y, self_thr(v)); o[n, "formula"] = (v, y, thr(.1))
        k, a, b = [], [], []
        for i, t in enumerate(F): p, u = peaks(t, dt); k += [i] * len(p); a += p; b += u
        k, a, b = map(np.array, (k, a, b)); o[n, "sim"] = (a, truth(k, b, a, ev), None); w = tnorm({"fwd": F, "dt": dt}, np.c_[k, a, b], 39); o[n, "tnorm"] = (w, truth(k, b, w, ev), None)
    c.parent.mkdir(exist_ok=True); w = f"{c}.{os.getpid()}"; pickle.dump(o, open(w, "wb")); os.replace(w, c); return o


def load(split):
    D = {}; fs = sorted(f for d in ("final6_0", "final6_1", "final6_2") for f in glob.glob(str(C.D / d / f"{split}_*.npz")))
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(nets, fs, chunksize=4))
    for f, o in zip(fs, R):
        c, s = f[:-4].split("_")[-2:]; c, sec = c.split("@"); d = D.setdefault((sec, c, s), {}); d.update(o); g = C.D / FA / f"{split}_{c}@{sec}_{s}.npz"
        if g.exists() and ("audfprint", "count") not in d:
            z = np.load(g); ev = {int(k): a for k, a, _ in z["events"]}
            for n, u in (("audfprint", "shipped"), ("audfprint+", "search")): q = z[u]; d[n, "count"] = (q[:, 2], truth(q[:, 0], q[:, 1], q[:, 2], ev), None)
    return D


def frozen(P, q):
    """lowest score value whose acceptance keeps the false share <= q (ties accepted together)"""
    s = np.concatenate([p[0] for p in P]); y = np.concatenate([p[1] for p in P]); best = np.inf
    for t in np.unique(s[y]):
        tp, fp = (s[y] >= t).sum(), (s[~y] >= t).sum()
        if fp <= q * (tp + fp): best = t; break
    return float(best)


def main(split, js=None):
    dev = load("dev"); D = dev if split == "dev" else load(split); names = list(dict.fromkeys(m for d in D.values() for m in d)); rows = {}
    for m in names:
        for q in ((None,) if m[1] in ("self", "formula") else (.05, .01)):
            r = rows[m[0], m[1] + ("" if q is None else f"@{q:.0%}")] = {}
            for sec in ("6", "3"):
                t = None if q is None else frozen([d[m] for k, d in dev.items() if k[0] == sec and m in d], q)
                for k, d in D.items():
                    if k[0] == sec and m in d: s, y, u = d[m]; h = u if q is None else t; r[k] = ((s[y] >= h).sum() / 20, int((s[~y] >= h).sum()))
    out = {}; group = lambda n: re.sub(r"_\d$", "", n)
    for sec in ("6", "3"):
        ks = sorted(k for k in D if k[0] == sec)
        if not ks: continue
        cs = [c for c in HARD if any(k[1] == c for k in ks)]; ss = sorted({k[2] for k in ks}); print(f"\n=== {split} {sec} s, {len(ks)} recordings, {len(ss)} song sets ===\n{'':19s}" + " ".join(f"{c[:8]:>8s}" for c in cs) + " |  mean    SD worst | false/rec share | median [Q1-Q3] of song sets | training repeats")
        for g in dict.fromkeys((group(n), u) for n, u in rows):
            M = [m for m in rows if (group(m[0]), m[1]) == g]; R = {k: np.mean([rows[m][k][0] for m in M if k in rows[m]]) for k in ks}; f = np.mean([rows[m][k][1] for m in M for k in ks if k in rows[m]]); co = np.array([np.mean([R[k] for k in ks if k[1] == c]) for c in cs]); ps = np.array([np.mean([R[k] for k in ks if k[2] == s]) for s in ss]); rep = [np.mean([rows[m][k][0] for k in ks if k in rows[m]]) for m in M]
            print(f"{g[0]:10s}{g[1]:9s}" + " ".join(f"{v:8.2f}" for v in co) + f" | {co.mean():.3f} {co.std():.3f} {co.min():.2f} | {f:6.2f} {f / max(1e-9, f + 20 * np.mean(list(R.values()))):5.1%} | {np.median(ps):.3f} [{np.quantile(ps, .25):.3f}-{np.quantile(ps, .75):.3f}] | " + " ".join(f"{v:.3f}" for v in rep))
            out["|".join((*g, sec))] = dict(cond=dict(zip(cs, map(float, co))), mean=float(co.mean()), sd=float(co.std()), worst=float(co.min()), false_per_recording=float(f), per_set=list(map(float, ps)), repeats=list(map(float, rep)))
    print("\npromised false hits per recording -> measured | recall, rule self")
    for sec in ("6", "3"):
        for g in dict.fromkeys(group(n) for n, u in names if u == "self"):
            V = [d[m][:2] for k, d in D.items() if k[0] == sec for m in d if m[1] == "self" and group(m[0]) == g]
            if not V: continue
            row = {a: (float(np.mean([(v[~y] >= self_thr(v, a)).sum() for v, y in V])), float(np.mean([(v[y] >= self_thr(v, a)).sum() / 20 for v, y in V]))) for a in (.1, .3, 1, 3, 10)}
            out[f"promise|{g}|{sec}"] = row; print(f"{sec} s {g:6s}", "  ".join(f"{a}: {b:.2f} | {c:.3f}" for a, (b, c) in row.items()))
    if js: json.dump(out, open(js, "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])