"""Freeze one threshold per method on dev, then score test.  python report.py [score-split=test]"""
import sys, glob, json, collections
import numpy as np, core as C
from exp2 import HARD, EXTRA
from ana4 import tnorm
from ana1 import peaks

CC = ["spot", "time", "dense", "rate", "pitch", "order", "rowonly", "raw", "lagz"]
Q = 0.05


def truth(k, t, s, ev):
    """a hit is the best-scoring detection of the right spot within 2 s of the true start"""
    y = np.zeros(len(k), bool); seen = set()
    for i in np.argsort(-s):
        q = int(k[i])
        if q in ev and q not in seen and abs(t[i] - ev[q]) < 2: y[i] = True; seen.add(q)
    return y


def load(f):
    z = np.load(f); c = z["cand"]; ev = {int(k): a for k, a, _ in z["events"]}; k, t = c[:, 0], c[:, 1]
    alt = np.c_[k, c[:, 2], t]                                   # layout tnorm() expects: spot, score, time
    S = {n: c[:, CC.index(n)] for n in ("dense", "lagz", "raw", "rowonly", "order")}
    for n in (1, 4, 39): S[f"tnorm{n}"] = tnorm(z, alt, n)
    out = {n: (s, truth(k, t, s, ev)) for n, s in S.items()}
    lk, ls, lt = [], [], []
    for i, tr in enumerate(z["lm"]):
        a, b = peaks(tr, float(z["dt"])); lk += [i] * len(a); ls += a; lt += b
    ls = np.array(ls); out["landmark"] = (ls, truth(np.array(lk), np.array(lt), ls, ev))
    return out, len(ev), float(z["hours"])


def files(split, cond): return sorted(glob.glob(str(C.D / "final" / f"{split}_{cond}_*.npz")))


def main(split="test"):
    pool = collections.defaultdict(list)
    for sec in ("@6", "@3"):
        for c in HARD:
            for f in files("dev", c + sec):
                for n, v in load(f)[0].items(): pool[n].append(v)
    th = {}
    for n, v in pool.items():
        s = np.concatenate([a for a, _ in v]); y = np.concatenate([b for _, b in v]); o = np.argsort(-s); tp, fp = np.cumsum(y[o]), np.cumsum(~y[o])
        th[n] = float(s[o][np.flatnonzero(fp / (tp + fp) <= Q)[-1]])
    print("frozen thresholds", {n: round(t, 2) for n, t in th.items()})
    order = ["landmark", "dense", "lagz", "tnorm1", "tnorm4", "tnorm39", "raw", "rowonly", "order"]; js = {"thresholds": th}
    for sec in ("@6", "@3"):
        res = {n: {} for n in order}; nf = 0
        for c in HARD + EXTRA:
            fs = files(split, c + sec); nf += len(fs)
            for f in fs:
                d, ne, hr = load(f)
                for n in order:
                    s, y = d[n]; g = s >= th[n]; res[n].setdefault(c, []).append((y[g].sum() / ne, (~y[g]).sum(), y[g].sum(), hr, int(f[:-4].split("_")[-1])))
        print(f"\n=== {split}, {sec[1:]}-second spots, {nf} recordings ===  recall at the frozen threshold")
        used = [c for c in HARD if c in res["order"]]; ex = [c for c in EXTRA if c in res["order"]]
        print(f"{'':9s}" + " ".join(f"{c:>8s}" for c in used) + " |  mean    SD  worst | false share  false/h || " + " ".join(f"{c:>10s}" for c in ex) + "  (recall/false share)")
        for n in order:
            r = np.array([np.mean([a[0] for a in res[n][c]]) for c in used]); al = [a for c in used for a in res[n][c]]
            fs = sum(a[1] for a in al) / max(1, sum(a[1] + a[2] for a in al)); fh = sum(a[1] for a in al) / sum(a[3] for a in al)
            seeds = sorted({a[4] for a in al}); ps = [np.mean([a[0] for a in al if a[4] == s]) for s in seeds]
            e = " ".join(f"{np.mean([a[0] for a in res[n][c]]):5.2f}/{sum(a[1] for a in res[n][c]) / max(1, sum(a[1] + a[2] for a in res[n][c])):.2f}" for c in ex)
            print(f"{n:9s}" + " ".join(f"{v:8.2f}" for v in r) + f" | {r.mean():.3f} {r.std():.3f}  {r.min():.2f} |    {fs:.3f}     {fh:5.2f} || {e}   seeds {np.median(ps):.3f} [{np.quantile(ps, .25):.3f}-{np.quantile(ps, .75):.3f}]")
            js[n + sec] = dict(cond=dict(zip(used, map(float, r))), mean=float(r.mean()), sd=float(r.std()), false_share=fs, false_per_hour=fh, seeds=list(map(float, ps)))
    json.dump(js, open(C.D.parent / "research" / f"results_{split}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
