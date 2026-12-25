"""Post-hoc (not in the locked protocol): same false share for every method, seed by seed; and where the false hits come from."""
import collections, json
import numpy as np, core as C
from exp2 import HARD
from report import load, files, CC

M = ["dense", "tnorm39", "raw", "rowonly", "order"]
D = {(s, c, f[:-4].split("_")[-1]): load(f)[0] for s in ("@6", "@3") for c in HARD for f in files("test", c + s)}
seeds = sorted({k[2] for k in D})


def rec(n, keys, q):
    s = np.concatenate([D[k][n][0] for k in keys]); y = np.concatenate([D[k][n][1] for k in keys]); o = np.argsort(-s)
    tp, fp = np.cumsum(y[o]), np.cumsum(~y[o]); g = np.flatnonzero(fp / (tp + fp) <= q); t = s[o][g[-1]] if len(g) else np.inf
    return {k: (D[k][n][0][D[k][n][1]] >= t).sum() / 20 for k in keys}, t


out = {}
for q in (0.01, 0.05, 0.10):
    for sec in ("@6", "@3"):
        print(f"\nfalse share fixed at {q:.0%}, {sec[1:]} s spots (one threshold per seed over all 10 conditions)")
        per = {}
        for n in M:
            v = {s: rec(n, [k for k in D if k[0] == sec and k[2] == s], q)[0] for s in seeds}
            ps = np.array([np.mean(list(v[s].values())) for s in seeds]); cond = np.array([np.mean([v[s][sec, c, s] for s in seeds]) for c in HARD]); per[n] = ps
            print(f"  {n:8s} recall {ps.mean():.3f}  median [Q1-Q3] {np.median(ps):.3f} [{np.quantile(ps, .25):.3f}-{np.quantile(ps, .75):.3f}]  SD over conditions {cond.std():.3f}  worst {cond.min():.2f}")
            out[f"{n}{sec}q{q}"] = dict(mean=ps.mean(), med=np.median(ps), q1=np.quantile(ps, .25), q3=np.quantile(ps, .75), sd=cond.std(), worst=cond.min(), cond=list(cond))
        for n in ("tnorm39", "raw"): d = per["order"] - per[n]; print(f"  order - {n}: " + " ".join(f"{x:+.3f}" for x in d) + f"   wins {(d > 0).sum()}/{len(d)}")
json.dump(out, open(C.D.parent / "research" / "results_fair.json", "w"), indent=1, default=float)

print("\nfalse hits of 'order' above 7.0 on 'clean': which spots, how strong")
for sec in ("@6", "@3"):
    for f in files("test", "clean" + sec):
        s, y = load(f)[0]["order"]; c = np.load(f)["cand"]; g = (s >= 7) & ~y
        cnt = collections.Counter(c[g, 0].astype(int)); print(sec, f[-5], "false", g.sum(), "from spots", dict(cnt.most_common(4)), "strongest", np.round(np.sort(s[g])[::-1][:4], 1), "| weakest true", round(float(s[y].min()), 1))
