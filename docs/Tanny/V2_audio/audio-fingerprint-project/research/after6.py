"""After the holdout was read: where do the false hits come from, paired differences per song set, and separation in hindsight"""
import json, collections, glob
import numpy as np, core as C
from report import truth
from report5 import self_thr
from report6 import load, frozen

if __name__ == "__main__":
    for net in ("npc", "nce", "trip"):
        E = collections.defaultdict(list)
        for r in (0, 1, 2):
            for f in glob.glob(str(C.D / f"final6_{r}" / "hold_*.npz")):
                z = np.load(f); q = z[f"{net}_{r}_cand"]; v = q[:, 6]; ev = {int(k): a for k, a, _ in z["events"]}; y = truth(q[:, 0], q[:, 1], v, ev); t = self_thr(v); c, s = f[:-4].split("_")[-2:]
                for i in np.flatnonzero(~y & (v >= t)): E[c.split("@")[1], s, int(q[i, 0])].append((c.split("@")[0], r, round(float(q[i, 1]), 1), round(float(v[i]), 1), round(float(t), 1), round(float(q[i, 3]), 3), int(q[i, 4]), int(q[i, 0]) in ev, round(float(q[i, 1] - ev.get(int(q[i, 0]), np.nan)), 1)))
        print(f"\n{net}: {sum(map(len, E.values()))} false hits in 300 results, {len(E)} different (length, song set, clip)")
        for k, a in sorted(E.items(), key=lambda b: -len(b[1])): print("  ", k, len(a), "times; places", sorted({b[2] for b in a})[:6], "scores", min(b[3] for b in a), "-", max(b[3] for b in a), "speed/pitch", sorted({b[5:7] for b in a})[:3], "airs in file:", a[0][7], "seconds from its true airing", sorted({b[8] for b in a})[:4])
    R = json.load(open(C.D / "result6_hold_nets.json"))
    print("\nrecall per song set (rows: 5 sets)")
    for sec in "63":
        for g in ("npc|self", "trip|self", "nce|self", "white|self", "trip|tnorm@1%", "trip|sim@1%"): print(sec, f"{g:14s}", [round(v, 3) for v in R[f"{g}|{sec}"]["per_set"]], "| minus ours", [round(v - w, 3) for v, w in zip(R[f"{g}|{sec}"]["per_set"], R[f"npc|self|{sec}"]["per_set"])])
    D = load("hold"); print("\nin hindsight, one best threshold on the holdout itself at 1% false share (separation only, not usable in practice)")
    for sec in "63":
        for g, u in (("npc", "self"), ("trip", "self"), ("nce", "self"), ("trip", "tnorm"), ("trip", "sim"), ("nce", "tnorm")):
            o = []
            for r in (0, 1, 2): P = [d[f"{g}_{r}", u] for k, d in D.items() if k[0] == sec]; t = frozen(P, .01); o.append(sum((p[0][p[1]] >= t).sum() for p in P) / 20 / len(P))
            print(sec, g, "our statistic" if u == "self" else u, np.round(o, 3), round(float(np.mean(o)), 3))