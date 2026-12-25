"""The real audfprint (Dan Ellis, Columbia; MIT licence; Shazam-type landmarks) on our recordings.
shipped : as the program is used: clips in its hash table, the recording as the query, 4 time shifts of the query as its README advises
search  : every clip also stored at our 17 speeds and 9 pitch shifts, so it gets the same help as the other methods
python audfp.py <split> <cond@sec> <seed>     env DENS=hash density (default of the program: 20)"""
import sys, os, time, types
import core as C, numpy as np
import exp2
from scipy.signal import resample_poly
sys.modules.setdefault("psutil", types.ModuleType("psutil"))                      # only used for its memory printout
sys.path.insert(0, r"C:\Users\qt\AppData\Local\Temp\claude\s\700241916666\scratchpad\audfprint")
import audfprint_analyze as A, audfprint_match as AM, hash_table as H
DENS = float(os.environ.get("DENS", 20)); FT = 256 / 11025


def hashes(x, shifts=1):
    a = A.Analyzer(DENS); d = resample_poly(x, 441, 640).astype("float32"); h = []
    for s in range(shifts): h.append(a.landmarks2hashes(a.peaks2landmarks(a.find_peaks(d[int(s * a.n_hop / shifts):], 11025))) if hasattr(a, "landmarks2hashes") else A.landmarks2hashes(a.peaks2landmarks(a.find_peaks(d[int(s * a.n_hop / shifts):], 11025))))
    h = np.concatenate(h); return np.unique(h, axis=0)


def match(refs, Q):
    ht = H.HashTable(hashbits=20, depth=100, maxtime=16384)
    for n, h in refs: ht.store(n, [(int(t), int(v)) for t, v in h])
    m = AM.Matcher(); m.search_depth = len(refs); m.max_returns = 10 ** 6; r = m.match_hashes(ht, Q); out = []
    for i, c, dt, *_ in r: out.append((int(ht.names[i].split("|")[0]), -dt * FT, c))       # clip, second in the recording, aligned hashes
    keep = []                                                                    # like every other method: best first, alignments of one clip at least 15 s apart
    for k, t, c in sorted(out, key=lambda q: -q[2]):
        if all(k != a or abs(t - b) >= 15 for a, b, _ in keep): keep.append((k, t, c))
    return np.array(keep, "float32").reshape(-1, 3)


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec)); Q = hashes(x, 4); t1 = time.time()
    a = match([(f"{k}|", hashes(s)) for k, s in enumerate(spots)], Q); t2 = time.time(); refs = []
    b = a
    if os.environ.get("SEARCH", "1") == "1":
        q = C.D / "audfp_refs" / f"{split}_{sec}_{seed}_{int(DENS)}.npz"; q.parent.mkdir(exist_ok=True)      # same clips in every condition
        if not q.exists():
            for k, s in enumerate(spots):
                for p in C.SHIFTS:
                    y = C.pitch(s, p / 2) if p else s
                    for r in C.RATES: refs.append((f"{k}|{p}|{r}", hashes(C.stretch(y, r) if r != 1 else y)))
            w = f"{q}.{os.getpid()}.npz"; np.savez(w, n=np.array([n for n, _ in refs]), i=np.cumsum([0] + [len(h) for _, h in refs]), h=np.concatenate([h for _, h in refs])); os.replace(w, q)
        z = np.load(q); i = z["i"]; h = z["h"]; b = match([(str(n), h[i[j]:i[j + 1]]) for j, n in enumerate(z["n"])], Q)
    d = C.D / (f"audfp{int(DENS)}" + ("" if os.environ.get("SEARCH", "1") == "1" else "s")); d.mkdir(exist_ok=True); np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", shipped=a, search=b, events=np.array(ev))
    print(split, cond, seed, f"query hashes {len(Q)} ({t1 - t0:.0f}s) shipped {t2 - t1:.0f}s search {time.time() - t2:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))