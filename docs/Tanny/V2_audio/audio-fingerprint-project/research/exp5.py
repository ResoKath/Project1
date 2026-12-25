"""Order evidence with context: blocks may be misplaced anywhere in the candidate stretch +- PAD seconds.
Re-scores the candidates cached by exp4 (seconds, not minutes).  python exp5.py <split> <cond> <seed>"""
import sys, time
import core as C, numpy as np
import exp2                      # registers the hard conditions

VAR = [(b, pad) for b in (2, 3, 4, 6, 8) for pad in (0, 3, 8)]


def order_ctx(K, b, x0, guard=4):
    """K [Tq, Tw]; frame i of the spot belongs at column x0+i.  returns z"""
    G = K.shape[0] // b; nS = K.shape[1] - b + 1
    M = np.zeros((G, nS), "float32")
    for i in range(b): M += K[np.arange(G) * b + i, i:i + nS]
    home = x0 + np.arange(G) * b; ok = home < nS; M, home = M[ok], home[ok]; G = len(M); g = np.arange(G)
    near = np.abs(np.arange(nS)[None] - home[:, None]) < max(b, guard)            # the right place and its blur
    w = ~near; n = w.sum()
    row = (M * w).sum(1) / w.sum(1); d = M - row[:, None]                          # this block fits everywhere?
    col = (d * w).sum(0) / np.maximum(w.sum(0), 1); d = d - col                    # this moment fits every block?
    sd = np.sqrt((d ** 2 * w).sum() / n)
    return float(d[g, home].sum() / (np.sqrt(G) * sd + 1e-9))


def main(split, cond, seed, minutes=30, src="exp4", dst="exp5"):
    t0 = time.time(); c, _, sec = cond.partition("@"); z = np.load(C.D / src / f"{split}_{cond}_{seed}.npz"); cand = z["cand"]
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec or 15)); S = C.white(C.spec(x)); T = S.shape[1]; Ls = [C.spec(s) for s in spots]
    t1 = time.time(); out = np.zeros((len(cand), len(VAR)), "float32"); P = int(8 * C.FPS); cache = {}
    for i, r in enumerate(cand):
        k, rate, p, s0 = int(r[0]), round(float(r[3]), 3), int(r[4]), int(round(r[2] * C.FPS))
        if (k, rate) not in cache: cache[k, rate] = C.white(C.warp(Ls[k], rate))
        W = cache[k, rate]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
        K = W[lo - p:hi - p].T @ S[lo:hi, a:e]
        for j, (b, pad) in enumerate(VAR):
            q = int(pad * C.FPS); u, v = max(a, s0 - q), min(e, s0 + W.shape[1] + q); out[i, j] = order_ctx(K[:, u - a:v - a], b, s0 - u)
    d = C.D / dst; d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", ctx=out, **{n: z[n] for n in ("cand", "fwd", "events", "hours", "dt")})
    print(split, cond, seed, f"{time.time() - t0:.0f}s (scoring {time.time() - t1:.0f}s)", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
