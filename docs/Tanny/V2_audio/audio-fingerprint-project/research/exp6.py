"""Two-way model of the block-by-moment table:  M[g,s] = a_g + b_s + theta*1[s = home(g)] + r_g*c_s*eps[g,s]
Which test of theta is best calibrated over songs?  Re-scores the candidates cached by final.py.
python exp6.py <split> <cond> <seed>"""
import sys, time
import core as C, numpy as np
import exp2                      # registers the hard conditions
from scipy.special import ndtri

import os; B, PAD, OUT = int(os.environ.get("BLK", 4)), int(os.environ.get("PAD", 8)), os.environ.get("OUT", "exp6")
NAMES_ROUND1 = ["order", "lrv", "lag", "row", "scale", "scale_lrv", "scale_lag", "clip", "rank", "half"]      # data/exp6_round1
NAMES = ["order", "lrv", "chern", "saddle", "chern_row", "saddle_row", "lrv_long", "edge"]


def table(K, x0, b=B, guard=4):
    G = K.shape[0] // b; nS = K.shape[1] - b + 1; g = np.arange(G); M = np.zeros((G, nS), "float32")
    for i in range(b): M += K[g * b + i, i:i + nS]
    home = x0 + g * b; ok = home < nS; M, home = M[ok], home[ok]
    return M.astype("float64"), home, np.abs(np.arange(nS)[None] - home[:, None]) >= max(b, guard)


def centre(M, w):
    d = M - ((M * w).sum(1) / w.sum(1))[:, None]
    return d - (d * w).sum(0) / np.maximum(w.sum(0), 1)


def lrv(d, w, b, K=8):
    """variance of a sum along a diagonal, correlation between consecutive blocks included (Bartlett weights)"""
    G = len(d); v0 = (d ** 2 * w).sum() / w.sum(); s = v0
    for k in range(1, min(K, G - 1) + 1):
        a, c = d[:-k, :-k * b], d[k:, k * b:]; u = w[:-k, :-k * b] & w[k:, k * b:]
        if u.sum() > 20: s += 2 * (1 - k / (K + 1)) * (1 - k / G) * (a * c * u).sum() / u.sum()
    return max(s, 0.3 * v0)


def lagz(d, home):
    G, nS = d.shape; g = np.arange(G); lag = np.arange(-home[0], nS - home[-1]); far = np.abs(lag) >= 8
    if far.sum() < 20: return 0.0
    t = np.array([d[g, home + l].sum() for l in lag]); return float((t[lag == 0][0] - t[far].mean()) / (t[far].std() + 1e-9))


def tilt(d, home, w, rows):
    """tail of the diagonal sum when every block is put at a random place of its row (observed place included, so p is never 0).
    returns (Chernoff z, Lugannani-Rice z).  rows=False: one common distribution for all blocks"""
    G = len(d); g = np.arange(G); u = w.copy(); u[g, home] = True; sd = np.sqrt((d ** 2 * w).sum() / w.sum()); e = d / sd; t = e[g, home].sum()
    if t <= 0: return 0.0, 0.0
    th = np.linspace(0, 6, 121)[:, None]; k0 = np.zeros(121); k2 = np.zeros(121)
    for x in ([e[i][u[i]] for i in g] if rows else [e[u]]):
        a = th * x[None]; m = a.max(1, keepdims=True); q = np.exp(a - m); s = q.sum(1); mu = (q * x).sum(1) / s
        f = 1 if rows else G; k0 += f * (m[:, 0] + np.log(s / len(x))); k2 += f * ((q * x * x).sum(1) / s - mu ** 2)
    I = th[:, 0] * t - k0; j = int(I.argmax()); r = np.sqrt(2 * max(I[j], 0)); v = th[j, 0] * np.sqrt(max(k2[j], 1e-9))
    return r, r + np.log(max(v, 1e-6) / r) / r if r > 1 and v > 0 else r


def tests(M, home, w, b=B):
    G = len(M); g = np.arange(G); n = w.sum(); d = centre(M, w); s2 = (d ** 2 * w).sum() / n; z = d[g, home].sum() / np.sqrt(G * s2); L = lrv(d, w, b); z1 = z * np.sqrt(s2 / L)
    if z1 < 4 or OUT != "exp6": return [z] + [z1] * 7
    f = np.sqrt(s2 / L); c, s = tilt(d, home, w, False); cr, sr = tilt(d, home, w, True); x = d[w] / np.sqrt(s2)
    sk, ku = (x ** 3).mean() / np.sqrt(G), ((x ** 4).mean() - 3) / G; edge = z - sk / 6 * (z * z - 1) - ku / 24 * (z ** 3 - 3 * z) + sk * sk / 36 * (4 * z ** 3 - 7 * z)
    return [z, z1, c * f, s * f, cr * f, sr * f, z * np.sqrt(s2 / lrv(d, w, b, 16)), edge * f]


def tests_round1(M, home, w, b=B):
    G = len(M); g = np.arange(G); n = w.sum(); d = centre(M, w); s2 = (d ** 2 * w).sum() / n; T = lambda e: e[g, home].sum() / np.sqrt(G)
    rs = np.sqrt((d ** 2 * w).sum(1) / w.sum(1)); row = T(d / rs[:, None])                       # every block has its own noise level
    e = d.copy(); nu = 6
    for _ in range(3):                                                                              # block level x moment level
        e = e / np.sqrt((e ** 2 * w).sum(1) / w.sum(1))[:, None]
        e = e / np.sqrt(((e ** 2 * w).sum(0) + nu) / (w.sum(0) + nu))
    e = centre(e, w); e /= np.sqrt((e ** 2 * w).sum() / n)
    clip = np.clip(e, -3, 3); r = np.array([((d[i][w[i]] < d[i, home[i]]).sum() + .5) / (w[i].sum() + 1) for i in g])
    h = G // 2; half = min(e[g[:h], home[:h]].sum() / np.sqrt(h), e[g[h:], home[h:]].sum() / np.sqrt(G - h)) if G > 3 else 0
    return [T(d) / np.sqrt(s2), T(d) / np.sqrt(lrv(d, w, b)), lagz(d, home), row, T(e), T(e) / np.sqrt(lrv(e, w, b)), lagz(e, home), T(clip) / np.sqrt((clip ** 2 * w).sum() / n), ndtri(r).sum() / np.sqrt(G), half]


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); z = np.load(C.D / "final" / f"{split}_{cond}_{seed}.npz"); cand = z["cand"]
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec)); S = C.white(C.spec(x)); T = S.shape[1]; Ls = [C.spec(s) for s in spots]
    out = np.zeros((len(cand), len(NAMES)), "float32"); P = int(PAD * C.FPS); cache = {}
    for i, r in enumerate(cand):
        k, rate, p, s0 = int(r[0]), round(float(r[3]), 3), int(r[4]), int(round(r[1] * C.FPS))
        if (k, rate) not in cache: cache[k, rate] = C.white(C.warp(Ls[k], rate))
        W = cache[k, rate]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
        out[i] = tests(*table(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a))
    d = C.D / OUT; d.mkdir(exist_ok=True); np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", v=out, cand=cand, events=np.array(ev))
    print(split, cond, seed, len(cand), f"{time.time() - t0:.0f}s  max|order-cached| {np.abs(out[:, 0] - cand[:, 5]).max():.4f}", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
