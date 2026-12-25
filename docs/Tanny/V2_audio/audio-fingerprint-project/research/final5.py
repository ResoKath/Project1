"""One statistic for the search AND the decision, different front-ends: hand-made whitening vs the network trained with each loss.
Removing row and column means of the block table = removing the clip's own time average and the recording's local time average before correlating,
so the search below uses the numerator of the decision statistic, divided by its local spread.  (final3.py searched by plain similarity.)
python final5.py <split> <cond@sec> <seed>      env FRONTS=white,order_0,nce_0,trip_0"""
import os, sys, time
import core as C, numpy as np
import torch, net
import exp2, exp6, exp7
from scipy import fft as sfft
from ana1 import peaks
from scipy.ndimage import uniform_filter1d as uf

torch.set_num_threads(1); P = int(exp6.PAD * C.FPS); PLAIN = os.environ.get("PLAIN", "0") == "1"; FRONTS = os.environ.get("FRONTS", "white,order_0,nce_0,trip_0").split(",")


def front(name):
    if name == "white": return C.white
    m = net.load(C.D / "nets" / f"{name}.pt")
    def f(L, n=2048, o=32):                       # long recordings go through in overlapping pieces
        out = np.empty_like(L)
        with torch.no_grad():
            for s in range(0, L.shape[1], n):
                a, b = max(0, s - o), min(L.shape[1], s + n + o); y = m(torch.from_numpy(L[None, None, :, a:b].copy()))[0, 0].numpy(); e = min(L.shape[1], s + n); out[:, s:e] = y[:, s - a:e - a]
        return out
    return f


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec)); LS = C.spec(x); T = LS.shape[1]
    nfft = sfft.next_fast_len(T + 320, real=True); Ls = [C.spec(s) for s in spots]; out = {}; tm = []
    for name in FRONTS:
        t1 = time.time(); g = front(name); S = g(LS); Sf = sfft.rfft(S, nfft, axis=1); Cf = sfft.rfft(S - uf(S, 2 * P + 1, axis=1, mode="nearest"), nfft, axis=1); rows = []; tr = []
        for k, L in enumerate(Ls):
            Ws = [g(C.warp(L, r)) for r in C.RATES]; best = np.full(T, -99, "float32"); arg = np.zeros(T, "int32")
            plain = np.full(T, -99, "float32")
            for r, W in enumerate(Ws):
                plain = np.maximum(plain, (C.band_traces(Sf, W, nfft, T).sum(1) / np.sqrt(C.NB)).max(0)) if PLAIN else plain
                v = C.band_traces(Cf, W - W.mean(1, keepdims=True), nfft, T).sum(1); v = v / np.sqrt(uf(v * v, 2 * P + 1, axis=1, mode="nearest") + 1e-9); a = v.argmax(0); m = v[a, np.arange(T)]; u = m > best; best[u] = m[u]; arg[u] = (r * 16 + a)[u]
            tr.append(exp2.pk(plain if PLAIN else best))
            for sc, tt in zip(*peaks(best, 1 / C.FPS)):
                s0 = int(round(tt * C.FPS)); r, p = divmod(int(arg[s0]), 16); p = int(C.SHIFTS[p]); W = Ws[r]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
                if T - s0 < W.shape[1] // 2: continue
                M, home, w = exp6.table(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a); d = exp6.centre(M, w); G = len(M); z = d[np.arange(G), home].sum() / np.sqrt(G * exp6.lrv(d, w, exp6.B)); nu = exp7.dof(d, w); rows.append([k, tt, sc, C.RATES[r], p, z, exp7.wallace(z, nu), nu])
        out[name + "_cand"] = np.array(rows, "float32"); out[name + "_fwd"] = np.array(tr); tm.append(time.time() - t1)
    d = C.D / os.environ.get("OUT", "final5"); d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", events=np.array(ev), hours=T / C.FPS / 3600, dt=exp2.DEC / C.FPS, tm=np.array(tm), fronts=np.array(FRONTS), **out)
    print(split, cond, seed, " ".join(f"{n} {t:.0f}s" for n, t in zip(FRONTS, tm)), f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
