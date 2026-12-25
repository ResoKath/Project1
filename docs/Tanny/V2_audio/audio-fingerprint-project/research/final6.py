"""Same search and same decision as final5.py, faster: all speeds and pitches of a clip are correlated at once in short overlapping blocks.
python final6.py <split> <cond@sec> <seed>      env FRONTS=white,npc_0,trip_0   OUT=folder   PLAIN=1 also stores the plain-similarity trace"""
import os, sys, time
import core as C, numpy as np
import torch
import exp2, exp6, exp7
from ana1 import peaks
from final5 import front, FRONTS, P, PLAIN
from scipy.ndimage import uniform_filter1d as uf
n, step = 1024, 900


def blocks(S, T):
    m = -(-T // step); X = np.zeros((C.F, m * step + n), "float32"); X[:, :T] = S
    return torch.fft.rfft(torch.from_numpy(np.stack([X[:, i * step:i * step + n] for i in range(m)], 1)), dim=2).permute(2, 1, 0).contiguous()      # freq, block, band


def traces(B, Ws, T):
    """correlation of the recording with every template: [speeds, pitches, T]"""
    H = np.zeros((len(Ws), len(C.SHIFTS), C.F, n), "float32")
    for r, W in enumerate(Ws):
        for a, p in enumerate(C.SHIFTS): lo, hi = max(p, 0), min(C.F, C.F + p); H[r, a, lo:hi, :W.shape[1]] = W[lo - p:hi - p]
    H = torch.fft.rfft(torch.from_numpy(H.reshape(-1, C.F, n)), dim=2).conj().resolve_conj().permute(2, 1, 0)                                        # freq, band, template
    y = torch.fft.irfft(torch.bmm(B, H.contiguous()).permute(2, 1, 0), n, dim=2)[:, :, :step]
    return y.reshape(len(Ws), len(C.SHIFTS), -1)[:, :, :T].numpy()


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@"); x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec)); LS = C.spec(x); T = LS.shape[1]; Ls = [C.spec(s) for s in spots]; out = {}; tm = []
    for name in FRONTS:
        t1 = time.time(); g = front(name); S = g(LS); B = blocks(S - uf(S, 2 * P + 1, axis=1, mode="nearest"), T); B0 = blocks(S, T) if PLAIN else None; rows = []; tr = []
        for k, L in enumerate(Ls):
            Ws = [g(C.warp(L, r)) for r in C.RATES]; V = traces(B, [W - W.mean(1, keepdims=True) for W in Ws], T); V = V / np.sqrt(uf(V * V, 2 * P + 1, axis=2, mode="nearest") + 1e-9); V = V.reshape(-1, T); arg = V.argmax(0); best = V[arg, np.arange(T)]
            tr.append(exp2.pk((traces(B0, Ws, T) / np.sqrt([W.size for W in Ws])[:, None, None]).reshape(-1, T).max(0).astype("float32") if PLAIN else best))
            for sc, tt in zip(*peaks(best, 1 / C.FPS)):
                s0 = int(round(tt * C.FPS)); r, p = divmod(int(arg[s0]), len(C.SHIFTS)); p = int(C.SHIFTS[p]); W = Ws[r]; lo, hi = max(p, 0), min(C.F, C.F + p); a, e = max(0, s0 - P), min(T, s0 + W.shape[1] + P)
                if T - s0 < W.shape[1] // 2: continue
                M, home, w = exp6.table(W[lo - p:hi - p].T @ S[lo:hi, a:e], s0 - a); d = exp6.centre(M, w); G = len(M); z = d[np.arange(G), home].sum() / np.sqrt(G * exp6.lrv(d, w, exp6.B)); nu = exp7.dof(d, w); rows.append([k, tt, sc, C.RATES[r], p, z, exp7.wallace(z, nu), nu])
        out[name + "_cand"] = np.array(rows, "float32"); out[name + "_fwd"] = np.array(tr); tm.append(time.time() - t1)
    d = C.D / os.environ.get("OUT", "final6"); d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", events=np.array(ev), hours=T / C.FPS / 3600, dt=exp2.DEC / C.FPS, tm=np.array(tm), fronts=np.array(FRONTS), **out)
    print(split, cond, seed, " ".join(f"{q} {t:.0f}s" for q, t in zip(FRONTS, tm)), f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))