"""Score one recording: real edits vs three families of physically impossible edits. Saves decimated traces for analysis.
python exp1.py <split> <cond> <seed> [minutes]"""
import sys, time
import core as C, numpy as np
from scipy import fft as sfft

SLIPS = np.array([[0, 23, 41, 67, 97, 131], [0, 89, 31, 113, 53, 19], [0, 47, 109, 29, 79, 151], [0, 61, 137, 101, 17, 43]])  # seconds per band


def stats(b):                      # b [shift, band, T] -> dict of [shift, T]
    return {"sum": b.sum(1) / np.sqrt(C.NB), "root": (np.sign(b) * np.sqrt(np.abs(b))).sum(1) / np.sqrt(C.NB)}


def main(split, cond, seed, minutes=30):
    t0 = time.time()
    x, spots, ev = C.build(split, cond, seed, minutes)
    S = C.white(C.spec(x)); T = S.shape[1]; nfft = sfft.next_fast_len(T + 320, real=True)
    Sf = sfft.rfft(S, nfft, axis=1); dec = 8; Td = T // dec
    names = ["fwd", "rev", "flip"] + [f"slip{j}" for j in range(len(SLIPS))]
    out = {s: np.full((len(spots), len(names), Td), -9, "float32") for s in ("sum", "root")}
    arg = np.zeros((len(spots), Td), "int16")
    pk = lambda a: a[:, :Td * dec].reshape(len(a), Td, dec).max(2).max(0)
    for k, sp in enumerate(spots):
        L = C.spec(sp)
        for r, rate in enumerate(C.RATES):
            W = C.white(C.warp(L, rate))
            b = C.band_traces(Sf, W, nfft, T)
            for s, v in stats(b).items():
                m = pk(v)
                if s == "sum": arg[k] = np.where(m > out[s][k, 0], r, arg[k])
                np.maximum(out[s][k, 0], m, out=out[s][k, 0])
            for j, sl in enumerate(SLIPS):
                bb = np.stack([np.roll(b[:, q], int(sl[q] * C.FPS), axis=1) for q in range(C.NB)], 1)
                for s, v in stats(bb).items(): np.maximum(out[s][k, 3 + j], pk(v), out=out[s][k, 3 + j])
            for i, M in ((1, W[:, ::-1]), (2, W[::-1])):
                for s, v in stats(C.band_traces(Sf, M, nfft, T)).items(): np.maximum(out[s][k, i], pk(v), out=out[s][k, i])
    C.D.joinpath("exp1").mkdir(exist_ok=True)
    np.savez_compressed(C.D / "exp1" / f"{split}_{cond}_{seed}.npz", events=np.array(ev), arg=arg, dt=dec / C.FPS, names=names, T=T, **out)
    print(split, cond, seed, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 30)
