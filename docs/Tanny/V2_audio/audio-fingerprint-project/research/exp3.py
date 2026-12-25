"""Ablation: is it really the direction of time? Subtract other decoys of the same spot instead of the reversed one.
alt_flip  = upside-down in frequency; alt_shuf = 0.5 s pieces in random order (attacks intact); alt_other = a reversed DIFFERENT spot;
alt_fwdother = a different spot played forward.   python exp3.py <split> <cond> <seed>"""
import sys, time
import core as C, numpy as np
from scipy import fft as sfft
from exp2 import pk, DEC


def main(split, cond, seed, minutes=30):
    t0 = time.time(); c, _, sec = cond.partition("@")
    x, spots, ev = C.build(split, c, seed, minutes, spot_sec=int(sec or 15))
    S = C.white(C.spec(x)); T = S.shape[1]; nfft = sfft.next_fast_len(T + 320, real=True); Sf = sfft.rfft(S, nfft, axis=1)
    Ls = [C.spec(s) for s in spots]; out = {n: np.full((len(spots), T // DEC), -99, "float32") for n in ("fwd", "rev", "alt_flip", "alt_shuf")}
    for k, L in enumerate(Ls):
        rng = np.random.default_rng([seed, k]); n = L.shape[1]; o = np.arange(n); ch = [o[i:i + 8] for i in range(0, n, 8)]; o = np.concatenate([ch[i] for i in rng.permutation(len(ch))])
        for rate in C.RATES:
            W = C.white(C.warp(L, rate))
            for name, M in (("fwd", W), ("rev", W[:, ::-1]), ("alt_flip", W[::-1]), ("alt_shuf", C.white(C.warp(L[:, o], rate)))):
                np.maximum(out[name][k], pk(C.band_traces(Sf, M, nfft, T).sum(1).max(0) / np.sqrt(C.NB)), out=out[name][k])
    out["alt_other"] = np.roll(out["rev"], 1, 0); out["alt_fwdother"] = np.roll(out["fwd"], 1, 0)
    d = C.D / "exp3"; d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", lm=out["fwd"] * 0, events=np.array(ev), dt=DEC / C.FPS, hours=T / C.FPS / 3600, **out)
    print(split, cond, seed, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
