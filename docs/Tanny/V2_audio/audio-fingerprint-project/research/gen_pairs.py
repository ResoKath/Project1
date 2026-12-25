"""Training pairs for the network: (clean spot spectrogram, the stretch of recording around its airing, where it sits).
Only SINGLE edits are used here, never the chains A, B, C, so the chains stay unseen.  Music and speech come from the old 'test' split.
python gen_pairs.py <part> <n>"""
import sys, time
import core as C, numpy as np

SR, PAD = C.SR, 125                     # 8 s of context on both sides
TQ = 47                                # frames of a 3 s spot


IDS = []                               # songs heard in the last pair: the spot first, then the programme around it


def one(M, S, rng):
    mi = int(rng.integers(len(M))); IDS[:] = [mi]; m = M[mi]; n = 3 * SR; o = int(rng.integers(0, len(m) - n)); q = m[o:o + n].astype("float32") / 32768
    if C.rms(q) < 0.01: return one(M, S, rng)
    kind = rng.choice(["none", "pitch", "speed", "noise", "low", "mp3", "clip"], p=[.28, .2, .2, .1, .08, .07, .07]); y, rate, p = q, 1.0, 0
    if kind == "pitch": p = int(rng.integers(-4, 5)); y = C.pitch(q, p / 2)
    if kind == "speed": rate = float(rng.choice(C.RATES)); y = C.stretch(q, rate)
    if kind == "noise": y = q + rng.normal(0, C.rms(q) / 10 ** (rng.uniform(5, 20) / 20), n).astype("float32")
    if kind == "low": y = C.lowpass(q, rng.uniform(3000, 6000))
    if kind == "mp3": y = C.mp3(q)
    if kind == "clip": z = q / np.abs(q).max(); y = np.clip(z * 2, -.5, .5)
    y = y / C.rms(y) * 0.08
    if rng.random() < .85: s = C.speech_cut(S, len(y), rng); y = y + s / C.rms(s) * 0.08 * 10 ** (rng.uniform(5, 23) / 20)
    def side(k):                       # programme around the spot, sometimes another part of the same song
        t = rng.choice(4, p=[.35, .2, .3, .15]); z = np.zeros(k, "float32")
        if t != 1:
            ai = mi if t == 3 else int(rng.integers(len(M))); IDS.append(ai); a = M[ai]; i = int(rng.integers(0, len(a) - k)); a = a[i:i + k].astype("float32") / 32768; z += a / C.rms(a) * 0.08
        if t in (1, 2): s = C.speech_cut(S, k, rng); z += s / C.rms(s) * 0.08
        return z
    k = PAD * C.HOP; x = np.concatenate([side(k), y, side(k + 12 * SR // 10)]).astype("float32"); x += rng.normal(0, 1e-4, len(x)).astype("float32")
    W = C.warp(C.spec(q), rate); X = C.spec(x)[:, :W.shape[1] + 2 * PAD]                 # the spot starts at column PAD
    return W, X, p


if __name__ == "__main__":
    part, n = int(sys.argv[1]), int(sys.argv[2]); rng = np.random.default_rng([2026, part]); t = time.time()
    M = np.load(C.D / "music_test.npy", mmap_mode="r"); S = np.load(C.D / "speech_test.npy", mmap_mode="r"); Q, X, P, L, J = [], [], [], [], []
    for _ in range(n):
        w, x, p = one(M, S, rng); l = min(w.shape[1], 60); a = np.full((C.F, 60), np.log(1e-5), "float32"); a[:, :l] = w[:, :l]
        b = np.full((C.F, 60 + 2 * PAD), np.log(1e-5), "float32"); e = min(x.shape[1], b.shape[1]); b[:, :e] = x[:, :e]; Q.append(a.astype("float16")); X.append(b.astype("float16")); P.append(p); L.append(l); J.append((IDS + [-1, -1, -1])[:4])
    d = C.D / "pairs"; d.mkdir(exist_ok=True); np.savez(d / f"{sys.argv[3] if len(sys.argv) > 3 else 'p'}{part}.npz", Q=np.stack(Q), X=np.stack(X), P=np.array(P), L=np.array(L), J=np.array(J)); print(part, n, f"{time.time() - t:.0f}s", flush=True)
