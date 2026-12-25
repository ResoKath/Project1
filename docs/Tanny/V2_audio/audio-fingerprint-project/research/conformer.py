"""Published 2025 model with its public weights (Pretrained Conformer, medium, arXiv 2508.11609) on our recordings.
3 s windows every 0.25 s; score = cosine similarity, averaged along the clip for 6 s spots.  python conformer.py <split> <cond@sec> <seed>"""
import sys, time, importlib.util
from pathlib import Path
import core as C, numpy as np
import torch, exp2

W = Path(r"C:\Users\qt\AppData\Local\Temp\claude\s\700241916666\scratchpad\conformer"); torch.set_num_threads(2); HOPS = 4000


def mel(n_mels=80, n_fft=1024, sr=16000):
    """torchaudio's default MelSpectrogram filterbank (HTK scale, no normalisation)"""
    f = np.linspace(0, sr / 2, n_fft // 2 + 1); m = lambda h: 2595 * np.log10(1 + h / 700); p = 700 * (10 ** (np.linspace(m(0), m(sr / 2), n_mels + 2) / 2595) - 1)
    d = np.diff(p); s = p[:, None] - f[None]; return np.maximum(0, np.minimum(-s[:-2] / d[:-1, None], s[2:] / d[1:, None]))


def load():
    s = importlib.util.spec_from_file_location("pc", W / "pretrained_conformers.py"); pc = importlib.util.module_from_spec(s); s.loader.exec_module(pc)
    m = pc.PretrainedConformer(device="cpu", **pc.model_parameters["medium"]); m.load_state_dict(torch.load(W / "medium.pth", map_location="cpu", weights_only=True)); return m.eval()


def embed(m, x, starts, B=torch.tensor(mel(), dtype=torch.float32)):
    out = []; x = torch.from_numpy(x.astype("float32")); w = torch.hann_window(1024)
    with torch.no_grad():
        for i in range(0, len(starts), 32):
            a = torch.stack([x[s:s + 48000] for s in starts[i:i + 32]]); S = torch.stft(a, 1024, 128, window=w, center=True, pad_mode="reflect", return_complex=True).abs() ** 2
            out.append(m((10 * torch.log10(torch.clamp(B @ S, min=1e-10)))[:, None]))
    return torch.cat(out).numpy()


def main(split, cond, seed, minutes=30):
    t0 = time.time(); m = load(); c, _, sec = cond.partition("@"); sec = int(sec); x, spots, ev = C.build(split, c, seed, minutes, spot_sec=sec)
    E = embed(m, x, np.arange(0, len(x) - 48000, HOPS)); n = 1 + (sec - 3) * 16000 // HOPS; tr = []
    for s in spots:
        q = embed(m, s, np.arange(0, len(s) - 48000 + 1, HOPS)); K = E @ q.T; T = len(E) - n + 1; tr.append(sum(K[i:i + T, i] for i in range(n)) / n)
    d = C.D / "conformer"; d.mkdir(exist_ok=True); np.savez_compressed(d / f"{split}_{cond}_{seed}.npz", fwd=np.array(tr, "float32"), events=np.array(ev), dt=HOPS / 16000, tm=time.time() - t0)
    print(split, cond, seed, len(E), "windows", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
