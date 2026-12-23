"""
Pilot experiment following output/Proposal_Audio_Fingerprinting.pdf (scaled down).

Deviations from the proposal, all deliberate and reported in output/pilot_fma/REPORT.md:
  * Backbone: NMFP Triplet CNN is not available offline; Branch 1 uses a 128-bin log-Mel
    mean vector as a stand-in for the frozen backbone (same as the proposal's Pilot Guide).
  * Data: 1000 tracks from FMA-small (not FMA-medium 10k). Split 600/150/250 by track_id.
  * Codec: MP3/AAC simulation is omitted (sr=16 kHz; no ffmpeg). Chain A = pitch + EQ,
    Chain B = time-stretch + low-pass 4 kHz, Chain C = resample 8 kHz + limiter + noise 10 dB.
  * Mining: batch-hard negatives instead of semi-hard (simpler, same margin 0.25).
  * Retrieval: brute-force cosine over 1000 catalog vectors (identical result to FAISS flat IP).

Stages:
  python scripts/pilot_fma.py --stage features   # decode audio, build cached features
  python scripts/pilot_fma.py --stage train      # train 3 methods x 5 seeds, evaluate
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import librosa
from scipy import signal
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "input" / "fma" / "audio"
OUT = ROOT / "output" / "pilot_fma"
OUT.mkdir(parents=True, exist_ok=True)
FEAT_PATH = OUT / "features.npz"

SR = 16000
DUR = 30.0
REF_OFF, REF_LEN = 5.0, 10.0   # catalog clip: 10 s inside the track
Q_OFF, Q_LEN = 7.0, 5.0        # query: 5 s inside the reference
SEEDS = [42, 123, 456, 789, 2026]
MARGIN = 0.25
P_MOD = 0.2
EMB = 128
ZH_DIM = 12  # chroma input width; 24 when raw + DFT-magnitude chroma are concatenated
EPOCHS = 40
BATCH = 128
LR = 1e-3
CHAINS = ["clean", "chainA", "chainB", "chainC"]
SINGLES = ["pitch", "eq", "noise"]


# ----------------------------------------------------------------------------
# Transformations
# ----------------------------------------------------------------------------
def lowpass(y, cutoff, order=8):
    b, a = signal.butter(order, cutoff / (SR / 2), btype="low")
    return signal.filtfilt(b, a, y)


def eq(y, rng):
    g = rng.uniform(-6, 6, 3)
    lo = lowpass(y, 300)
    hi = y - lowpass(y, 3000)
    mid = y - lo - hi
    return (10 ** (g[0] / 20)) * lo + (10 ** (g[1] / 20)) * mid + (10 ** (g[2] / 20)) * hi


def pitch(y, rng):
    return librosa.effects.pitch_shift(y, sr=SR, n_steps=float(rng.choice([-1.5, 1.5])))


def add_noise(y, rng, snr=None):
    snr = float(rng.choice([10, 15, 20])) if snr is None else snr
    p_noise = np.mean(y ** 2) / (10 ** (snr / 10))
    return y + rng.normal(0.0, np.sqrt(p_noise), y.shape)


def chain_A(y, rng):
    return eq(pitch(y, rng), rng)


def chain_B(y, rng):
    return lowpass(librosa.effects.time_stretch(y, rate=0.85), 4000)


def chain_C(y, rng):
    y8 = librosa.resample(y, orig_sr=SR, target_sr=8000)
    y = librosa.resample(y8, orig_sr=8000, target_sr=SR)
    y = np.clip(2.0 * y, -0.5, 0.5)  # hard limiter / overdrive
    return add_noise(y, rng, snr=10)


def apply(kind, y, rng):
    return {
        "clean": lambda: y,
        "pitch": lambda: pitch(y, rng),
        "eq": lambda: eq(y, rng),
        "noise": lambda: add_noise(y, rng),
        "chainA": lambda: chain_A(y, rng),
        "chainB": lambda: chain_B(y, rng),
        "chainC": lambda: chain_C(y, rng),
    }[kind]()


# ----------------------------------------------------------------------------
# Features (Branches 1-2, reliability signals)
# ----------------------------------------------------------------------------
def l2(v):
    return v / (np.linalg.norm(v) + 1e-8)


def features(y):
    M = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=EMB, fmax=8000)
    za = l2(librosa.power_to_db(M, ref=np.max).mean(axis=1))
    tuning = librosa.estimate_tuning(y=y, sr=SR)
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, tuning=tuning, n_chroma=12)
    zh = l2(chroma.mean(axis=1))
    onset = librosa.onset.onset_strength(y=y, sr=SR)
    zr = l2(np.interp(np.linspace(0, len(onset) - 1, 16), np.arange(len(onset)), onset))

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2  # (K, T)
    frame_pow = S.sum(axis=0)
    p_signal = frame_pow.mean()
    p_noise = np.percentile(frame_pow, 10) + 1e-10
    snr_db = 10 * np.log10(p_signal / p_noise + 1e-10)
    P = S / (S.sum(axis=0, keepdims=True) + 1e-10)
    H = -(P * np.log2(P + 1e-10)).sum(axis=0) / np.log2(S.shape[0])
    return za.astype(np.float32), zh.astype(np.float32), zr.astype(np.float32), float(snr_db), float(H.mean())


def load_clip(tid):
    y, _ = librosa.load(AUDIO / f"{int(tid):06d}.mp3", sr=SR, mono=True, duration=DUR)
    return y


def stage_features(n_tracks):
    ids = np.load(ROOT / "input" / "fma" / "subset_track_ids.npy")[:n_tracks]
    n = len(ids)
    split = split_ids(ids)
    rows = []  # (track_index, kind, split_name, za, zh, zr, snr, H)
    for k, tid in enumerate(ids):
        y = load_clip(tid)
        if len(y) < int((REF_OFF + REF_LEN) * SR):
            print(f"short clip, skipped: {tid}")
            continue
        rng = np.random.default_rng(1000 + k)
        ref = y[int(REF_OFF * SR): int((REF_OFF + REF_LEN) * SR)]
        q = y[int(Q_OFF * SR): int((Q_OFF + Q_LEN) * SR)]
        rows.append((k, "ref", split[k], *features(ref)))
        kinds = ["clean"]
        if split[k] in ("train", "val"):
            kinds += SINGLES
        if split[k] == "test":
            kinds += ["chainA", "chainB", "chainC"]
        for kind in kinds:
            rows.append((k, kind, split[k], *features(apply(kind, q, rng))))
        if (k + 1) % 50 == 0:
            print(f"features {k + 1}/{n}")

    track = np.array([r[0] for r in rows])
    kind = np.array([r[1] for r in rows])
    sp = np.array([r[2] for r in rows])
    za = np.stack([r[3] for r in rows])
    zh = np.stack([r[4] for r in rows])
    zr = np.stack([r[5] for r in rows])
    snr = np.array([r[6] for r in rows])
    H = np.array([r[7] for r in rows])
    np.savez(FEAT_PATH, track=track, kind=kind, split=sp, za=za, zh=zh, zr=zr, snr=snr, H=H)
    print(f"saved {len(rows)} feature rows to {FEAT_PATH}")


def split_ids(ids):
    n = len(ids)
    n_tr = int(round(0.6 * n))
    n_va = int(round(0.15 * n))
    out = np.array(["train"] * n_tr + ["val"] * n_va + ["test"] * (n - n_tr - n_va), dtype=object)
    return out


# ----------------------------------------------------------------------------
# Model: Reliability-Gated Adapter (+ ablations)
# ----------------------------------------------------------------------------
def build_models():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Fuser(nn.Module):
        def __init__(self, mode):
            super().__init__()
            self.mode = mode  # "gate" (M5) | "fixed" (M4)
            self.ph = nn.Linear(ZH_DIM, EMB)
            self.pr = nn.Linear(16, EMB)
            self.gate = nn.Linear(EMB + ZH_DIM + 16 + 2, 3)
            self.adapt = nn.Linear(EMB, EMB)

        def forward(self, za, zh, zr, rrel):
            if self.mode == "gate":
                w = torch.softmax(self.gate(torch.cat([za, zh, zr, rrel], 1)), 1)
            else:
                w = torch.full((za.shape[0], 3), 1.0 / 3.0)
            if self.training:
                keep = (torch.rand(za.shape[0], 1) >= P_MOD).float()
                za = za * keep
            z = w[:, 0:1] * za + w[:, 1:2] * self.ph(zh) + w[:, 2:3] * self.pr(zr)
            z = z + self.adapt(z)
            return F.normalize(z, dim=1), w

    return torch, Fuser


def tensors(torch, arr):
    return torch.tensor(arr, dtype=torch.float32)


def triplet_batch_hard(torch, a, p):
    # a: anchors (transformed), p: clean refs of the same tracks; negatives = other rows
    D = 1.0 - a @ p.T
    d_ap = torch.diag(D)
    eye = torch.eye(D.shape[0], dtype=torch.bool)
    d_an = D.masked_fill(eye, float("inf")).min(dim=1).values
    return torch.relu(d_ap - d_an + MARGIN).mean()


def recall_at1(emb_q, true_idx, catalog):
    sims = emb_q @ catalog.T
    return (sims.argmax(axis=1) == true_idx).astype(np.float32)


def stage_train():
    import torch

    torch, Fuser = build_models()
    d = np.load(FEAT_PATH, allow_pickle=True)
    track, kind, split = d["track"], d["kind"], d["split"]
    za, zh, zr, snr, H = d["za"], d["zh"], d["zr"], d["snr"], d["H"]

    # SNR normalization uses TRAIN clean refs only (no test leakage)
    tr_ref = (kind == "ref") & (split == "train")
    snr_min, snr_max = snr[tr_ref].min(), snr[tr_ref].max()
    snr_norm = np.clip((snr - snr_min) / (snr_max - snr_min + 1e-8), 0, 1)
    rrel = np.stack([snr_norm, H], 1).astype(np.float32)

    def rows(mask):
        return dict(za=za[mask], zh=zh[mask], zr=zr[mask], rrel=rrel[mask], track=track[mask], kind=kind[mask])

    ref = rows(kind == "ref")
    ref_order = np.argsort(ref["track"])
    cat = {k: v[ref_order] for k, v in ref.items()}  # catalog: clean refs of all tracks, index = track id
    assert np.all(cat["track"] == np.arange(len(cat["track"])))

    tr_track = np.unique(track[split == "train"])
    val_q = rows((split == "val") & np.isin(kind, SINGLES))
    test_sets = {}
    for ck in CHAINS:
        m = (split == "test") & (kind == ck)
        test_sets[ck] = rows(m)

    def embed(model, r):
        model.eval()
        with torch.no_grad():
            e, _ = model(tensors(torch, r["za"]), tensors(torch, r["zh"]), tensors(torch, r["zr"]), tensors(torch, r["rrel"]))
        return e.numpy()

    def catalog_emb(model):
        return embed(model, cat)

    def val_recall(model):
        C = catalog_emb(model)
        return float(np.mean(recall_at1(embed(model, val_q), val_q["track"], C)))

    results = {}  # method -> chain -> list over seeds of per-query hit arrays
    per_seed_mean = {}
    gate_stats = {}
    for mode, name in [("fixed", "M4_fixed_fusion"), ("gate", "M5_gated_adapter")]:
        per_seed_mean[name] = {ck: [] for ck in CHAINS}
        results[name] = {ck: [] for ck in CHAINS}
        gate_stats[name] = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Fuser(mode)
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            best, best_state = -1.0, None

            # Anchors: one transformed (seen single) query per train track per epoch.
            train_single = {t: [] for t in tr_track}
            for i in np.where((split == "train") & np.isin(kind, SINGLES))[0]:
                train_single[track[i]].append(i)
            ref_idx = {t: i for i, t in zip(np.where(kind == "ref")[0], track[kind == "ref"])}

            for epoch in range(EPOCHS):
                model.train()
                order = rng.permutation(tr_track)
                for s in range(0, len(order), BATCH):
                    batch = order[s:s + BATCH]
                    if len(batch) < 2:
                        continue
                    ai = [rng.choice(train_single[t]) for t in batch]
                    pi = [ref_idx[t] for t in batch]
                    a, _ = model(tensors(torch, za[ai]), tensors(torch, zh[ai]), tensors(torch, zr[ai]), tensors(torch, rrel[ai]))
                    p, _ = model(tensors(torch, za[pi]), tensors(torch, zh[pi]), tensors(torch, zr[pi]), tensors(torch, rrel[pi]))
                    loss = triplet_batch_hard(torch, a, p)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if (epoch + 1) % 5 == 0:
                    v = val_recall(model)
                    if v > best:
                        best = v
                        best_state = {k: t.clone() for k, t in model.state_dict().items()}
            model.load_state_dict(best_state)
            model.eval()

            C = catalog_emb(model)
            for ck in CHAINS:
                tq = test_sets[ck]
                hits = recall_at1(embed(model, tq), tq["track"], C)
                results[name][ck].append(hits)
                per_seed_mean[name][ck].append(float(hits.mean()) * 100)
            if mode == "gate":
                with torch.no_grad():
                    _, w = model(tensors(torch, test_sets["clean"]["za"]), tensors(torch, test_sets["clean"]["zh"]),
                                 tensors(torch, test_sets["clean"]["zr"]), tensors(torch, test_sets["clean"]["rrel"]))
                    gate_stats.setdefault(name, {})
                    for ck in CHAINS:
                        _, wc = model(tensors(torch, test_sets[ck]["za"]), tensors(torch, test_sets[ck]["zh"]),
                                      tensors(torch, test_sets[ck]["zr"]), tensors(torch, test_sets[ck]["rrel"]))
                        gate_stats[name].setdefault(ck, []).append(wc.mean(0).numpy().tolist())
            print(f"{name} seed={seed} val_best={best:.3f} " +
                  " ".join(f"{ck}={per_seed_mean[name][ck][-1]:.1f}" for ck in CHAINS))

    # Baseline M1: frozen Mel-only, no training
    mel = {}
    mel_results = {}
    for ck in CHAINS:
        tq = test_sets[ck]
        sims = tq["za"] @ cat["za"].T
        hits = (sims.argmax(1) == tq["track"]).astype(np.float32)
        mel_results[ck] = hits
    results["M1_mel_only"] = {ck: [mel_results[ck]] * len(SEEDS) for ck in CHAINS}
    per_seed_mean["M1_mel_only"] = {ck: [float(mel_results[ck].mean()) * 100] * len(SEEDS) for ck in CHAINS}

    # Summaries
    summary = {}
    for name in per_seed_mean:
        summary[name] = {}
        for ck in CHAINS:
            vals = np.array(per_seed_mean[name][ck])
            summary[name][ck] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                 "per_seed": vals.tolist()}
    tests = {}
    for ck in CHAINS:
        a = np.mean(np.stack(results["M5_gated_adapter"][ck]), axis=0)
        b = np.mean(np.stack(results["M4_fixed_fusion"][ck]), axis=0)
        if np.allclose(a, b):
            p = 1.0
        else:
            p = float(wilcoxon(a, b).pvalue)
        tests[ck] = {"M5_minus_M4_mean": float((a.mean() - b.mean()) * 100), "wilcoxon_p": p}

    out = {"summary": summary, "gate_weights_mean_over_seeds": gate_stats.get("M5_gated_adapter", {}),
           "wilcoxon_M5_vs_M4": tests, "snr_norm_range": [float(snr_min), float(snr_max)],
           "n_test_queries_per_chain": {ck: int(len(test_sets[ck]["track"])) for ck in CHAINS}}
    (OUT / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {c: round(v["mean"], 1) for c, v in s.items()} for k, s in summary.items()}, indent=2))
    print("wrote", OUT / "results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "train"], required=True)
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    if args.stage == "features":
        stage_features(args.n)
    else:
        stage_train()


if __name__ == "__main__":
    sys.exit(main())
