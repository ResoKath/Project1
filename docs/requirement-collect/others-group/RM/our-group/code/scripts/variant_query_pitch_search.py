"""
Query-side pitch search at retrieval time (no retraining on test data).
For each query, embed the query shifted by several semitone levels and score each catalog track by the best
match over levels. Standard (level 0 only) and pitch-search are evaluated on the same regenerated test audio.
Model: M5 (Gate + Adapter) trained exactly as in pilot_fma.stage_train, 5 seeds, on the 100-track split.
"""
import sys
from pathlib import Path
import json
import numpy as np
import librosa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_fma as p

ROOT = p.ROOT
OUT = ROOT / "output" / "pilot_fma_query_pitch_search"
OUT.mkdir(parents=True, exist_ok=True)
LEVELS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
CONDS = ["clean", "pitch", "eq", "chainA", "chainB", "chainC"]

torch, Fuser = p.build_models()
d = dict(np.load(ROOT / "output" / "pilot_fma_diag" / "features_diag.npz", allow_pickle=True))
track, kind, split = d["track"], d["kind"], d["split"]
za, zh, zr, snr, H = d["za"], d["zh"], d["zr"], d["snr"], d["H"]
tr_ref = (kind == "ref") & (split == "train")
snr_min, snr_max = snr[tr_ref].min(), snr[tr_ref].max()
snr_norm = np.clip((snr - snr_min) / (snr_max - snr_min + 1e-8), 0, 1)
rrel = np.stack([snr_norm, H], 1).astype(np.float32)
ids = np.load(ROOT / "input" / "fma" / "subset_track_ids.npy")[: int(track.max()) + 1]
tsplit = p.split_ids(ids)

ref_idx = {t: i for i, t in zip(np.where(kind == "ref")[0], track[kind == "ref"])}
cat_rows = np.array([ref_idx[t] for t in range(len(ids))])
cat = {"za": za[cat_rows], "zh": zh[cat_rows], "zr": zr[cat_rows], "rrel": rrel[cat_rows]}
train_tracks = np.where(tsplit == "train")[0]
train_single = {t: [] for t in train_tracks}
for i in np.where((split == "train") & np.isin(kind, p.SINGLES))[0]:
    train_single[track[i]].append(i)
val_rows = np.where((split == "val") & np.isin(kind, p.SINGLES))[0]


def emb(model, a, h, r, rr):
    model.eval()
    with torch.no_grad():
        e, _ = model(p.tensors(torch, a), p.tensors(torch, h), p.tensors(torch, r), p.tensors(torch, rr))
    return e.numpy()


def train_model(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Fuser("gate")
    opt = torch.optim.Adam(model.parameters(), lr=p.LR)
    best, best_state = -1, None
    C = emb(model, cat["za"], cat["zh"], cat["zr"], cat["rrel"])
    for epoch in range(p.EPOCHS):
        model.train()
        order = rng.permutation(train_tracks)
        for s in range(0, len(order), p.BATCH):
            b = order[s:s + p.BATCH]
            if len(b) < 2:
                continue
            ai = [rng.choice(train_single[t]) for t in b]
            pi = [ref_idx[t] for t in b]
            a, _ = model(p.tensors(torch, za[ai]), p.tensors(torch, zh[ai]), p.tensors(torch, zr[ai]), p.tensors(torch, rrel[ai]))
            pp, _ = model(p.tensors(torch, za[pi]), p.tensors(torch, zh[pi]), p.tensors(torch, zr[pi]), p.tensors(torch, rrel[pi]))
            loss = p.triplet_batch_hard(torch, a, pp)
            opt.zero_grad(); loss.backward(); opt.step()
        if (epoch + 1) % 5 == 0:
            C = emb(model, cat["za"], cat["zh"], cat["zr"], cat["rrel"])
            E = emb(model, za[val_rows], zh[val_rows], zr[val_rows], rrel[val_rows])
            v = float(np.mean((E @ C.T).argmax(1) == track[val_rows]))
            if v > best:
                best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model


def snr_features(y):
    za_, zh_, zr_, s_, h_ = p.features(y)
    return za_, zh_, zr_, np.array([np.clip((s_ - snr_min) / (snr_max - snr_min + 1e-8), 0, 1), h_], np.float32)


# Regenerate test query audio per condition, then features at every level
test_tracks = np.where(tsplit == "test")[0]
qfeat = {c: {L: [] for L in LEVELS} for c in CONDS}
truth = {c: [] for c in CONDS}
for k in test_tracks:
    y = p.load_clip(ids[k])
    q = y[int(p.Q_OFF * p.SR): int((p.Q_OFF + p.Q_LEN) * p.SR)]
    for c in CONDS:
        rng = np.random.default_rng(9000 + int(k) * 10 + CONDS.index(c))
        base = p.apply(c, q, rng)
        for L in LEVELS:
            yy = base if L == 0 else librosa.effects.pitch_shift(base, sr=p.SR, n_steps=float(L))
            qfeat[c][L].append(snr_features(yy))
        truth[c].append(int(k))
    print(f"test track {k} done", flush=True)

results = {"standard": {c: [] for c in CONDS}, "pitch_search": {c: [] for c in CONDS}}
for seed in p.SEEDS:
    model = train_model(seed)
    C = emb(model, cat["za"], cat["zh"], cat["zr"], cat["rrel"])
    for c in CONDS:
        per_level = {}
        for L in LEVELS:
            fz = qfeat[c][L]
            a = np.stack([f[0] for f in fz]); h = np.stack([f[1] for f in fz])
            r = np.stack([f[2] for f in fz]); rr = np.stack([f[3] for f in fz])
            per_level[L] = emb(model, a, h, r, rr) @ C.T          # (queries, catalog)
        t = np.array(truth[c])
        std = (per_level[0.0].argmax(1) == t).astype(float)
        best = np.max(np.stack([per_level[L] for L in LEVELS]), axis=0)
        srch = (best.argmax(1) == t).astype(float)
        results["standard"][c].append(float(std.mean()) * 100)
        results["pitch_search"][c].append(float(srch.mean()) * 100)
    print(f"seed {seed} done", flush=True)

summary = {m: {c: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "per_seed": v}
               for c, v in d_.items()} for m, d_ in results.items()}
(OUT / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
for m in summary:
    print(m, {c: round(summary[m][c]["mean"], 1) for c in CONDS})
print("wrote", OUT / "results.json")
