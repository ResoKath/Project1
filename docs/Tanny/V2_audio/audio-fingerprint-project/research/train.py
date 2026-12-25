"""python train.py <order|nce|trip|np1|np4|npd|nps|npm> <seed> <steps> [threads]
np1, np4: Neyman-Pearson loss with a fixed price for breaking the null; npd: the price rises by itself while the null is broken (dual ascent)
nps, npm: the wrong scores are SEARCHED (all recordings of the batch x pitch shifts x start times, worst 64 kept), price by dual ascent, slow / fast
npt: npm on the Student-t statistic (our final loss).   tripN, nceN: the standard losses with the same null constraint (ablation)
npc: npt, but the price reacts to the excess BEYOND what luck gives an exact normal null, so it can also fall
a W in the ending: wider network (40 channels)
a name ending in E uses the energy-even output (net.py)"""
import sys, os, time, glob
full, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); kind = full.rstrip("EW"); th = sys.argv[4] if len(sys.argv) > 4 else "4"; os.environ["OMP_NUM_THREADS"] = th
import numpy as np, torch
from pathlib import Path
import net, check

torch.set_num_threads(int(th)); torch.manual_seed(seed); rng = np.random.default_rng(seed); D = Path(__file__).resolve().parent.parent / "data"
Z = [np.load(f) for f in sorted(glob.glob(str(D / "pairs" / "j*.npz")))]; Q, X, P, L, J = (np.concatenate([z[k] for z in Z]) for k in "QXPLJ"); n = len(Q); nv = 256
m = net.Net(ch=40 if "W" in full else 20, even="E" in full); tau = torch.nn.Parameter(torch.tensor(0.1)); opt = torch.optim.AdamW([*m.parameters(), tau], 2e-3, weight_decay=1e-3); B = 12; t0 = time.time()
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(1, i / steps))))


lam = {"np1": 1.0, "np4": 4.0, "npd": 1.0, "nps": 1.0, "npm": 1.0, "npt": 1.0, "npc": 1.0, "tripN": 1.0, "nceN": 1.0}.get(kind, 0.0); step = {"npd": 0.05, "nps": 0.05, "npm": 0.5, "npt": 0.5, "npc": 0.5, "tripN": 0.5, "nceN": 0.5}.get(kind, 0.0)
other = lambda a, b: torch.tensor([[not (set(J[i][:1]) & set(J[j])) for j in b] for i in a])          # the clip's song is nowhere in that recording
exc = 0.0; SEARCH = ("nps", "npm", "npt", "npc", "tripN", "nceN"); luck = None; main_loss = {"npt": "t", "npc": "t", "tripN": "trip", "nceN": "nce"}.get(kind, "order" if lam > 0 else kind)


def run(ix, null=False):
    q, x = (torch.from_numpy(a[ix].astype("float32"))[:, None] for a in (Q, X)); q, x = m(q)[:, 0], m(x)[:, 0]
    ts = [net.table(q[j], x[j], int(P[i]), int(L[i])) for j, i in enumerate(ix)]
    if not null: return ts
    if kind in SEARCH: return ts, net.searched_excess(q, x, [int(L[i]) for i in ix], other(ix, ix), stat=net.null_many if kind in ("nps", "npm") else net.null_t)
    n = len(ix); return ts, [net.null_z(q[j], x[(j + s) % n], int(rng.integers(-4, 5)), int(L[ix[j]])) for j in range(n) for s in (1, 2, 5)]


def val(): return check.report(m, Q, X, P, L, J, nv)


print(full, seed, sum(p.numel() for p in m.parameters()), "parameters", n, "pairs | start", val(), flush=True); run_l = 0
for i in range(1, steps + 1):
    ts = run(rng.integers(nv, n, B), lam > 0); ts, nz = ts if lam > 0 else (ts, None); l = torch.stack([net.loss_of(main_loss, *t, tau.clamp(min=0.01)) for t in ts]).mean()
    if kind in SEARCH:
        e = nz[0]; l = l + lam * e; exc += e.item(); luck = luck or net.chance_excess(nz[1])
        lam = max(0.1, lam + step * (e.item() - (luck if kind == "npc" else 0)))
    if nz and kind not in SEARCH: e = torch.stack([net.tail_excess(z) for z in nz]).mean() + net.tail_excess(torch.cat(nz)); l = l + lam * e; exc += e.item(); lam += step * e.item()
    opt.zero_grad(); l.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); run_l += l.item()
    if i % max(1, steps // 8) == 0: print(i, f"loss {run_l / max(1, steps // 8):.3f}  {time.time() - t0:.0f}s ", val(), f" null excess {exc / max(1, steps // 8):.3f} price {lam:.2f}", flush=True); run_l = 0; exc = 0.0
(D / "nets").mkdir(exist_ok=True); torch.save(m.state_dict(), D / "nets" / f"{full}_{seed}.pt"); print("SAVED", full, seed)
