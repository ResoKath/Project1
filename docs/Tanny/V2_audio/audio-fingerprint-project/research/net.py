"""A small network that replaces the hand-made whitening. It only slides along frequency and time, so shifting pitch or time of the
input shifts the output: the same search over speeds and pitches still works.
Losses, same network and same data:
  order : the test statistic used at decision time (diagonal sum over its own long-run spread of misplaced blocks). No negatives are drawn.
  nce   : InfoNCE, the contrastive loss of most neural fingerprints: each block must pick its own place among all others
  trip  : triplet loss with the hardest wrong place"""
import torch, torch.nn as nn, torch.nn.functional as Fn

F, PAD, BLK = 120, 125, 4


def white_t(L, w=19):
    k = lambda z: Fn.avg_pool2d(Fn.pad(z, (0, 0, w // 2, w // 2), mode="replicate"), (w, 1), 1)
    m = k(L); return ((L - m) / torch.sqrt(k((L - m) ** 2) + 0.05)).clamp(-2.5, 2.5)


class Net(nn.Module):
    def __init__(self, ch=20, even=False):
        super().__init__(); self.register_buffer("even", torch.tensor(even)); D = [(1, 1), (2, 1), (4, 2), (8, 4)]; c = 2; self.c = nn.ModuleList(); self.d = D
        for d in D: self.c.append(nn.Conv2d(c, ch, (5, 3), dilation=d)); c = ch
        self.o = nn.Conv2d(ch, 2, 1); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)

    def forward(self, L):                                   # [B,1,F,T] log spectrogram -> evidence map of the same size
        w = white_t(L); lev = (L - L.mean(2, keepdim=True)) / 3; h = torch.cat([w, lev], 1)
        for i, (c, d) in enumerate(zip(self.c, self.d)):
            g = Fn.gelu(c(Fn.pad(h, (d[1], d[1], 2 * d[0], 2 * d[0]), mode="replicate"))); h = g if i == 0 else h + g
        a, b = self.o(h).chunk(2, 1); y = w * torch.exp(a.clamp(-4, 4)) + b         # starts exactly as the hand-made whitening
        if self.even:                                       # every moment gets the same energy and no single bin can dominate: keeps the sum close to normal
            y = y - y.mean(2, keepdim=True); y = y / (y.pow(2).mean(2, keepdim=True) + 0.05).sqrt(); y = 2.5 * torch.tanh(y / 2.5)
        y = y - y.mean(2, keepdim=True); return y / (y.pow(2).mean((2, 3), keepdim=True) + 1e-4).sqrt()


def load(path):
    s = torch.load(path, weights_only=True); m = Net(ch=s["o.weight"].shape[1], even=bool(s.get("even", False))); s.setdefault("even", torch.tensor(False)); m.load_state_dict(s); return m.eval()


def table(q, x, p, l):
    """one pair -> block-by-moment table [G, S], home column of every block, mask of misplaced cells"""
    lo, hi = max(p, 0), min(F, F + p); K = q[lo - p:hi - p, :l].T @ x[lo:hi, :l + 2 * PAD]; G = l // BLK; nS = K.shape[1] - BLK + 1
    M = sum(K[torch.arange(G) * BLK + i, i:i + nS] for i in range(BLK)); home = PAD + torch.arange(G) * BLK
    return M, home, (torch.arange(nS)[None] - home[:, None]).abs() >= BLK


def order_z(M, home, w, K=8):
    f = w.float(); d = M - ((M * f).sum(1) / f.sum(1))[:, None]; d = d - (d * f).sum(0) / f.sum(0).clamp(min=1); G = len(M); v0 = (d ** 2 * f).sum() / f.sum(); s = v0
    for k in range(1, min(K, G - 1) + 1):
        u = f[:-k, :-k * BLK] * f[k:, k * BLK:]; s = s + 2 * (1 - k / (K + 1)) * (1 - k / G) * (d[:-k, :-k * BLK] * d[k:, k * BLK:] * u).sum() / u.sum()
    return d[torch.arange(G), home].sum() / torch.sqrt(G * torch.maximum(s, 0.3 * v0) + 1e-6)


def loss_of(kind, M, home, w, tau, thr=6.1):
    g = torch.arange(len(M))
    if kind == "order": return Fn.softplus((2 * thr - order_z(M, home, w)) / 2)      # push past the decision threshold, with a margin of one more threshold
    if kind == "t": return Fn.softplus((2 * thr - order_t(M, home, w)) / 2)
    s = M / (BLK * F) ; pos = s[g, home]; neg = s.masked_fill(~w, -9)
    if kind == "nce": return -(pos / tau - torch.logsumexp(torch.cat([pos[:, None], neg], 1) / tau, 1)).mean()
    return Fn.relu(neg.max(1).values - pos + 0.3).mean()


# ---- Neyman-Pearson training: raise the statistic of true airings SUBJECT TO wrong clips still giving a standard normal statistic
def null_z(q, x, p, l, K=8):
    """statistic of a clip against a recording it is NOT in, at every start time"""
    lo, hi = max(p, 0), min(F, F + p); T = q[lo - p:hi - p, :l].T @ x[lo:hi, :l + 2 * PAD]; G = l // BLK; nS = T.shape[1] - BLK + 1
    M = sum(T[torch.arange(G) * BLK + i, i:i + nS] for i in range(BLK)); d = M - M.mean(1, keepdim=True); d = d - d.mean(0); v0 = d.pow(2).mean(); s = v0
    for k in range(1, min(K, G - 1) + 1): s = s + 2 * (1 - k / (K + 1)) * (1 - k / G) * (d[:-k, :-k * BLK] * d[k:, k * BLK:]).mean()
    n = nS - (G - 1) * BLK; t = d[torch.arange(G)[:, None], torch.arange(n)[None] + torch.arange(G)[:, None] * BLK].sum(0)
    return t / torch.sqrt(G * torch.maximum(s, 0.3 * v0) + 1e-6)


def tail_excess(z, ks=(1, 2, 4, 8, 16, 32, 64)):
    """how far the largest wrong scores lie above where a standard normal would put them (one-sided quantile match)"""
    k = torch.tensor([i for i in ks if i < len(z) / 8]); top = z.sort(descending=True).values[k - 1]; q = -torch.special.ndtri((k - 0.4) / (len(z) + 0.2)); return Fn.relu(top - q).mean()


# ---- the null as it is at use: every wrong recording x every pitch shift x every start time, only the worst scores matter
def null_many(q, X, p, K=8):
    """clip q [F,l] against recordings X [R,F,T] at pitch shift p -> statistics [R, starts]"""
    l = q.shape[1]; lo, hi = max(p, 0), min(F, F + p); T = q[lo - p:hi - p].T[None] @ X[:, lo:hi]; G = l // BLK; nS = T.shape[2] - BLK + 1; g = torch.arange(G)
    M = sum(T[:, g * BLK + i, i:i + nS] for i in range(BLK)); d = M - M.mean(2, keepdim=True); d = d - d.mean(1, keepdim=True); v0 = d.pow(2).mean((1, 2)); s = v0
    for k in range(1, min(K, G - 1) + 1): s = s + 2 * (1 - k / (K + 1)) * (1 - k / G) * (d[:, :-k, :-k * BLK] * d[:, k:, k * BLK:]).mean((1, 2))
    n = nS - (G - 1) * BLK; t = d[:, g[:, None], torch.arange(n)[None] + g[:, None] * BLK].sum(1)
    return t / torch.sqrt(G * torch.maximum(s, 0.3 * v0) + 1e-6)[:, None]


def searched_excess(q, x, L, ok, shifts=range(-4, 5), top=64, stat=None):
    """search first without gradients, then differentiate only through the worst wrong scores.
    ok[i,j]: clip i and recording j share no song.  Returns (mean excess over the normal quantiles, number of tests, worst score)"""
    stat = stat or null_many
    with torch.no_grad():
        Z, W = [], []
        for i in range(len(q)):
            js = torch.nonzero(ok[i])[:, 0]
            if not len(js): continue
            for p in shifts: z = stat(q[i, :, :L[i]], x[js], p); v, c = z.flatten().topk(min(top, z.numel())); Z.append(v); W += [(i, int(js[a // z.shape[1]]), p, int(a % z.shape[1])) for a in c]; n = z.numel(); N = n if len(Z) == 1 else N + n
        Z = torch.cat(Z); v, o = Z.topk(top)
    pick = [W[a] for a in o.tolist()]; rows = {}
    for r, (i, j, p, s) in enumerate(pick): rows.setdefault((i, p), []).append((r, j, s))
    out = [None] * top
    for (i, p), a in rows.items():
        js = sorted({j for _, j, _ in a}); z = stat(q[i, :, :L[i]], x[js], p)
        for r, j, s in a: out[r] = z[js.index(j), s]
    z = torch.stack(out); k = torch.arange(1, top + 1); ref = -torch.special.ndtri(((k - 0.4) / (N + 0.2)).double()).float()
    return Fn.relu(z - ref).mean(), N, float(v[0])


# ---- Student-t version of the statistic (derivation in exp7.py), batched and differentiable
def _spread(d, w, K=8):
    """d, w [R,G,S] -> long-run variance and its degrees of freedom, one value per table"""
    R, G, S = d.shape; w = w.expand_as(d); e = d * w; c = w.sum((1, 2)); v0 = e.pow(2).sum((1, 2)) / c; s = v0; k = torch.arange(1, min(K, G - 1) + 1)
    for i in k.tolist(): s = s + 2 * (1 - i / (K + 1)) * (1 - i / G) * (e[:, :-i, :-i * BLK] * e[:, i:, i * BLK:]).sum((1, 2)) / (w[:, :-i, :-i * BLK] * w[:, i:, i * BLK:]).sum((1, 2))
    with torch.no_grad():
        n = 2 * S; L = K * BLK; ac = lambda a: torch.fft.irfft(torch.fft.rfft(a, n).abs() ** 2, n)[..., 1:L + 1].sum(1); m = ac(w).clamp(min=1); r = ac(e) / m / v0[:, None]
        nu = (c / ((1 + 2 * (r ** 2 - 1 / m).clamp(min=0).sum(1)) * (1 + 2 * ((1 - k / (K + 1)) ** 2 * (1 - k / G)).sum()))).clamp(min=5)
    return torch.maximum(s, 0.3 * v0), nu


def wallace(z, nu): return torch.sign(z) * (8 * nu + 1) / (8 * nu + 3) * torch.sqrt(nu * torch.log1p(z * z / nu) + 1e-9)


def order_t(M, home, w):
    f = w.float(); d = M - ((M * f).sum(1) / f.sum(1))[:, None]; d = d - (d * f).sum(0) / f.sum(0).clamp(min=1); s, nu = _spread(d[None], f[None]); G = len(M)
    return wallace(d[torch.arange(G), home].sum() / torch.sqrt(G * s[0] + 1e-6), nu[0])


def null_t(q, X, p):
    l = q.shape[1]; lo, hi = max(p, 0), min(F, F + p); T = q[lo - p:hi - p].T[None] @ X[:, lo:hi]; G = l // BLK; nS = T.shape[2] - BLK + 1; g = torch.arange(G)
    M = sum(T[:, g * BLK + i, i:i + nS] for i in range(BLK)); d = M - M.mean(2, keepdim=True); d = d - d.mean(1, keepdim=True); s, nu = _spread(d, torch.ones(1, G, nS))
    n = nS - (G - 1) * BLK; t = d[:, g[:, None], torch.arange(n)[None] + g[:, None] * BLK].sum(1); return wallace(t / torch.sqrt(G * s + 1e-6)[:, None], nu[:, None])


def chance_excess(N, top=64, sims=4000):
    """the excess a perfect standard normal null shows by luck alone (exact joint law of the largest order statistics, by simulation)"""
    g = torch.Generator().manual_seed(0); u = torch.cumsum(-torch.log(torch.rand(sims, top, generator=g, dtype=torch.float64)), 1) / N; k = torch.arange(1, top + 1)
    return float(Fn.relu(-torch.special.ndtri(u) + torch.special.ndtri(((k - 0.4) / (N + 0.2)).double())).mean())
