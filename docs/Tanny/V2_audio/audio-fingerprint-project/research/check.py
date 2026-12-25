"""Fast check of a network on 256 pairs it never trained on (1-2 min instead of a full search over 30-minute recordings).
power: statistic of true airings.   null: statistic of wrong clips, compared with the standard normal the formula threshold relies on.
python check.py <net name> ..."""
import sys, glob
import numpy as np, torch
import net


def report(m, Q, X, P, L, J, nv=256, shifts=(-3, 0, 3)):
    m.eval(); z, zz = [], []
    with torch.no_grad():
        for s in range(0, nv, 32):
            ix = np.arange(s, min(nv, s + 32)); q, x = (m(torch.from_numpy(a[ix].astype("float32"))[:, None])[:, 0] for a in (Q, X))
            for a, i in enumerate(ix):
                z.append(float(net.order_t(*net.table(q[a], x[a], int(P[i]), int(L[i])))))
                js = [b for b, j in enumerate(ix) if J[i][0] not in J[j]][:12]                # recordings without the clip's song
                for p in shifts: zz.append(net.null_t(q[a, :, :int(L[i])], x[js], p).flatten())
    m.train(); z = np.array(z); zz = torch.cat(zz).numpy(); tail = {3.0: 1.3499e-3, 4.0: 3.1671e-5, 4.5: 3.3977e-6}
    r = " ".join(f"{(zz > c).mean() / t:.1f}" for c, t in tail.items())
    return f"wrong/normal at 3|4|4.5: {r}  max {zz.max():.1f} of {len(zz):.0e} | true z 10% {np.quantile(z, .1):.1f} 25% {np.quantile(z, .25):.1f} median {np.median(z):.1f} over 6.09 {(z > 6.09).mean():.3f}"


if __name__ == "__main__":
    torch.set_num_threads(2); from pathlib import Path; D = Path(__file__).resolve().parent.parent / "data"
    Z = np.load(D / "pairs" / "j0.npz"); a = [Z[k] for k in "QXPLJ"]                        # the first 256 pairs are never trained on
    for n in sys.argv[1:]:
        m = net.Net(even=n == "even") if n in ("white", "even") else net.load(D / "nets" / f"{n}.pt")
        print(f"{n:9s}", report(m, *a), flush=True)