// Lightweight pitch-invariant search: peak-triplet index + verification of a few candidates.
// Single thread, lowest priority, no GPU.  Usage: node light.js <seed> [dev]
'use strict';
const fs = require('fs'), os = require('os'), vm = require('vm'), path = require('path');
os.setPriority(os.constants.priority.PRIORITY_LOW);
vm.runInThisContext(fs.readFileSync(path.join(__dirname, 'audio.js'), 'utf8'));

const SEED = +process.argv[2] || 1, DEV = process.argv[3] === 'dev';
// same sizes and random sequence as the GPU run, so seeds 1 and 2 are the identical data
const CFG = DEV ? { train: 0, cat: 300, queries: 100 } : { train: 1500, cat: 1000, queries: 200 };
const CONDS = ['clean', 'pitch', 'chainA', 'chainA_snr-10', 'chainA_snr-15'];
const PER_SEC = +(process.env.PER_SEC || 30), FAN = +(process.env.FAN || 5), TOP = +(process.env.TOP || 50), K = +(process.env.K || 300), TAU = +(process.env.TAU || 0.7);

function peaks(s) {
  const c = [];
  for (let t = 0; t < s.T; t++) for (let f = 1; f < F - 1; f++) {
    const v = s.white[t * F + f];
    if (v < 0.7) continue;
    let ok = true;
    for (let dt = -3; ok && dt <= 3; dt++) { const u = t + dt; if (u < 0 || u >= s.T) continue; for (let g = Math.max(0, f - 3); g <= Math.min(F - 1, f + 3); g++) if (s.white[u * F + g] > v) { ok = false; break; } }
    if (!ok) continue;
    const a = s.white[t * F + f - 1], b = s.white[t * F + f + 1], d = a - 2 * v + b; // sub-bin frequency
    c.push({ t, f: f + (d < 0 ? 0.5 * (a - b) / d : 0), v });
  }
  const win = Math.round(SR / HOP), by = new Map(), out = [];
  for (const p of c) { const k = p.t / win | 0; if (!by.has(k)) by.set(k, []); by.get(k).push(p); }
  for (const l of by.values()) out.push(...l.sort((x, y) => y.v - x.v).slice(0, PER_SEC));
  return out.sort((x, y) => x.t - y.t);
}
// hashes use only frequency DIFFERENCES on a log axis, which a pitch shift leaves unchanged
function triplets(p, emit) {
  for (let i = 0; i < p.length; i++) {
    const a = p[i], z = [];
    for (let j = i + 1; j < p.length && p[j].t - a.t <= 40; j++) if (p[j].t > a.t && Math.abs(p[j].f - a.f) <= 30) z.push(p[j]);
    z.sort((x, y) => y.v - x.v); z.length = Math.min(z.length, FAN);
    z.sort((x, y) => x.t - y.t);
    for (let j = 0; j < z.length; j++) for (let k = j + 1; k < z.length; k++)
      emit(Math.round(z[j].f - a.f), (z[j].t - a.t) >> 1, Math.round(z[k].f - a.f), (z[k].t - a.t) >> 1, a);
  }
}
const key = (d1, t1, d2, t2) => (((d1 + 32) * 32 + t1) * 64 + d2 + 32) * 32 + t2;

function buildIndex(catalog) {
  const map = new Map(); let n = 0;
  catalog.forEach((s, id) => triplets(peaks(s), (d1, t1, d2, t2, a) => {
    const k = key(d1, t1, d2, t2); let l = map.get(k); if (!l) map.set(k, l = []); l.push(id, a.t, a.f); n++;
  }));
  return { map, n };
}
function lookup(index, q) {
  const votes = new Map(); // (track, time offset, pitch offset) -> count
  triplets(peaks(q), (d1, t1, d2, t2, a) => {
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) {
      const l = index.map.get(key(d1 + x, t1, d2 + y, t2)); if (!l) continue;
      for (let i = 0; i < l.length; i += 3) {
        const off = l[i + 1] - a.t, sh = Math.round(l[i + 2] - a.f);
        if (off < -2 || sh < -5 || sh > 5) continue;
        const k = l[i] * 8192 + (off + 4) * 16 + sh + 5;
        votes.set(k, (votes.get(k) || 0) + 1);
      }
    }
  });
  const best = new Map();
  for (const [k, c] of votes) { const id = k / 8192 | 0, r = k % 8192; const b = best.get(id); if (!b || c > b.c) best.set(id, { id, c, off: (r / 16 | 0) - 4, sh: r % 16 - 5 }); }
  return [...best.values()].sort((a, b) => b.c - a.c).slice(0, TOP);
}
// compare spectrograms only around the offset and pitch the index proposed
function verify(cands, qm, Tq, refs, Tr) {
  let best = -1e9, id = -1;
  for (const c of cands) {
    const r = refs[c.id];
    for (let off = Math.max(0, c.off - 2); off <= Math.min(Tr - Tq, c.off + 2); off++) for (let sh = c.sh - 1; sh <= c.sh + 1; sh++) {
      let v = 0; const lo = Math.max(0, -sh), hi = Math.min(F, F - sh);
      for (let t = 0; t < Tq; t++) { const a = t * F, b = (off + t) * F + sh; for (let f = lo; f < hi; f++) v += qm[a + f] * r[b + f]; }
      if (v > best) { best = v; id = c.id; }
    }
  }
  return { id, v: best / Tq };
}

// fallback for unsure queries: score EVERY track, but only at the K strongest points of the query
function sparse(qm, Tq, refs, Tr) {
  const pts = [];
  for (let i = 0; i < Tq * F; i++) if (qm[i] > 0) pts.push(i);
  pts.sort((a, b) => qm[b] - qm[a]); pts.length = Math.min(K, pts.length);
  const by = [];
  for (let sh = -4; sh <= 4; sh++) {
    const l = pts.filter(i => i % F + sh >= 0 && i % F + sh < F);
    by.push({ sh, at: Int32Array.from(l, i => i + sh), w: Float32Array.from(l, i => qm[i]) });
  }
  const best = [];
  for (let id = 0; id < refs.length; id++) {
    const r = refs[id]; let b = -1e9, bo = 0, bs = 0;
    for (const { sh, at, w } of by) for (let off = 0; off <= Tr - Tq; off++) {
      const base = off * F; let v = 0;
      for (let i = 0; i < at.length; i++) v += w[i] * r[base + at[i]];
      if (v > b) { b = v; bo = off; bs = sh; }
    }
    best.push({ id, c: b, off: bo, sh: bs });
  }
  return best.sort((a, b) => b.c - a.c).slice(0, 10);
}

const start = process.cpuUsage(), wall = Date.now();
seedRng(SEED * 1000);
for (let i = 0; i < CFG.train; i++) track(); // consume the same random numbers as the GPU run's training clips
const audio = [], catalog = [];
for (let i = 0; i < CFG.cat; i++) { audio.push(track()); catalog.push(features(audio[i])); }
const q = Object.fromEntries(CONDS.map(c => [c, []])), ids = audio.map((_, i) => i);
for (let i = 0; i < CFG.queries; i++) {
  const id = ids.splice(ri(ids.length), 1)[0];
  const s0 = ri((REF_SEC - Q_SEC) * SR), x = audio[id].slice(s0, s0 + Q_SEC * SR);
  const semi = (rnd() < 0.5 ? -1 : 1) * uni(1, 2), p = 2 ** (semi / 12), gains = [uni(-6, 6), uni(-6, 6), uni(-6, 6)];
  const a = pitchEq(x, p, gains);
  const v = { clean: x, pitch: pitchEq(x, p, [0, 0, 0]), chainA: a, 'chainA_snr-10': addNoise(a, -10), 'chainA_snr-15': addNoise(a, -15) };
  for (const c of CONDS) q[c].push({ id, spec: features(v[c]) });
}
const t0 = performance.now();
const mem = () => { const m = process.memoryUsage(); return m.heapUsed + m.arrayBuffers; }, m0 = mem();
const index = buildIndex(catalog), refs = catalog.map(matchFeat);
const searchMB = (mem() - m0) / 1e6;
const buildMs = performance.now() - t0;
const res = {}; let lookupMs = 0, verifyMs = 0, sparseMs = 0, n = 0, nSparse = 0; const conf = {};
for (const c of CONDS) {
  let h = 0, hv = 0, hc = 0, fell = 0; const sc = [];
  for (const x of q[c]) {
    let t = performance.now(); const cands = lookup(index, x.spec); lookupMs += performance.now() - t;
    t = performance.now(); const qm = matchFeat(x.spec); let r = verify(cands, qm, x.spec.T, refs, catalog[0].T); verifyMs += performance.now() - t;
    h += cands.length > 0 && cands[0].id === x.id; hv += r.id === x.id; n++; sc.push([r.v, r.id === x.id]);
    if (r.v < TAU) {
      t = performance.now(); const s = verify(sparse(qm, x.spec.T, refs, catalog[0].T), qm, x.spec.T, refs, catalog[0].T); sparseMs += performance.now() - t;
      if (s.v > r.v) r = s; fell++; nSparse++;
    }
    hc += r.id === x.id;
  }
  res[c] = { index: 100 * h / q[c].length, indexVerify: 100 * hv / q[c].length, cascade: 100 * hc / q[c].length, fallbackPct: 100 * fell / q[c].length };
  const ok = sc.filter(s => s[1]).map(s => s[0]).sort((a, b) => a - b), bad = sc.filter(s => !s[1]).map(s => s[0]).sort((a, b) => a - b);
  conf[c] = { okP05: ok[ok.length * 0.05 | 0], okMedian: ok[ok.length >> 1], wrongP95: bad[bad.length * 0.95 | 0] };
}
if (DEV) console.log(JSON.stringify(conf));
const cpu = process.cpuUsage(start);
const out = { seed: SEED, cfg: CFG, params: { PER_SEC, FAN, TOP, K, TAU }, res, msPerQuery: { lookup: lookupMs / n, verify: verifyMs / n, perFallback: nSparse ? sparseMs / nSparse : 0, average: (lookupMs + verifyMs + sparseMs) / n }, indexBuildSec: buildMs / 1000,
  hashes: index.n, searchMB, rssMB: process.memoryUsage().rss / 1e6, cpuSec: (cpu.user + cpu.system) / 1e6, wallSec: (Date.now() - wall) / 1000 };
console.log(JSON.stringify(out));
if (!DEV) fs.writeFileSync(path.join(__dirname, `light_${SEED}.json`), JSON.stringify(out));
