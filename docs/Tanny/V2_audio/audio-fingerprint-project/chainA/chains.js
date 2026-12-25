// Chains B and C with the lightweight method, plus a speed search for stretched queries.
// Usage: node chainA/chains.js <seed> [dev]
'use strict';
// reuse everything in light.js above its main program
const src = require('fs').readFileSync(require('path').join(__dirname, 'light.js'), 'utf8');
new Function('require', '__dirname', 'process', src.slice(0, src.indexOf('const start = process.cpuUsage()')) + main.toString() + '\nmain();')(require, __dirname, process);

function main() {
  const RATES = Array.from({ length: 11 }, (_, i) => 0.8 + 0.04 * i);
  const names = ['clean', 'chainA', 'chainB', 'chainC'];
  // slow down without changing pitch: shift pitch up, then play slower
  const stretch = (x, rate) => {
    const y = pitchEq(x, 1 / rate, [0, 0, 0]);
    return Float32Array.from({ length: Math.floor(x.length / rate) }, (_, i) => { const t = i * rate, j = Math.floor(t), a = t - j; return y[j] * (1 - a) + (y[j + 1] || 0) * a; });
  };
  const overdrive = x => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return x.map(v => Math.max(-0.5, Math.min(0.5, 2 * v / m))); };
  const warp = (s, rate) => {
    const T = Math.floor((s.T - 1) * rate) + 1, white = new Float32Array(T * F);
    for (let t = 0; t < T; t++) { const u = t / rate, j = Math.floor(u), a = u - j, k = Math.min(s.T - 1, j + 1); for (let f = 0; f < F; f++) white[t * F + f] = s.white[j * F + f] * (1 - a) + s.white[k * F + f] * a; }
    return { T, white };
  };

  seedRng(SEED * 1000);
  for (let i = 0; i < CFG.train; i++) track();
  const audio = [], catalog = [];
  for (let i = 0; i < CFG.cat; i++) { audio.push(track()); catalog.push(features(audio[i])); }
  const q = Object.fromEntries(names.map(c => [c, []])), ids = audio.map((_, i) => i);
  for (let i = 0; i < CFG.queries; i++) {
    const id = ids.splice(ri(ids.length), 1)[0];
    const s0 = ri((REF_SEC - Q_SEC) * SR), x = audio[id].slice(s0, s0 + Q_SEC * SR);
    const semi = rnd() < 0.5 ? -1.5 : 1.5, gains = [uni(-6, 6), uni(-6, 6), uni(-6, 6)];
    const v = { clean: x, chainA: pitchEq(x, 2 ** (semi / 12), gains), chainB: stretch(x, 0.85), chainC: addNoise(overdrive(x), 10) };
    for (const c of names) q[c].push({ id, spec: features(v[c]) });
  }
  const index = buildIndex(catalog), refs = catalog.map(matchFeat), Tr = catalog[0].T;

  const fast = spec => { const qm = matchFeat(spec), r = verify(lookup(index, spec), qm, spec.T, refs, Tr); return { id: r.id, v: r.v, qm, spec }; };
  const full = a => { const s = verify(sparse(a.qm, a.spec.T, refs, Tr), a.qm, a.spec.T, refs, Tr); return s.v > a.v ? s : a; };
  const res = {};
  for (const c of names) {
    let base = 0, plain = 0, speed = 0, ms1 = 0, ms2 = 0;
    for (const x of q[c]) {
      let t = performance.now();
      let a = fast(x.spec); plain += (a.v < TAU ? full(a) : a).id === x.id;
      ms1 += performance.now() - t; t = performance.now();
      const all = RATES.map(r => fast(warp(x.spec, r))).sort((p, r) => r.v - p.v);
      let best = all[0];
      if (best.v < TAU) for (const cand of all.slice(0, 3)) { const s = full(cand); if (s.v > best.v) best = s; }
      speed += best.id === x.id; ms2 += performance.now() - t;
      let bm = -1e9, im = -1;
      catalog.forEach((s, n) => { let v = 0; for (let d = 0; d < MELN; d++) v += x.spec.mel[d] * s.mel[d]; if (v > bm) { bm = v; im = n; } });
      base += im === x.id;
    }
    const n = q[c].length;
    res[c] = { baseline: 100 * base / n, light: 100 * plain / n, lightSpeedSearch: 100 * speed / n, msLight: Math.round(ms1 / n), msSpeedSearch: Math.round(ms2 / n) };
    console.log(c, JSON.stringify(res[c]));
  }
  if (!DEV) require('fs').writeFileSync(require('path').join(__dirname, `chains_${SEED}.json`), JSON.stringify({ seed: SEED, cfg: CFG, rates: RATES, res }));
}
