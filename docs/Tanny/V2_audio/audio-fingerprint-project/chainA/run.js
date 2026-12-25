'use strict';
const Q = new URLSearchParams(location.search), QUICK = Q.has('quick');
const CFG = QUICK ? { seeds: [1], train: 60, cat: 100, queries: 20, steps: 40 } : { seeds: [1, 2, 3, 4, 5], train: 1500, cat: 1000, queries: 200, steps: 2000 };
const CONDS = ['clean', 'pitch', 'chainA', 'chainA_snr-10', 'chainA_snr-15'];
function log(m) { document.getElementById('log').textContent += m + '\n'; document.title = m.slice(0, 60); }
const tick = () => new Promise(r => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });
const save = (name, obj) => fetch('/' + name, { method: 'POST', body: JSON.stringify(obj) });

// patch [PF x PT] from a whitened log-frequency spectrogram, frequency axis shifted by `shift` bins
function patchInto(out, at, s, t0, shift, noise) {
  let sum = 0;
  for (let f = 0; f < PF; f++) {
    const src = f - shift, j = Math.floor(src), a = src - j;
    for (let t = 0; t < PT; t++) {
      const u = Math.max(0, Math.min(s.T - 1, t0 + t)) * PF;
      let v = (j >= 0 && j < PF ? s.white[u + j] * (1 - a) : 0) + (j + 1 >= 0 && j + 1 < PF ? s.white[u + j + 1] * a : 0);
      if (noise) v += gauss() * noise;
      out[at + f * PT + t] = v; sum += v;
    }
  }
  const n = PF * PT, mean = sum / n; let sq = 0;
  for (let i = at; i < at + n; i++) { out[i] -= mean; sq += out[i] * out[i]; }
  const sd = Math.sqrt(sq / n) + 1e-3;
  for (let i = at; i < at + n; i++) out[i] /= sd;
}

function normalise(raw) {
  const e = new Float32Array(raw.length), norms = new Float32Array(raw.length / EMB);
  for (let i = 0; i < norms.length; i++) {
    let n = 0; for (let d = 0; d < EMB; d++) n += raw[i * EMB + d] ** 2;
    n = Math.sqrt(n) + 1e-8; norms[i] = n;
    for (let d = 0; d < EMB; d++) e[i * EMB + d] = raw[i * EMB + d] / n;
  }
  return { e, norms };
}
function infoNce(raw) { // rows 0..B/2-1 anchors, B/2.. positives
  const B = BATCH, H = B / 2, tau = 0.08, { e, norms } = normalise(raw), sim = new Float64Array(B * B);
  for (let i = 0; i < B; i++) for (let k = i; k < B; k++) { let s = 0; for (let d = 0; d < EMB; d++) s += e[i * EMB + d] * e[k * EMB + d]; sim[i * B + k] = sim[k * B + i] = s / tau; }
  const coef = new Float64Array(B * B); let loss = 0;
  for (let i = 0; i < B; i++) {
    const j = (i + H) % B; let mx = -1e9, Z = 0;
    for (let k = 0; k < B; k++) if (k !== i) mx = Math.max(mx, sim[i * B + k]);
    for (let k = 0; k < B; k++) if (k !== i) Z += Math.exp(sim[i * B + k] - mx);
    for (let k = 0; k < B; k++) if (k !== i) {
      const p = Math.exp(sim[i * B + k] - mx) / Z, c = (p - (k === j ? 1 : 0)) / tau;
      coef[i * B + k] += c; coef[k * B + i] += c;
      if (k === j) loss -= Math.log(p + 1e-9);
    }
  }
  const grad = new Float32Array(B * EMB), ge = new Float64Array(EMB);
  for (let i = 0; i < B; i++) {
    ge.fill(0);
    for (let k = 0; k < B; k++) { const c = coef[i * B + k]; if (c) for (let d = 0; d < EMB; d++) ge[d] += c * e[k * EMB + d]; }
    let dot = 0; for (let d = 0; d < EMB; d++) dot += ge[d] * e[i * EMB + d];
    for (let d = 0; d < EMB; d++) grad[i * EMB + d] = (ge[d] - dot * e[i * EMB + d]) / norms[i];
  }
  return { grad, loss: loss / B };
}

async function train(clips, weights, pitchAug, label) {
  const net = new GpuNet(weights), H = BATCH / 2, input = new Float32Array(BATCH * PF * PT);
  let acc = 0, n = 0, gpuMs = 0;
  for (let it = 0; it < CFG.steps; it++) {
    const picked = new Set();
    while (picked.size < Math.min(H, clips.length)) picked.add(ri(clips.length));
    const ids = [...picked];
    for (let b = 0; b < H; b++) {
      const s = clips[ids[b % ids.length]], t = ri(s.T - PT);
      patchInto(input, b * PF * PT, s, t, 0, 0);
      patchInto(input, (b + H) * PF * PT, s, t + ri(9) - 4, pitchAug ? uni(-4.5, 4.5) : 0, uni(0, 0.6));
    }
    const t0 = performance.now();
    const raw = await net.forward(input);
    const { grad, loss } = infoNce(raw);
    net.backward(grad, it < CFG.steps * 0.7 ? 1e-3 : 2.5e-4);
    gpuMs += performance.now() - t0;
    acc += loss; n++;
    if ((it + 1) % Math.max(1, CFG.steps / 5 | 0) === 0) { log(`${label} step ${it + 1}/${CFG.steps} loss ${(acc / n).toFixed(3)} (${(gpuMs / (it + 1)).toFixed(1)} ms/step)`); acc = 0; n = 0; }
  }
  return { net, msPerStep: gpuMs / CFG.steps };
}

// embed many patches in batches of BATCH; jobs = [spec, t0, shift]
async function embedAll(net, jobs) {
  const out = new Float32Array(jobs.length * EMB), input = new Float32Array(BATCH * PF * PT);
  for (let at = 0; at < jobs.length; at += BATCH) {
    const n = Math.min(BATCH, jobs.length - at);
    for (let i = 0; i < n; i++) patchInto(input, i * PF * PT, jobs[at + i][0], jobs[at + i][1], jobs[at + i][2], 0);
    const { e } = normalise(await net.forward(input));
    out.set(e.subarray(0, n * EMB), at * EMB);
  }
  return out;
}
const SHIFTS = [-4, -3, -2, -1, 0, 1, 2, 3, 4];
const positions = T => { const p = []; for (let t = 0; t + PT <= T; t += 8) p.push(t); return p; };
async function cnnEval(net, catalog, queries) {
  const rp = positions(catalog[0].T), qp = positions(queries.clean[0].spec.T);
  const ref = await embedAll(net, catalog.flatMap(s => rp.map(t => [s, t, 0])));
  const N = catalog.length, cb = buf(ref.length, ref), qb = buf(SHIFTS.length * qp.length * EMB), rb = buf(N * 2), u = ubuf(new Uint32Array([N, rp.length, qp.length, EMB]));
  const bg = bind('matchE', [u, cb, qb, rb]);
  const res = {};
  for (const c of CONDS) {
    const qs = queries[c], per = SHIFTS.length * qp.length * EMB;
    const emb = await embedAll(net, qs.flatMap(q => SHIFTS.flatMap(sh => qp.map(t => [q.spec, t, sh]))));
    let plain = 0, search = 0;
    for (let qi = 0; qi < qs.length; qi++) {
      dev.queue.writeBuffer(qb, 0, emb.subarray(qi * per, (qi + 1) * per));
      const e = dev.createCommandEncoder(); run(e, 'matchE', bg, N); dev.queue.submit([e.finish()]);
      const r = await read(rb, N * 2);
      let a = -1e9, ia = -1, b = -1e9, ib = -1;
      for (let n = 0; n < N; n++) { if (r[2 * n] > a) { a = r[2 * n]; ia = n; } if (r[2 * n + 1] > b) { b = r[2 * n + 1]; ib = n; } }
      plain += ia === qs[qi].id; search += ib === qs[qi].id;
    }
    res[c] = { plain: 100 * plain / qs.length, search: 100 * search / qs.length };
  }
  for (const x of [cb, qb, rb, u]) x.destroy();
  return res;
}
function makeQueries(audio) {
  const q = Object.fromEntries(CONDS.map(c => [c, []]));
  const ids = audio.map((_, i) => i);
  for (let i = 0; i < CFG.queries; i++) {
    const id = ids.splice(ri(ids.length), 1)[0];
    const start = ri((REF_SEC - Q_SEC) * SR), x = audio[id].slice(start, start + Q_SEC * SR);
    const semi = (rnd() < 0.5 ? -1 : 1) * uni(1, 2), p = 2 ** (semi / 12), gains = [uni(-6, 6), uni(-6, 6), uni(-6, 6)];
    const a = pitchEq(x, p, gains);
    const v = { clean: x, pitch: pitchEq(x, p, [0, 0, 0]), chainA: a, 'chainA_snr-10': addNoise(a, -10), 'chainA_snr-15': addNoise(a, -15) };
    for (const c of CONDS) q[c].push({ id, semi, spec: features(v[c]) });
  }
  return q;
}

async function dspEval(catalog, queries) {
  const N = catalog.length, Tr = catalog[0].T, Tq = queries.clean[0].spec.T;
  const cat = new Float32Array(N * Tr * F); catalog.forEach((s, i) => cat.set(matchFeat(s), i * Tr * F));
  const cb = buf(cat.length, cat), qb = buf(Tq * F), rb = buf(N * 9), ab = buf(N * 9 * (Tr - Tq + 1)), u = ubuf(new Uint32Array([N, Tr, Tq, F]));
  const bg = bind('match', [u, cb, qb, ab]), bg2 = bind('matchMax', [u, ab, rb]);
  const res = {}; let ms = 0, count = 0, cpu = null;
  for (const c of CONDS) {
    let m1 = 0, plain = 0, search = 0;
    for (const q of queries[c]) {
      const t0 = performance.now(), qm = matchFeat(q.spec);
      dev.queue.writeBuffer(qb, 0, qm);
      const e = dev.createCommandEncoder(); run(e, 'match', bg, N * 9 * (Tr - Tq + 1)); run(e, 'matchMax', bg2, N * 9); dev.queue.submit([e.finish()]);
      const r = await read(rb, N * 9);
      ms += performance.now() - t0; count++;
      let b0 = -1e9, i0 = -1, b = -1e9, i = -1, bm = -1e9, im = -1;
      for (let n = 0; n < N; n++) {
        if (r[n * 9 + 4] > b0) { b0 = r[n * 9 + 4]; i0 = n; }
        for (let s = 0; s < 9; s++) if (r[n * 9 + s] > b) { b = r[n * 9 + s]; i = n; }
        let v = 0; for (let d = 0; d < MELN; d++) v += q.spec.mel[d] * catalog[n].mel[d];
        if (v > bm) { bm = v; im = n; }
      }
      m1 += im === q.id; plain += i0 === q.id; search += i === q.id;
      if (!cpu) cpu = cpuMatch(cat, qm, N, Tr, Tq, r);
    }
    res[c] = { m1: 100 * m1 / queries[c].length, plain: 100 * plain / queries[c].length, search: 100 * search / queries[c].length };
  }
  for (const b of [cb, qb, rb, ab, u]) b.destroy();
  return { res, gpuMsPerQuery: ms / count, cpu };
}
// time the same matching in plain JS on 10 catalog tracks and check it agrees with the shader
function cpuMatch(cat, q, N, Tr, Tq, gpu) {
  const n10 = Math.min(10, N); let worst = 0; const t0 = performance.now();
  for (let n = 0; n < n10; n++) for (let s = 0; s < 9; s++) {
    const sh = s - 4, lo = Math.max(0, -sh), hi = Math.min(F, F - sh); let best = -1e9;
    for (let off = 0; off <= Tr - Tq; off++) { let v = 0; for (let t = 0; t < Tq; t++) { const a = t * F, c = (n * Tr + off + t) * F; for (let f = lo; f < hi; f++) v += q[a + f] * cat[c + f + sh]; } if (v > best) best = v; }
    worst = Math.max(worst, Math.abs(best / Tq - gpu[n * 9 + s]));
  }
  return { msPerQuery: (performance.now() - t0) * N / n10, maxDiff: worst };
}

async function checkNet() {
  seedRng(99);
  const w = initWeights(), x = Float32Array.from({ length: BATCH * PF * PT }, gauss), g = Float32Array.from({ length: BATCH * EMB }, () => gauss() * 0.1);
  const t0 = performance.now(); const c = cpuStep(w, x, g); const cpuMs = performance.now() - t0;
  const net = new GpuNet(w);
  const rel = (a, b) => { let d = 0, s = 0; for (let i = 0; i < a.length; i++) { d += (a[i] - b[i]) ** 2; s += b[i] ** 2; } return Math.sqrt(d / (s + 1e-12)); };
  const out = await net.forward(x); net.backward(g, 0);
  const grads = await net.grads();
  const ref = c.grads.flatMap(l => [l.k, l.b]);
  const errs = grads.map((a, i) => rel(a, ref[i]));
  await net.forward(x); // warm
  let t = performance.now();
  for (let i = 0; i < 20; i++) { await net.forward(x); net.backward(g, 1e-4); }
  await read(net.par[0].b.w, 16);
  const gpuMs = (performance.now() - t) / 20;
  net.destroy();
  return { cpuMsPerStep: cpuMs, gpuMsPerStep: gpuMs, outputRelErr: rel(out, c.out), maxGradRelErr: Math.max(...errs) };
}

async function main() {
  const gpu = await initGpu(); log('GPU: ' + gpu);
  const check = await checkNet(); log('net check ' + JSON.stringify(check));
  if (!(check.outputRelErr < 1e-3 && check.maxGradRelErr < 1e-2)) { log('FAILED: shaders disagree with CPU'); return; }
  const all = { config: CFG, gpu, check, seeds: [] };
  for (const seed of CFG.seeds) {
    const t0 = performance.now(), el = () => ((performance.now() - t0) / 1000).toFixed(0) + 's';
    seedRng(seed * 1000);
    const clips = [];
    for (let i = 0; i < CFG.train; i++) { clips.push(features(track())); if (i % 50 === 0) await tick(); }
    const audio = [], catalog = [];
    for (let i = 0; i < CFG.cat; i++) { audio.push(track()); catalog.push(features(audio[i])); if (i % 50 === 0) await tick(); }
    const queries = makeQueries(audio);
    log(`seed ${seed} data ready ${el()}`);
    const dsp = await dspEval(catalog, queries);
    log(`seed ${seed} matching ${el()} ` + JSON.stringify(dsp));
    const row = { seed, dsp };
    for (const [name, aug] of [['cnn_noaug', false], ['cnn_pitchaug', true]]) {
      seedRng(seed * 7777 + 5);
      const { net, msPerStep } = await train(clips, initWeights(), aug, `seed ${seed} ${name}`);
      row[name] = { res: await cnnEval(net, catalog, queries), msPerStep };
      net.destroy();
      log(`seed ${seed} ${name} ${el()} ` + JSON.stringify(row[name].res));
    }
    row.seconds = (performance.now() - t0) / 1000;
    all.seeds.push(row);
    await save(QUICK ? 'results_quick.json' : 'results.json', all);
  }
  log('DONE');
}
main().catch(e => log('ERROR ' + (e.stack || e)));
