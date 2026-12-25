// Pilot: ad-spot detection on synthetic audio. Usage: node pilot.js <seed> [quick]
'use strict';
const fs = require('fs');
const path = require('path');
const SEED = +process.argv[2] || 1;
const QUICK = process.argv[3] === 'quick';

let _s = SEED * 7919 + 17;
function rnd() { _s |= 0; _s = _s + 0x6D2B79F5 | 0; let t = Math.imul(_s ^ _s >>> 15, 1 | _s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
const uni = (a, b) => a + rnd() * (b - a);
const ri = n => Math.floor(rnd() * n);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

// ---------------- synthetic audio ----------------
const SR = 8000, HOP = 256, WIN = 512, BINS = 256, MELS = 32, PW = 48;
const SPOT_SEC = 8, SPOT_N = SPOT_SEC * SR;

function rms(x) { let e = 0; for (const v of x) e += v * v; return Math.sqrt(e / x.length) + 1e-9; }
function norm(x, r = 0.1) { const g = r / rms(x); for (let i = 0; i < x.length; i++) x[i] *= g; return x; }

function resonator(x, f, bw) {
  const r = Math.exp(-Math.PI * bw / SR), c = 2 * r * Math.cos(2 * Math.PI * f / SR), d = -r * r;
  let y1 = 0, y2 = 0; const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) { const y = (1 - r) * x[i] + c * y1 + d * y2; out[i] = y; y2 = y1; y1 = y; }
  return out;
}
const VOWELS = [[730, 1090, 2440], [270, 2290, 3010], [300, 870, 2240], [530, 1840, 2480], [570, 840, 2410], [660, 1720, 2410], [440, 1020, 2240]];
const speaker = () => ({ f0: uni(95, 230), scale: uni(0.85, 1.18) });
function speech(n, spk) {
  const out = new Float32Array(n);
  let i = 0, phase = 0;
  while (i < n) {
    if (rnd() < 0.08) { i += Math.floor(uni(0.15, 0.5) * SR); continue; }
    const len = Math.min(n - i, Math.floor(uni(0.09, 0.28) * SR));
    if (len <= 0) break;
    const src = new Float32Array(len);
    const f0a = spk.f0 * uni(0.8, 1.25), f0b = spk.f0 * uni(0.8, 1.25);
    const fric = Math.floor(rnd() < 0.4 ? uni(0.02, 0.06) * SR : 0);
    for (let k = 0; k < len; k++) {
      if (k < fric) { src[k] = gauss() * 0.15; continue; }
      phase += (f0a + (f0b - f0a) * k / len) / SR;
      if (phase >= 1) { phase -= 1; src[k] = 1; }
      src[k] += gauss() * 0.01;
    }
    const v = VOWELS[ri(VOWELS.length)];
    const a = resonator(src, v[0] * spk.scale, 80), b = resonator(src, v[1] * spk.scale, 100), c = resonator(src, v[2] * spk.scale, 150);
    const amp = uni(0.5, 1);
    for (let k = 0; k < len; k++) out[i + k] = amp * Math.sin(Math.PI * (k + 0.5) / len) ** 0.6 * (a[k] + 0.6 * b[k] + 0.35 * c[k]);
    i += len;
  }
  return out;
}
function music(n) {
  const out = new Float32Array(n);
  const root = uni(130, 260), scale = [0, 2, 4, 5, 7, 9, 11, 12, 14, 16], step = uni(0.18, 0.4), nh = 2 + ri(4);
  for (let t = 0; t < n; t += Math.floor(step * SR)) {
    for (let v = 0; v < 1 + ri(3); v++) {
      const f = root * 2 ** ((scale[ri(scale.length)] + (v ? 12 : 0)) / 12);
      const len = Math.min(n - t, Math.floor(step * SR * uni(1, 2.2)));
      const amp = uni(0.4, 1), dec = uni(2, 7);
      for (let h = 1; h <= nh && f * h < 3800; h++) {
        const w = 2 * Math.PI * f * h / SR, ph = rnd() * 6.28;
        for (let k = 0; k < len; k++) out[t + k] += amp / h * Math.exp(-dec * k / SR) * Math.min(1, k / 80) * Math.sin(w * k + ph);
      }
    }
  }
  return out;
}
function gameNoise(n) {
  const out = new Float32Array(n); let lp = 0; const a = uni(0.2, 0.9);
  for (let i = 0; i < n; i++) { lp += a * (gauss() - lp); out[i] = lp * 0.3; }
  for (let k = 0; k < n / SR * 2; k++) { // random bursts and sweeps
    const s = ri(n), len = Math.min(n - s, Math.floor(uni(0.03, 0.3) * SR)), f0 = uni(150, 3000), f1 = uni(150, 3000), noisy = rnd() < 0.5;
    let ph = 0;
    for (let j = 0; j < len; j++) { ph += 2 * Math.PI * (f0 + (f1 - f0) * j / len) / SR; out[s + j] += Math.exp(-4 * j / len) * (noisy ? gauss() : Math.sin(ph)) * 1.5; }
  }
  return out;
}
function mix(parts) { const out = new Float32Array(parts[0][0].length); for (const [x, g] of parts) for (let i = 0; i < out.length; i++) out[i] += x[i] * g; return out; }
function makeSpot(spk) {
  spk = spk || speaker();
  const kind = rnd();
  let x;
  if (kind < 0.25) x = norm(speech(SPOT_N, spk));
  else if (kind < 0.5) x = norm(music(SPOT_N));
  else x = mix([[norm(speech(SPOT_N, spk)), 1], [norm(music(SPOT_N)), uni(0.4, 0.9)]]);
  return { audio: norm(x), spk, kind: kind < 0.25 ? 'voice' : kind < 0.5 ? 'music' : 'mixed' };
}
// host talk + game sound (+ sometimes unrelated music)
function interference(n) {
  const x = mix([[norm(speech(n, speaker())), 1], [norm(gameNoise(n)), uni(0.3, 0.8)], [norm(music(n)), rnd() < 0.4 ? uni(0.2, 0.6) : 0]]);
  return norm(x);
}
// playback channel: gain, one-pole lowpass, soft clip
function channel(x) {
  const g = uni(0.5, 1.6), a = uni(0.55, 1), out = new Float32Array(x.length); let lp = 0;
  for (let i = 0; i < x.length; i++) { lp += a * (x[i] - lp); out[i] = Math.tanh(lp * g * 2) / 2; }
  return norm(out);
}

// ---------------- features ----------------
const HANN = Float64Array.from({ length: WIN }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / WIN));
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) { let cr = 1, ci = 0; for (let k = 0; k < len / 2; k++) { const a = i + k, b = a + len / 2, vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr; re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi; const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr; } }
  }
}
const mel = f => 2595 * Math.log10(1 + f / 700), imel = m => 700 * (10 ** (m / 2595) - 1);
const FB = (() => { const lo = mel(80), hi = mel(4000), pts = Array.from({ length: MELS + 2 }, (_, i) => imel(lo + (hi - lo) * i / (MELS + 1)) / (SR / WIN)); return Array.from({ length: MELS }, (_, m) => { const w = []; for (let k = 0; k < BINS; k++) { const v = Math.max(0, Math.min((k - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - k) / (pts[m + 2] - pts[m + 1]))); if (v > 0) w.push([k, v]); } if (!w.length) w.push([Math.round(pts[m + 1]), 1]); return w; }); })();
function spec(x) {
  const T = Math.floor((x.length - WIN) / HOP) + 1, mag = new Float32Array(T * BINS), lm = new Float32Array(T * MELS), re = new Float64Array(WIN), im = new Float64Array(WIN);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < WIN; i++) { re[i] = x[t * HOP + i] * HANN[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < BINS; k++) mag[t * BINS + k] = Math.log(Math.hypot(re[k], im[k]) + 1e-5);
    for (let m = 0; m < MELS; m++) { let e = 0; for (const [k, w] of FB[m]) e += w * (re[k] * re[k] + im[k] * im[k]); lm[t * MELS + m] = Math.log(e + 1e-6); }
  }
  return { T, mag, lm };
}
function peaks(s, perSec = 30) {
  const { T, mag } = s, cand = [];
  for (let t = 0; t < T; t++) for (let f = 2; f < BINS - 1; f++) {
    const v = mag[t * BINS + f];
    let ok = true;
    for (let dt = -4; ok && dt <= 4; dt++) { const u = t + dt; if (u < 0 || u >= T) continue; for (let df = -6; df <= 6; df++) { const g = f + df; if (g >= 0 && g < BINS && mag[u * BINS + g] > v) { ok = false; break; } } }
    if (ok) cand.push([t, f, v]);
  }
  const block = Math.round(SR / HOP), out = [], by = new Map();
  for (const p of cand) { const b = Math.floor(p[0] / block); if (!by.has(b)) by.set(b, []); by.get(b).push(p); }
  for (const l of by.values()) { l.sort((a, b) => b[2] - a[2]); out.push(...l.slice(0, perSec)); }
  return out;
}
// patch of PW frames, per-patch standardised
function patch(lm, T, t0) {
  const p = new Float32Array(MELS * PW);
  let sum = 0;
  for (let t = 0; t < PW; t++) { const u = Math.max(0, Math.min(T - 1, t0 + t)); for (let m = 0; m < MELS; m++) { const v = lm[u * MELS + m]; p[m * PW + t] = v; sum += v; } }
  const mean = sum / p.length; let sq = 0;
  for (let i = 0; i < p.length; i++) { p[i] -= mean; sq += p[i] * p[i]; }
  const sd = Math.sqrt(sq / p.length) + 1e-3;
  for (let i = 0; i < p.length; i++) p[i] /= sd;
  return p;
}
function pairInput(a, b) { const n = a.length, x = new Float32Array(3 * n); x.set(a, 0); x.set(b, n); for (let i = 0; i < n; i++) x[2 * n + i] = a[i] * b[i]; return x; }

// ---------------- tiny CNN ----------------
function param(n, sd) { const p = { w: new Float32Array(n), g: new Float32Array(n), m: new Float32Array(n), v: new Float32Array(n) }; if (sd) for (let i = 0; i < n; i++) p.w[i] = gauss() * sd; return p; }
class Conv {
  constructor(ci, co, H, W) { Object.assign(this, { ci, co, H, W }); this.k = param(ci * co * 9, Math.sqrt(2 / (9 * ci))); this.b = param(co); }
  fwd(x) {
    const { ci, co, H, W } = this, N = H * W, y = new Float32Array(co * N), k = this.k.w;
    for (let o = 0; o < co; o++) {
      y.fill(this.b.w[o], o * N, (o + 1) * N);
      for (let c = 0; c < ci; c++) for (let dh = -1; dh <= 1; dh++) for (let dw = -1; dw <= 1; dw++) {
        const w = k[((o * ci + c) * 3 + dh + 1) * 3 + dw + 1];
        for (let h = Math.max(0, -dh); h < H - Math.max(0, dh); h++) {
          const oy = o * N + h * W, ix = c * N + (h + dh) * W + dw;
          for (let q = Math.max(0, -dw), e = W - Math.max(0, dw); q < e; q++) y[oy + q] += w * x[ix + q];
        }
      }
    }
    // relu + 2x2 maxpool
    const H2 = H >> 1, W2 = W >> 1, z = new Float32Array(co * H2 * W2), idx = new Int32Array(co * H2 * W2);
    for (let o = 0; o < co; o++) for (let h = 0; h < H2; h++) for (let q = 0; q < W2; q++) {
      const s = o * N + 2 * h * W + 2 * q;
      let bi = s;
      if (y[s + 1] > y[bi]) bi = s + 1;
      if (y[s + W] > y[bi]) bi = s + W;
      if (y[s + W + 1] > y[bi]) bi = s + W + 1;
      const j = o * H2 * W2 + h * W2 + q;
      if (y[bi] > 0) { z[j] = y[bi]; idx[j] = bi; } else idx[j] = -1;
    }
    return { out: z, x, idx };
  }
  bwd(c, gz, needX) {
    const { ci, co, H, W } = this, N = H * W, gy = new Float32Array(co * N), gx = needX ? new Float32Array(ci * N) : null, k = this.k.w, gk = this.k.g, x = c.x;
    for (let j = 0; j < gz.length; j++) if (c.idx[j] >= 0) gy[c.idx[j]] += gz[j];
    // gy is sparse (at most one in four positions), so iterate over its nonzeros
    for (let j = 0; j < c.idx.length; j++) {
      const p = c.idx[j]; if (p < 0) continue;
      const g = gy[p]; if (!g) continue;
      const o = (p / N) | 0, r = p - o * N, h = (r / W) | 0, q = r - h * W;
      this.b.g[o] += g;
      for (let ch = 0; ch < ci; ch++) for (let dh = -1; dh <= 1; dh++) {
        const hh = h + dh; if (hh < 0 || hh >= H) continue;
        for (let dw = -1; dw <= 1; dw++) {
          const qq = q + dw; if (qq < 0 || qq >= W) continue;
          const ki = ((o * ci + ch) * 3 + dh + 1) * 3 + dw + 1, xi = ch * N + hh * W + qq;
          gk[ki] += g * x[xi];
          if (gx) gx[xi] += g * k[ki];
        }
      }
    }
    return gx;
  }
  params() { return [this.k, this.b]; }
}
class Dense {
  constructor(ni, no, relu) { Object.assign(this, { ni, no, relu }); this.k = param(ni * no, Math.sqrt(2 / ni)); this.b = param(no); }
  fwd(x) {
    const { ni, no } = this, y = new Float32Array(no), k = this.k.w;
    for (let o = 0; o < no; o++) { let s = this.b.w[o]; for (let i = 0, a = o * ni; i < ni; i++) s += k[a + i] * x[i]; y[o] = this.relu && s < 0 ? 0 : s; }
    return { out: y, x };
  }
  bwd(c, gy) {
    const { ni, no } = this, gx = new Float32Array(ni), k = this.k.w, gk = this.k.g;
    for (let o = 0; o < no; o++) { const g = this.relu && c.out[o] <= 0 ? 0 : gy[o]; if (!g) continue; this.b.g[o] += g; for (let i = 0, a = o * ni; i < ni; i++) { gk[a + i] += g * c.x[i]; gx[i] += g * k[a + i]; } }
    return gx;
  }
  params() { return [this.k, this.b]; }
}
class Net {
  constructor(ci, nout) {
    this.layers = [new Conv(ci, 8, MELS, PW), new Conv(8, 16, MELS / 2, PW / 2), new Conv(16, 24, MELS / 4, PW / 4),
      new Dense(24 * (MELS / 8) * (PW / 8), 48, true), new Dense(48, nout, false)];
    this.t = 0;
  }
  fwd(x) { const cache = []; for (const l of this.layers) { const c = l.fwd(x); cache.push(c); x = c.out; } return { out: x, cache }; }
  bwd(cache, g) { for (let i = this.layers.length - 1; i >= 0; i--) g = this.layers[i].bwd(cache[i], g, i > 0); }
  step(lr, n) {
    this.t++;
    const b1 = 0.9, b2 = 0.999, a = lr * Math.sqrt(1 - b2 ** this.t) / (1 - b1 ** this.t);
    for (const l of this.layers) for (const p of l.params()) for (let i = 0; i < p.w.length; i++) {
      const g = p.g[i] / n; p.m[i] = b1 * p.m[i] + (1 - b1) * g; p.v[i] = b2 * p.v[i] + (1 - b2) * g * g;
      p.w[i] -= a * p.m[i] / (Math.sqrt(p.v[i]) + 1e-8); p.g[i] = 0;
    }
  }
}

// ---------------- training data (both CNNs use the same clips) ----------------
function trainingClips(n) {
  const clips = [];
  for (let i = 0; i < n; i++) {
    const spot = makeSpot(), clean = spec(spot.audio);
    const dirty = [];
    for (let v = 0; v < 2; v++) {
      const snr = uni(-20, 5), c = channel(spot.audio);
      dirty.push(spec(mix([[c, 1], [interference(SPOT_N), 10 ** (-snr / 20)]])));
    }
    // same speaker, different content: hard negative
    const other = spec(mix([[channel(makeSpot(spot.spk).audio), 1], [interference(SPOT_N), uni(0.3, 1.5)]]));
    clips.push({ clean, dirty, other });
  }
  return clips;
}
const maxT0 = s => s.T - PW;
function trainVerifier(clips, iters) {
  const net = new Net(3, 1), B = 16; let loss = 0;
  for (let it = 0; it < iters; it++) {
    for (let b = 0; b < B; b++) {
      const c = clips[ri(clips.length)], t = ri(maxT0(c.clean)), y = b % 2;
      const ref = patch(c.clean.lm, c.clean.T, t);
      let q;
      const d = c.dirty[ri(2)];
      if (y) q = patch(d.lm, d.T, t + ri(3) - 1);
      else {
        const kind = rnd();
        if (kind < 0.35) { let u; do u = ri(maxT0(d)); while (Math.abs(u - t) < 16); q = patch(d.lm, d.T, u); }
        else if (kind < 0.6) q = patch(c.other.lm, c.other.T, t);
        else { const o = clips[ri(clips.length)].dirty[ri(2)]; q = patch(o.lm, o.T, ri(maxT0(o))); }
      }
      const f = net.fwd(pairInput(ref, q)), p = 1 / (1 + Math.exp(-f.out[0]));
      loss += -(y ? Math.log(p + 1e-7) : Math.log(1 - p + 1e-7));
      net.bwd(f.cache, Float32Array.of(p - y));
    }
    net.step(it < iters * 0.7 ? 1.5e-3 : 4e-4, B);
    if ((it + 1) % Math.max(1, iters / 5 | 0) === 0) { console.error(`seed ${SEED} verifier ${it + 1}/${iters} loss ${(loss / (B * Math.max(1, iters / 5 | 0))).toFixed(3)}`); loss = 0; }
  }
  return net;
}
const D = 48;
function embed(net, p) { const f = net.fwd(p); let n = 0; for (const v of f.out) n += v * v; n = Math.sqrt(n) + 1e-8; return { e: f.out.map(v => v / n), n, cache: f.cache }; }
function trainEmbedder(clips, iters) {
  const net = new Net(1, D), B = 8, tau = 0.1; let loss = 0;
  for (let it = 0; it < iters; it++) {
    const A = [], P = [];
    for (let b = 0; b < B; b++) {
      const c = clips[ri(clips.length)], t = ri(maxT0(c.clean)), d = c.dirty[ri(2)];
      A.push(embed(net, patch(c.clean.lm, c.clean.T, t)));
      P.push(embed(net, patch(d.lm, d.T, t + ri(9) - 4)));
    }
    const all = A.concat(P), N = all.length, grad = all.map(() => new Float32Array(D));
    for (let i = 0; i < N; i++) {
      const j = (i + B) % N, sim = new Float64Array(N); let mx = -1e9;
      for (let k = 0; k < N; k++) { if (k === i) continue; let s = 0; for (let d = 0; d < D; d++) s += all[i].e[d] * all[k].e[d]; sim[k] = s / tau; mx = Math.max(mx, sim[k]); }
      let Z = 0; for (let k = 0; k < N; k++) if (k !== i) Z += Math.exp(sim[k] - mx);
      for (let k = 0; k < N; k++) {
        if (k === i) continue;
        const p = Math.exp(sim[k] - mx) / Z, coef = (p - (k === j ? 1 : 0)) / tau;
        for (let d = 0; d < D; d++) { grad[i][d] += coef * all[k].e[d]; grad[k][d] += coef * all[i].e[d]; }
        if (k === j) loss += -Math.log(p + 1e-9);
      }
    }
    for (let i = 0; i < N; i++) {
      const { e, n, cache } = all[i]; let dot = 0; for (let d = 0; d < D; d++) dot += grad[i][d] * e[d];
      net.bwd(cache, grad[i].map((g, d) => (g - dot * e[d]) / n));
    }
    net.step(it < iters * 0.7 ? 1.5e-3 : 4e-4, N);
    if ((it + 1) % Math.max(1, iters / 5 | 0) === 0) { console.error(`seed ${SEED} embedder ${it + 1}/${iters} loss ${(loss / (N * Math.max(1, iters / 5 | 0))).toFixed(3)}`); loss = 0; }
  }
  return net;
}

// ---------------- evaluation streams ----------------
const STREAM_SEC = 100, N_OCC = 5, CATALOG = 8;
const SNRS = [0, -5, -10, -15, -20];
function makeCatalog() {
  return Array.from({ length: CATALOG }, () => { const s = makeSpot(), sp = spec(s.audio); return { ...s, spec: sp, peaks: peaks(sp) }; });
}
function makeStream(catalog, snr) {
  const n = STREAM_SEC * SR, x = interference(n), truth = [], slot = Math.floor(n / N_OCC);
  const g = 10 ** (-snr / 20);
  for (let i = 0; i < N_OCC; i++) {
    const id = ri(CATALOG), start = i * slot + ri(slot - 2 * SPOT_N) + SPOT_N / 2 | 0;
    const c = channel(catalog[id].audio), intr = x.slice(start, start + SPOT_N);
    norm(intr);
    for (let k = 0; k < SPOT_N; k++) x[start + k] = c[k] * 0.1 / 0.1 + intr[k] * g;
    truth.push({ id, t: start / HOP });
    // decoy right after: same speaker, different content
    if (i % 2 === 0) { const d = makeSpot(catalog[id].spk).audio, at = start + SPOT_N + SR; if (at + SPOT_N < (i + 1) * slot) for (let k = 0; k < SPOT_N; k++) x[at + k] = d[k] + x[at + k] * 0.5; }
  }
  const s = spec(x);
  return { s, peaks: peaks(s), truth, snr };
}

// ---------------- detectors ----------------
const L = Math.floor((SPOT_N - WIN) / HOP) + 1;
function localMax(score, step, sep) { // greedy NMS over offsets, returns [{t,score}]
  const order = Array.from(score.keys()).sort((a, b) => score[b] - score[a]), taken = [];
  for (const i of order) { if (taken.every(j => Math.abs(j - i) * step >= sep)) taken.push(i); if (taken.length >= 12) break; }
  return taken.map(i => ({ t: i * step, score: score[i] }));
}
function peakCandidates(cat, st) {
  const { T } = st.s, grid = new Uint8Array(T * BINS);
  for (const [t, f] of st.peaks) for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) if (t + a >= 0 && t + a < T && f + b >= 0 && f + b < BINS) grid[(t + a) * BINS + f + b] = 1;
  const out = [];
  cat.forEach((spot, id) => {
    const score = new Float64Array(T - L + 1);
    for (let o = 0; o < score.length; o++) { let h = 0; for (const [t, f] of spot.peaks) h += grid[(o + t) * BINS + f]; score[o] = h / spot.peaks.length; }
    for (const c of localMax(score, 1, L / 2)) out.push({ id, ...c });
  });
  return out;
}
const VT = []; for (let t = 4; t + PW <= L; t += 30) VT.push(t);
function verifyCnn(net, cat, st, cands) {
  return cands.map(c => {
    let best = -1e9;
    for (let j = -1; j <= 1; j++) {
      let s = 0; for (const v of VT) s += net.fwd(pairInput(patch(cat[c.id].spec.lm, L, v), patch(st.s.lm, st.s.T, c.t + v + j))).out[0];
      best = Math.max(best, s / VT.length);
    }
    return { ...c, score: best };
  });
}
function verifyCorr(cat, st, cands) {
  return cands.map(c => {
    let best = -1e9;
    for (let j = -1; j <= 1; j++) {
      let s = 0; for (const v of VT) { const a = patch(cat[c.id].spec.lm, L, v), b = patch(st.s.lm, st.s.T, c.t + v + j); let d = 0; for (let i = 0; i < a.length; i++) d += a[i] * b[i]; s += d / a.length; }
      best = Math.max(best, s / VT.length);
    }
    return { ...c, score: best };
  });
}
const EH = 8; // embedding hop in frames
function embedCandidates(net, cat, st) {
  const q = []; for (let t = 0; t + PW <= st.s.T; t += EH) q.push(embed(net, patch(st.s.lm, st.s.T, t)).e);
  const out = [];
  cat.forEach((spot, id) => {
    const r = spot.emb || (spot.emb = (() => { const a = []; for (let t = 0; t + PW <= L; t += EH) a.push(embed(net, patch(spot.spec.lm, L, t)).e); return a; })());
    const score = new Float64Array(q.length - r.length + 1);
    for (let o = 0; o < score.length; o++) { let s = 0; for (let k = 0; k < r.length; k++) for (let d = 0; d < D; d++) s += r[k][d] * q[o + k][d]; score[o] = s / r.length; }
    for (const c of localMax(score, EH, L / 2)) out.push({ id, ...c });
  });
  return out;
}
function detect(cands, thr) { // one spot at a time in a stream
  const sel = cands.filter(c => c.score >= thr).sort((a, b) => b.score - a.score), keep = [];
  for (const c of sel) if (keep.every(k => Math.abs(k.t - c.t) >= L / 2)) keep.push(c);
  return keep;
}
function evaluate(dets, truth) {
  const used = new Set(); let tp = 0;
  for (const d of dets) { const i = truth.findIndex((g, i) => !used.has(i) && g.id === d.id && Math.abs(g.t - d.t) <= SR / HOP); if (i >= 0) { used.add(i); tp++; } }
  const fp = dets.length - tp, fn = truth.length - tp;
  return { tp, fp, fn, p: dets.length ? tp / dets.length : 0, r: tp / truth.length, f1: 2 * tp / (2 * tp + fp + fn) };
}
function pickThreshold(runs) { // maximise pooled F1 on validation streams
  const all = runs.flatMap(r => r.c.map(c => c.score)).sort((a, b) => a - b);
  let best = [-1, 0];
  for (let i = 0; i < all.length; i++) {
    const thr = all[i]; let tp = 0, fp = 0, fn = 0;
    for (const r of runs) { const e = evaluate(detect(r.c, thr), r.truth); tp += e.tp; fp += e.fp; fn += e.fn; }
    const f = 2 * tp / (2 * tp + fp + fn); if (f > best[0]) best = [f, thr];
  }
  return best[1];
}

// ---------------- run ----------------
const t0 = Date.now(), log = m => console.error(`seed ${SEED} [${((Date.now() - t0) / 1000).toFixed(0)}s] ${m}`);
const clips = trainingClips(QUICK ? 30 : 600); log('training audio ready');
const verifier = trainVerifier(clips, QUICK ? 40 : 6000); log('verifier trained');
const embedder = trainEmbedder(clips, QUICK ? 40 : 6000); log('embedder trained');

const run = (perSnr) => {
  const out = [];
  for (const snr of SNRS) for (let i = 0; i < perSnr; i++) {
    const cat = makeCatalog(), st = makeStream(cat, snr);
    const pk = peakCandidates(cat, st);
    const low = pk.filter(c => c.score >= 0.05);
    out.push({ snr, truth: st.truth, m: { peak: pk, corr: verifyCorr(cat, st, low), hybrid: verifyCnn(verifier, cat, st, low), embed: embedCandidates(embedder, cat, st) } });
  }
  return out;
};
const val = run(QUICK ? 1 : 3); log('validation done');
const test = run(QUICK ? 1 : 8); log('test done');
const METHODS = ['embed', 'peak', 'corr', 'hybrid'];
const result = { seed: SEED, thresholds: {}, streams: [] };
for (const m of METHODS) result.thresholds[m] = pickThreshold(val.map(r => ({ c: r.m[m], truth: r.truth })));
test.forEach((r, i) => {
  const row = { seed: SEED, stream: i, snr: r.snr };
  for (const m of METHODS) row[m] = evaluate(detect(r.m[m], result.thresholds[m]), r.truth);
  // ceiling for the two-stage methods: was the true spot among stage-A candidates?
  row.stageA = r.truth.filter(g => r.m.corr.some(c => c.id === g.id && Math.abs(c.t - g.t) <= SR / HOP)).length / r.truth.length;
  result.streams.push(row);
});
fs.writeFileSync(path.join(__dirname, `result_${QUICK ? 'quick_' : ''}${SEED}.json`), JSON.stringify(result));
for (const m of METHODS) log(`${m} meanF1=${(result.streams.reduce((a, s) => a + s[m].f1, 0) / result.streams.length).toFixed(3)}`);
log(`stageA recall=${(result.streams.reduce((a, s) => a + s.stageA, 0) / result.streams.length).toFixed(3)}`);
