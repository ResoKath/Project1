// Synthetic music, transformations (Chain A) and features.
'use strict';
let _s = 1;
const seedRng = s => { _s = s | 0; };
function rnd() { _s = _s + 0x6D2B79F5 | 0; let t = Math.imul(_s ^ _s >>> 15, 1 | _s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
const uni = (a, b) => a + rnd() * (b - a);
const ri = n => Math.floor(rnd() * n);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

const SR = 8000, HOP = 256, NFFT = 2048, F = 120, BPO = 24, REF_SEC = 10, Q_SEC = 5;

function track() {
  const n = REF_SEC * SR, x = new Float32Array(n);
  const root = 130.8 * 2 ** (ri(12) / 12), scale = rnd() < 0.5 ? [0, 2, 4, 5, 7, 9, 11] : [0, 2, 3, 5, 7, 8, 10];
  const beat = uni(0.3, 0.6), prog = [0, 1, 2, 3].map(() => ri(7));
  const amps = [1, uni(0.2, 0.7), uni(0.1, 0.5), uni(0, 0.35), uni(0, 0.2)];
  const note = deg => root * 2 ** ((scale[deg % 7] + 12 * Math.floor(deg / 7)) / 12);
  function tone(f, start, dur, amp, decay, partials) {
    const s = Math.floor(start * SR), len = Math.min(n - s, Math.floor(dur * SR));
    for (let h = 0; h < partials && f * (h + 1) < 3900; h++) {
      const w = 2 * Math.PI * f * (h + 1) / SR, c = 2 * Math.cos(w), ph = rnd() * 6.28, a = amp * amps[h];
      let y1 = Math.sin(ph - w), y2 = Math.sin(ph - 2 * w), env = 1;
      const dk = Math.exp(-decay / SR);
      for (let k = 0; k < len; k++) { const y = c * y1 - y2; y2 = y1; y1 = y; x[s + k] += a * env * Math.min(1, k / 60) * y; env *= dk; }
    }
  }
  for (let t = 0, b = 0; t < REF_SEC; t += beat, b++) {
    const chord = prog[Math.floor(b / 4) % 4];
    if (b % 2 === 0) for (const d of [0, 2, 4]) tone(note(chord + d), t, beat * 2, 0.35, 1.5, 4);
    tone(note(chord) / 2, t, beat * 0.9, 0.6, 3, 3);
    for (let m = 0; m < 2; m++) if (rnd() < 0.75) tone(note(chord + ri(8) + 7), t + m * beat / 2, beat * uni(0.4, 0.9), uni(0.3, 0.8), uni(2, 6), 5);
    if (rnd() < 0.8) { const s = Math.floor(t * SR); for (let k = 0; k < 600 && s + k < n; k++) x[s + k] += gauss() * 0.4 * Math.exp(-k / 120); }
  }
  let e = 0; for (const v of x) e += v * v;
  const g = 0.1 / Math.sqrt(e / n + 1e-12);
  for (let i = 0; i < n; i++) x[i] *= g;
  return x;
}

function fft(re, im, inv) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inv ? 2 : -2) * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
    for (let i = 0; i < n; i += len) { let cr = 1, ci = 0; for (let k = 0; k < half; k++) { const a = i + k, b = a + half, vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr; re[b] = re[a] - vr; im[b] = im[a] - vi; re[a] += vr; im[a] += vi; const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t; } }
  }
  if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
const hann = n => Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));

// phase-vocoder pitch shift by ratio p (tempo unchanged) with 3-band EQ gains in dB
function pitchEq(x, p, gains) {
  const N = 1024, hs = 128, win = hann(N), L = x.length, outLen = Math.ceil(L * p) + N;
  const y = new Float64Array(outLen), norm = new Float64Array(outLen), prev = new Float64Array(N / 2 + 1), acc = new Float64Array(N / 2 + 1);
  const re = new Float64Array(N), im = new Float64Array(N), g = gains.map(d => 10 ** (d / 20));
  let last = 0;
  for (let k = 0; k * hs + N <= outLen; k++) {
    const pos = Math.round(k * hs / p) - N / 2, ha = pos - last; last = pos;
    for (let i = 0; i < N; i++) { const j = pos + i; re[i] = j >= 0 && j < L ? x[j] * win[i] : 0; im[i] = 0; }
    fft(re, im);
    for (let b = 0; b <= N / 2; b++) {
      const mag = Math.hypot(re[b], im[b]), ph = Math.atan2(im[b], re[b]), om = 2 * Math.PI * b / N;
      if (k === 0 || ha <= 0) acc[b] = ph;
      else { let d = ph - prev[b] - om * ha; d -= 2 * Math.PI * Math.round(d / (2 * Math.PI)); acc[b] += (om + d / ha) * hs; }
      prev[b] = ph;
      const hz = b * SR / N, a = mag * (hz < 300 ? g[0] : hz < 2000 ? g[1] : g[2]);
      re[b] = a * Math.cos(acc[b]); im[b] = a * Math.sin(acc[b]);
      if (b > 0 && b < N / 2) { re[N - b] = re[b]; im[N - b] = -im[b]; }
    }
    fft(re, im, true);
    for (let i = 0; i < N; i++) { const j = k * hs + i - Math.round(N / 2 * p); if (j >= 0 && j < outLen) { y[j] += re[i] * win[i]; norm[j] += win[i] * win[i]; } }
  }
  const out = new Float32Array(L);
  for (let i = 0; i < L; i++) { const t = i * p, j = Math.floor(t), f = t - j; const a = norm[j] > 1e-6 ? y[j] / norm[j] : 0, b = norm[j + 1] > 1e-6 ? y[j + 1] / norm[j + 1] : 0; out[i] = a + (b - a) * f; }
  return out;
}
function addNoise(x, snr) {
  let e = 0; for (const v of x) e += v * v;
  const s = Math.sqrt(e / x.length / 10 ** (snr / 10));
  return x.map(v => v + gauss() * s);
}

const MELN = 64;
const MELFB = (() => { const mel = f => 2595 * Math.log10(1 + f / 700), imel = m => 700 * (10 ** (m / 2595) - 1), hi = mel(4000), pts = Array.from({ length: MELN + 2 }, (_, i) => imel(hi * i / (MELN + 1)) * NFFT / SR); return Array.from({ length: MELN }, (_, m) => { const w = []; for (let k = 0; k <= NFFT / 2; k++) { const v = Math.min((k - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - k) / (pts[m + 2] - pts[m + 1])); if (v > 0) w.push([k, v]); } return w; }); })();
const HANNW = hann(NFFT);
// returns { T, white: [T*F] log-frequency spectrogram minus local spectral envelope, mel: mean log-mel unit vector }
function features(x) {
  const T = Math.floor((x.length - NFFT) / HOP) + 1, white = new Float32Array(T * F), mel = new Float64Array(T * MELN);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT), pow = new Float64Array(NFFT / 2 + 1), row = new Float64Array(F);
  let maxMel = 1e-12;
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < NFFT; i++) { re[i] = x[t * HOP + i] * HANNW[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k <= NFFT / 2; k++) pow[k] = re[k] * re[k] + im[k] * im[k];
    for (let f = 0; f < F; f++) {
      const lo = 100 * 2 ** ((f - 0.5) / BPO) * NFFT / SR, hi = 100 * 2 ** ((f + 0.5) / BPO) * NFFT / SR;
      let s = 0;
      for (let q = 0; q < 4; q++) { const k = lo + (hi - lo) * (q + 0.5) / 4, j = Math.floor(k), a = k - j; s += pow[j] * (1 - a) + pow[j + 1] * a; }
      row[f] = Math.log(s / 4 + 1e-4);
    }
    for (let f = 0; f < F; f++) { let s = 0, c = 0; for (let g = Math.max(0, f - 9); g <= Math.min(F - 1, f + 9); g++) { s += row[g]; c++; } white[t * F + f] = row[f] - s / c; }
    for (let m = 0; m < MELN; m++) { let e = 0; for (const [k, w] of MELFB[m]) e += w * pow[k]; mel[t * MELN + m] = e; if (e > maxMel) maxMel = e; }
  }
  const mm = new Float64Array(MELN);
  for (let t = 0; t < T; t++) for (let m = 0; m < MELN; m++) mm[m] += Math.max(-80, 10 * Math.log10(mel[t * MELN + m] / maxMel + 1e-12)) / T;
  let n = 0; for (const v of mm) n += v * v; n = Math.sqrt(n) + 1e-9;
  return { T, white, mel: mm.map(v => v / n) };
}
// for template matching: keep positive (peak-like) part, unit norm per frame
function matchFeat(s) {
  const out = new Float32Array(s.T * F);
  for (let t = 0; t < s.T; t++) {
    let n = 0; for (let f = 0; f < F; f++) { const v = Math.max(0, s.white[t * F + f]); out[t * F + f] = v; n += v * v; }
    n = Math.sqrt(n) + 1e-6; for (let f = 0; f < F; f++) out[t * F + f] /= n;
  }
  return out;
}
