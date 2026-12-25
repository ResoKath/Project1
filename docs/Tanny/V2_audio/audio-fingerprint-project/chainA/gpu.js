// Small CNN fingerprint net + template matcher in WGSL, with a plain-JS CPU twin of the net.
'use strict';
const BATCH = 128, PF = 120, PT = 32, EMB = 128;
const LAYERS = [ // ci, co, H, W
  [1, 16, 120, 32], [16, 32, 60, 16], [32, 64, 30, 8], [64, 64, 15, 4]];
const DIN = 64 * 8 * 2;

const HEAD = `struct P { B:u32, ci:u32, co:u32, H:u32, W:u32, OH:u32, OW:u32, pad:u32 }
@group(0) @binding(0) var<uniform> p: P;`;
const ST = (i, n, rw) => `@group(0) @binding(${i}) var<storage, ${rw ? 'read_write' : 'read'}> ${n}: array<f32>;`;
const MAIN = `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) { let i = gid.x;`;
const WGSL = {
  convF: `${HEAD}${ST(1, 'x')}${ST(2, 'k')}${ST(3, 'bs')}${ST(4, 'y', 1)}${MAIN}
    let N = p.OH*p.OW; if (i >= p.B*p.co*N) { return; }
    let b = i/(N*p.co); let o = (i/N)%p.co; let h = (i%N)/p.OW; let w = i%p.OW;
    var s = bs[o];
    for (var c=0u; c<p.ci; c++) { for (var dy=0u; dy<3u; dy++) { let ih = i32(2u*h+dy)-1; if (ih<0 || ih>=i32(p.H)) { continue; }
      for (var dx=0u; dx<3u; dx++) { let iw = i32(2u*w+dx)-1; if (iw<0 || iw>=i32(p.W)) { continue; }
        s += k[((o*p.ci+c)*3u+dy)*3u+dx] * x[((b*p.ci+c)*p.H+u32(ih))*p.W+u32(iw)]; } } }
    y[i] = max(s, 0.0); }`,
  convX: `${HEAD}${ST(1, 'gy')}${ST(2, 'y')}${ST(3, 'k')}${ST(4, 'gx', 1)}${MAIN}
    let M = p.H*p.W; if (i >= p.B*p.ci*M) { return; }
    let b = i/(M*p.ci); let c = (i/M)%p.ci; let ih = (i%M)/p.W; let iw = i%p.W;
    var s = 0.0;
    for (var dy=0u; dy<3u; dy++) { let th = i32(ih)+1-i32(dy); if (th<0 || (th&1)!=0 || th/2>=i32(p.OH)) { continue; }
      for (var dx=0u; dx<3u; dx++) { let tw = i32(iw)+1-i32(dx); if (tw<0 || (tw&1)!=0 || tw/2>=i32(p.OW)) { continue; }
        for (var o=0u; o<p.co; o++) { let j = ((b*p.co+o)*p.OH+u32(th/2))*p.OW+u32(tw/2);
          if (y[j] > 0.0) { s += gy[j]*k[((o*p.ci+c)*3u+dy)*3u+dx]; } } } }
    gx[i] = s; }`,
  convW: `${HEAD}${ST(1, 'gy')}${ST(2, 'y')}${ST(3, 'x')}${ST(4, 'part', 1)}${MAIN.replace('64', '256')}
    let nw = p.co*p.ci*9u; if (i >= p.B*nw) { return; }
    let b = i/nw; let j0 = i%nw; let o = j0/(p.ci*9u); let c = (j0/9u)%p.ci; let dy = (j0%9u)/3u; let dx = j0%3u;
    var s = 0.0;
    for (var h=0u; h<p.OH; h++) { let ih = i32(2u*h+dy)-1; if (ih<0 || ih>=i32(p.H)) { continue; }
      for (var w=0u; w<p.OW; w++) { let iw = i32(2u*w+dx)-1; if (iw<0 || iw>=i32(p.W)) { continue; }
        let j = ((b*p.co+o)*p.OH+h)*p.OW+w;
        if (y[j] > 0.0) { s += gy[j]*x[((b*p.ci+c)*p.H+u32(ih))*p.W+u32(iw)]; } } }
    part[i] = s; }`,
  convSum: `${HEAD}${ST(1, 'part')}${ST(2, 'gk', 1)}${MAIN}
    let nw = p.co*p.ci*9u; if (i >= nw) { return; }
    var s = 0.0; for (var b=0u; b<p.B; b++) { s += part[b*nw+i]; } gk[i] = s; }`,
  biasG: `${HEAD}${ST(1, 'gy')}${ST(2, 'y')}${ST(3, 'part', 1)}${MAIN}
    if (i >= p.B*p.co) { return; } let N = p.OH*p.OW;
    var s = 0.0; for (var r=0u; r<N; r++) { let j = i*N+r; if (p.pad == 0u || y[j] > 0.0) { s += gy[j]; } } part[i] = s; }`,
  biasSum: `${HEAD}${ST(1, 'part')}${ST(2, 'gb', 1)}${MAIN}
    if (i >= p.co) { return; } var s = 0.0; for (var b=0u; b<p.B; b++) { s += part[b*p.co+i]; } gb[i] = s; }`,
  denseF: `${HEAD}${ST(1, 'x')}${ST(2, 'k')}${ST(3, 'bs')}${ST(4, 'y', 1)}${MAIN}
    if (i >= p.B*p.co) { return; } let b = i/p.co; let m = i%p.co;
    var s = bs[m]; for (var n=0u; n<p.ci; n++) { s += k[m*p.ci+n]*x[b*p.ci+n]; } y[i] = s; }`,
  denseX: `${HEAD}${ST(1, 'gy')}${ST(2, 'k')}${ST(3, 'gx', 1)}${MAIN}
    if (i >= p.B*p.ci) { return; } let b = i/p.ci; let n = i%p.ci;
    var s = 0.0; for (var m=0u; m<p.co; m++) { s += gy[b*p.co+m]*k[m*p.ci+n]; } gx[i] = s; }`,
  denseW: `${HEAD}${ST(1, 'gy')}${ST(2, 'x')}${ST(3, 'gk', 1)}${MAIN}
    if (i >= p.co*p.ci) { return; } let m = i/p.ci; let n = i%p.ci;
    var s = 0.0; for (var b=0u; b<p.B; b++) { s += gy[b*p.co+m]*x[b*p.ci+n]; } gk[i] = s; }`,
  adam: `struct A { a:f32, n:f32 } @group(0) @binding(0) var<uniform> u: A;
    ${ST(1, 'w', 1)}${ST(2, 'g')}${ST(3, 'm', 1)}${ST(4, 'v', 1)}${MAIN}
    if (i >= arrayLength(&w)) { return; }
    let gr = g[i]/u.n; m[i] = 0.9*m[i]+0.1*gr; v[i] = 0.999*v[i]+0.001*gr*gr;
    w[i] -= u.a*m[i]/(sqrt(v[i])+1e-8); }`,
  match: `struct M { N:u32, Tr:u32, Tq:u32, F:u32 } @group(0) @binding(0) var<uniform> u: M;
    ${ST(1, 'cat')}${ST(2, 'q')}${ST(3, 'res', 1)}${MAIN}
    let no = u.Tr-u.Tq+1u; if (i >= u.N*9u*no) { return; }
    let n = i/(9u*no); let sh = i32((i/no)%9u)-4; let off = i%no;
    let lo = u32(max(0, -sh)); let hi = u32(min(i32(u.F), i32(u.F)-sh));
    var s = 0.0;
    for (var t=0u; t<u.Tq; t++) { let a = t*u.F; let c = (n*u.Tr+off+t)*u.F;
      for (var f=lo; f<hi; f++) { s += q[a+f]*cat[c+u32(i32(f)+sh)]; } }
    res[i] = s/f32(u.Tq); }`,
  matchMax: `struct M { N:u32, Tr:u32, Tq:u32, F:u32 } @group(0) @binding(0) var<uniform> u: M;
    ${ST(1, 'all')}${ST(2, 'res', 1)}${MAIN}
    if (i >= u.N*9u) { return; } let no = u.Tr-u.Tq+1u;
    var best = -1e9; for (var off=0u; off<no; off++) { best = max(best, all[i*no+off]); } res[i] = best; }`,
  // embedding sequences: q holds 9 shifted versions; out = best score without shift, and over all shifts
  matchE: `struct M { N:u32, Tr:u32, Tq:u32, F:u32 } @group(0) @binding(0) var<uniform> u: M;
    ${ST(1, 'cat')}${ST(2, 'q')}${ST(3, 'res', 1)}${MAIN}
    if (i >= u.N) { return; } var plain = -1e9; var best = -1e9;
    for (var s=0u; s<9u; s++) { for (var off=0u; off<=u.Tr-u.Tq; off++) { var v = 0.0;
      for (var t=0u; t<u.Tq; t++) { let a = (s*u.Tq+t)*u.F; let c = (i*u.Tr+off+t)*u.F;
        for (var d=0u; d<u.F; d++) { v += q[a+d]*cat[c+d]; } }
      best = max(best, v); if (s == 4u) { plain = max(plain, v); } } }
    res[2u*i] = plain; res[2u*i+1u] = best; }`,
};
let dev, PIPE = {};
async function initGpu() {
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  dev = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: a.limits.maxStorageBufferBindingSize, maxBufferSize: a.limits.maxBufferSize } });
  dev.addEventListener('uncapturederror', e => log('GPU error: ' + e.error.message));
  dev.lost.then(e => log('GPU lost: ' + e.message));
  for (const [name, code] of Object.entries(WGSL)) PIPE[name] = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
  return (a.info && a.info.vendor + ' ' + a.info.architecture) || 'gpu';
}
const buf = (n, data) => { const b = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
const ubuf = data => { const b = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
const bind = (name, bufs) => dev.createBindGroup({ layout: PIPE[name].getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
function run(enc, name, bg, count) { const p = enc.beginComputePass(); p.setPipeline(PIPE[name]); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(count / (name === 'convW' ? 256 : 64))); p.end(); }
async function read(src, n) {
  const r = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const e = dev.createCommandEncoder(); e.copyBufferToBuffer(src, 0, r, 0, n * 4); dev.queue.submit([e.finish()]);
  await r.mapAsync(GPUMapMode.READ); const out = new Float32Array(r.getMappedRange().slice(0)); r.destroy(); return out;
}

function initWeights() {
  const w = [];
  for (const [ci, co] of LAYERS) w.push({ k: Float32Array.from({ length: ci * co * 9 }, () => gauss() * Math.sqrt(2 / (9 * ci))), b: new Float32Array(co) });
  w.push({ k: Float32Array.from({ length: DIN * EMB }, () => gauss() * Math.sqrt(1 / DIN)), b: new Float32Array(EMB) });
  return w;
}

class GpuNet {
  constructor(weights) {
    const P = (a) => ubuf(new Uint32Array(a));
    const par = d => ({ w: buf(d.length, d), g: buf(d.length), m: buf(d.length), v: buf(d.length), n: d.length });
    this.par = weights.map(l => ({ k: par(l.k), b: par(l.b) }));
    this.x = [buf(BATCH * PF * PT)];
    this.gx = [null];
    LAYERS.forEach(([ci, co, H, W], l) => { const n = BATCH * co * Math.ceil(H / 2) * Math.ceil(W / 2); this.x.push(buf(n)); this.gx.push(buf(n)); });
    this.out = buf(BATCH * EMB); this.gout = buf(BATCH * EMB);
    this.au = ubuf(); this.t = 0;
    this.f = []; this.bw = []; this.parts = [];
    LAYERS.forEach(([ci, co, H, W], l) => {
      const OH = Math.ceil(H / 2), OW = Math.ceil(W / 2), u = P([BATCH, ci, co, H, W, OH, OW, 1]), q = this.par[l], x = this.x[l], y = this.x[l + 1], gy = this.gx[l + 1];
      this.f.push(['convF', bind('convF', [u, x, q.k.w, q.b.w, y]), BATCH * co * OH * OW]);
      const part = buf(BATCH * q.k.n), bp = buf(BATCH * co); this.parts.push(part, bp);
      const ops = [['convW', bind('convW', [u, gy, y, x, part]), BATCH * q.k.n], ['convSum', bind('convSum', [u, part, q.k.g]), q.k.n], ['biasG', bind('biasG', [u, gy, y, bp]), BATCH * co], ['biasSum', bind('biasSum', [u, bp, q.b.g]), co]];
      if (l > 0) ops.push(['convX', bind('convX', [u, gy, y, q.k.w, this.gx[l]]), BATCH * ci * H * W]);
      this.bw.unshift(ops);
    });
    const u = P([BATCH, DIN, EMB, 1, 1, 1, 1, 0]), q = this.par[4], x = this.x[4], dbp = buf(BATCH * EMB); this.parts.push(dbp);
    this.f.push(['denseF', bind('denseF', [u, x, q.k.w, q.b.w, this.out]), BATCH * EMB]);
    this.bw.unshift([['denseX', bind('denseX', [u, this.gout, q.k.w, this.gx[4]]), BATCH * DIN], ['denseW', bind('denseW', [u, this.gout, x, q.k.g]), q.k.n],
      ['biasG', bind('biasG', [u, this.gout, this.out, dbp]), BATCH * EMB], ['biasSum', bind('biasSum', [u, dbp, q.b.g]), EMB]]);
    this.adam = this.par.flatMap(l => [l.k, l.b]).map(p => [bind('adam', [this.au, p.w, p.g, p.m, p.v]), p.n]);
  }
  forward(input) {
    dev.queue.writeBuffer(this.x[0], 0, input);
    const e = dev.createCommandEncoder(); for (const [n, bg, c] of this.f) run(e, n, bg, c); dev.queue.submit([e.finish()]);
    return read(this.out, BATCH * EMB);
  }
  backward(grad, lr) {
    dev.queue.writeBuffer(this.gout, 0, grad);
    const e = dev.createCommandEncoder();
    for (const ops of this.bw) for (const [n, bg, c] of ops) run(e, n, bg, c);
    if (lr) {
      this.t++;
      dev.queue.writeBuffer(this.au, 0, new Float32Array([lr * Math.sqrt(1 - 0.999 ** this.t) / (1 - 0.9 ** this.t), BATCH]));
      for (const [bg, n] of this.adam) run(e, 'adam', bg, n);
    }
    dev.queue.submit([e.finish()]);
  }
  grads() { return Promise.all(this.par.flatMap(l => [l.k, l.b]).map(p => read(p.g, p.n))); }
  destroy() { for (const b of [...this.x, ...this.gx.slice(1), ...this.parts, this.out, this.gout, this.au, ...this.par.flatMap(l => [l.k, l.b]).flatMap(p => [p.w, p.g, p.m, p.v])]) b.destroy(); }
}

// same network on the CPU (single thread), used to verify the shaders and to time them against
function cpuStep(weights, input, grad) {
  const acts = [input];
  LAYERS.forEach(([ci, co, H, W], l) => {
    const OH = Math.ceil(H / 2), OW = Math.ceil(W / 2), x = acts[l], y = new Float32Array(BATCH * co * OH * OW), { k, b: bs } = weights[l];
    for (let b = 0; b < BATCH; b++) for (let o = 0; o < co; o++) {
      const base = (b * co + o) * OH * OW; y.fill(bs[o], base, base + OH * OW);
      for (let c = 0; c < ci; c++) for (let dy = 0; dy < 3; dy++) for (let dx = 0; dx < 3; dx++) {
        const wv = k[((o * ci + c) * 3 + dy) * 3 + dx];
        for (let h = 0; h < OH; h++) { const ih = 2 * h + dy - 1; if (ih < 0 || ih >= H) continue; const xr = ((b * ci + c) * H + ih) * W;
          for (let w = 0; w < OW; w++) { const iw = 2 * w + dx - 1; if (iw >= 0 && iw < W) y[base + h * OW + w] += wv * x[xr + iw]; } }
      }
      for (let i = base; i < base + OH * OW; i++) if (y[i] < 0) y[i] = 0;
    }
    acts.push(y);
  });
  const last = weights[4], out = new Float32Array(BATCH * EMB);
  for (let b = 0; b < BATCH; b++) for (let m = 0; m < EMB; m++) { let s = last.b[m]; for (let n = 0; n < DIN; n++) s += last.k[m * DIN + n] * acts[4][b * DIN + n]; out[b * EMB + m] = s; }
  const grads = weights.map(l => ({ k: new Float32Array(l.k.length), b: new Float32Array(l.b.length) }));
  let gy = new Float32Array(BATCH * DIN);
  for (let b = 0; b < BATCH; b++) for (let m = 0; m < EMB; m++) {
    const g = grad[b * EMB + m]; grads[4].b[m] += g;
    for (let n = 0; n < DIN; n++) { grads[4].k[m * DIN + n] += g * acts[4][b * DIN + n]; gy[b * DIN + n] += g * last.k[m * DIN + n]; }
  }
  for (let l = 3; l >= 0; l--) {
    const [ci, co, H, W] = LAYERS[l], OH = Math.ceil(H / 2), OW = Math.ceil(W / 2), x = acts[l], y = acts[l + 1], { k } = weights[l], gk = grads[l].k;
    const gx = new Float32Array(BATCH * ci * H * W);
    for (let b = 0; b < BATCH; b++) for (let o = 0; o < co; o++) for (let h = 0; h < OH; h++) for (let w = 0; w < OW; w++) {
      const j = ((b * co + o) * OH + h) * OW + w; if (!(y[j] > 0)) continue;
      const g = gy[j]; grads[l].b[o] += g;
      for (let c = 0; c < ci; c++) for (let dy = 0; dy < 3; dy++) { const ih = 2 * h + dy - 1; if (ih < 0 || ih >= H) continue;
        for (let dx = 0; dx < 3; dx++) { const iw = 2 * w + dx - 1; if (iw < 0 || iw >= W) continue;
          const ki = ((o * ci + c) * 3 + dy) * 3 + dx, xi = ((b * ci + c) * H + ih) * W + iw; gk[ki] += g * x[xi]; gx[xi] += g * k[ki]; } }
    }
    gy = gx;
  }
  return { out, grads };
}
