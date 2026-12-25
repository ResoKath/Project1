'use strict';
const fs = require('fs');
const rows = [1, 2, 3, 4, 5].flatMap(s => JSON.parse(fs.readFileSync(`${__dirname}/result_${s}.json`)).streams);
const M = { embed: 'CNN embedding (old)', peak: 'Peak baseline', corr: 'Peak+correlation', hybrid: 'Peak+CNN (new)' };
const q = (a, p) => { const s = [...a].sort((x, y) => x - y), i = (s.length - 1) * p, l = Math.floor(i); return s[l] + (s[Math.ceil(i)] - s[l]) * (i - l); };
const f = v => v.toFixed(2);
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const iqr = a => `${f(q(a, .5))} [${f(q(a, .25))}-${f(q(a, .75))}] mean ${f(mean(a))}`;
const pooled = (rs, m) => { const t = k => rs.reduce((a, r) => a + r[m][k], 0); const tp = t('tp'), fp = t('fp'), fn = t('fn'); return { p: tp / (tp + fp || 1), r: tp / (tp + fn), f1: 2 * tp / (2 * tp + fp + fn), fp }; };
const snrs = [...new Set(rows.map(r => r.snr))];
console.log('streams', rows.length);
for (const k of ['f1', 'p', 'r']) {
  console.log(`\n## per-stream ${k}: median [Q1-Q3] mean`);
  for (const m in M) console.log(M[m].padEnd(22), 'ALL', iqr(rows.map(r => r[m][k])));
}
console.log('\n## per-stream F1 by SNR');
for (const s of snrs) for (const m in M) console.log(String(s).padStart(4), M[m].padEnd(22), iqr(rows.filter(r => r.snr === s).map(r => r[m].f1)));
console.log('\n## pooled P/R/F1/FP by SNR');
for (const s of ['ALL', ...snrs]) for (const m in M) { const x = pooled(s === 'ALL' ? rows : rows.filter(r => r.snr === s), m); console.log(String(s).padStart(4), M[m].padEnd(22), f(x.p), f(x.r), f(x.f1), x.fp); }
console.log('\n## pooled F1 per seed: median [Q1-Q3]');
for (const m in M) { const a = [1, 2, 3, 4, 5].map(s => pooled(rows.filter(r => r.seed === s), m).f1); console.log(M[m].padEnd(22), iqr(a), a.map(f).join(' ')); }
console.log('\n## paired F1 difference hybrid - other: median [Q1-Q3], win/tie/loss');
for (const m of ['peak', 'corr', 'embed']) { const d = rows.map(r => r.hybrid.f1 - r[m].f1); console.log(m.padEnd(8), iqr(d), [d.filter(x => x > 1e-9).length, d.filter(x => Math.abs(x) <= 1e-9).length, d.filter(x => x < -1e-9).length].join('/')); }
console.log('\nstage A recall by SNR', snrs.map(s => `${s}:${f(mean(rows.filter(r => r.snr === s).map(r => r.stageA)))}`).join(' '));
