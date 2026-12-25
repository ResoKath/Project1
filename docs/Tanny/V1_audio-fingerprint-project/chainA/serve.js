// Local-only static server for the WebGPU experiment page (127.0.0.1).
const http = require('http'), fs = require('fs'), path = require('path');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.wgsl': 'text/plain', '.json': 'application/json' };
http.createServer((req, res) => {
  const name = path.basename(decodeURIComponent(req.url.split('?')[0])) || 'gpucheck.html';
  if (req.method === 'POST' && name.endsWith('.json')) {
    let body = '';
    req.on('data', d => body += d);
    req.on('end', () => { fs.writeFileSync(path.join(__dirname, name), body); res.end('ok'); });
    return;
  }
  fs.readFile(path.join(__dirname, name), (e, data) => {
    if (e) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(name)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(data);
  });
}).listen(8765, '127.0.0.1');
