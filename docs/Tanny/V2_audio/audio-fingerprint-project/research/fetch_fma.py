"""Fetch a random subset of folders from the official fma_small.zip using HTTP ranges (resumable, 6 connections)."""
import bz2, io, sys, time, urllib.request, zipfile, zlib, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
OUT = Path(__file__).resolve().parent.parent / "data" / (sys.argv[3] if len(sys.argv) > 3 else "fma"); OUT.mkdir(parents=True, exist_ok=True)
N_FOLDERS = int(sys.argv[1]) if len(sys.argv) > 1 else 52; START = int(sys.argv[2]) if len(sys.argv) > 2 else 0      # START 52 = folders never downloaded before


def get(a, b):
    for k in range(8):
        try:
            r = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(r, timeout=60) as f: d = f.read()
            if len(d) == b - a + 1: return d
        except Exception as e: err = e
        time.sleep(2 * (k + 1))
    raise err


size = int(urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60).headers["Content-Length"])


class Remote(io.RawIOBase):            # just enough of a file for zipfile to read the directory
    tail0 = size - 4_000_000; tail = None; p = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else (self.p + o if w == 1 else size + o); return self.p
    def read(self, n=-1):
        if self.tail is None: Remote.tail = get(self.tail0, size - 1)
        n = size - self.p if n < 0 else n; a = self.p; self.p += n
        assert a >= self.tail0; return self.tail[a - self.tail0:a - self.tail0 + n]


info = [i for i in zipfile.ZipFile(Remote()).infolist() if i.filename.endswith(".mp3")]
folders = sorted({i.filename.split("/")[-2] for i in info})
use = set(np.random.default_rng(0).permutation(folders)[START:START + N_FOLDERS])
todo = sorted((i for i in info if i.filename.split("/")[-2] in use), key=lambda i: i.header_offset)
print(len(info), "in zip,", len(todo), "wanted,", round(sum(i.compress_size for i in todo) / 1e9, 2), "GB", flush=True)


def one(i):
    p = OUT / Path(i.filename).name
    if p.exists() and p.stat().st_size == i.file_size: return 0
    d = get(i.header_offset, i.header_offset + 30 + 400 + i.compress_size)
    n, m = struct.unpack("<HH", d[26:30]); d = d[30 + n + m:][:i.compress_size]
    if i.compress_type == 8: d = zlib.decompress(d, -15)
    if i.compress_type == 12: d = bz2.decompress(d)
    assert zlib.crc32(d) == i.CRC, i.filename
    p.write_bytes(d); return len(d)


t = time.time(); got = 0
with ThreadPoolExecutor(6) as ex:
    for k, n in enumerate(ex.map(one, todo), 1):
        got += n
        if k % 100 == 0: print(k, f"{got / 1e6 / (time.time() - t):.1f} MB/s", flush=True)
print("DONE", len(todo))
