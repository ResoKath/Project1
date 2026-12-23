"""
Fetch a reproducible subset of FMA-small (official host) without downloading the full 7.2 GB zip.

The zip's central directory is read through HTTP Range requests, then only the
selected MP3 members are fetched. Subset = N tracks from fma_small, chosen with a
fixed seed (default 1000), saved to input/fma/audio/<track_id>.mp3.

Usage:
  python scripts/fetch_fma_subset.py --n 1000 --seed 42
"""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
META_ZIP = ROOT / "input" / "fma" / "fma_metadata.zip"
SMALL_URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"
OUT_DIR = ROOT / "input" / "fma" / "audio"


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP Range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.pos + n - 1, self.size - 1)
        if self.pos > end:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.pos += len(data)
        return data


def select_track_ids(n, seed):
    z = zipfile.ZipFile(META_ZIP)
    tracks = pd.read_csv(z.open("fma_metadata/tracks.csv"), index_col=0, header=[0, 1])
    small = tracks[tracks[("set", "subset")] == "small"].index.values
    rng = np.random.default_rng(seed)
    return rng.permutation(small)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids = select_track_ids(args.n, args.seed)
    np.save(ROOT / "input" / "fma" / "subset_track_ids.npy", ids)

    fz = zipfile.ZipFile(HttpRangeFile(SMALL_URL))
    names = {n.split("/")[-1]: n for n in fz.namelist() if n.endswith(".mp3")}
    done = 0
    for tid in ids:
        out = OUT_DIR / f"{int(tid):06d}.mp3"
        if out.exists() and out.stat().st_size > 0:
            done += 1
            continue
        member = names.get(f"{int(tid):06d}.mp3")
        if member is None:
            print(f"missing in zip: {tid}")
            continue
        out.write_bytes(fz.read(member))
        done += 1
        if done % 50 == 0:
            print(f"fetched {done}/{len(ids)}")
    print(f"done: {done}/{len(ids)} tracks in {OUT_DIR}")


if __name__ == "__main__":
    main()
