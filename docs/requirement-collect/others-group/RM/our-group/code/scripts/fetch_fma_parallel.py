"""
Parallel fetch of the FMA-small subset via one Range request per MP3 member.
Reads the zip central directory once, then downloads each selected member's bytes.
"""
import sys, zlib, struct, urllib.request, zipfile, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_fma_subset import HttpRangeFile, SMALL_URL, OUT_DIR, ROOT

WORKERS = 8

def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()

def main():
    ids = np.load(ROOT / "input" / "fma" / "subset_track_ids.npy")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fz = zipfile.ZipFile(HttpRangeFile(SMALL_URL))
    infos = {i.filename.split("/")[-1]: i for i in fz.infolist() if i.filename.endswith(".mp3")}
    todo = []
    for tid in ids:
        name = f"{int(tid):06d}.mp3"
        out = OUT_DIR / name
        if out.exists() and out.stat().st_size > 0:
            continue
        if name in infos:
            todo.append((name, infos[name]))
    print(f"to fetch: {len(todo)}", flush=True)

    def work(item):
        name, info = item
        head_start = info.header_offset
        head = fetch_range(SMALL_URL, head_start, head_start + 30 + 1024)  # local header + name/extra
        n_len, x_len = struct.unpack("<HH", head[26:30])
        data_start = head_start + 30 + n_len + x_len
        data = fetch_range(SMALL_URL, data_start, data_start + info.compress_size - 1)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompressobj(-15).decompress(data)
        (OUT_DIR / name).write_bytes(data)
        return name

    done = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for _ in ex.map(work, todo):
            done += 1
            if done % 50 == 0:
                print(f"fetched {done}/{len(todo)}", flush=True)
    print(f"done. files now: {len(list(OUT_DIR.glob('*.mp3')))}", flush=True)

if __name__ == "__main__":
    main()
