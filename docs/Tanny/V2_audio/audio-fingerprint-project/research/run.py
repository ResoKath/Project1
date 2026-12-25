"""python run.py <script.py> <split> <seeds e.g. 0,1> <conds or all> [workers] -- low priority so the PC stays usable"""
import os, subprocess, sys, itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import core as C

script, split, seeds, conds = sys.argv[1:5]
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 5
if conds.startswith("hard"):
    from exp2 import HARD, EXTRA; conds = [h + conds[4:] for h in HARD]       # hard or hard@6
elif conds.startswith("extra"):
    from exp2 import EXTRA; conds = [h + conds[5:] for h in EXTRA]
else: conds = list(C.CONDS) if conds == "all" else conds.split(",")
here = Path(__file__).parent
jobs = [(c, s) for s in seeds.split(",") for c in conds if not (C.D / os.environ.get("OUT", script[:-3]) / f"{split}_{c}_{s}.npz").exists()]


def go(j):
    r = subprocess.run([sys.executable, str(here / script), split, *j], capture_output=True, text=True, creationflags=0x4000)   # below-normal priority
    print((r.stdout.strip() or r.stderr[-600:]), flush=True)


with ThreadPoolExecutor(workers) as ex: list(ex.map(go, jobs))
print("ALLDONE", len(jobs))
