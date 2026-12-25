"""python trainall.py gen            -> 7 parts of 650 training pairs
python trainall.py <seed> <steps>  -> the three losses side by side, below-normal priority, 3 threads each"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parent; low = dict(cwd=R, creationflags=0x4000)
if sys.argv[1] == "gen":
    go = lambda k: subprocess.run([sys.executable, "gen_pairs.py", str(k), "650", *sys.argv[2:3]], capture_output=True, text=True, **low)
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as ex:
        for q in ex.map(go, range(7)): print(q.stdout.strip(), q.stderr[-300:], flush=True)
else:
    s, n = sys.argv[1:3]
    ps = [subprocess.Popen([sys.executable, "train.py", k, s, n, "3"], stdout=open(R.parent / "data" / f"net_{k}_{s}.log", "w"), stderr=subprocess.STDOUT, **low) for k in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("order", "nce", "trip"))]
    print("exit codes", [p.wait() for p in ps])
