#!/usr/bin/env python3
"""Report completed replications per array task and print the sbatch line for incomplete tasks.

    python check_progress.py --run k07      # main analysis (kappa = 0.7): main + bandapp scenarios
    python check_progress.py --run k1       # sensitivity  (kappa = 1.0): main + bw scenarios
"""
import argparse, json, os
from scenarios import SCEN, NCHUNK, CHUNK

RUNS = {"k07": ("results_k07/raw", ("main", "bandapp"), "slurm/submit_sim_k07.sh"),
        "k1": ("results_k1/raw", ("main", "bw"), "slurm/submit_sim_k1.sh")}
ap = argparse.ArgumentParser()
ap.add_argument("--run", choices=RUNS, required=True)
ap.add_argument("--raw", default=None, help="override the raw-results folder")
a = ap.parse_args()
raw, kinds, script = RUNS[a.run]
raw = a.raw or raw

missing, total, errs, nscen = [], 0, 0, 0
for s in SCEN:
    if s["kind"] not in kinds:
        continue
    nscen += 1
    for k in range(NCHUNK):
        f = os.path.join(raw, s["name"], f"chunk{k:02d}.jsonl"); n = 0
        if os.path.exists(f):
            reps = set()
            for line in open(f):
                try:
                    r = json.loads(line); reps.add(r["rep"]); errs += "error" in r
                except Exception:
                    pass
            n = len(reps)
        total += n
        if n < CHUNK:
            missing.append(s["id"] * NCHUNK + k)
print(f"[{a.run}] replications done: {total}/{nscen * NCHUNK * CHUNK}   errored: {errs}")
if missing:
    def ranges(ids):
        out, st = [], ids[0]
        for x, y in zip(ids, ids[1:] + [None]):
            if y != x + 1:
                out.append(f"{st}-{x}" if x > st else f"{st}"); st = y
        return ",".join(out)
    print(f"{len(missing)} incomplete tasks. Resubmit (after the current array has finished) with:")
    print(f"  sbatch --array={ranges(missing)}%80 {script}")
else:
    print("all tasks complete")
if errs:
    kap = "0.7" if a.run == "k07" else "1.0"
    print(f"to recompute errored replications:  python repair_errors.py --raw {raw} --kappa {kap}")
