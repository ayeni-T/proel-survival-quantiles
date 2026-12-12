#!/usr/bin/env python3
"""Recompute errored replications in place (same seeds) with the current code.
    python repair_errors.py --raw results/raw
"""
import argparse, glob, json, os
import numpy as np
from scenarios import SCEN
from dgp import generate
import run_sim
from run_sim import run_one, BASE_SEED

ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="results/raw")
ap.add_argument("--kappa", type=float, required=True, help="the kappa this results folder was run with")
a = ap.parse_args(); run_sim.KAPPA = a.kappa
byname = {s["name"]: s for s in SCEN}
fixed = still = 0
for f in sorted(glob.glob(os.path.join(a.raw, "*", "chunk*.jsonl"))):
    s = byname[os.path.basename(os.path.dirname(f))]
    chunk = int(os.path.basename(f)[5:7])
    lines = open(f).read().splitlines()
    out, changed = [], False
    for line in lines:
        try:
            r = json.loads(line)
        except Exception:
            changed = True; continue
        if "error" in r:
            rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, s["id"], chunk, r["rep"]]))
            args = generate(s["n1"], s["n2"], s["cens"], s["design"], rng)
            try:
                rec = run_one(s, args)
                fixed += 1
            except Exception as e:
                rec = {"error": repr(e)}; still += 1
            rec["rep"] = r["rep"]; line = json.dumps(rec, separators=(",", ":")); changed = True
        out.append(line)
    if changed:
        open(f + ".tmp", "w").write("\n".join(out) + "\n"); os.replace(f + ".tmp", f)
print(f"repaired {fixed} replications; {still} still failing")
