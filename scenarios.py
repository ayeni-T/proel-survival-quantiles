"""Scenario list and the mapping SLURM_ARRAY_TASK_ID -> (scenario, chunk).

Run `python scenarios.py` to print the table and the array range to submit.
"""
REPS = 5000            # replications per scenario
CHUNK = 500            # replications per array task  -> 10 tasks per scenario

SIZES = [20, 30, 50, 100, 200, 500]          # per group
CENS = [0.10, 0.20, 0.40]


def build():
    S = []
    for design in ("A", "C"):
        for n in SIZES:
            for c in CENS:
                S.append({"kind": "main", "design": design, "n1": n, "n2": n, "cens": c})
    for (n1, n2) in [(40, 20), (100, 50), (200, 100)]:          # unbalanced, design A
        for c in CENS:
            S.append({"kind": "main", "design": "A", "n1": n1, "n2": n2, "cens": c})
    for (n, c) in [(30, 0.20), (50, 0.40), (100, 0.10)]:       # bandwidth sensitivity
        S.append({"kind": "bw", "design": "A", "n1": n, "n2": n, "cens": c})
    # ---- appended in the 2026 revision (ids 48-63); ids 0-47 above are unchanged, so their
    #      random streams (and results) are identical to the original runs.
    for design in ("A", "C"):                                   # C1: band at the applied configuration
        for n in (50, 100, 200, 500):
            for c in (0.20, 0.40):
                S.append({"kind": "bandapp", "design": design, "n1": n, "n2": n, "cens": c})
    for k, s in enumerate(S):
        s["id"] = k
        s["name"] = (f"{s['kind']}_{s['design']}_n{s['n1']}_{s['n2']}_c{int(round(s['cens']*100))}")
    return S


SCEN = build()
NCHUNK = REPS // CHUNK
NTASK = len(SCEN) * NCHUNK


def ids(kind):
    """Array-task ids of all scenarios of one kind, as a SLURM range string."""
    t = [s["id"] for s in SCEN if s["kind"] == kind]
    return f"{t[0] * NCHUNK}-{(t[-1] + 1) * NCHUNK - 1}"


def task(task_id):
    return SCEN[task_id // NCHUNK], task_id % NCHUNK


if __name__ == "__main__":
    for s in SCEN:
        print(f"{s['id']:3d}  {s['name']}")
    print(f"\n{len(SCEN)} scenarios x {NCHUNK} chunks of {CHUNK} = {NTASK} array tasks "
          f"(--array=0-{NTASK - 1})")
    for k in ("main", "bw", "bandapp"):
        print(f"  {k:8s} tasks {ids(k)}")
