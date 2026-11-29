"""Replica groups: runs whose approved plans are identical except for the seed, and their combined statistics."""
import hashlib
import json

import numpy as np
from scipy import stats

from .plan import StudyPlan
from .store import STORE, WORKSPACE

FREE_TEXT = {"seed", "objective", "rationale", "question"}  # not part of what was simulated
NOT_SCIENCE = {"ns_per_day"}  # machine speed, not a property of the molecule


def plan_key(plan: dict) -> str:
    full = StudyPlan(**plan).model_dump()  # fills fields added after older plans were saved
    return hashlib.sha256(json.dumps({k: v for k, v in full.items() if k not in FREE_TEXT}, sort_keys=True).encode()).hexdigest()[:16]


def members(plan: dict, statuses=("done",)):
    key, out = plan_key(plan), []
    for r in STORE.q(f"SELECT id, plan, status, created FROM runs WHERE plan IS NOT NULL AND status IN "
                     f"({','.join('?' * len(statuses))}) ORDER BY created", *statuses):
        p = json.loads(r["plan"])
        if plan_key(p) == key:
            out.append({"id": r["id"], "seed": p["seed"], "status": r["status"]})
    return out


def aggregate(plan: dict, include: str | None = None):
    """Combine the metrics of every finished replica (plus `include`, a run still writing its report).
    Uncertainty comes from the spread between replicas."""
    runs = members(plan)
    if include and include not in {r["id"] for r in runs}:
        runs.append({"id": include, "seed": plan["seed"], "status": "this run"})
    return combine(runs, plan_key(plan))


def combine(runs, key=None):
    """Statistics across the given runs ({id, seed, status}); a repeated seed counts once."""
    per_run, seeds, repeats = {}, set(), 0
    for r in runs:
        path = WORKSPACE / "runs" / r["id"] / "metrics.json"
        if not path.exists():
            continue
        if r["seed"] in seeds:  # same seed = a re-run of the same trajectory, not an independent sample
            repeats += 1
            continue
        seeds.add(r["seed"])
        per_run[r["id"]] = json.loads(path.read_text())
    base = {"key": key, "runs": runs, "n": len(per_run), "repeated_seeds_excluded": repeats}
    out = {}
    if len(per_run) < 2:
        return {**base, "metrics": out}
    keys = set.intersection(*(set(m) for m in per_run.values())) - NOT_SCIENCE
    for k in sorted(keys):
        ms = [m[k] for m in per_run.values()]
        vals = np.array([m["value"] for m in ms], float)
        n, sd = len(vals), float(vals.std(ddof=1))
        if sd == 0:  # a setting or a literature constant, not a sampled quantity
            continue
        sem = sd / np.sqrt(n)
        within = [m["sem"] for m in ms if m.get("sem")]
        within_med = float(np.median(within)) if within else None
        out[k] = {"label": ms[0]["label"], "unit": ms[0]["unit"], "n": n, "values": vals.round(6).tolist(),
                  "mean": float(vals.mean()), "sd": sd, "sem": float(sem),
                  "ci95": float(stats.t.ppf(0.975, n - 1) * sem),
                  "within_run_sem_median": within_med,
                  # >2 means the per-run error bars are too small to describe run-to-run variation
                  "spread_over_within": round(sd / within_med, 1) if within_med else None}
    return {**base, "metrics": out}


def markdown(agg) -> str:
    """Code-written report section (numbers come from artefacts, not from the model)."""
    if agg["n"] < 2:
        return ""
    from .report import sig3
    rows = ["| Quantity | Replica values | Mean ± SEM | 95% CI half-width |", "|---|---|---|---|"]
    flagged = []
    for k, m in agg["metrics"].items():
        rows.append(f"| {m['label']} ({m['unit']}) | {', '.join(sig3(v) for v in m['values'])} | "
                    f"{sig3(m['mean'])} ± {sig3(m['sem'])} | ± {sig3(m['ci95'])} |")
        if m["spread_over_within"] and m["spread_over_within"] > 2:
            flagged.append(f"{m['label']} ({m['spread_over_within']:g}x)")
    note = (f"\n\nThe spread between replicas is more than twice the single-run error bar for: {', '.join(flagged)}. "
            "Quote the replica values above, not single-run uncertainties." if flagged else "")
    same_seed = (f"\n\n{agg['repeated_seeds_excluded']} re-run(s) with a repeated seed were excluded: "
                 "they repeat a trajectory instead of sampling a new one." if agg["repeated_seeds_excluded"] else "")
    return (f"\n\n## Replicas (n = {agg['n']}, computed by code)\n"
            "Uncertainty here is the spread between independent runs (different random seeds), the honest error bar "
            "for short simulations.\n\n" + "\n".join(rows) + note + same_seed)
