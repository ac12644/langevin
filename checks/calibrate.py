"""Distribution of every (E) gate statistic over finished, valid runs. Usage: pixi run python checks/calibrate.py"""
import json, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "backend")
from langevin.plan import StudyPlan

ws = Path("workspace")
db = sqlite3.connect(ws / "langevin.sqlite")
sources = [(ws / "runs" / rid, plan) for rid, plan in
           db.execute("SELECT id, plan FROM runs WHERE status='done' AND plan IS NOT NULL")]
sources += [(d, (d / "plan.json").read_text()) for d in sorted((ws / "calibration").glob("*"))
            if (d / "status.json").exists() and json.loads((d / "status.json").read_text())["ok"]]
rows = []
for rd, plan in sources:
    rid, p = rd.name, StudyPlan(**json.loads(plan))
    if not (rd / "progress.csv").exists():
        continue
    df, st = pd.read_csv(rd / "progress.csv"), json.loads((rd / "status.json").read_text())
    nvt, npt, prod = (df[df.stage == s] for s in ("nvt", "npt", "production"))
    t, pe, tp = prod.temperature_K.to_numpy(), prod.potential_kJmol.to_numpy(), prod.time_ps.to_numpy()
    slope, ic = np.polyfit(tp, pe, 1)
    rows.append({"run": rid[-7:], "pdb": p.pdb_id, "T": p.temperature_K, "prod_ps": p.production_ps,
                 "nvt_dT": nvt.temperature_K.iloc[len(nvt)//2:].mean() - p.temperature_K,
                 "rho_minus_band": npt.density_gml.iloc[len(npt)//2:].mean() - (1.02 - 0.0011 * (p.temperature_K - 300)),
                 "ke_ratio": (t.std(ddof=1) / t.mean()) / np.sqrt(2 / st["dof"]),
                 "prod_dT": t.mean() - p.temperature_K,
                 "drift_z": abs(slope * (tp[-1] - tp[0])) / (pe - slope * tp - ic).std(ddof=2)})
d = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(d.round(3).to_string(index=False))
print("\nsummary over", len(d), "valid runs")
print(d.drop(columns=["run", "pdb", "T", "prod_ps"]).describe(percentiles=[.05, .5, .95]).round(3).to_string())
