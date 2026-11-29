import os
import sqlite3
import tempfile
from pathlib import Path

os.environ.setdefault("LANGEVIN_WORKSPACE", tempfile.mkdtemp())

import numpy as np
import pandas as pd
import pytest

from langevin import gates
from langevin.plan import StudyPlan, heuristic_plan, static_plan
from langevin.report import build_report
from langevin.store import Store


def by_name(results):
    return {g["name"]: g["status"] for g in results}


def test_default_plan_passes():
    assert "fail" not in by_name(static_plan(StudyPlan(pdb_id="1L2Y"))).values()


@pytest.mark.parametrize("kw,check", [
    (dict(timestep_fs=2.0, constraints="None"), "timestep vs constraints"),
    (dict(padding_nm=0.8, cutoff_nm=1.0), "box padding vs cutoff"),
    (dict(temperature_K=500), "parameter ranges"),
    (dict(production_ps=900), "compute budget"),
    (dict(pdb_id="ABCD"), "structure id"),
])
def test_bad_plans_are_caught(kw, check):
    assert by_name(static_plan(StudyPlan(**{"pdb_id": "1L2Y", **kw})))[check] == "fail"


def test_focus_residues():
    from langevin.plan import residues
    assert residues("72-76, 40") == [40, 72, 73, 74, 75, 76]
    assert by_name(static_plan(StudyPlan(pdb_id="1UBQ", focus_residues="72-76")))["focus residues"] == "pass"
    assert by_name(static_plan(StudyPlan(pdb_id="1UBQ", focus_residues="resname LEU")))["focus residues"] == "fail"
    rep, g = build_report("Residues 72-76 moved {{metric:x}}.", {"x": {"value": 1.0, "unit": "Å"}},
                          StudyPlan(pdb_id="1UBQ", focus_residues="72-76"))
    assert g["status"] == "pass"


def test_sig3():
    from langevin.report import sig3
    assert [sig3(v) for v in (1.0, 0.446, 12.0, 310.2, 97.54, -231000.0)] == ["1.00", "0.446", "12.0", "310", "97.5", "-2.31e+05"]


def test_offline_planner():
    p = heuristic_plan("simulate 1ubq at 310 K for 100 ps")
    assert (p.pdb_id, p.temperature_K, p.production_ps) == ("1UBQ", 310, 100)
    assert heuristic_plan("simulate a protein at 300K").question


def frames(t_mean=300.0, scale=1.0, drift=0.0, dof=18000, n=60, seed=0):
    rng = np.random.default_rng(seed)
    sd = 300 * np.sqrt(2 / dof) * scale
    rows = []
    for stage, rho in (("nvt", None), ("npt", 1.02), ("production", 1.02)):
        for i in range(n):
            vol = 100 + rng.normal(0, 0.3) if rho else 100.0
            rows.append(dict(stage=stage, time_ps=i, temperature_K=rng.normal(t_mean if stage == "production" else 300, sd),
                             potential_kJmol=-9e4 + drift * i + rng.normal(0, 150), volume_nm3=vol,
                             density_gml=(rho or 1.0) + rng.normal(0, 0.003)))
    cfg = dict(timestep_fs=2.0, thermostat_K=300.0, friction_per_ps=1.0, barostat_bar=1.0, barostat_K=300.0, barostat_frequency=25,
               nonbonded_method="PME", cutoff_nm=1.0, constraints=4000, constraints_without_hydrogen=0, seed=1)
    return pd.DataFrame(rows), {"dof": dof, "minimize": {"before": -5e4, "after": -9e4}, "config": cfg}


def test_physical_gates():
    plan = StudyPlan(pdb_id="1L2Y")
    df, st = frames()
    assert set(by_name(gates.early_run(df, st, plan) + gates.physical(df, st, plan)).values()) == {"pass"}
    assert by_name(gates.physical(*frames(t_mean=320), plan))["production temperature"] == "fail"
    assert by_name(gates.physical(*frames(scale=0.3), plan))["kinetic energy distribution"] == "fail"
    assert by_name(gates.physical(*frames(drift=50), plan))["potential energy drift"] == "fail"
    hot = frames(t_mean=400)[0].assign(density_gml=0.908)  # expanded water at 400 K is valid, at 300 K it is not
    assert by_name(gates.early_run(hot, st, StudyPlan(pdb_id="1UBQ", temperature_K=400)))["NPT density"] == "pass"
    assert by_name(gates.early_run(hot, st, plan))["NPT density"] == "fail"


def test_equilibration_detection_discards_transient():
    rng = np.random.default_rng(1)
    x = np.concatenate([np.linspace(10, 0, 30), rng.normal(0, 1, 170)])
    t0, g, ne = gates.equilibrated(x)
    assert t0 >= 20 and ne > 50


def test_log_chain_detects_tampering(tmp_path: Path):
    s = Store(tmp_path / "t.sqlite")
    for i in range(20):
        s.log("r1", "user", "act", i=i)
    assert s.verify_log() == {"ok": True, "entries": 20, "head": s.q("SELECT hash FROM log ORDER BY seq DESC LIMIT 1")[0]["hash"]}
    with pytest.raises(sqlite3.DatabaseError):
        s.x("UPDATE log SET data='{}' WHERE seq=5")
    s.x("DROP TRIGGER log_no_update")
    s.x("UPDATE log SET data='{\"i\": 99}' WHERE seq=5")
    assert s.verify_log()["broken_at"] == 5


def test_evidence_check():
    plan = StudyPlan(pdb_id="1L2Y")
    metrics = {"rmsd_ca_mean": {"value": 1.234, "sem": 0.05, "unit": "Å"}}
    rep, g = build_report("At 300 K with Amber14SB and TIP3P, 1L2Y had RMSD {{metric:rmsd_ca_mean}}.", metrics, plan)
    assert g["status"] == "pass" and "(#claim:rmsd_ca_mean)" in rep["markdown"]
    assert build_report("RMSD {{metric:rmsd_ca_mean}} Å.", metrics, plan)[0]["markdown"] == \
        "RMSD [1.234 ± 0.050 Å](#claim:rmsd_ca_mean)."  # error to 2 s.f., value to match
    assert build_report("RMSD {{metric:rmsd_ca_mean}} over 3 ns.", metrics, plan)[1]["status"] == "fail"
    assert build_report("RMSD was 3.7 Å.", metrics, plan)[1]["status"] == "fail"
    assert build_report("RMSD {{metric:nope}}.", metrics, plan)[1]["status"] == "fail"
    assert build_report("Rg {{metric:rmsd_ca_mean|skip}}", metrics, plan)[1]["status"] == "fail"


def test_regressions_from_fixes():
    from langevin.plan import residues
    m = {"a": {"value": 1.0, "unit": "Å"}, "b": {"value": 2.0, "unit": "Å"}}
    rep, g = build_report("E {{metric:e}} kJ/mol, rho {{metric:r}} g/mL.", {"e": {"value": -5.0, "unit": "kJ/mol"},
                          "r": {"value": 1.0, "unit": "g/mL"}}, StudyPlan(pdb_id="1UBQ"))
    assert rep["markdown"] == "E [-5.00 kJ/mol](#claim:e), rho [1.00 g/mL](#claim:r)." and g["status"] == "pass"
    for text in ("Range {{metric:a}}–{{metric:b}}.", "Ratio {{metric:a}}/{{metric:b}}.", "{{metric:a}} Å to {{metric:b}}."):
        rep, g = build_report(text, m, StudyPlan(pdb_id="1UBQ"))
        assert g["status"] == "pass" and "{{" not in rep["markdown"], text
    for bad in ("1-50000000", "76-72", "0-5"):
        with pytest.raises(ValueError):
            residues(bad)
    assert by_name(static_plan(StudyPlan(pdb_id="1UBQ", reproducible=True)))["reproducible mode"] == "warn"


def test_config_gate_catches_mismatch():
    from langevin.gates import config_matches
    plan = StudyPlan(pdb_id="1L2Y")
    good = frames()[1]["config"]
    assert config_matches(good, plan)["status"] == "pass"
    for change in ({"timestep_fs": 4.0}, {"thermostat_K": 330.0}, {"barostat_frequency": 0}, {"constraints_without_hydrogen": 12}):
        assert config_matches({**good, **change}, plan)["status"] == "fail", change
    assert config_matches(None, plan)["status"] == "fail"


def test_model_and_altloc_selection():
    from langevin.sim import _first_model_best_altlocs
    atom = "ATOM      1  CZ AARG A  42      27.132  29.000  10.000  0.30 10.00           C"
    text = "\n".join(["MODEL        1", atom, atom.replace(" AARG", " BARG").replace("27.132", "28.632").replace("0.30", "0.70"),
                      "ENDMDL", "MODEL        2", atom, "ENDMDL"])
    clean, rec = _first_model_best_altlocs(text)
    assert rec["models_in_file"] == 2 and rec["alternate_locations"][0]["kept"] == "B"
    assert "28.632" in clean and "27.132" not in clean and clean.count("ATOM") == 1


def test_replica_aggregation():
    import json as _json
    import time as _time
    from langevin import replicas
    from langevin.store import STORE, WORKSPACE
    plan = StudyPlan(pdb_id="9ZZZ").model_dump()
    for i, (seed, v, sem) in enumerate([(1, 1.0, 0.01), (2, 1.4, 0.01), (3, 0.8, 0.01), (1, 1.0, 0.01)]):
        rid = f"rep-test-{i}"
        (WORKSPACE / "runs" / rid).mkdir(parents=True, exist_ok=True)
        (WORKSPACE / "runs" / rid / "metrics.json").write_text(_json.dumps(
            {"rmsd_ca_mean": {"label": "RMSD", "unit": "Å", "value": v, "sem": sem}, "ns_per_day": {"label": "s", "unit": "ns/day", "value": 9, "sem": None}}))
        STORE.x("INSERT OR REPLACE INTO runs(id, prompt, status, created, plan) VALUES(?,?,?,?,?)",
                rid, "t", "done", _time.time() + i, _json.dumps({**plan, "seed": seed, "objective": f"text {i}"}))
    agg = replicas.aggregate(plan)
    m = agg["metrics"]["rmsd_ca_mean"]
    assert agg["n"] == 3 and agg["repeated_seeds_excluded"] == 1 and "ns_per_day" not in agg["metrics"]
    assert abs(m["mean"] - 1.0667) < 1e-3 and abs(m["sd"] - 0.3055) < 1e-3 and m["spread_over_within"] > 2
    assert abs(m["ci95"] - 4.303 * m["sem"]) < 1e-3  # t(0.975, df=2)
    assert "Replicas (n = 3" in replicas.markdown(agg) and "1 re-run" in replicas.markdown(agg)
    assert replicas.aggregate({**plan, "temperature_K": 310.0})["n"] == 0  # a different plan is a different group


def test_study_groups_points_and_combines_replicas():
    import json as _json
    import time as _time
    from langevin import app
    from langevin.store import STORE, WORKSPACE
    base = StudyPlan(pdb_id="8YYY").model_dump()
    rows = [("st-0", 300.0, 1, 2.0), ("st-1", 300.0, 2, 4.0), ("st-2", 310.0, 1, 5.0)]  # 2 replicas at 300 K, 1 at 310 K
    for i, (rid, T, seed, v) in enumerate(rows):
        (WORKSPACE / "runs" / rid).mkdir(parents=True, exist_ok=True)
        (WORKSPACE / "runs" / rid / "metrics.json").write_text(_json.dumps({"rg": {"label": "Rg", "unit": "Å", "value": v, "sem": 0.1}}))
        STORE.x("INSERT OR REPLACE INTO runs(id, prompt, status, created, plan) VALUES(?,?,?,?,?)",
                rid, "t", "done", _time.time() + i, _json.dumps({**base, "temperature_K": T, "seed": seed}))
    sid = app.create_study(app.StudyEdit(name="T scan", add=[r[0] for r in rows]))["id"]
    st = app.get_study(sid)
    assert st["varied"] == ["temperature_K"] and [p["params"]["temperature_K"] for p in st["points"]] == [300.0, 310.0]
    a, b = st["points"]
    assert a["n"] == 2 and a["metrics"]["rg"]["mean"] == 3.0 and abs(a["metrics"]["rg"]["sem"] - 1.0) < 1e-9  # between runs
    assert b["n"] == 1 and b["metrics"]["rg"]["sem"] == 0.1  # single run: its own error bar
    assert app.edit_study(sid, app.StudyEdit(remove=["st-2"]))["n_runs"] == 2


def test_run_list_search():
    import time as _time
    from langevin import app
    from langevin.store import STORE
    STORE.x("INSERT OR REPLACE INTO runs(id, prompt, status, created, note) VALUES(?,?,?,?,?)", "q-1", "zebrafish lysozyme", "done", _time.time(), "check tilt")
    STORE.x("INSERT OR REPLACE INTO runs(id, prompt, status, created) VALUES(?,?,?,?)", "q-2", "zebrafish insulin", "failed", _time.time())
    ids = lambda q: {r["id"] for r in app.list_runs(limit=50, q=q)["runs"]}
    assert ids("zebrafish") == {"q-1", "q-2"} and ids("Zebrafish FAILED") == {"q-2"} and ids("tilt") == {"q-1"} and ids("no-such-run") == set()


def test_one_server_per_workspace():
    from langevin import app
    first = app.claim_workspace()
    assert first is not None and app.claim_workspace() is None  # a second server must not start (it would fail live runs)
    first.close()
    assert app.claim_workspace() is not None


def test_running_tension_and_missing_control_warning():
    from langevin import interface
    plan = StudyPlan(kind="interface", surfactant="SDS", n_per_interface=10, area_per_molecule_A2=100.0)  # A = 10 nm2
    du = 0.5
    df = pd.DataFrame({"stage": ["production"] * 200, "time_ps": np.arange(200) * 0.5,
                       "du_plus_kJmol": [du] * 200, "du_minus_kJmol": [-du] * 200})
    r = interface.running_tension(df, plan)
    want = du / (2 * 10.0 * interface.EPS) * interface.KJMOL_NM2_TO_MN_M  # constant dU: every prefix gives the same gamma
    assert len(r["time_ps"]) > 10 and r["time_ps"][-1] == 99.5 and all(abs(g - want) < 1e-9 for g in r["surface_tension_mNm"])
    m = {"water_density_centre": {"value": 1.0}, "surface_tension_forward": {"value": 30.0},
         "surface_tension_backward": {"value": 30.0}, "surface_tension": {"value": 30.0, "sem": 1.0}}
    status = lambda mm: {g["name"]: g["status"] for g in interface.gates(mm, plan)}.get("matched water control")
    assert status(m) == "warn" and status({**m, "surface_pressure": {"value": 20.0}}) is None


def test_methods_text_comes_from_the_plan():
    from langevin.report import methods
    t = methods(StudyPlan(kind="interface", surfactant="SDS", production_ps=2000.0, seed=7).model_dump(), "8.6.1")
    assert "OpenMM 8.6.1" in t and "25 SDS molecules" in t and "2000 ps production" in t and "seed 7" in t and "[TA]" in t
    t = methods(StudyPlan(pdb_id="1L2Y", temperature_K=310.0).model_dump(), "8.6.1")
    assert "PDB 1L2Y" in t and "310 K" in t and "ff14SB" in t and "[TA]" not in t


def test_interface_plan_and_static_checks():
    from langevin.plan import heuristic_plan
    p = heuristic_plan("Surface tension of an SDS monolayer at the air-water interface, 50 Å2 per molecule")
    assert p.kind == "interface" and p.surfactant == "SDS" and p.forcefield == "charmm36-tip3p" and p.area_per_molecule_A2 == 50
    assert not p.question and not [g for g in static_plan(p) if g["status"] == "fail"]
    w = heuristic_plan("pure water slab control, no surfactant, air-water interface")
    assert w.surfactant == "none"
    names = lambda q: {g["name"] for g in static_plan(q) if g["status"] == "fail"}
    assert "force field" in names(p.model_copy(update={"forcefield": "amber14sb-tip3p"}))
    assert "box width vs cutoff" in names(p.model_copy(update={"n_per_interface": 9, "area_per_molecule_A2": 30}))
    assert "vacuum gap" in names(p.model_copy(update={"vacuum_nm": 3.0}))


def test_surface_tension_formula():
    from langevin import interface
    # constant dU: gamma = dU / dA exactly; dA = 2 * A * eps
    A, du = 10.0, 0.5
    g = interface.surface_tension([du] * 50, A, 300, +1)
    assert abs(g - du / (2 * A * interface.EPS) * interface.KJMOL_NM2_TO_MN_M) < 1e-9
    assert abs(interface.surface_tension([-du] * 50, A, 300, -1) - g) < 1e-9  # backward sign convention


def test_negative_surface_tension_fails():
    from langevin import interface
    m = lambda g: {"water_density_centre": {"value": 1.0}, "surface_tension_forward": {"value": g},
                   "surface_tension_backward": {"value": g}, "surface_tension": {"value": g, "sem": 1.0}}
    status = lambda g: {x["name"]: x["status"] for x in interface.gates(m(g), None)}["positive surface tension"]
    assert status(30.0) == "pass" and status(-3.0) == "fail"


def test_interface_build_geometry(tmp_path):
    import numpy as np
    from openmm import app
    from langevin import interface
    from langevin.plan import FORCEFIELDS
    ff = app.ForceField(*FORCEFIELDS["charmm36-tip3p"])
    rec = interface.build("SDS", 9, 50.0, 3.0, 3.0, ff, tmp_path, seed=1)
    top, xyz = rec["topology"], rec["positions"]
    assert rec["n_surfactant"] == 18 and rec["n_counterions"] == 18
    ow = [a.index for a in top.atoms() if a.residue.name == "HOH" and a.element.symbol == "O"]
    assert 3.0 - 0.05 <= xyz[ow, 2].min() and xyz[ow, 2].max() <= 6.0 + 0.05  # waters inside the slab, none in vacuum
    s = [a.index for a in top.atoms() if a.element.symbol == "S"]
    assert sorted(np.round(xyz[s, 2], 1)) == [2.9] * 9 + [5.9] * 9 or (np.abs(xyz[s, 2] - 3.15) < 0.2).sum() == 9
    system = ff.createSystem(top)  # every residue matches a CHARMM36 template
    q = sum(f.getParticleParameters(i)[0]._value for f in system.getForces() if type(f).__name__ == "NonbondedForce"
            for i in range(f.getNumParticles()))
    assert abs(q) < 1e-6


def test_surfactant_tails_do_not_overlap(tmp_path):
    import numpy as np
    from openmm import app
    from langevin import interface
    from langevin.plan import FORCEFIELDS
    ff = app.ForceField(*FORCEFIELDS["charmm36-tip3p"])
    rec = interface.build("SDS", 25, 45.0, 3.0, 4.0, ff, tmp_path, seed=4)  # seed 4 used to overlap two tails
    top, x, L = rec["topology"], rec["positions"], rec["box_nm"][0]
    mols = {}
    for a in top.atoms():
        if a.residue.name == "SDS":
            mols.setdefault(a.residue.index, []).append(a.index)
    m = [x[v] for v in mols.values()]
    assert min(interface._min_gap(a, b, L) for i, a in enumerate(m) for b in m[i + 1:]) >= 0.15  # was 0.015


def test_control_is_pure_water_same_box():
    """Only finished pure-water runs in the same box (any surfactant count) count as the control."""
    import json
    from langevin import interface
    from langevin.store import STORE, WORKSPACE
    base = dict(kind="interface", forcefield="charmm36-tip3p", cutoff_nm=1.2, water_nm=3.0, vacuum_nm=3.0)
    def done(rid, surf, n, area, gamma):
        plan = StudyPlan(**base, surfactant=surf, n_per_interface=n, area_per_molecule_A2=area)
        STORE.x("INSERT INTO runs(id, prompt, status, created, plan) VALUES (?,?,?,?,?)",
                rid, "t", "done", rid, plan.model_dump_json())
        (WORKSPACE / "runs" / rid).mkdir(parents=True, exist_ok=True)
        (WORKSPACE / "runs" / rid / "metrics.json").write_text(json.dumps({"surface_tension": {"value": gamma, "sem": 1.0}}))
    done("ctl-water", "none", 25, 45.0, 52.0)
    done("ctl-sds", "SDS", 25, 45.0, 30.0)   # a surfactant run must never count as a control
    done("ctl-other", "none", 25, 60.0, 99.0)  # different box
    want = StudyPlan(**base, surfactant="SDS", n_per_interface=20, area_per_molecule_A2=56.25)
    g, sem, ids = interface.control(want)
    assert (g, ids) == (52.0, "ctl-water")


def test_report_can_be_rewritten_after_network_loss(monkeypatch):
    import json, time
    import anthropic, httpx
    from langevin import llm, pipeline, report
    from langevin.store import STORE

    def offline(*a, **k):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))
    monkeypatch.setattr(llm, "enabled", lambda: True)
    monkeypatch.setattr(llm, "report", offline)
    monkeypatch.setattr(report, "template", lambda *a: "Surface tension was {{metric:surface_tension}}.")
    plan = StudyPlan(kind="interface", forcefield="charmm36-tip3p", surfactant="none")
    m = {"surface_tension": {"label": "Surface tension", "unit": "mN/m", "value": 55.1, "sem": 2.4, "n_eff": None,
                             "source": "progress.csv", "artifact": None}}

    def fake_run(rid, reached):
        pipeline.run_dir(rid).mkdir(parents=True)
        (pipeline.run_dir(rid) / "metrics.json").write_text(json.dumps(m))
        STORE.x("INSERT INTO runs(id, prompt, status, created, plan) VALUES(?,?,?,?,?)",
                rid, "t", "failed", time.time(), plan.model_dump_json())
        STORE.emit(rid, "gate.result", rung=3, name="positive surface tension", status="pass", detail="55.1")
        if reached:
            STORE.emit(rid, "step.started", step="report", label="Writing the report")

    fake_run("t-early", reached=False)  # failed before its checks were all passed: no report allowed
    with pytest.raises(ValueError):
        pipeline.rereport("t-early")
    fake_run("t-net", reached=True)
    pipeline.rereport("t-net")
    for _ in range(100):
        if pipeline._status_of("t-net") not in pipeline.ACTIVE:
            break
        time.sleep(0.05)
    assert pipeline._status_of("t-net") == "done"
    assert json.loads((pipeline.run_dir("t-net") / "report.json").read_text())["author"] == "template (model unreachable)"
    with pytest.raises(ValueError):  # a done run is not rewritten
        pipeline.rereport("t-net")
