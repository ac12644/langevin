"""Simulation tools: fetch, prepare, build, and the MD job (run in its own process)."""
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import openmm
from openmm import app, unit

AMINO = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
         "SER", "THR", "TRP", "TYR", "VAL", "ACE", "NME", "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN"}
WATER = {"HOH", "WAT", "DOD"}
MAX_GAP = 10
SEEDED = threading.Lock()  # prepare/build seed the shared random module; hold this around them
CONSTRAINTS = {"None": None, "HBonds": app.HBonds, "AllBonds": app.AllBonds, "HAngles": app.HAngles}
KJ = unit.kilojoule_per_mole
DETACHED = os.environ.get("LANGEVIN_DETACHED") == "1"  # remote job, meant to outlive its ssh session
EPS = 1e-3  # relative area change for the test-area surface tension perturbation
R = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(KJ / unit.kelvin)


def _net_charge(system):
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    return round(sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                     for i in range(nb.getNumParticles())), 4)


def _deterministic_cpu():
    """CPU platform made bit-reproducible (one thread, deterministic forces). Used for the small preparation
    minimisations; set as defaults because PDBFixer and Modeller accept a platform but not properties."""
    cpu = openmm.Platform.getPlatformByName("CPU")
    cpu.setPropertyDefaultValue("Threads", "1")
    cpu.setPropertyDefaultValue("DeterministicForces", "true")
    return cpu


def _state(res):
    """Protonation state from the residue's hydrogens; None for residues without titratable variants."""
    h = {a.name for a in res.atoms()}
    if res.name == "HIS":
        return {(True, True): "HIP", (True, False): "HID", (False, True): "HIE"}.get(("HD1" in h, "HE2" in h), "HIN")
    return {"ASP": "ASH" if "HD2" in h else "ASP", "GLU": "GLH" if "HE2" in h else "GLU",
            "LYS": "LYS" if "HZ3" in h else "LYN", "CYS": "CYS" if "HG" in h else "CYX"}.get(res.name)


def _first_model_best_altlocs(text):
    """Keep model 1 only and, per residue, the alternate location with the highest mean occupancy
    (OpenMM would otherwise keep whichever is listed first). Returns (clean_text, record)."""
    lines, n_models = [], text.count("\nMODEL ") + text.startswith("MODEL ")
    for l in text.splitlines():
        if l.startswith("ENDMDL"):
            break
        lines.append(l)
    occ = {}
    for l in lines:
        if l.startswith(("ATOM", "HETATM")) and l[16] != " ":
            occ.setdefault((l[21], l[22:27], l[17:20]), {}).setdefault(l[16], []).append(float(l[54:60] or 0))
    keep = {res: max(alts, key=lambda a: (sum(alts[a]) / len(alts[a]), -ord(a))) for res, alts in occ.items()}
    out = []
    for l in lines:
        if l.startswith(("ATOM", "HETATM", "ANISOU")) and l[16] != " ":
            if l[16] != keep.get((l[21], l[22:27], l[17:20])):
                continue
            l = l[:16] + " " + l[17:]
        out.append(l)
    chosen = [{"residue": f"{c}:{name}{num.strip()}", "kept": k,
               "occupancy": round(sum(occ[(c, num, name)][k]) / len(occ[(c, num, name)][k]), 2),
               "dropped": sorted(a for a in occ[(c, num, name)] if a != k)}
              for (c, num, name), k in keep.items()]
    return "\n".join(out) + "\n", {"models_in_file": max(n_models, 1), "model_used": 1, "alternate_locations": chosen}


def fetch(pdb_id, cache: Path, dest: Path):
    cache.mkdir(parents=True, exist_ok=True)
    src = cache / f"{pdb_id.upper()}.pdb"
    if not src.exists():
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", timeout=30) as r:
                src.write_bytes(r.read())
        except urllib.error.HTTPError as e:
            raise ValueError(f"PDB entry {pdb_id} could not be downloaded (HTTP {e.code}); "
                             "large entries without a PDB-format file are not supported") from None
    dest.write_bytes(src.read_bytes())


def prepare(src: Path, ph, ff_files, dest: Path):
    """PDBFixer repair plus protonation. Returns the preparation record the researcher approves."""
    from pdbfixer import PDBFixer
    random.seed(0)  # PDBFixer/Modeller place new atoms with the random module
    clean, picked = _first_model_best_altlocs(src.read_text())
    clean_path = dest.with_name("input_model1.pdb")
    clean_path.write_text(clean)
    fixer = PDBFixer(filename=str(clean_path))
    fixer.platform = _deterministic_cpu()  # its small minimisations otherwise run on the non-deterministic GPU
    clean_path.unlink()
    rec = {"source": src.name, "ph": ph, "refused": None, **picked}

    fixer.findMissingResidues()
    chains = list(fixer.topology.chains())
    filled, dropped = [], []
    for (ci, ri), names in list(fixer.missingResidues.items()):
        chain = chains[ci]
        entry = {"chain": chain.id, "after_residue_index": ri, "residues": names}
        if ri == 0 or ri == len(list(chain.residues())):
            del fixer.missingResidues[(ci, ri)]  # do not invent floppy termini
            dropped.append(entry)
        elif len(names) > MAX_GAP:
            rec["refused"] = (f"chain {chain.id} has an internal gap of {len(names)} missing residues "
                              f"(limit {MAX_GAP}); modelling it would be unreliable")
        else:
            filled.append(entry)
    rec["gaps_filled"], rec["terminal_residues_not_built"] = filled, dropped
    if rec["refused"]:
        return rec

    fixer.findNonstandardResidues()
    rec["nonstandard_replaced"] = [{"residue": f"{r.chain.id}:{r.name}{r.id}", "replaced_by": rep}
                                   for r, rep in fixer.nonstandardResidues]
    fixer.replaceNonstandardResidues()
    rec["heterogens_removed"] = dict(Counter(r.name for r in fixer.topology.residues()
                                             if r.name not in AMINO and r.name not in WATER))
    rec["crystal_waters_removed"] = sum(1 for r in fixer.topology.residues() if r.name in WATER)
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    rec["heavy_atoms_added"] = (sum(len(v) for v in fixer.missingAtoms.values())
                                + sum(len(v) for v in fixer.missingTerminals.values()))
    fixer.addMissingAtoms(seed=0)

    ff = app.ForceField(*ff_files)
    m = app.Modeller(fixer.topology, fixer.positions)
    m.addHydrogens(ff, pH=ph, platform=_deterministic_cpu())  # relaxes new H atoms by minimisation
    # Read states from the hydrogens actually present: addHydrogens' return value omits auto-chosen ASH/GLH.
    rec["protonation_variants"] = [{"residue": f"{r.chain.id}:{r.name}{r.id}", "variant": v}
                                   for r in m.topology.residues() if (v := _state(r)) not in (None, r.name)]
    rec["protonation_method"] = ("OpenMM model pKa values at the requested pH; environment-dependent pKa shifts "
                                 "(e.g. buried or salt-bridged residues) are not predicted")
    rec["disulfides"] = [f"{a.residue.name}{a.residue.id}-{b.residue.name}{b.residue.id}"
                         for a, b in m.topology.bonds() if a.name == "SG" and b.name == "SG"]
    rec["net_charge"] = _net_charge(ff.createSystem(m.topology, nonbondedMethod=app.NoCutoff))
    rec["chains"] = [c.id for c in m.topology.chains()]
    rec["residues"], rec["atoms"] = m.topology.getNumResidues(), m.topology.getNumAtoms()
    with open(dest, "w") as f:
        app.PDBFile.writeFile(m.topology, m.positions, f, keepIds=True)
    return rec


def build(prepared: Path, plan, ff_files, rd: Path):
    pdb = app.PDBFile(str(prepared))
    ff = app.ForceField(*ff_files)
    m = app.Modeller(pdb.topology, pdb.positions)
    random.seed(plan.seed)  # addSolvent picks which waters become ions at random
    m.addSolvent(ff, model="tip3p", padding=plan.padding_nm * unit.nanometer,
                 ionicStrength=plan.ionic_strength_M * unit.molar, neutralize=True)
    system = ff.createSystem(m.topology, nonbondedMethod=app.PME, nonbondedCutoff=plan.cutoff_nm * unit.nanometer,
                             constraints=CONSTRAINTS[plan.constraints], rigidWater=True, ewaldErrorTolerance=5e-4)
    with open(rd / "solvated.pdb", "w") as f:
        app.PDBFile.writeFile(m.topology, m.positions, f)
    (rd / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    names = Counter(r.name for r in m.topology.residues())
    vecs = m.topology.getPeriodicBoxVectors()
    return {"n_atoms": m.topology.getNumAtoms(), "n_protein_atoms": pdb.topology.getNumAtoms(),
            "n_waters": names["HOH"], "n_na": names["NA"], "n_cl": names["CL"],
            "box_nm": [round(vecs[i][i].value_in_unit(unit.nanometer), 3) for i in range(3)],
            "net_charge": _net_charge(system), "n_constraints": system.getNumConstraints()}


class TestArea:
    """Energy change for a +/- EPS area change at constant volume, moving whole molecules by their centre of mass
    (molecules keep their internal geometry, so constraints stay satisfied)."""

    def __init__(self, groups, mass):
        self.groups, self.mass = groups, mass
        self.gid = np.empty(len(mass), int)
        for g, idx in enumerate(groups):
            self.gid[idx] = g
        self.gmass = np.bincount(self.gid, weights=mass)

    def deltas(self, ctx):
        st = ctx.getState(getPositions=True, getEnergy=True)
        x = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = [v.value_in_unit(unit.nanometer) for v in st.getPeriodicBoxVectors()]
        u0 = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        com = np.stack([np.bincount(self.gid, weights=self.mass * x[:, d]) / self.gmass for d in range(3)], 1)
        out = []
        for eps in (EPS, -EPS):
            s = np.array([math.sqrt(1 + eps), math.sqrt(1 + eps), 1 / (1 + eps)])
            ctx.setPeriodicBoxVectors(*(openmm.Vec3(*(np.array(v) * s)) for v in box))
            ctx.setPositions(x + (com * (s - 1))[self.gid])
            out.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) - u0)
        ctx.setPeriodicBoxVectors(*(openmm.Vec3(*v) for v in box))
        ctx.setPositions(x)
        return out  # [dU(+eps), dU(-eps)] in kJ/mol


class _Cancelled(Exception):
    pass


def run_job(rd: str, plan: dict):
    """Process entry point. Writes progress.csv as it goes and status.json at the end."""
    rd, status = Path(rd), {"ok": False, "parent_pid": os.getppid()}
    try:
        _run(rd, plan, status)
        status["ok"] = True
    except _Cancelled:
        status["cancelled"] = True
    except Exception as e:  # reported to the researcher as a failed stability gate
        status["error"] = f"{type(e).__name__}: {e}"
    (rd / "status.json").write_text(json.dumps(status, indent=2))


def _run(rd: Path, p: dict, status: dict):
    system = openmm.XmlSerializer.deserialize((rd / "system.xml").read_text())
    pdb = app.PDBFile(str(rd / "solvated.pdb"))
    iface = p.get("kind") == "interface"
    # interface: no protein, the trajectory holds every atom (water/surfactant density profiles), no restraints
    protein = pdb.topology if iface else app.PDBFile(str(rd / "prepared.pdb")).topology
    n_prot = protein.getNumAtoms()  # Modeller keeps the protein atoms first
    dcd_stride = max(1, round(5.0 / p["report_interval_ps"])) if iface else 1  # interface: a frame every 5 ps
    ta = TestArea([np.array([a.index for a in r.atoms()]) for r in pdb.topology.residues()],
                  np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])) if iface else None
    temp, dt = p["temperature_K"] * unit.kelvin, p["timestep_fs"]
    every = max(1, round(p["report_interval_ps"] * 1000 / dt))
    n = system.getNumParticles()
    dof = 3 * n - system.getNumConstraints() - 3 * any(isinstance(f, openmm.CMMotionRemover) for f in system.getForces())
    mass = sum(system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n))
    status.update(dof=dof, n_atoms=n, report_every_steps=every, seed=p["seed"])

    # Heavy-atom restraints for the NVT stage, switched off (k=0) afterwards.
    rest = openmm.CustomExternalForce("k*periodicdistance(x,y,z,x0,y0,z0)^2")
    rest.addGlobalParameter("k", 1000.0)
    for v in ("x0", "y0", "z0"):
        rest.addPerParticleParameter(v)
    for a in pdb.topology.atoms():
        if not iface and a.index < n_prot and a.element is not None and a.element.symbol != "H":
            rest.addParticle(a.index, pdb.positions[a.index].value_in_unit(unit.nanometer))
    system.addForce(rest)

    def context():
        err = None
        # Bitwise reproducibility measured on this Mac: only single-threaded CPU with deterministic forces.
        # GPU (OpenCL) and multi-threaded CPU differ from the first force evaluation and diverge chaotically.
        choices = ([("CPU", {"DeterministicForces": "true", "Threads": "1"})] if p.get("reproducible")
                   else [("CUDA", {}), ("OpenCL", {}), ("CPU", {})])
        for name, props in choices:
            try:
                integ = openmm.LangevinMiddleIntegrator(temp, 1 / unit.picosecond, dt * unit.femtosecond)
                integ.setRandomNumberSeed(p["seed"])
                ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(name), props)
                status["bitwise_reproducible"] = bool(props)
                return ctx, integ
            except Exception as e:
                err = e
        raise err

    out = open(rd / "progress.csv", "w")
    out.write("stage,step,time_ps,potential_kJmol,kinetic_kJmol,temperature_K,volume_nm3,density_gml"
              + (",du_plus_kJmol,du_minus_kJmol\n" if iface else "\n"))
    step, frame = 0, 0

    def segment(stage, ps, ctx, integ, dcd=None):
        nonlocal step, frame
        for _ in range(round(ps * 1000 / dt / every)):
            integ.step(every)
            step += every
            write = dcd is not None and frame % dcd_stride == 0
            # interface frames are wrapped into the box, whole molecules at a time, so the slab stays a slab in the
            # viewer and in z-profiles; protein frames stay unwrapped so RMSD sees a continuous path
            st = ctx.getState(getEnergy=True, getPositions=write, enforcePeriodicBox=bool(iface and write))
            pe, ke = st.getPotentialEnergy().value_in_unit(KJ), st.getKineticEnergy().value_in_unit(KJ)
            if not (math.isfinite(pe) and math.isfinite(ke)):
                raise RuntimeError(f"non-finite energy during {stage} at step {step}")
            vol = st.getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)
            extra = "".join(f",{d:.4f}" for d in ta.deltas(ctx)) if ta and stage == "production" else ",," if ta else ""
            out.write(f"{stage},{step},{step * dt / 1000:.4f},{pe:.3f},{ke:.3f},{2 * ke / (dof * R):.3f},"
                      f"{vol:.4f},{mass * 1.66054e-3 / vol:.5f}{extra}\n")
            out.flush()
            if dcd is not None:
                frame += 1
            if write:
                dcd.writeModel(st.getPositions(asNumpy=True)[:n_prot], periodicBoxVectors=st.getPeriodicBoxVectors())
            if not DETACHED and os.getppid() != status["parent_pid"]:  # the server died: stop instead of running unwatched
                status["orphaned"] = True
                raise _Cancelled()
            if (rd / "cancel").exists():
                raise _Cancelled()

    ctx, integ = context()
    status["platform"] = ctx.getPlatform().getName()
    ctx.setPeriodicBoxVectors(*pdb.topology.getPeriodicBoxVectors())
    ctx.setPositions(pdb.positions)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 5000)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    status["minimize"] = {"before": e0, "after": e1}
    ctx.setVelocitiesToTemperature(temp, p["seed"])
    segment("nvt", p["nvt_ps"], ctx, integ)

    baro = None
    if iface:  # fixed box: a barostat would squeeze the vacuum; the second stage is a longer NVT equilibration
        segment("equil", p["npt_ps"], ctx, integ)
    else:
        state = ctx.getState(getPositions=True, getVelocities=True)
        del ctx, integ
        baro = openmm.MonteCarloBarostat(p["pressure_bar"] * unit.bar, temp, 25)
        baro.setRandomNumberSeed(p["seed"])
        system.addForce(baro)
        ctx, integ = context()
        ctx.setState(state)
        ctx.setParameter("k", 0.0)
        segment("npt", p["npt_ps"], ctx, integ)

    with open(rd / "traj.dcd", "wb") as f:
        dcd = app.DCDFile(f, protein, dt * unit.femtosecond, firstStep=step, interval=every * dcd_stride)
        t0, s0 = time.time(), step
        segment("production", p["production_ps"], ctx, integ, dcd)
        status["ns_per_day"] = round((step - s0) * dt * 1e-6 / ((time.time() - t0) / 86400), 1)
    out.close()
    final = ctx.getState(getPositions=True, getVelocities=True, getParameters=True)
    (rd / "state.xml").write_text(openmm.XmlSerializer.serialize(final))
    status["steps"] = step
    # What actually ran (system with barostat + restraint, and the integrator), read back from the live objects,
    # so a code gate can compare it with the approved plan.
    (rd / "system_run.xml").write_text(openmm.XmlSerializer.serialize(system))
    (rd / "integrator.xml").write_text(openmm.XmlSerializer.serialize(integ))
    nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    pairs = [system.getConstraintParameters(i)[:2] for i in range(system.getNumConstraints())]
    status["config"] = {
        "timestep_fs": integ.getStepSize().value_in_unit(unit.femtosecond),
        "thermostat_K": integ.getTemperature().value_in_unit(unit.kelvin),
        "friction_per_ps": integ.getFriction().value_in_unit(unit.picosecond ** -1),
        "barostat_bar": baro.getDefaultPressure().value_in_unit(unit.bar) if baro else None,
        "barostat_K": baro.getDefaultTemperature().value_in_unit(unit.kelvin) if baro else None,
        "barostat_frequency": baro.getFrequency() if baro else 0,
        "switch_nm": nb.getSwitchingDistance().value_in_unit(unit.nanometer) if nb.getUseSwitchingFunction() else None,
        "nonbonded_method": {openmm.NonbondedForce.PME: "PME"}.get(nb.getNonbondedMethod(), str(nb.getNonbondedMethod())),
        "cutoff_nm": nb.getCutoffDistance().value_in_unit(unit.nanometer),
        "constraints": len(pairs),
        "constraints_without_hydrogen": sum(1 for a, b in pairs if min(masses[a], masses[b]) > 1.5),
        "seed": integ.getRandomNumberSeed(),
    }


if __name__ == "__main__":  # remote runner: python sim.py <run dir> (reads plan.json there)
    import sys
    run_job(sys.argv[1], json.loads((Path(sys.argv[1]) / "plan.json").read_text()))
