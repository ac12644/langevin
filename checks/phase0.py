"""Phase 0 checks: run with `pixi run python checks/phase0.py`.

1. Which OpenMM platforms exist here.
2. Ligand path with OpenFF Sage + NAGL charges only (no AmberTools).
3. Restart: State XML vs binary checkpoint across platforms.
"""
import shutil
import tempfile
import time
from pathlib import Path

import openmm
from openmm import unit
from openff.toolkit import ForceField, Molecule

print("openmm", openmm.__version__)
platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
print("platforms:", platforms)

# --- 2. ligand path without AmberTools -------------------------------------
assert shutil.which("antechamber") is None, "AmberTools is on PATH; this check must run without it"
mol = Molecule.from_smiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
mol.generate_conformers(n_conformers=1)
t = time.time()
mol.assign_partial_charges("openff-gnn-am1bcc-1.0.0.pt")
print(f"NAGL charges in {time.time() - t:.1f}s, net {sum(mol.partial_charges.m):+.3f}")
assert abs(sum(mol.partial_charges.m)) < 1e-3

ff = ForceField("openff-2.3.0.offxml")
interchange = ff.create_interchange(mol.to_topology(), charge_from_molecules=[mol])
system = interchange.to_openmm()
positions = interchange.positions.to_openmm()


def make_context(platform_name):
    integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName(platform_name))
    return ctx, integ


fast = "OpenCL" if "OpenCL" in platforms else "CUDA" if "CUDA" in platforms else "CPU"
ctx, integ = make_context(fast)
ctx.setPositions(positions)
openmm.LocalEnergyMinimizer.minimize(ctx)
integ.step(5000)
e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
print(f"ligand MD on {fast}: 5000 steps ok, potential energy {e:.1f} kJ/mol")
assert e == e, "energy is NaN"

# --- 3. restart: State XML vs checkpoint ------------------------------------
tmp = Path(tempfile.mkdtemp())
state = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True)
(tmp / "state.xml").write_text(openmm.XmlSerializer.serialize(state))
(tmp / "run.chk").write_bytes(ctx.createCheckpoint())

for target in [p for p in platforms if p != "Reference"]:
    c2, i2 = make_context(target)
    c2.setState(openmm.XmlSerializer.deserialize((tmp / "state.xml").read_text()))
    e2 = c2.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    i2.step(100)
    xml_ok = abs(e2 - e) < 0.5
    try:
        c3, _ = make_context(target)
        c3.loadCheckpoint((tmp / "run.chk").read_bytes())
        chk = "loaded"
    except Exception as exc:  # expected off the original platform
        chk = f"FAILED ({type(exc).__name__})"
    print(f"restore {fast} -> {target}: State XML {'ok' if xml_ok else 'MISMATCH'} (dE={e2 - e:+.3f} kJ/mol), checkpoint {chk}")
    assert xml_ok

print("all phase 0 checks passed")
