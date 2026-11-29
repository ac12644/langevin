"""Surfactant monolayers at the air-water interface: build (no Packmol), and surface tension by the test-area method.

Geometry: a water slab centred in an elongated box (vacuum above and below), with the same number of surfactants
at both interfaces, heads in the water and tails pointing into the vacuum. A pure-water slab with the same box
is the control: surface pressure = gamma(water) - gamma(monolayer).
"""
import math
import random

import numpy as np
import openmm
from openmm import app, unit

from .sim import EPS, TestArea  # noqa: F401 (TestArea lives in sim.py, which runs remotely)

# CHARMM36 (shipped with OpenMM) residue templates, validated for these molecules. `head` is the element of the
# atom placed at the water surface; `charge` is the net charge (counterions are added to neutralise).
SURFACTANTS = {
    "SDS": {"smiles": "CCCCCCCCCCCCOS(=O)(=O)[O-]", "head": "S", "charge": -1,
            "name": "sodium dodecyl sulfate (anionic)"},
    "DPC": {"smiles": "CCCCCCCCCCCCOP(=O)([O-])OCC[N+](C)(C)C", "head": "P", "charge": 0,
            "name": "dodecylphosphocholine (zwitterionic)"},
    "LDAO": {"smiles": "CCCCCCCCCCCC[N+](C)(C)[O-]", "head": "N", "charge": 0,
             "name": "lauryldimethylamine oxide (zwitterionic)"},
}
FORCEFIELD = ["charmm36.xml", "charmm36/water.xml"]
KJMOL_NM2_TO_MN_M = 1.66054  # 1 kJ/mol/nm^2 = 1.66054 mN/m


def _molecule(smiles, seed):
    """3D coordinates (nm) and elements/bonds for one surfactant, long axis along +z with the head at the origin."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(m)
    xyz = m.GetConformer().GetPositions() / 10.0
    return m, xyz


def _orient(m, xyz, head_el, up):
    """Rotate so the head -> tail-end vector points along +z (up) or -z, head atom at the origin."""
    head = next(a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == head_el)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"]
    tail = max(heavy, key=lambda i: np.linalg.norm(xyz[i] - xyz[head]))
    v = xyz[tail] - xyz[head]
    v /= np.linalg.norm(v)
    z = np.array([0, 0, 1.0 if up else -1.0])
    axis, c = np.cross(v, z), float(np.dot(v, z))
    if np.linalg.norm(axis) < 1e-8:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    else:
        k = axis / np.linalg.norm(axis)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        s = np.linalg.norm(axis)
        R = np.eye(3) + s * K + (1 - c) * K @ K
    return (xyz - xyz[head]) @ R.T


def _min_gap(a, b, L):
    """Closest distance (nm) between point sets a and b, periodic in x and y with box side L."""
    if not len(b):
        return np.inf
    d = a[:, None, :] - b[None, :, :]
    d[..., :2] -= L * np.round(d[..., :2] / L)
    return float(np.sqrt((d ** 2).sum(-1)).min())


def build(surfactant,n_per_interface, area_A2, water_nm, vacuum_nm, ff, rd, seed):
    """Write solvated.pdb (whole system, with box) and system.xml. Returns a composition record."""
    rng = random.Random(seed)
    L = math.sqrt(n_per_interface * area_A2) / 10.0  # nm, square box
    Lz = water_nm + 2 * vacuum_nm
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, model="tip3p", boxSize=openmm.Vec3(L, L, water_nm) * unit.nanometer)
    pos = np.array(mod.positions.value_in_unit(unit.nanometer))
    for r in mod.topology.residues():  # Modeller does not wrap: put each whole water into the slab, by its oxygen
        idx = [a.index for a in r.atoms()]
        pos[idx] -= np.floor(pos[idx[0]] / [L, L, water_nm]) * [L, L, water_nm]
    pos += [0, 0, vacuum_nm]
    top_new = app.Topology()
    top_new.setPeriodicBoxVectors([openmm.Vec3(L, 0, 0), openmm.Vec3(0, L, 0), openmm.Vec3(0, 0, Lz)] * unit.nanometer)
    chain = top_new.addChain()
    coords, n_surf = [], 0
    z_top, z_bot = vacuum_nm + water_nm, vacuum_nm
    if surfactant != "none":
        spec = SURFACTANTS[surfactant]
        m, xyz = _molecule(spec["smiles"], seed)
        k = math.ceil(math.sqrt(n_per_interface))
        for up, z0 in ((True, z_top - 0.15), (False, z_bot + 0.15)):  # head just inside the water
            for i in range(n_per_interface):
                gx, gy = (i % k + 0.5 + (0.5 if (i // k) % 2 and up else 0)) / k, (i // k + 0.5) / k
                placed = np.vstack(coords) if coords else np.zeros((0, 3))
                best = (-1.0, None)
                for _ in range(100):  # spin about z until no atom sits within 0.2 nm of a placed neighbour
                    ang = rng.uniform(0, 2 * math.pi)
                    rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
                    c = _orient(m, xyz, spec["head"], up) @ rz.T + [gx * L, gy * L, z0]
                    gap = _min_gap(c, placed, L)
                    if gap > best[0]:
                        best = (gap, c)
                    if gap >= 0.2:
                        break
                c = best[1]
                res = top_new.addResidue(surfactant, chain)
                atoms = [top_new.addAtom(f"{a.GetSymbol()}{a.GetIdx() + 1}", app.Element.getBySymbol(a.GetSymbol()), res)
                         for a in m.GetAtoms()]
                for b in m.GetBonds():
                    top_new.addBond(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()])
                coords.append(c)
                n_surf += 1
    surf_xyz = np.vstack(coords) if coords else np.zeros((0, 3))
    # keep waters that do not clash with a surfactant atom (x/y periodic minimum image)
    waters = [list(r.atoms()) for r in mod.topology.residues()]
    keep = []
    for w in waters:
        o = pos[w[0].index]
        if len(surf_xyz):
            d = surf_xyz - o
            d[:, :2] -= L * np.round(d[:, :2] / L)
            if (np.einsum("ij,ij->i", d, d) < 0.25 ** 2).any():
                continue
        keep.append(w)
    n_ions = -SURFACTANTS[surfactant]["charge"] * n_surf * 1 if surfactant != "none" else 0
    # counterions replace the waters closest to the slab centre plane, chosen reproducibly
    centre = vacuum_nm + water_nm / 2
    order = sorted(range(len(keep)), key=lambda j: (abs(pos[keep[j][0].index][2] - centre) // 0.5, rng.random()))
    ion_slots = set(order[:n_ions])
    ion_pos = []
    wchain = top_new.addChain()
    for j, w in enumerate(keep):
        if j in ion_slots:
            ion_pos.append(pos[w[0].index])
            continue
        res = top_new.addResidue("HOH", wchain)
        new = [top_new.addAtom(a.name, a.element, res) for a in w]
        top_new.addBond(new[0], new[1])
        top_new.addBond(new[0], new[2])
        coords.append(pos[[a.index for a in w]])
    ichain = top_new.addChain()
    for p in ion_pos:
        res = top_new.addResidue("SOD", ichain)
        top_new.addAtom("SOD", app.Element.getBySymbol("Na"), res)
        coords.append(p[None, :])
    xyz_all = np.vstack(coords)
    with open(rd / "solvated.pdb", "w") as f:
        app.PDBFile.writeFile(top_new, xyz_all * unit.nanometer, f, keepIds=False)
    n_w = len(keep) - n_ions
    return {"box_nm": [L, L, Lz], "n_atoms": len(xyz_all), "n_waters": n_w, "n_surfactant": n_surf,
            "n_counterions": n_ions, "area_per_molecule_A2": area_A2 if n_surf else None,
            "water_slab_nm": water_nm, "vacuum_nm": vacuum_nm, "topology": top_new, "positions": xyz_all}


def molecules(topology, system):
    """Atom index arrays of each molecule (here every residue is one molecule: water, ion or surfactant), and masses."""
    groups = [np.array([a.index for a in r.atoms()]) for r in topology.residues()]
    mass = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])
    return groups, mass


def surface_tension(du, area_nm2, T, sign):
    """gamma (mN/m) from test-area energy changes; two interfaces, so the area change is 2 * A * eps."""
    kT = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(unit.kilojoule_per_mole / unit.kelvin) * T
    du = np.asarray(du, float)
    dA = 2 * area_nm2 * EPS * sign
    lse = np.log(np.mean(np.exp(-(du - du.min()) / kT))) - du.min() / kT
    return float(-kT * lse / dA * KJMOL_NM2_TO_MN_M)


def make(plan, ff_files, rd):
    """Build the slab and the CHARMM36 system (PME, LJ switched off between cutoff-0.2 and cutoff, as CHARMM is
    parameterised). Writes solvated.pdb and system.xml."""
    from .sim import CONSTRAINTS, _net_charge
    ff = app.ForceField(*ff_files)
    rec = build(plan.surfactant, plan.n_per_interface, plan.area_per_molecule_A2, plan.water_nm, plan.vacuum_nm,
                ff, rd, plan.seed)
    top, xyz = rec.pop("topology"), rec.pop("positions")
    system = ff.createSystem(top, nonbondedMethod=app.PME, nonbondedCutoff=plan.cutoff_nm * unit.nanometer,
                             switchDistance=(plan.cutoff_nm - 0.2) * unit.nanometer,
                             constraints=CONSTRAINTS[plan.constraints], rigidWater=True, ewaldErrorTolerance=5e-4)
    (rd / "system.xml").write_text(openmm.XmlSerializer.serialize(system))
    rec.update(net_charge=_net_charge(system), n_constraints=system.getNumConstraints(),
               surfactant=plan.surfactant, surfactant_name=SURFACTANTS.get(plan.surfactant, {}).get("name", "none"),
               forcefield="CHARMM36 (OpenMM charmm36.xml) with CHARMM TIP3P water; Na+ counterions")
    return rec


def _profiles(rd, plan):
    """Per-frame z information from the trajectory: water density profile, head and tail-end positions."""
    import mdtraj as md
    t = md.load_dcd(str(rd / "traj.dcd"), top=str(rd / "solvated.pdb"))
    top = t.topology
    ow = top.select("water and element O")
    head_el = SURFACTANTS[plan.surfactant]["head"] if plan.surfactant != "none" else None
    heads = [next(a.index for a in r.atoms if a.element.symbol == head_el) for r in top.residues if r.name == plan.surfactant]
    tails = [next(iter(r.atoms)).index for r in top.residues if r.name == plan.surfactant]  # SMILES starts at the tail methyl
    return t, ow, np.array(heads, int), np.array(tails, int)


def analyse(rd, df, plan, control_gamma=None):
    """Surface tension (+ surface pressure against a pure-water control), density profile, monolayer structure."""
    from .analysis import _metric
    prod = df[df.stage == "production"]
    side = (plan.n_per_interface * plan.area_per_molecule_A2) ** 0.5 / 10
    A = side * side
    dup, dum = prod.du_plus_kJmol.to_numpy(), prod.du_minus_kJmol.to_numpy()
    T = plan.temperature_K
    g_plus, g_minus = surface_tension(dup, A, T, +1), surface_tension(dum, A, T, -1)
    blocks = [0.5 * (surface_tension(a, A, T, 1) + surface_tension(b, A, T, -1))
              for a, b in zip(np.array_split(dup, 5), np.array_split(dum, 5))]
    gamma, sem = 0.5 * (g_plus + g_minus), float(np.std(blocks, ddof=1) / np.sqrt(len(blocks)))
    m = {"surface_tension": {"label": "Surface tension (test-area)", "unit": "mN/m", "value": gamma, "sem": sem,
                             "n_eff": None, "source": "progress.csv",
                             "method": f"test-area method, area change ±{EPS:g} at constant volume moving molecules by "
                                       "their centre of mass, mean of the forward and backward estimates; SEM from 5 blocks"},
         "surface_tension_forward": {"label": "Surface tension, forward (+ΔA) estimate", "unit": "mN/m", "value": g_plus,
                                     "sem": None, "n_eff": None, "source": "progress.csv", "method": "exp-averaged ΔU for +ΔA"},
         "surface_tension_backward": {"label": "Surface tension, backward (-ΔA) estimate", "unit": "mN/m", "value": g_minus,
                                      "sem": None, "n_eff": None, "source": "progress.csv", "method": "exp-averaged ΔU for -ΔA"},
         "box_side": {"label": "Box width (square, x = y)", "unit": "nm", "value": side, "sem": None, "n_eff": None,
                      "source": "progress.csv", "method": "sqrt(n_per_interface x area_per_molecule), fixed during the run"},
         "temperature_mean": _metric("Production temperature", "K", prod.temperature_K, "progress.csv"),
         "potential_mean": _metric("Production potential energy", "kJ/mol", prod.potential_kJmol, "progress.csv")}
    if plan.surfactant == "none":  # literature references, so a report can compare without typing numbers
        m["ref_water_experiment"] = {"label": "Experimental surface tension of water (298 K)", "unit": "mN/m", "value": 71.99,
                                     "sem": None, "n_eff": None, "source": "literature",
                                     "method": "IAPWS release on the surface tension of ordinary water (2014)"}
        m["ref_water_tip3p"] = {"label": "Published TIP3P surface tension (test-area method, 300 K)", "unit": "mN/m",
                                "value": 52.3, "sem": None, "n_eff": None, "source": "literature",
                                "method": "Vega and de Miguel, J. Chem. Phys. 126, 154707 (2007); 1.3 nm cutoff with long-range corrections"}
    if control_gamma is not None:
        g0, s0, ctrl = control_gamma
        m["surface_pressure"] = {"label": "Surface pressure Π = γ(pure water) - γ(monolayer)", "unit": "mN/m",
                                 "value": g0 - gamma, "sem": float(np.hypot(sem, s0 or 0)), "n_eff": None,
                                 "source": "progress.csv", "method": f"against the pure-water control run {ctrl} "
                                                                     "(same box, force field, cutoff and temperature)"}
    t, ow, heads, tails = _profiles(rd, plan)
    Lz = float(t.unitcell_lengths[0, 2])
    edges = np.linspace(0, Lz, int(Lz / 0.1) + 1)
    hist = np.mean([np.histogram(f[ow, 2], bins=edges)[0] for f in t.xyz], axis=0)
    rho = hist * 18.015 * 1.66054e-3 / (A * 0.1)  # g/mL in each 0.1 nm bin (1 Da/nm^3 = 1.66054e-3 g/mL)
    zc = 0.5 * (edges[1:] + edges[:-1])
    cols, names = [zc, rho], ["z_nm", "water_density_gml"]
    centre = plan.vacuum_nm + plan.water_nm / 2
    mid = np.abs(zc - centre) < 0.5
    m["water_density_centre"] = {"label": "Water density at the slab centre", "unit": "g/mL", "value": float(rho[mid].mean()),
                                 "sem": None, "n_eff": None, "source": "profile.csv", "method": "mean over ±0.5 nm of the slab centre, all frames"}
    if len(heads):
        hz = t.xyz[:, heads, 2]
        hh = np.mean([np.histogram(f, bins=edges)[0] for f in hz], axis=0)
        cols.append(hh / (A * 0.1)); names.append("head_number_density_nm3")
        top_side = hz.mean(axis=0) > centre
        sep = hz[:, top_side].mean(axis=1) - hz[:, ~top_side].mean(axis=1)
        v = t.xyz[:, tails, :] - t.xyz[:, heads, :]
        cos = np.abs(v[..., 2]) / np.linalg.norm(v, axis=2)
        upper_surface = np.percentile(t.xyz[-1, ow, 2], 99)
        lower_surface = np.percentile(t.xyz[-1, ow, 2], 1)
        depth = np.where(top_side, upper_surface - hz[-1], hz[-1] - lower_surface)
        m.update({
            "head_layer_separation": {"label": "Distance between the two head-group layers", "unit": "nm",
                                      "value": float(sep.mean()), "sem": None, "n_eff": None, "source": "traj.dcd",
                                      "method": "mean z of head atoms in the upper minus the lower monolayer, all frames"},
            "tail_tilt": {"label": "Tail tilt from the surface normal", "unit": "degrees",
                          "value": float(np.degrees(np.arccos(cos)).mean()), "sem": None, "n_eff": None, "source": "traj.dcd",
                          "method": "angle between the head-to-tail-end vector and z, all molecules and frames"},
            "desorbed_fraction": {"label": "Surfactants more than 1 nm inside the slab at the last frame", "unit": "%",
                                  "value": float(100 * (depth > 1.0).mean()), "sem": None, "n_eff": None, "source": "traj.dcd",
                                  "method": "head atom depth below the outermost 1% of water oxygens"},
        })
    np.savetxt(rd / "profile.csv", np.column_stack(cols), delimiter=",", header=",".join(names), comments="", fmt="%.5f")
    return m


def running_tension(df, plan, points=80):
    """Surface tension from the start of production up to each of `points` times: has the number settled?"""
    prod = df[df.stage == "production"].dropna(subset=["du_plus_kJmol", "du_minus_kJmol"])
    if len(prod) < 40:
        return {"time_ps": [], "surface_tension_mNm": []}
    A = plan.n_per_interface * plan.area_per_molecule_A2 / 100
    dup, dum, T = prod.du_plus_kJmol.to_numpy(), prod.du_minus_kJmol.to_numpy(), plan.temperature_K
    ends = np.unique(np.linspace(max(20, len(prod) // 10), len(prod), points).astype(int))  # the first 10% is too noisy to plot
    return {"time_ps": prod.time_ps.to_numpy()[ends - 1].tolist(),
            "surface_tension_mNm": [0.5 * (surface_tension(dup[:i], A, T, 1) + surface_tension(dum[:i], A, T, -1)) for i in ends]}


def gates(m, plan):
    from .plan import gate
    out = [gate(3, "water slab bulk density", "pass" if 0.95 <= m["water_density_centre"]["value"] <= 1.03 else "fail",
                f"{m['water_density_centre']['value']:.3f} g/mL at the slab centre (TIP3P bulk about 0.98-1.00; "
                "pass 0.95-1.03) (E)")]
    d = abs(m["surface_tension_forward"]["value"] - m["surface_tension_backward"]["value"])
    # the exponential average biases forward and backward estimates in opposite directions by about
    # var(dU)/(kT dA); the reported mean cancels that to first order, so only a large gap signals a problem
    out.append(gate(3, "test-area forward vs backward", "pass" if d <= 8 else "warn" if d <= 15 else "fail",
                    f"forward and backward surface tension estimates differ by {d:.1f} mN/m (pass <= 8; their mean "
                    "is reported) (E)"))
    if "desorbed_fraction" in m:
        f = m["desorbed_fraction"]["value"] / 100
        out.append(gate(3, "monolayer intact", "pass" if f <= 0.1 else "warn" if f <= 0.25 else "fail",
                        f"{f:.0%} of surfactants more than 1 nm inside the slab at the end (pass <= 10%) (E)"))
    if plan is not None and plan.surfactant != "none" and "surface_pressure" not in m:
        out.append(gate(3, "matched water control", "warn",
                        "no finished pure-water run with the same box and settings, so surface pressure is not reported; "
                        "run this plan with surfactant 'none', then re-run this one"))
    s = m["surface_tension"]
    # a flat interface with gamma <= 0 is mechanically unstable (a real film would buckle or collapse);
    # the fixed box only hides that, so the number is not a physical surface tension
    out.append(gate(3, "positive surface tension", "pass" if s["value"] > 0 else "fail",
                    f"{s['value']:.1f} mN/m (a flat interface needs > 0; at or below 0 the film is over-compressed)"))
    out.append(gate(4, "surface tension precision", "pass" if s["sem"] <= 2 else "warn" if s["sem"] <= 5 else "fail",
                    f"block SEM {s['sem']:.1f} mN/m (pass <= 2) (E)"))
    return out


PHYSICAL = ("kind", "forcefield", "surfactant", "water_nm", "vacuum_nm",
            "temperature_K", "timestep_fs", "constraints", "cutoff_nm")  # what sets gamma; run lengths and seed do not


def _physical(p):
    """PHYSICAL plus the box area: a water control matches any surfactant count in the same box."""
    return tuple(p[k] for k in PHYSICAL) + (round(p["n_per_interface"] * p["area_per_molecule_A2"]),)


def control(plan):
    """Surface tension of finished pure-water control runs with the same physical settings (PHYSICAL: box, force field,
    temperature, cutoff, time step); run lengths and seed may differ. Returns (gamma, sem, run ids) or None. Several controls: their mean, SEM from the spread between them."""
    if plan.surfactant == "none":
        return None
    import json as _json
    from . import replicas
    from .store import WORKSPACE
    from .store import STORE
    vals, want = [], _physical(plan.model_dump())
    for r in STORE.q("SELECT id, plan FROM runs WHERE status='done' AND plan IS NOT NULL ORDER BY created"):
        other = replicas.StudyPlan(**_json.loads(r["plan"])).model_dump()
        if other["kind"] != "interface" or other["surfactant"] != "none":  # only pure-water runs are controls
            continue
        if _physical({**other, "surfactant": plan.surfactant}) != want:
            continue
        f = WORKSPACE / "runs" / r["id"] / "metrics.json"
        if f.exists():
            g = _json.loads(f.read_text()).get("surface_tension")
            if not g:
                continue
            vals.append((r["id"], g["value"], g["sem"]))
    if not vals:
        return None
    g = np.array([v[1] for v in vals])
    sem = float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else vals[0][2]
    return float(g.mean()), sem, ", ".join(v[0] for v in vals)
