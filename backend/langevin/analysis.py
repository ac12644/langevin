"""Deterministic analysis. Every metric records the artefact it was computed from."""
import json

import numpy as np

from .gates import equilibrated
from .plan import residues


def _metric(label, unit, series, source):
    y = np.asarray(series, float)
    t0, g, ne = equilibrated(y)
    z = y[t0:]
    return {"label": label, "unit": unit, "value": float(z.mean()),
            "sem": float(z.std(ddof=1) * np.sqrt(g / len(z))) if len(z) > 1 else None,
            "n_eff": round(float(ne), 1), "discarded": int(t0), "source": source,
            "method": "mean after automatic equilibration detection; SEM from the statistical inefficiency"}


def _rmsf_metric(label, values, spec):
    return {"label": label, "unit": "Å", "value": float(values.mean()), "sem": None, "n_eff": None,
            "source": "rmsf.csv", "method": f"per-residue Cα RMSF after aligning every frame on all Cα atoms, "
                                            f"averaged over {spec}"}


def _structure(rd):
    """Native contacts Q(t), secondary structure and intra-protein H-bonds per frame (mdtraj), plus start values."""
    import mdtraj as md
    ref = md.load(str(rd / "prepared.pdb"))
    traj = md.load_dcd(str(rd / "traj.dcd"), top=ref.topology)
    heavy = ref.topology.select("not element H")
    pairs = np.array([(i, j) for k, i in enumerate(heavy) for j in heavy[k + 1:]
                      if abs(ref.topology.atom(i).residue.index - ref.topology.atom(j).residue.index) > 3])
    r0 = md.compute_distances(ref, pairs)[0]
    native, r0 = pairs[r0 < 0.45], r0[r0 < 0.45]  # Best-Hummer: heavy atoms within 4.5 Å, |i-j| > 3
    from scipy.special import expit  # 1/(1+exp(x)) without overflow
    q = np.mean(expit(-50.0 * (md.compute_distances(traj, native) - 1.8 * r0)), axis=1)
    def ss(t):
        d = md.compute_dssp(t, simplified=True)
        return 100 * (d == "H").mean(axis=1), 100 * (d == "E").mean(axis=1)
    helix, strand = ss(traj)
    helix0, strand0 = ss(ref)
    hb = np.array([len(f) for f in md.wernet_nilsson(traj)])
    return {"q": q, "helix": helix, "strand": strand, "hbonds": hb,
            "helix0": float(helix0[0]), "strand0": float(strand0[0]), "hbonds0": len(md.wernet_nilsson(ref)[0]),
            "n_native": len(native)}


def _start(label, unit, value, method):
    return {"label": label, "unit": unit, "value": value, "sem": None, "n_eff": None, "source": "prepared.pdb",
            "method": method}


def analyse(rd, df, status, plan):
    import MDAnalysis as mda
    from MDAnalysis.analysis import align, rms

    u = mda.Universe(str(rd / "prepared.pdb"), str(rd / "traj.dcd"))
    rmsd = rms.RMSD(u, select="name CA").run().results.rmsd[:, 2]
    prot = u.select_atoms("protein")
    rg = np.array([prot.radius_of_gyration() for _ in u.trajectory])
    prod, npt = df[df.stage == "production"], df[df.stage == "npt"]
    t = prod.time_ps.to_numpy()[: len(rmsd)]
    st = _structure(rd)
    np.savetxt(rd / "analysis.csv", np.column_stack([t, rmsd, rg, st["q"], st["helix"], st["strand"], st["hbonds"]]),
               delimiter=",", header="time_ps,rmsd_ca_A,rg_A,q_native,helix_pct,strand_pct,hbonds",
               comments="", fmt="%.4f")

    metrics = {
        "rmsd_ca_mean": _metric("Cα RMSD from the starting structure", "Å", rmsd, "analysis.csv"),
        "rmsd_ca_final": {"label": "Cα RMSD at the last frame", "unit": "Å", "value": float(rmsd[-1]), "sem": None,
                          "n_eff": None, "source": "analysis.csv", "method": "last production frame"},
        "rg_mean": _metric("Radius of gyration", "Å", rg, "analysis.csv"),
        "temperature_mean": _metric("Production temperature", "K", prod.temperature_K, "progress.csv"),
        "potential_mean": _metric("Production potential energy", "kJ/mol", prod.potential_kJmol, "progress.csv"),
        "density_npt": {"label": "Density over the second half of NPT", "unit": "g/mL",
                        "value": float(npt.density_gml.iloc[len(npt) // 2:].mean()), "sem": None, "n_eff": None,
                        "source": "progress.csv", "method": "mean over the second half of the NPT stage"},
        "q_native_mean": _metric("Fraction of native contacts Q", "fraction", st["q"], "analysis.csv")
                         | {"method": f"Best-Hummer Q over {st['n_native']} heavy-atom contacts of the starting "
                                      "structure (4.5 Å, |i-j| > 3); mean after equilibration detection"},
        "helix_pct_mean": _metric("Helix content (DSSP)", "%", st["helix"], "analysis.csv"),
        "helix_pct_start": _start("Helix content (DSSP) of the starting structure", "%", st["helix0"], "DSSP on prepared.pdb"),
        "strand_pct_mean": _metric("Strand content (DSSP)", "%", st["strand"], "analysis.csv"),
        "strand_pct_start": _start("Strand content (DSSP) of the starting structure", "%", st["strand0"], "DSSP on prepared.pdb"),
        "hbonds_mean": _metric("Intra-protein hydrogen bonds", "count", st["hbonds"], "analysis.csv")
                       | {"method": "Wernet-Nilsson criterion per frame; mean after equilibration detection"},
        "hbonds_start": _start("Intra-protein hydrogen bonds in the starting structure", "count", float(st["hbonds0"]),
                               "Wernet-Nilsson criterion on prepared.pdb"),
        "ns_per_day": {"label": "Simulation speed", "unit": "ns/day", "value": status["ns_per_day"], "sem": None,
                       "n_eff": None, "source": "status.json", "method": f"wall clock on the {status['platform']} platform"},
    }
    ca = u.select_atoms("name CA")
    align.AlignTraj(u, u, select="name CA", in_memory=True).run()
    rmsf = rms.RMSF(ca).run().results.rmsf
    np.savetxt(rd / "rmsf.csv", np.column_stack([ca.resids, rmsf]), delimiter=",",
               header="resid,rmsf_ca_A", comments="", fmt=["%d", "%.4f"])
    mask = np.isin(ca.resids, residues(plan.focus_residues))
    if mask.any() and not mask.all():
        metrics["rmsf_focus_mean"] = _rmsf_metric(f"Cα RMSF of residues {plan.focus_residues}", rmsf[mask],
                                                  f"residues {plan.focus_residues}")
        metrics["rmsf_rest_mean"] = _rmsf_metric("Cα RMSF of all other residues", rmsf[~mask], "all other residues")
    metrics["rmsf_all_mean"] = _rmsf_metric("Cα RMSF averaged over the whole protein", rmsf, "every residue")
    (rd / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
