"""Report building and the rung 5 evidence check: prose may cite numbers only through {{metric:key}} tokens."""
import math
import re

from .plan import StudyPlan, gate

TOKEN = re.compile(r"\{\{metric:([a-z0-9_]+)\}\}")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")  # not digits inside names like Amber14SB or TIP3P


def sig3(v):
    """3 significant figures, keeping trailing zeros (1.00, 12.0, 310), scientific outside 1e-3..1e4."""
    if v == 0 or not 1e-3 <= abs(v) < 1e4:
        return f"{v:.3g}"
    return f"{v:.{max(0, 2 - math.floor(math.log10(abs(v))))}f}"


def fmt(m):
    sem = m.get("sem")
    if not sem:
        return f"{sig3(m['value'])} {m['unit']}"
    d = max(0, 1 - math.floor(math.log10(abs(sem))))  # uncertainty to 2 significant figures, value to the same place
    return f"{m['value']:.{d}f} ± {sem:.{d}f} {m['unit']}"


def methods(plan: dict, version: str) -> str:
    """A Methods paragraph written by code from the approved plan and the fixed protocol in sim.py."""
    p = StudyPlan(**plan)
    common = (f"Electrostatics used particle-mesh Ewald [PME] with a {p.cutoff_nm:g} nm real-space cutoff and an error "
              f"tolerance of 5e-4. {'Bonds to hydrogen were' if p.constraints == 'HBonds' else 'Constraints (' + p.constraints + ') were'} "
              f"constrained and water was kept rigid. The system was energy-minimised, then propagated with the "
              f"LangevinMiddle integrator [LM] at {p.temperature_K:g} K (friction 1 ps^-1, time step {p.timestep_fs:g} fs, "
              f"random seed {p.seed}).")
    if p.kind == "interface":
        what = ("a pure-water slab" if p.surfactant == "none" else
                f"a water slab with {p.n_per_interface} {p.surfactant} molecules on each of its two surfaces "
                f"({p.area_per_molecule_A2:g} Å^2 per molecule, neutralised with counter-ions)")
        side = (p.n_per_interface * p.area_per_molecule_A2) ** 0.5 / 10
        text = (f"Simulations were run with OpenMM {version} [OpenMM] using the CHARMM36 force field [C36] and CHARMM TIP3P "
                f"water [TIP3P]. The system was {what}, {p.water_nm:g} nm thick, in a {side:.2f} x {side:.2f} x "
                f"{p.water_nm + 2 * p.vacuum_nm:g} nm periodic box with {p.vacuum_nm:g} nm of vacuum on each side. {common} "
                f"Lennard-Jones interactions were switched off between {p.cutoff_nm - 0.2:g} and {p.cutoff_nm:g} nm. "
                f"The box was fixed (NVT) throughout: {p.nvt_ps:g} ps warm-up, {p.npt_ps:g} ps equilibration and "
                f"{p.production_ps:g} ps production, sampled every {p.report_interval_ps:g} ps. Surface tension was "
                f"computed with the test-area method [TA] (relative area change ±{_eps():g} at constant volume), averaging "
                "the forward and backward estimates; surface pressure is the surface tension of a matched pure-water "
                "slab minus that of the monolayer.")
        refs = ["C36", "TIP3P", "TA"]
    else:
        text = (f"Simulations were run with OpenMM {version} [OpenMM] using the Amber ff14SB force field [14SB] and TIP3P "
                f"water [TIP3P]. The protein (PDB {p.pdb_id}) was protonated at pH {p.ph:g}, solvated with {p.padding_nm:g} nm "
                f"padding and neutralised, with ions added to {p.ionic_strength_M:g} M. {common} Equilibration was {p.nvt_ps:g} ps "
                f"at constant volume with heavy-atom position restraints (1000 kJ mol^-1 nm^-2), then {p.npt_ps:g} ps at "
                f"{p.pressure_bar:g} bar with a Monte Carlo barostat and no restraints. Production was {p.production_ps:g} ps "
                f"at constant pressure, with frames saved every {p.report_interval_ps:g} ps.")
        refs = ["14SB", "TIP3P"]
    return (text + "\n\nReferences (check against the journal style before submission):\n"
            + "\n".join(f"[{k}] {REFS[k]}" for k in ["OpenMM", *refs, "PME", "LM"]))


def _eps():
    from .sim import EPS
    return EPS


REFS = {
    "OpenMM": "Eastman et al., OpenMM 8, J. Phys. Chem. B 128, 109 (2024).",
    "14SB": "Maier et al., ff14SB, J. Chem. Theory Comput. 11, 3696 (2015).",
    "C36": "Klauda et al., CHARMM36 lipid force field, J. Phys. Chem. B 114, 7830 (2010); surfactant parameters as distributed in OpenMM's charmm36.xml.",
    "TIP3P": "Jorgensen et al., J. Chem. Phys. 79, 926 (1983).",
    "PME": "Essmann et al., J. Chem. Phys. 103, 8577 (1995).",
    "LM": "Zhang et al., J. Phys. Chem. A 123, 6056 (2019).",
    "TA": "Gloor et al., J. Chem. Phys. 123, 134703 (2005).",
}


def build_report(text: str, metrics: dict, plan: StudyPlan):
    missing = []

    def sub(match):
        key = match[1]
        if key not in metrics:
            missing.append(key)
            return "**[unknown metric]**"
        return f"[{fmt(metrics[key])}](#claim:{key})"

    for key, m in metrics.items():  # the token already carries its unit: drop an exact repeat written after it
        text = re.sub(r"(\{\{metric:%s\}\})[ \t]*%s(?![\w/])" % (re.escape(key), re.escape(m["unit"])), r"\1", text)
    markdown = TOKEN.sub(sub, text)
    bare_text = TOKEN.sub(" ", text)
    prose = re.sub(re.escape(plan.pdb_id), " ", bare_text, flags=re.I) if plan.pdb_id else bare_text
    # ponytail: plan settings may be restated bare; a coincidental match (e.g. "2 Å" with a 2 fs step) slips through.
    allowed = {float(v) for v in plan.model_dump().values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    allowed |= {float(n) for n in re.findall(r"\d+", plan.focus_residues)}  # "residues 72-76" restates the plan
    bare = sorted({n for n in NUMBER.findall(prose) if float(n) not in allowed})
    junk = re.findall(r"\{\{[^}]*\}?\}?|\}\}", bare_text)  # malformed or leftover tokens
    problems = ([f"unknown metric {k!r}" for k in missing] + [f"malformed token {j!r}" for j in junk]
                + [f"number {n!r} not linked to an artefact" for n in bare])
    g = gate(5, "evidence", "fail" if problems else "pass",
             "; ".join(problems) or "every number in the report links to an artefact from this run")
    return {"markdown": markdown, "unverified": problems}, g


def gate_notes(gates: list) -> str:
    flagged = [g for g in gates if g["status"] in ("warn", "fail")]
    if not flagged:
        return "\n\n## Checks that did not pass\n- None: every check passed."
    return "\n\n## Checks that did not pass\n" + "\n".join(
        f"- **{g['name']}** ({g['status']}, rung {g['rung']}): {g['detail']}" for g in flagged)


def template(plan: StudyPlan, metrics: dict, gates: list) -> str:
    if plan.kind == "interface":
        return _template_interface(plan, metrics)
    lines = [
        "## Summary",
        f"{plan.pdb_id} was simulated in explicit TIP3P water with the Amber14SB force field at {plan.temperature_K:g} K "
        f"and {plan.pressure_bar:g} bar: {plan.nvt_ps:g} ps of restrained NVT and {plan.npt_ps:g} ps of NPT "
        f"equilibration, then {plan.production_ps:g} ps of production.",
        "",
        "The Cα RMSD from the starting structure averaged {{metric:rmsd_ca_mean}} and was {{metric:rmsd_ca_final}} "
        "at the last frame. The radius of gyration averaged {{metric:rg_mean}}.",
        "",
        "The production temperature averaged {{metric:temperature_mean}}, and the density at the end of NPT "
        "equilibration was {{metric:density_npt}}. The run achieved {{metric:ns_per_day}}.",
        "",
        "## Limitations",
        "- This is one short replica. The values describe this trajectory, not converged ensemble averages.",
    ]
    if "rmsf_focus_mean" in metrics:
        lines[4:4] = ["", f"Residues {plan.focus_residues} had a mean Cα RMSF of {{{{metric:rmsf_focus_mean}}}}, "
                          "against {{metric:rmsf_rest_mean}} for the rest of the protein."]
    lines.append("- Written from a fixed template (no model configured); it does not interpret the structure's biology.")
    return "\n".join(lines)


def _template_interface(plan, metrics):
    what = (f"{plan.n_per_interface} {plan.surfactant} molecules on each side of a water slab "
            f"({plan.area_per_molecule_A2:g} Å² per molecule)" if plan.surfactant != "none" else "a pure-water slab")
    lines = ["## Summary",
             f"An air-water interface was simulated: {what}, CHARMM36 with CHARMM TIP3P water, PME electrostatics, "
             f"Lennard-Jones switched off at {plan.cutoff_nm:g} nm, {plan.temperature_K:g} K, fixed box. After "
             f"{plan.nvt_ps + plan.npt_ps:g} ps of NVT equilibration, {plan.production_ps:g} ps of production gave a "
             "surface tension of {{metric:surface_tension}} by the test-area method.", ""]
    if "surface_pressure" in metrics:
        lines += ["Against the pure-water control with the same box and settings, the surface pressure is "
                  "{{metric:surface_pressure}}.", ""]
    elif plan.surfactant != "none":
        lines += ["No finished pure-water control with identical settings exists yet, so no surface pressure is "
                  "reported. Run the same plan with surfactant 'none' to get one.", ""]
    else:
        lines += ["For comparison, the experimental surface tension of water is {{metric:ref_water_experiment}} and the "
                  "published test-area value for TIP3P is {{metric:ref_water_tip3p}}.", ""]
    if "tail_tilt" in metrics:
        lines += ["The tails were tilted {{metric:tail_tilt}} from the surface normal on average, and the head-group "
                  "layers were {{metric:head_layer_separation}} apart.", ""]
    lines += ["The water density at the slab centre was {{metric:water_density_centre}} and the production temperature "
              "averaged {{metric:temperature_mean}}.", "", "## Limitations",
              "- Absolute surface tensions from a truncated Lennard-Jones potential are too low; the surface pressure "
              "against a control with identical settings cancels most of that error.",
              "- One replica of a short simulation; surface tension fluctuates strongly, so treat the uncertainty as a lower bound.",
              "- Written from a fixed template (no model configured)."]
    return "\n".join(lines)
