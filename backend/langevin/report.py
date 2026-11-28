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
    s = sig3(m["value"])
    if m.get("sem"):
        s += f" ± {m['sem']:.2g}"
    return f"{s} {m['unit']}"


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
