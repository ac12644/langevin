"""Claude as planner and report writer. Used only when ANTHROPIC_API_KEY is set."""
import json
import os

from .plan import MAX_FRAMES, RANGES, StudyPlan
from .runner import budget_ps, where


def budget_interface():
    from .plan import LOCAL_MAX_INTERFACE_PS
    from .runner import remote_host
    return budget_ps() if remote_host() else LOCAL_MAX_INTERFACE_PS


MODEL = os.environ.get("LANGEVIN_MODEL", "claude-sonnet-5-5")


def enabled():
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


class Refusal(Exception):
    """The provider declined. Shown to the researcher as-is; never retried with a rephrased prompt."""


_RANGES = "; ".join(f"{k} {lo:g}-{hi:g}" for k, (lo, hi) in RANGES.items())

PLAN_SYSTEM = f"""You turn a researcher's request into a StudyPlan for a classical molecular dynamics simulation \
run with OpenMM. Two kinds are supported:
- kind "protein": one protein from the PDB in explicit water (forcefield amber14sb-tip3p). Ligands, membranes and \
nucleic acids are not supported; if asked, say so in `rationale` and plan the protein alone. Set pdb_id only when \
you are confident of the ID; otherwise leave it empty and put one short question in `question`.
- kind "interface": surfactant monolayers at the air-water interface, for surface tension and surface pressure \
(forcefield charmm36-tip3p, cutoff_nm 1.2, which CHARMM36 is parameterised for). Supported surfactants: SDS, DPC, \
LDAO, or "none" for the pure-water control that surface pressure is measured against (same plan, surfactant none). \
Other surfactants are not supported yet; say so in `rationale`. Use npt_ps as the NVT equilibration (there is no \
barostat: the box has vacuum), at least 100 ps, nvt_ps at least 20, and production of at least 1000 ps with \
report_interval_ps 0.5, because surface tension fluctuates strongly. A pure-water control and the surfactant run \
must share box and settings (n_per_interface, area_per_molecule_A2, water_nm, vacuum_nm, temperature, cutoff). \
\
The control is not started for the user: the surface pressure uses a finished matching pure-water run if one exists, \
so never say a control is proposed or run alongside; if one is needed, say the user should run it. Interface runs add \
only counter-ions (no salt), so do not mention ionic strength. The pdb_id stays empty.
- Use defaults for anything the request does not specify, and name the defaults you applied in `rationale`. In `rationale`, describe what will happen in plain words (warm-up, equilibration, production), never plan field names such as npt_ps.
- Hard ranges (anything outside is refused): {_RANGES}. Total simulated time (nvt + npt + production) must be \
at most {budget_ps():g} ps on {where()} for protein runs and {budget_interface():g} ps for interface runs, and \
production_ps / report_interval_ps at most {MAX_FRAMES} frames.
- If the question is about specific residues (a loop, tail, binding site), set focus_residues to their numbers \
in the PDB entry's numbering; the analysis then reports their Cα RMSF against the rest of the protein.
- Never weaken a setting to make a request fit. If it cannot fit, plan the closest valid version and say so.
Platform code validates the plan and the researcher approves it before anything runs."""

REPORT_SYSTEM = """You write the results section for a completed molecular dynamics run.
- Every quantitative value MUST be written as a token {{metric:KEY}} using the keys provided. Never type a digit \
yourself, except the PDB ID and the plan's own settings. Platform code substitutes the values and rejects any \
other number. A token renders as value ± uncertainty plus its unit, so never write the unit after a token.
- Two or three short paragraphs of markdown that answer the researcher's question with the metrics available, \
then a "## Limitations" list of scientific limits (run length, single replica, what the metrics cannot show).
- Do not discuss individual verification checks or quote their statistics (effective samples, thresholds): \
platform code appends the list of checks that did not pass. Use a token only for the quantity it names.
- Do not overstate. Describe what this trajectory shows; do not claim convergence."""


def _client():
    import anthropic
    return anthropic.Anthropic(max_retries=5)  # rides out a brief network drop (backoff up to ~30 s)


def _refused(r):
    if r.stop_reason == "refusal":
        text = " ".join(b.text for b in r.content if b.type == "text")
        raise Refusal(text or "The model provider declined this request.")


def plan(conversation: list[str]) -> StudyPlan:
    r = _client().messages.create(
        model=MODEL, max_tokens=1500, system=PLAN_SYSTEM,
        tools=[{"name": "propose_plan", "description": "Propose the study plan.",
                "input_schema": StudyPlan.model_json_schema()}],
        # Not a forced tool_choice: some models (e.g. Opus 5.5) reject it. The prompt asks for the tool instead.
        messages=[{"role": "user", "content": "\n\n".join(conversation)
                   + "\n\nRespond by calling the propose_plan tool."}])
    _refused(r)
    call = next((b for b in r.content if b.type == "tool_use"), None)
    if call is None:
        raise ValueError("the model replied without proposing a plan")
    return StudyPlan(**call.input)


def report(plan: StudyPlan, metrics: dict, gates: list, rejected: str = "", problems: list = ()) -> str:
    facts = {"plan": plan.model_dump(exclude={"question"}),
             "metrics": {k: {f: m[f] for f in ("label", "value", "unit", "sem", "n_eff")} for k, m in metrics.items()},
             "gates": gates}
    msgs = [{"role": "user", "content": json.dumps(facts, indent=1)}]
    if rejected:
        msgs += [{"role": "assistant", "content": rejected},
                 {"role": "user", "content": "Platform code rejected that report: " + "; ".join(problems)
                  + ". Write the complete report again from scratch, output only the final report."}]
    r = _client().messages.create(model=MODEL, max_tokens=1500, system=REPORT_SYSTEM, messages=msgs)
    _refused(r)
    return "".join(b.text for b in r.content if b.type == "text")
