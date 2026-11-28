"""Study plan schema, parameter registry, rung 1 static checks and the offline planner."""
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

FORCEFIELDS = {"amber14sb-tip3p": ("amber14-all.xml", "amber14/tip3p.xml"),
               "charmm36-tip3p": ("charmm36.xml", "charmm36/water.xml")}  # CHARMM36 has validated surfactant templates
SURFACTANTS = ("SDS", "DPC", "LDAO")  # must match interface.SURFACTANTS
MAX_FRAMES = 20_000  # ~120 MB of protein trajectory for a 500-residue protein
LOCAL_MAX_TOTAL_PS = 500.0  # ponytail: fixed local budget; derive from measured ns/day when there is a second machine
LOCAL_MAX_INTERFACE_PS = 3000.0  # interface slabs are small (~6k atoms) but surface tension converges slowly

# Hard limits: a plan outside these is refused, never silently clamped.
RANGES = {
    "ph": (2.0, 12.0), "temperature_K": (250.0, 400.0), "pressure_bar": (0.5, 2.0),
    "timestep_fs": (0.5, 2.0), "cutoff_nm": (0.8, 1.2), "padding_nm": (0.8, 2.0),
    "ionic_strength_M": (0.0, 0.5), "nvt_ps": (5.0, 200.0), "npt_ps": (5.0, 200.0),
    "production_ps": (10.0, 100_000.0), "report_interval_ps": (0.1, 10.0),
    "n_per_interface": (9, 100), "area_per_molecule_A2": (25.0, 200.0), "water_nm": (3.0, 10.0), "vacuum_nm": (3.0, 10.0),
}


class StudyPlan(BaseModel):
    kind: Literal["protein", "interface"] = Field("protein", description="protein: one PDB protein in water. "
        "interface: surfactant monolayers on both sides of a water slab in vacuum (air-water interface); "
        "measures surface tension")
    pdb_id: str = Field("", description="protein only: 4-character PDB ID; empty if the request does not identify one")
    surfactant: Literal["none", "SDS", "DPC", "LDAO"] = Field("none", description="interface only: SDS (anionic), "
        "DPC or LDAO (zwitterionic); 'none' = pure-water control slab with the same box")
    n_per_interface: int = Field(25, description="interface only: surfactant molecules on each of the two interfaces")
    area_per_molecule_A2: float = Field(45.0, description="interface only: area per surfactant (Å²); sets the box "
        "width as sqrt(n_per_interface * area). Same value for the pure-water control")
    water_nm: float = Field(4.0, description="interface only: water slab thickness")
    vacuum_nm: float = Field(4.0, description="interface only: vacuum above and below the slab")
    question: Optional[str] = Field(None, description="Clarifying question when the request is missing something essential")
    objective: str = Field("", description="One sentence: what the researcher wants to learn")
    rationale: str = Field("", description="Why these settings; name every default applied")
    forcefield: Literal["amber14sb-tip3p", "charmm36-tip3p"] = Field("amber14sb-tip3p", description="amber14sb-tip3p for proteins, charmm36-tip3p for surfactant interfaces")
    ph: float = 7.0
    temperature_K: float = 300.0
    pressure_bar: float = 1.0
    timestep_fs: float = 2.0
    constraints: Literal["None", "HBonds", "AllBonds", "HAngles"] = "HBonds"
    cutoff_nm: float = 1.0
    padding_nm: float = 1.0
    ionic_strength_M: float = 0.15
    nvt_ps: float = 10.0
    npt_ps: float = 20.0
    production_ps: float = 50.0
    report_interval_ps: float = 1.0
    seed: int = 1
    reproducible: bool = Field(False, description="Bit-for-bit reproducible run on one CPU thread; about 10-30x "
                                                  "slower than the GPU. Only when the researcher asks for exact reproducibility")
    focus_residues: str = Field("", description="Residue numbers the question is about (loop, tail, site), "
                                                "e.g. '72-76' or '10-15,40'; their Cα RMSF is reported. Empty if none")


def gate(rung, name, status, detail):
    return {"rung": rung, "name": name, "status": status, "detail": detail}


def residues(spec: str):
    """'10-15,40' -> [10..15, 40]. Raises ValueError on anything else (never passed to a selection language)."""
    out = []
    for part in filter(None, spec.replace(" ", "").split(",")):
        a, _, b = part.partition("-")
        lo, hi = int(a), int(b or a)
        if not 1 <= lo <= hi <= 99999 or hi - lo > 5000:
            raise ValueError(f"bad residue range {part!r}")
        out += range(lo, hi + 1)
    return sorted(set(out))


def static_plan(p: StudyPlan):
    ok_id = re.fullmatch(r"[1-9][A-Za-z0-9]{3}", p.pdb_id or "") and re.search(r"[A-Za-z]", p.pdb_id)
    bad = [f"{k}={getattr(p, k):g} outside [{lo:g}, {hi:g}]" for k, (lo, hi) in RANGES.items()
           if not lo <= getattr(p, k) <= hi]
    max_dt = 1.0 if p.constraints == "None" else 2.0  # 4 fs would need hydrogen mass repartitioning (not supported)
    from .runner import budget_ps, remote_host, where
    iface = p.kind == "interface"
    total = p.nvt_ps + p.npt_ps + p.production_ps
    limit = LOCAL_MAX_INTERFACE_PS if iface and not remote_host() else budget_ps()
    frames = p.production_ps / p.report_interval_ps
    try:
        focus = residues(p.focus_residues)
        focus_gate = gate(1, "focus residues", "pass", f"{len(focus)} residues: {p.focus_residues}" if focus else "none")
    except ValueError:
        focus_gate = gate(1, "focus residues", "fail", f"{p.focus_residues!r} is not a residue list like '72-76' or '10-15,40'")
    if iface:
        side = (p.n_per_interface * p.area_per_molecule_A2) ** 0.5 / 10
        system_gates = [
            gate(1, "force field", "pass" if p.forcefield == "charmm36-tip3p" else "fail",
                 f"{p.forcefield} (interfaces need charmm36-tip3p, which has validated surfactant parameters)"),
            gate(1, "box width vs cutoff", "pass" if side > 2 * p.cutoff_nm else "fail",
                 f"box {side:.2f} nm wide from {p.n_per_interface} x {p.area_per_molecule_A2:g} Å², needs > {2 * p.cutoff_nm:g} nm"),
            gate(1, "vacuum gap", "pass" if 2 * p.vacuum_nm - 2 * 2.0 > 2 * p.cutoff_nm else "fail",
                 f"{p.vacuum_nm:g} nm vacuum each side leaves {2 * p.vacuum_nm - 4:.1f} nm between tail tips across the "
                 f"boundary (allowing 2 nm per tail), needs > {2 * p.cutoff_nm:g} nm"),
            gate(1, "surfactant", "pass", "pure-water control (no surfactant)" if p.surfactant == "none" else p.surfactant),
        ]
    else:
        system_gates = [focus_gate,
            gate(1, "structure id", "pass" if ok_id else "fail", f"PDB ID {p.pdb_id!r}" if ok_id else "no valid PDB ID")]
    bad = [b for b in bad if iface or not any(b.startswith(k + "=") for k in INTERFACE_ONLY)]
    return [*system_gates,
        gate(1, "parameter ranges", "fail" if bad else "pass", "; ".join(bad) or "all parameters inside hard ranges"),
        gate(1, "timestep vs constraints", "pass" if p.timestep_fs <= max_dt else "fail",
             f"{p.timestep_fs:g} fs with constraints={p.constraints} (max {max_dt:g} fs)"),
        *([] if iface else [gate(1, "box padding vs cutoff", "pass" if p.padding_nm >= p.cutoff_nm else "fail",
             f"padding {p.padding_nm:g} nm, cutoff {p.cutoff_nm:g} nm (minimum image needs padding >= cutoff)")]),
        gate(1, "compute budget", "pass" if total <= limit else "fail",
             f"{total:g} ps simulated in total; the limit on {where()} is {limit:g} ps"),
        gate(1, "reproducible mode", "warn" if p.reproducible else "pass",
             "single CPU thread: measured 12 ns/day for a 4,800-atom system on this Mac (about 18x slower than "
             "the GPU) and slower still for larger proteins" if p.reproducible else "off (fast GPU run)"),
        gate(1, "sampling", "pass" if 50 <= frames <= MAX_FRAMES else "warn" if 20 <= frames <= MAX_FRAMES else "fail",
             f"{frames:.0f} production frames (want 50-{MAX_FRAMES:,}"
             + ("; raise report_interval_ps to keep the trajectory and analysis a manageable size)" if frames > MAX_FRAMES else ")")),
    ]


INTERFACE_ONLY = ("n_per_interface", "area_per_molecule_A2", "water_nm", "vacuum_nm")


def heuristic_plan(text: str) -> StudyPlan:
    """Offline planner used when no model is configured. Later mentions override earlier ones."""
    p = {}
    for tok in re.findall(r"\b[1-9][A-Za-z0-9]{3}\b", text):
        if re.search(r"[A-Za-z]", tok) and not re.fullmatch(r"\d+(k|ns|ps|fs|nm|mm)", tok, re.I):
            p["pdb_id"] = tok.upper()
    if m := re.findall(r"(\d{3}(?:\.\d+)?)\s*K\b", text):
        p["temperature_K"] = float(m[-1])
    if m := re.findall(r"(\d+(?:\.\d+)?)\s*(ns|ps)\b", text):
        p["production_ps"] = float(m[-1][0]) * (1000 if m[-1][1] == "ns" else 1)
    if m := re.findall(r"\bpH\s*(\d+(?:\.\d+)?)", text, re.I):
        p["ph"] = float(m[-1])
    surf = re.search(r"\b(SDS|DPC|LDAO)\b|dodecyl ?sulfate|surface tension|air.water|monolayer|surfactant", text, re.I)
    if surf:
        p.pop("pdb_id", None)
        p.update(kind="interface", forcefield="charmm36-tip3p", npt_ps=200.0, nvt_ps=50.0,
                 production_ps=p.get("production_ps", 1000.0), report_interval_ps=0.5, cutoff_nm=1.2,
                 surfactant=(surf.group(1) or "SDS").upper() if not re.search(r"pure water|no surfactant", text, re.I) else "none")
        if m := re.findall(r"(\d+(?:\.\d+)?)\s*(?:Å|A|angstrom)\s*(?:\^?2|²)", text):
            p["area_per_molecule_A2"] = float(m[-1])
    plan = StudyPlan(**p, objective=text.strip().splitlines()[0][:200],
                     rationale="Parsed by the offline rule-based planner (no ANTHROPIC_API_KEY set). "
                               "Every setting the request did not name is a registry default.")
    if plan.kind == "protein" and not plan.pdb_id:
        plan.question = "Which protein should I simulate? Please give a PDB ID, for example 1L2Y (Trp-cage)."
    return plan
