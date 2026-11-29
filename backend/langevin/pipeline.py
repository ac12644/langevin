"""Run orchestration: a fixed spine of code steps. The model only drafts the plan and the prose.

ponytail: one thread per run and an in-memory inbox; runs do not survive a server restart.
The LangGraph checkpointed graph in docs/plan/02-agent.md replaces this when resume is needed.
"""
import json
import queue
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import anthropic
import pandas as pd
from pydantic import ValidationError

from . import analysis, gates, interface, llm, replicas, report, runner, sim
from .plan import FORCEFIELDS, StudyPlan, gate, heuristic_plan, static_plan
from .store import STORE, WORKSPACE

ACTIVE = {"planning", "awaiting_input", "awaiting_approval", "preparing", "queued", "running", "verifying"}
JOB_SLOT = threading.Semaphore(1)  # ponytail: one simulation at a time on this machine; raise for a multi-GPU host
INBOX: dict[str, queue.Queue] = {}
PRESET: dict[str, dict] = {}  # {"plan": ..., "replica_of": run id} supplied by a re-run or replica request


class Cancelled(Exception):
    pass


class Stop(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def run_dir(rid):
    return WORKSPACE / "runs" / rid


# ---- API-facing -------------------------------------------------------------

def start(prompt: str, plan: dict | None = None, replica_of: str | None = None, study_id: str | None = None) -> str:
    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    run_dir(rid).mkdir(parents=True)
    if study_id is None and replica_of:  # replicas stay in their source run's study
        study_id = (STORE.q("SELECT study_id FROM runs WHERE id=?", replica_of) or [{}])[0].get("study_id")
    STORE.x("INSERT INTO runs(id, prompt, status, created, study_id) VALUES(?,?,?,?,?)",
            rid, prompt, "planning", time.time(), study_id)
    STORE.emit(rid, "message", role="user", text=prompt)
    STORE.log(rid, "user", "run.created", prompt=prompt)
    INBOX[rid] = queue.Queue()
    if plan:
        PRESET[rid] = {"plan": plan, "replica_of": replica_of}
    threading.Thread(target=_main, args=(rid,), daemon=True).start()
    return rid


def post_message(rid, text):
    if _status_of(rid) != "awaiting_input" or rid not in INBOX:
        raise ValueError("this run is not waiting for a message")
    STORE.emit(rid, "message", role="user", text=text)
    INBOX[rid].put({"type": "message", "text": text})


def decide(rid, aid, decision, comment="", plan=None):
    if decision == "reject" and not comment.strip():
        raise ValueError("a comment is required to reject")
    cur = STORE.x("UPDATE approvals SET status='resolved', decision=?, comment=?, resolved=? "
                  "WHERE id=? AND run_id=? AND status='pending'", decision, comment, time.time(), aid, rid)
    if cur.rowcount != 1 or rid not in INBOX:
        raise ValueError("this approval is not pending")
    INBOX[rid].put({"type": "approval", "approval_id": aid, "decision": decision, "comment": comment, "plan": plan})


def cancel(rid):
    if _status_of(rid) not in ACTIVE:
        raise ValueError("this run is not active")
    (run_dir(rid) / "cancel").touch()
    if rid in INBOX:
        INBOX[rid].put({"type": "cancel"})


def rereport(rid):
    """Write the report again for a run that passed every check but failed while writing its report (e.g. no network)."""
    rows = STORE.q("SELECT status FROM runs WHERE id=?", rid)
    reached = STORE.q("SELECT 1 FROM events WHERE run_id=? AND type='step.started' AND json_extract(data, '$.step')='report'", rid)
    if not rows or rows[0]["status"] != "failed" or not reached or (run_dir(rid) / "report.json").exists():
        raise ValueError("only a failed run that passed its checks and reached the report step can have its report written again")
    STORE.log(rid, "user", "report.retry")
    _set_status(rid, "verifying")
    threading.Thread(target=_main, args=(rid, _redo_report), daemon=True).start()


def recover():
    for r in STORE.q(f"SELECT id FROM runs WHERE status IN ({','.join('?' * len(ACTIVE))})", *ACTIVE):
        STORE.emit(r["id"], "error", message="The server restarted while this run was active. "
                                             "The prototype cannot resume runs; start a new one.")
        _set_status(r["id"], "failed")
    STORE.x("UPDATE approvals SET status='expired' WHERE status='pending' AND run_id IN "
            f"(SELECT id FROM runs WHERE status NOT IN ({','.join('?' * len(ACTIVE))}))", *ACTIVE)


# ---- helpers ----------------------------------------------------------------

def _status_of(rid):
    rows = STORE.q("SELECT status FROM runs WHERE id=?", rid)
    return rows[0]["status"] if rows else None


def _set_status(rid, status):
    STORE.x("UPDATE runs SET status=? WHERE id=?", status, rid)
    STORE.emit(rid, "run.status", status=status)


def _wait(rid, want):
    while True:
        item = INBOX[rid].get()
        if item["type"] == "cancel":
            raise Cancelled()
        if want(item):
            return item


def _ask(rid, text):
    STORE.emit(rid, "message", role="assistant", text=text)
    _set_status(rid, "awaiting_input")
    item = _wait(rid, lambda i: i["type"] == "message")
    return item["text"]


def _approve(rid, kind, title, payload):
    aid = uuid.uuid4().hex[:12]
    STORE.x("INSERT INTO approvals(id, run_id, kind, title, payload, status, created) VALUES(?,?,?,?,?,?,?)",
            aid, rid, kind, title, json.dumps(payload, default=str), "pending", time.time())
    STORE.emit(rid, "approval.requested", approval_id=aid, kind=kind, title=title, payload=payload)
    STORE.log(rid, "system", "approval.requested", approval_id=aid, kind=kind)
    before = _status_of(rid)
    _set_status(rid, "awaiting_approval")
    item = _wait(rid, lambda i: i["type"] == "approval" and i["approval_id"] == aid)
    STORE.emit(rid, "approval.resolved", approval_id=aid, decision=item["decision"], comment=item["comment"])
    STORE.log(rid, "user", "approval.resolved", approval_id=aid, kind=kind, decision=item["decision"],
              comment=item["comment"], edited_plan=item["plan"])
    _set_status(rid, before)
    return item


@contextmanager
def _step(rid, name, label):
    STORE.emit(rid, "step.started", step=name, label=label)
    t0, info = time.time(), {"summary": "", "artifacts": []}
    try:
        yield info
    except Exception as e:
        STORE.emit(rid, "step.finished", step=name, ok=False, summary=str(e))
        raise
    STORE.emit(rid, "step.finished", step=name, ok=True, seconds=round(time.time() - t0, 1), **info)
    STORE.log(rid, "system", f"step.{name}", **info)


def _gates(rid, results, all_gates):
    for g in results:
        STORE.emit(rid, "gate.result", **g)
    STORE.log(rid, "code", "gates", results=results)
    all_gates.extend(results)
    return results


def _art(rid, name, kind):
    sha = STORE.add_artifact(rid, run_dir(rid) / name, kind)
    return {"name": name, "sha256": sha, "kind": kind}


# ---- the run ----------------------------------------------------------------

def _main(rid, body=None):
    try:
        (body or _pipeline)(rid)
    except Cancelled:
        STORE.log(rid, "user", "run.cancelled")
        _set_status(rid, "cancelled")
    except Stop as s:
        STORE.emit(rid, "message", role="assistant", text=str(s))
        STORE.log(rid, "system", "run.stopped", status=s.status, reason=str(s))
        _set_status(rid, s.status)
    except Exception as e:
        traceback.print_exc()
        STORE.emit(rid, "error", message=f"{type(e).__name__}: {e}")
        STORE.log(rid, "system", "run.failed", error=str(e))
        _set_status(rid, "failed")
    finally:  # a finished run is never waiting on anyone
        STORE.x("UPDATE approvals SET status='expired', resolved=? WHERE run_id=? AND status='pending'", time.time(), rid)
        INBOX.pop(rid, None)


def _draft(convo):
    if llm.enabled():
        return llm.plan(convo)
    return heuristic_plan("\n".join(c.split(": ", 1)[1] for c in convo if c.startswith("Researcher")))


def _plan_until_approved(rid, all_gates, preset=None, source_plan=None):
    prompt = STORE.q("SELECT prompt FROM runs WHERE id=?", rid)[0]["prompt"]
    convo = [f"Researcher: {prompt}"]
    planner = f"model:{llm.MODEL}" if llm.enabled() else "offline-rules"
    candidate, author, repaired = None, planner, False
    auto = False
    if preset:  # re-run or replica: the supplied plan still goes through the static checks
        candidate, author = StudyPlan(**preset["plan"]), "user (re-run of an earlier plan)"
        STORE.log(rid, author, "plan.proposed", plan=candidate.model_dump())
        # a replica of an approved plan (only the seed differs) needs no second approval
        auto = bool(source_plan) and replicas.plan_key(candidate.model_dump()) == replicas.plan_key(source_plan)
    while True:
        if candidate is None:
            _set_status(rid, "planning")
            STORE.emit(rid, "step.started", step="plan", label="Drafting the study plan")
            try:
                candidate, author = _draft(convo), planner
            except llm.Refusal as r:
                STORE.emit(rid, "step.finished", step="plan", ok=False, summary="The model provider declined")
                STORE.emit(rid, "refusal", text=str(r))
                STORE.log(rid, planner, "refusal", text=str(r))
                convo.append("Researcher: " + _ask(rid, "The model provider declined this request. "
                                                        "You can send a different request or cancel the run."))
                continue
            except ValueError as e:  # no plan in the reply, or a plan that fails the schema (ValidationError)
                STORE.emit(rid, "step.finished", step="plan", ok=False, summary="The draft was not a valid plan")
                STORE.log(rid, planner, "plan.invalid", error=str(e)[:500])
                if not repaired:
                    repaired = True
                    convo.append(f"Platform: your reply was not a valid plan ({str(e)[:300]}). "
                                 "Call the propose_plan tool with a corrected plan.")
                else:
                    repaired = False
                    convo.append("Researcher: " + _ask(rid, "I could not produce a valid plan for this request. "
                                                            "Please rephrase it or give more detail."))
                continue
            STORE.emit(rid, "step.finished", step="plan", ok=True, summary=candidate.objective or "Plan drafted")
            STORE.log(rid, planner, "plan.proposed", plan=candidate.model_dump())

        if candidate.kind == "protein" and not candidate.pdb_id:
            q = candidate.question or "Which protein (PDB ID) should I simulate?"
            convo += [f"Assistant: {q}", "Researcher: " + _ask(rid, q)]
            candidate = None
            continue

        results = _gates(rid, static_plan(candidate), all_gates)
        fails = "; ".join(f"{g['name']}: {g['detail']}" for g in results if g["status"] == "fail")
        if fails:
            if llm.enabled() and not repaired and author != "user":
                repaired = True
                convo.append(f"Platform: validation refused the plan ({fails}). Propose a corrected plan.")
            else:
                convo.append("Researcher: " + _ask(rid, f"The plan failed validation: {fails}. "
                                                        "Tell me what to change, or cancel the run."))
                repaired = False
            candidate = None
            continue

        if auto:
            STORE.log(rid, "code", "approval.auto", kind="plan", replica_of=preset["replica_of"],
                      reason="identical to the approved plan of the source run except the random seed")
            STORE.emit(rid, "message", role="assistant", text=f"Replica of {preset['replica_of']} with seed "
                       f"{candidate.seed}: the plan is identical to the one you approved there, so it was not asked again.")
            return candidate
        d = _approve(rid, "plan", "Approve the study plan",
                     {"plan": candidate.model_dump(), "author": author, "gates": results})
        if d["decision"] == "approve":
            return candidate
        if d["decision"] == "edit":
            try:
                candidate, author = StudyPlan(**{**candidate.model_dump(), **(d["plan"] or {})}), "user"
            except ValidationError as e:
                STORE.emit(rid, "message", role="assistant", text=f"That edit is not a valid plan: {e.errors()[0]['msg']}")
            continue
        convo.append(f"Researcher (rejected the plan): {d['comment']}")
        candidate, repaired = None, False


def _run_job(rid, plan: StudyPlan):
    rd = run_dir(rid)
    total = plan.nvt_ps + plan.npt_ps + plan.production_ps
    STORE.emit(rid, "job.status", status="running", total_ps=total)
    import hashlib
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest() if Path(f).exists() else None
    STORE.log(rid, "system", "job.started", seed=plan.seed, where=runner.where(), sim_py_sha256=sha(sim.__file__),
              pixi_lock_sha256=sha(Path(sim.__file__).resolve().parents[2] / "pixi.lock"))
    job = runner.start(rd, plan.model_dump())
    seen, cancel_at = 0, None
    try:
        while job.alive():
            csv = rd / "progress.csv"
            if csv.exists():
                lines = csv.read_text().splitlines()
                if len(lines) - 1 > seen and len(lines) > 1:
                    seen = len(lines) - 1
                    row = dict(zip(lines[0].split(","), lines[-1].split(",")))
                    STORE.emit(rid, "job.progress", stage=row["stage"], time_ps=float(row["time_ps"]), total_ps=total,
                               latest={k: float(v) for k, v in row.items() if k != "stage" and v})
            if (rd / "cancel").exists():
                if cancel_at is None:
                    cancel_at = time.time()
                    job.cancel()
                elif time.time() - cancel_at > 15:
                    job.kill()
    except BaseException:  # the monitor failed: never leave the simulation running unwatched
        job.kill()
        raise
    error = job.finish()
    status = json.loads((rd / "status.json").read_text()) if (rd / "status.json").exists() else {"ok": False, "error": error}
    STORE.emit(rid, "job.status", status="succeeded" if status["ok"] else "cancelled" if status.get("cancelled") else "failed")
    STORE.log(rid, "system", "job.finished", **status)
    return status


def _pipeline(rid):
    rd, all_gates = run_dir(rid), []
    preset = PRESET.pop(rid, None)
    src = preset and preset.get("replica_of")
    src_rows = STORE.q("SELECT plan FROM runs WHERE id=? AND status='done'", src) if src else []
    source_plan = json.loads(src_rows[0]["plan"]) if src_rows else None
    plan = _plan_until_approved(rid, all_gates, preset, source_plan)
    STORE.x("UPDATE runs SET plan=? WHERE id=?", plan.model_dump_json(), rid)
    ff = FORCEFIELDS[plan.forcefield]

    _set_status(rid, "preparing")
    if plan.kind == "interface":
        _build_interface(rid, plan, ff, all_gates, src, source_plan)
    else:
        _build_protein(rid, plan, ff, all_gates, src, source_plan)
    _run_and_report(rid, plan, all_gates)


def _build_interface(rid, plan, ff, all_gates, src, source_plan):
    rd = run_dir(rid)
    what = f"{plan.n_per_interface} {plan.surfactant} per interface" if plan.surfactant != "none" else "pure water (control)"
    with _step(rid, "build", f"Building the air-water slab: {what}") as s:
        with sim.SEEDED:
            info = interface.make(plan, ff, rd)
        (rd / "preparation.json").write_text(json.dumps(info, indent=2))
        s["artifacts"] = [_art(rid, "solvated.pdb", "structure.solvated"), _art(rid, "system.xml", "system.openmm"),
                          _art(rid, "preparation.json", "record.preparation")]
        s["summary"] = (f"{info['n_atoms']} atoms, {info['n_waters']} waters, {info['n_surfactant']} {plan.surfactant}, "
                        f"box {info['box_nm'][0]:.2f} x {info['box_nm'][1]:.2f} x {info['box_nm'][2]:.1f} nm")
    if any(g["status"] == "fail" for g in _gates(rid, gates.static_system(info, plan), all_gates)):
        raise Stop("failed", "The built system failed its static checks, so nothing was run.")
    src_sys = STORE.q("SELECT sha256 FROM artifacts WHERE run_id=? AND name='solvated.pdb'", src) if source_plan else []
    mine = STORE.q("SELECT sha256 FROM artifacts WHERE run_id=? AND name='solvated.pdb'", rid)
    if src_sys and src_sys[0]["sha256"] == mine[0]["sha256"]:
        STORE.log(rid, "code", "approval.auto", kind="preparation", replica_of=src, reason="built slab is byte-identical")
        return
    d = _approve(rid, "preparation", "Approve the built interface system", info)
    if d["decision"] != "approve":
        raise Stop("cancelled", f"Build rejected ({d['comment']}). Start a new run with different settings.")


def _build_protein(rid, plan, ff, all_gates, src, source_plan):
    rd = run_dir(rid)
    with _step(rid, "fetch", f"Fetching {plan.pdb_id} from the PDB") as s:
        sim.fetch(plan.pdb_id, WORKSPACE / "cache", rd / "original.pdb")
        s["artifacts"] = [_art(rid, "original.pdb", "structure.original")]
        s["summary"] = f"{plan.pdb_id} downloaded"
    with _step(rid, "prepare", "Preparing the structure (repair and protonation)") as s:
        with sim.SEEDED:
            rec = sim.prepare(rd / "original.pdb", plan.ph, ff, rd / "prepared.pdb")
        (rd / "preparation.json").write_text(json.dumps(rec, indent=2))
        if rec["refused"]:
            raise Stop("failed", f"Preparation refused: {rec['refused']}.")
        s["artifacts"] = [_art(rid, "prepared.pdb", "structure.prepared"), _art(rid, "preparation.json", "record.preparation")]
        s["summary"] = f"{rec['residues']} residues, {rec['atoms']} atoms, net charge {rec['net_charge']:+g}"
    src_prep = STORE.q("SELECT sha256 FROM artifacts WHERE run_id=? AND name='prepared.pdb'", src) if source_plan else []
    mine = STORE.q("SELECT sha256 FROM artifacts WHERE run_id=? AND name='prepared.pdb'", rid)
    if src_prep and src_prep[0]["sha256"] == mine[0]["sha256"]:
        STORE.log(rid, "code", "approval.auto", kind="preparation", replica_of=src,
                  reason=f"prepared structure is byte-identical to the approved one (sha256 {mine[0]['sha256'][:16]})")
        d = {"decision": "approve"}
    else:
        d = _approve(rid, "preparation", "Approve the prepared structure", rec)
    if d["decision"] != "approve":
        raise Stop("cancelled", f"Preparation rejected ({d['comment']}). Start a new run with a different structure or settings.")

    with _step(rid, "build", "Solvating and building the system") as s:
        with sim.SEEDED:
            info = sim.build(rd / "prepared.pdb", plan, ff, rd)
        s["artifacts"] = [_art(rid, "solvated.pdb", "structure.solvated"), _art(rid, "system.xml", "system.openmm")]
        s["summary"] = f"{info['n_atoms']} atoms, {info['n_waters']} waters, box {info['box_nm'][0]:.2f} nm"
    if any(g["status"] == "fail" for g in _gates(rid, gates.static_system(info, plan), all_gates)):
        raise Stop("failed", "The built system failed its static checks, so nothing was run.")


def _run_and_report(rid, plan, all_gates):
    rd = run_dir(rid)
    if not JOB_SLOT.acquire(blocking=False):
        _set_status(rid, "queued")
        STORE.emit(rid, "message", role="assistant", text="Another simulation is running; this one starts when it finishes.")
        while not JOB_SLOT.acquire(timeout=1):
            if (rd / "cancel").exists():
                raise Cancelled()
    try:
        _set_status(rid, "running")
        status = _run_job(rid, plan)
    finally:
        JOB_SLOT.release()
    if status.get("cancelled"):
        raise Cancelled()
    if not status["ok"]:
        _gates(rid, [gate(2, "simulation stability", "fail", status["error"])], all_gates)
        raise Stop("failed", "The simulation stopped early, so no results are reported.")
    for name, kind in [("progress.csv", "series.thermo"), ("traj.dcd", "trajectory"),
                       ("state.xml", "state.restart"), ("status.json", "record.job"),
                       ("system_run.xml", "system.as_run"), ("integrator.xml", "integrator.as_run")]:
        _art(rid, name, kind)

    _set_status(rid, "verifying")
    df = pd.read_csv(rd / "progress.csv")
    failed = [g for g in _gates(rid, gates.early_run(df, status, plan) + gates.physical(df, status, plan), all_gates)
              if g["status"] == "fail"]
    if failed:
        raise Stop("failed", "Results are withheld because the simulation failed physical validity checks: "
                   + "; ".join(f"{g['name']} ({g['detail']})" for g in failed)
                   + ". The trajectory and logs are kept in the Files tab for inspection.")
    with _step(rid, "analyse", "Analysing the trajectory") as s:
        if plan.kind == "interface":
            metrics = interface.analyse(rd, df, plan, interface.control(plan))
            files = [("profile.csv", "series.profile"), ("traj.dcd", "trajectory")]
        else:
            metrics = analysis.analyse(rd, df, status, plan)
            files = [("analysis.csv", "series.analysis"), ("rmsf.csv", "series.rmsf"), ("prepared.pdb", "structure.prepared")]
        shas = {n: _art(rid, n, k)["sha256"] for n, k in files + [("progress.csv", "series.thermo"), ("status.json", "record.job")]}
        for m in metrics.values():
            m["artifact"] = shas.get(m["source"])  # None for literature reference values
        (rd / "metrics.json").write_text(json.dumps(metrics, indent=2))
        s["artifacts"] = [_art(rid, "metrics.json", "metrics")]
        s["summary"] = f"{len(metrics)} metrics"
    if plan.kind == "interface":
        failed = [g for g in _gates(rid, interface.gates(metrics, plan), all_gates) if g["status"] == "fail" and g["rung"] <= 3]
        if failed:
            raise Stop("failed", "Results are withheld because the interface failed physical validity checks: "
                       + "; ".join(f"{g['name']} ({g['detail']})" for g in failed) + ".")
    agg = replicas.aggregate(plan.model_dump(), include=rid)
    _gates(rid, gates.statistics(metrics, max(agg["n"], 1)), all_gates)
    _report(rid, plan, metrics, all_gates)


def _redo_report(rid):
    """The report step only, from what the finished run already recorded: its plan, metrics and gate results."""
    plan = StudyPlan(**json.loads(STORE.q("SELECT plan FROM runs WHERE id=?", rid)[0]["plan"]))
    metrics = json.loads((run_dir(rid) / "metrics.json").read_text())
    all_gates = [json.loads(e["data"]) for e in STORE.q(
        "SELECT data FROM events WHERE run_id=? AND type='gate.result' ORDER BY id", rid)]
    _report(rid, plan, metrics, all_gates)


def _report(rid, plan, metrics, all_gates):
    rd = run_dir(rid)
    agg = replicas.aggregate(plan.model_dump(), include=rid)
    with _step(rid, "report", "Writing the report") as s:
        author = f"model:{llm.MODEL}" if llm.enabled() else "template"
        try:
            text = llm.report(plan, metrics, all_gates) if llm.enabled() else report.template(plan, metrics, all_gates)
            rep, g = report.build_report(text, metrics, plan)
            if g["status"] == "fail" and llm.enabled():
                STORE.log(rid, author, "report.rejected", problems=rep["unverified"], text=text)
                text = llm.report(plan, metrics, all_gates, text, rep["unverified"])
                rep, g = report.build_report(text, metrics, plan)
                if g["status"] == "fail":
                    STORE.log(rid, author, "report.rejected", problems=rep["unverified"], text=text)
                    text, author = report.template(plan, metrics, all_gates), "template (model report failed the evidence check twice)"
        except llm.Refusal as r:
            STORE.emit(rid, "refusal", text=str(r))
            text, author = report.template(plan, metrics, all_gates), "template (model declined)"
        except anthropic.APIConnectionError:  # still unreachable after the client's retries: results stay visible
            text, author = report.template(plan, metrics, all_gates), "template (model unreachable)"
        rep, g = report.build_report(text, metrics, plan)
        rep.update(author=author, plan=plan.model_dump(), metrics=metrics)
        s["summary"] = f"written by {author}"
        _gates(rid, [g], all_gates)
        # code-written sections, added after the evidence check, so their numbers are code's
        rep["markdown"] += replicas.markdown(agg) + report.gate_notes(all_gates)
        rep["gates"], rep["replicas"] = all_gates, agg
        (rd / "report.json").write_text(json.dumps(rep, indent=2))
        s["artifacts"] = [_art(rid, "report.json", "report")]  # registered after the last write
    STORE.x("UPDATE runs SET report=? WHERE id=?", json.dumps(rep), rid)
    counts = {k: sum(x["status"] == k for x in all_gates) for k in ("pass", "warn", "fail")}
    STORE.emit(rid, "report.ready", evidence=g["status"], **counts)
    _set_status(rid, "done")
