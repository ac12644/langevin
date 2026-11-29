"""Local HTTP API and UI server. Loopback only, one random token per launch."""
import asyncio
import csv
import json
import os
import secrets
import socket
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Literal, Optional

_ENV = Path(__file__).resolve().parents[2] / ".env"
if _ENV.exists():  # KEY=value lines; real environment variables win
    for _line in _ENV.read_text().splitlines():
        _k, _, _v = _line.partition("=")
        if _k.strip() and not _k.lstrip().startswith("#") and _v:
            os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

import openmm
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from pydantic import ValidationError

from . import llm, pipeline, replicas
from .plan import StudyPlan
from .store import STORE, WORKSPACE

TOKEN = os.environ.get("LANGEVIN_TOKEN") or secrets.token_urlsafe(24)
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
app = FastAPI(title="Langevin")


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.headers.get("host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
        return JSONResponse({"detail": "bad host"}, 403)  # blocks DNS rebinding
    if request.url.path.startswith("/api/"):
        tok = request.cookies.get("langevin") or request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(tok, TOKEN):
            return JSONResponse({"detail": "unauthorised"}, 401)
    return await call_next(request)


def _run(rid):
    rows = STORE.q("SELECT id, prompt, status, created, plan, study_id, note FROM runs WHERE id=?", rid)
    if not rows:
        raise HTTPException(404, "run not found")
    r = rows[0]
    r["plan"] = json.loads(r["plan"]) if r["plan"] else None
    r["pending"] = STORE.q("SELECT id, kind, title FROM approvals WHERE run_id=? AND status='pending'", rid)
    return r


def _bad(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.get("/open")
def open_app(token: str):
    if not secrets.compare_digest(token, TOKEN):
        raise HTTPException(401, "bad token")
    r = RedirectResponse("/")
    r.set_cookie("langevin", TOKEN, httponly=True, samesite="strict")
    return r


@app.get("/")
def index():
    return FileResponse(FRONTEND, headers={"Cache-Control": "no-cache"})  # always revalidate after an update


@app.get("/api/health")
def health():
    return {"llm": llm.enabled(), "planner": f"Claude ({llm.MODEL})" if llm.enabled() else "offline rule-based planner",
            "openmm": openmm.__version__,
            "platforms": [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]}


class NewRun(BaseModel):
    prompt: str
    plan: Optional[dict] = None
    study_id: Optional[str] = None


def title(prompt, plan):
    """Short name for lists: what was simulated, not the whole request (which stays as the tooltip)."""
    if not plan:
        return prompt
    seed = f" · seed {plan['seed']}" if prompt.startswith(("Replica", "Re-run")) else ""
    if plan.get("kind") == "interface":
        what = "Pure water" if plan["surfactant"] == "none" else plan["surfactant"]
        return f"{what} · {plan['area_per_molecule_A2']:g} Å² · {plan['temperature_K']:g} K{seed}"
    return f"{plan.get('pdb_id') or 'Protein'} · {plan['temperature_K']:g} K · {plan['production_ps']:g} ps{seed}"


class Message(BaseModel):
    text: str


class Decision(BaseModel):
    decision: Literal["approve", "reject", "edit"]
    comment: str = ""
    plan: Optional[dict] = None


@app.get("/api/runs")
def list_runs(limit: Optional[int] = None, q: str = ""):
    """All runs, newest first. With ?limit=N: the newest N, whether more exist, and how many need the researcher."""
    sql = ("SELECT r.id, r.prompt, r.status, r.created, r.plan, r.study_id, r.note, "
           "(SELECT COUNT(*) FROM approvals a WHERE a.run_id=r.id AND a.status='pending') AS pending "
           "FROM runs r {where} ORDER BY r.created DESC")
    words = [f"%{w}%" for w in q.lower().split()][:5]  # every word must appear in the request, plan, status or note
    sql = sql.format(where="WHERE " + " AND ".join(
        ["LOWER(r.prompt || ' ' || COALESCE(r.plan, '') || ' ' || r.status || ' ' || COALESCE(r.note, '')) LIKE ?"] * len(words))
        if words else "")

    def titled(rows):
        for r in rows:
            r["title"] = title(r["prompt"], json.loads(r.pop("plan")) if r["plan"] else None)
        return rows
    if limit is None:
        return titled(STORE.q(sql, *words))
    limit = max(1, min(limit, 1000))
    rows = titled(STORE.q(sql + " LIMIT ?", *words, limit + 1))
    waiting = STORE.q("SELECT COUNT(*) AS n FROM runs r WHERE r.status='awaiting_input' OR EXISTS "
                      "(SELECT 1 FROM approvals a WHERE a.run_id=r.id AND a.status='pending')")[0]["n"]
    return {"runs": rows[:limit], "more": len(rows) > limit, "waiting": waiting}


@app.post("/api/runs")
def create_run(body: NewRun):
    if not body.prompt.strip():
        raise HTTPException(422, "empty request")
    if body.plan is not None:
        try:
            StudyPlan(**body.plan)
        except ValidationError as e:
            raise HTTPException(422, f"invalid plan: {e.errors()[0]['msg']}")
    if body.study_id:
        _study(body.study_id)
    return _run(pipeline.start(body.prompt.strip(), body.plan, study_id=body.study_id))


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    return _run(rid)


@app.post("/api/runs/{rid}/messages")
def post_message(rid: str, body: Message):
    _bad(pipeline.post_message, rid, body.text)
    return {"ok": True}


@app.post("/api/runs/{rid}/approvals/{aid}")
def resolve(rid: str, aid: str, body: Decision):
    _bad(pipeline.decide, rid, aid, body.decision, body.comment, body.plan)
    return {"ok": True}


@app.post("/api/runs/{rid}/report")
def rewrite_report(rid: str):
    _bad(pipeline.rereport, rid)
    return {"ok": True}


@app.post("/api/runs/{rid}/cancel")
def cancel(rid: str):
    _bad(pipeline.cancel, rid)
    return {"ok": True}


@app.get("/api/runs/{rid}/events")
async def events(rid: str, request: Request):
    after = int(request.headers.get("last-event-id") or 0)

    async def stream():
        nonlocal after
        idle = 0.0
        while not await request.is_disconnected():
            rows = STORE.events_after(rid, after)
            for r in rows:
                after = r["id"]
                ev = {"id": r["id"], "type": r["type"], "ts": r["ts"], "data": json.loads(r["data"])}
                yield f"id: {r['id']}\ndata: {json.dumps(ev)}\n\n"
            idle = 0.0 if rows else idle + 0.5
            if idle >= 15:
                yield ": ping\n\n"
                idle = 0.0
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _columns(path: Path):
    if not path.exists():
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: [r[k] if k == "stage" else float(r[k]) if r[k] else None for r in rows] for k in rows[0]}


@app.get("/api/runs/{rid}/timeseries")
def timeseries(rid: str):
    return _columns(pipeline.run_dir(rid) / "progress.csv")


@app.get("/api/runs/{rid}/analysis")
def analysis_series(rid: str):
    return _columns(pipeline.run_dir(rid) / "analysis.csv")


class StudyEdit(BaseModel):
    name: Optional[str] = None
    add: list[str] = []
    remove: list[str] = []


def _study(sid):
    rows = STORE.q("SELECT id, name, created FROM studies WHERE id=?", sid)
    if not rows:
        raise HTTPException(404, "study not found")
    return rows[0]


@app.get("/api/studies")
def list_studies():
    out = []
    for s in STORE.q("SELECT id, name, created FROM studies ORDER BY created DESC"):
        st = [r["status"] for r in STORE.q("SELECT status FROM runs WHERE study_id=?", s["id"])]
        out.append({**s, "n": len(st), "done": st.count("done"), "active": sum(x in pipeline.ACTIVE for x in st)})
    return out


@app.post("/api/studies")
def create_study(body: StudyEdit):
    if not (body.name or "").strip():
        raise HTTPException(422, "a study needs a name")
    sid = uuid.uuid4().hex[:8]
    STORE.x("INSERT INTO studies(id, name, created) VALUES(?,?,?)", sid, body.name.strip(), time.time())
    return edit_study(sid, StudyEdit(add=body.add))


@app.post("/api/studies/{sid}")
def edit_study(sid: str, body: StudyEdit):
    _study(sid)
    for rid in body.add:
        _run(rid)
    if body.name and body.name.strip():
        STORE.x("UPDATE studies SET name=? WHERE id=?", body.name.strip(), sid)
    for rid in body.add:
        STORE.x("UPDATE runs SET study_id=? WHERE id=?", sid, rid)
    for rid in body.remove:
        STORE.x("UPDATE runs SET study_id=NULL WHERE id=? AND study_id=?", rid, sid)
    STORE.log("", "user", "study.edited", study_id=sid, name=body.name, add=body.add, remove=body.remove)
    return get_study(sid)


@app.get("/api/studies/{sid}")
def get_study(sid: str):
    """The study's runs grouped into points (identical plans apart from the seed), with each point's metrics:
    the spread between runs when 2+ finished, else the single run's own error bar."""
    s = _study(sid)
    runs = STORE.q("SELECT id, prompt, status, created, plan FROM runs WHERE study_id=? ORDER BY created", sid)
    points = {}
    for r in runs:
        r["plan"] = json.loads(r["plan"]) if r["plan"] else None
        r["title"] = title(r["prompt"], r["plan"])
        r["seed"] = r["plan"]["seed"] if r["plan"] else None
        if r["plan"]:
            points.setdefault(replicas.plan_key(r["plan"]), {"plan": r["plan"], "runs": []})["runs"].append(r)
    skip = replicas.FREE_TEXT | {"seed"}
    varied = sorted(k for k in StudyPlan.model_fields if k not in skip
                    and len({json.dumps(p["plan"].get(k)) for p in points.values()}) > 1)
    out = []
    for key, p in points.items():
        done = [{"id": r["id"], "seed": r["seed"], "status": "done"} for r in p["runs"] if r["status"] == "done"]
        agg = replicas.combine(done, key)
        metrics = agg["metrics"]
        if agg["n"] == 1:
            path = WORKSPACE / "runs" / done[0]["id"] / "metrics.json"
            metrics = {k: {"label": m["label"], "unit": m["unit"], "n": 1, "values": [m["value"]], "mean": m["value"],
                           "sem": m.get("sem")} for k, m in json.loads(path.read_text()).items()
                       if isinstance(m, dict) and isinstance(m.get("value"), (int, float))} if path.exists() else {}
        out.append({"key": key, "params": {k: p["plan"].get(k) for k in varied}, "plan": p["plan"], "n": agg["n"],
                    "runs": [{k: r[k] for k in ("id", "title", "status", "seed")} for r in p["runs"]],
                    "metrics": metrics})
    out.sort(key=lambda p: [json.dumps(p["params"][k]) if not isinstance(p["params"][k], (int, float))
                            else f"{p['params'][k]:020.6f}" for k in varied])
    return {**s, "varied": varied, "points": out, "n_runs": len(runs)}


class ReplicaRequest(BaseModel):
    n: int = 3


@app.post("/api/runs/{rid}/replicas")
def start_replicas(rid: str, body: ReplicaRequest):
    src = _run(rid)
    if src["status"] != "done" or not src["plan"]:
        raise HTTPException(409, "replicas can only be started from a finished run")
    if not 1 <= body.n <= 10:
        raise HTTPException(422, "between 1 and 10 replicas at a time")
    used = {r["seed"] for r in replicas.members(src["plan"], statuses=tuple(pipeline.ACTIVE | {"done"}))}
    started = []
    while len(started) < body.n:
        seed = 1 + secrets.randbelow(999_999)
        if seed not in used:
            used.add(seed)
            plan = {**src["plan"], "seed": seed}
            started.append(pipeline.start(f"Replica (seed {seed}) of {rid}: {src['prompt']}", plan, replica_of=rid))
    return {"started": started}


@app.get("/api/runs/{rid}/replicas")
def get_replicas(rid: str):
    src = _run(rid)
    if not src["plan"]:
        raise HTTPException(404, "this run has no approved plan")
    return replicas.aggregate(src["plan"])


@app.get("/api/runs/{rid}/profile")
def profile_series(rid: str):
    return _columns(pipeline.run_dir(rid) / "profile.csv")


@app.get("/api/runs/{rid}/rmsf")
def rmsf_series(rid: str):
    return _columns(pipeline.run_dir(rid) / "rmsf.csv")


@app.get("/api/runs/{rid}/report")
def get_report(rid: str):
    path = pipeline.run_dir(rid) / "report.json"
    if not path.exists():
        raise HTTPException(404, "no report yet")
    return json.loads(path.read_text())


class Note(BaseModel):
    text: str


@app.post("/api/runs/{rid}/note")
def set_note(rid: str, body: Note):
    _run(rid)
    text = body.text.strip()[:500]
    STORE.x("UPDATE runs SET note=? WHERE id=?", text or None, rid)
    STORE.log(rid, "user", "run.note", text=text)
    return {"note": text}


@app.get("/api/runs/{rid}/convergence")
def convergence(rid: str):
    """Interface runs: the surface tension estimate as production data accumulates (also while running)."""
    r, path = _run(rid), pipeline.run_dir(rid) / "progress.csv"
    if not r["plan"] or r["plan"].get("kind") != "interface" or not path.exists():
        return {}
    import pandas as pd
    from . import interface
    df = pd.read_csv(path)
    return interface.running_tension(df, StudyPlan(**r["plan"])) if "du_plus_kJmol" in df else {}


@app.get("/api/runs/{rid}/methods")
def get_methods(rid: str):
    r = _run(rid)
    if not r["plan"]:
        raise HTTPException(404, "no approved plan yet")
    from .report import methods
    return {"text": methods(r["plan"], openmm.version.version)}


@app.get("/api/runs/{rid}/export")
def export(rid: str):
    """Everything about one run in a zip: its files, plan, report, methods text, note and audit log entries."""
    import io
    import zipfile
    r = _run(rid)
    buf = io.BytesIO()  # ponytail: built in memory (runs here are tens of MB); stream from disk if trajectories grow
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for a in STORE.q("SELECT name, path FROM artifacts WHERE run_id=?", rid):
            if Path(a["path"]).exists():
                z.write(a["path"], a["name"])
        z.writestr("request.txt", r["prompt"] + (f"\n\nNote: {r['note']}" if r.get("note") else "") + "\n")
        if r["plan"]:
            z.writestr("plan.json", json.dumps(r["plan"], indent=1))
            z.writestr("methods.txt", get_methods(rid)["text"] + "\n")
        rep = pipeline.run_dir(rid) / "report.json"
        if rep.exists():
            z.writestr("report.md", json.loads(rep.read_text())["markdown"] + "\n")
        z.writestr("audit_log.json", json.dumps(run_log(rid), indent=1))
    return StreamingResponse(iter([buf.getvalue()]), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="langevin-{rid}.zip"'})


@app.get("/api/runs/{rid}/artifacts")
def list_artifacts(rid: str):
    return STORE.q("SELECT sha256, kind, name, size, created FROM artifacts WHERE run_id=? ORDER BY created", rid)


@app.get("/api/runs/{rid}/files/{name}")
def get_file(rid: str, name: str):
    rows = STORE.q("SELECT path FROM artifacts WHERE run_id=? AND name=?", rid, name)
    if not rows:
        raise HTTPException(404, "no such artefact")
    return FileResponse(rows[0]["path"], filename=name)


@app.get("/api/artifacts/{sha}")
def get_artifact(sha: str):
    rows = STORE.q("SELECT path, name FROM artifacts WHERE sha256=? LIMIT 1", sha)
    if not rows:
        raise HTTPException(404, "no such artefact")
    return FileResponse(rows[0]["path"], filename=rows[0]["name"])


@app.get("/api/runs/{rid}/log")
def run_log(rid: str):
    entries = STORE.q("SELECT seq, ts, actor, action, data, hash FROM log WHERE run_id=? ORDER BY seq", rid)
    for e in entries:
        e["data"] = json.loads(e["data"])
    return {"entries": entries, "chain": STORE.verify_log()}


def claim_workspace():
    """One server per workspace: a second one would mark the first one's active runs as failed on start-up."""
    import fcntl  # ponytail: POSIX only; use msvcrt.locking when Windows support lands
    f = open(WORKSPACE / "server.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f  # keep it open: the lock lasts as long as this process


def main():
    import uvicorn
    lock = claim_workspace()
    if lock is None:
        raise SystemExit(f"Another Langevin server is already using {WORKSPACE}. "
                         "Stop it first, or set LANGEVIN_WORKSPACE to a different folder.")
    pipeline.recover()
    port = int(os.environ.get("LANGEVIN_PORT") or 0)
    if not port:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/open?token={TOKEN}"
    print(f"Langevin: {url}\nworkspace: {WORKSPACE}", flush=True)
    if not os.environ.get("LANGEVIN_NO_BROWSER"):
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
