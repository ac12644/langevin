"""Local HTTP API and UI server. Loopback only, one random token per launch."""
import asyncio
import csv
import json
import os
import secrets
import socket
import threading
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
    rows = STORE.q("SELECT id, prompt, status, created, plan FROM runs WHERE id=?", rid)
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


class Message(BaseModel):
    text: str


class Decision(BaseModel):
    decision: Literal["approve", "reject", "edit"]
    comment: str = ""
    plan: Optional[dict] = None


@app.get("/api/runs")
def list_runs(limit: Optional[int] = None):
    """All runs, newest first. With ?limit=N: the newest N, whether more exist, and how many need the researcher."""
    sql = ("SELECT r.id, r.prompt, r.status, r.created, "
           "(SELECT COUNT(*) FROM approvals a WHERE a.run_id=r.id AND a.status='pending') AS pending "
           "FROM runs r ORDER BY r.created DESC")
    if limit is None:
        return STORE.q(sql)
    limit = max(1, min(limit, 1000))
    rows = STORE.q(sql + " LIMIT ?", limit + 1)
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
    return _run(pipeline.start(body.prompt.strip(), body.plan))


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


def main():
    import uvicorn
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
