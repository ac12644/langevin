"""Where the MD job runs: this Mac (a spawned process) or any machine reachable by `ssh` (a GPU workstation,
a cloud VM, a cluster login node with a GPU). The remote needs only Python with OpenMM: each job ships its own
copy of sim.py, so the code that ran is the code in this repo.

Configure the remote with environment variables (e.g. in .env):
  LANGEVIN_REMOTE_HOST    ssh destination, e.g. gpu-box or user@10.0.0.5 (unset = run locally)
  LANGEVIN_REMOTE_DIR     work directory on the remote (default ~/langevin-jobs)
  LANGEVIN_REMOTE_PYTHON  python with openmm on the remote (default python3)
  LANGEVIN_REMOTE_MAX_PS  simulated-time budget per run on the remote (default 100000 = 100 ns)
  LANGEVIN_SSH            ssh command (default "ssh -o BatchMode=yes"), replaceable for tests
"""
import json
import multiprocessing as mp
import os
import shlex
import subprocess
import tarfile
import time
import io
from pathlib import Path

from . import sim

INPUTS = ["system.xml", "solvated.pdb", "prepared.pdb", "plan.json"]
OUTPUTS = ["progress.csv", "status.json", "traj.dcd", "state.xml", "system_run.xml", "integrator.xml", "job.log"]


def remote_host():
    return os.environ.get("LANGEVIN_REMOTE_HOST", "").strip()


def budget_ps():
    from .plan import LOCAL_MAX_TOTAL_PS
    return float(os.environ.get("LANGEVIN_REMOTE_MAX_PS", 100_000)) if remote_host() else LOCAL_MAX_TOTAL_PS


def where():
    return f"remote host {remote_host()}" if remote_host() else "this machine"


class Local:
    def __init__(self, rd: Path, plan: dict):
        self.proc = mp.get_context("spawn").Process(target=sim.run_job, args=(str(rd), plan), daemon=True)
        self.proc.start()

    def alive(self):
        self.proc.join(1.0)
        return self.proc.is_alive()

    def cancel(self):  # sim.py polls this file
        pass

    def kill(self):
        self.proc.terminate()

    def finish(self):
        return f"the simulation process exited with code {self.proc.exitcode}"


class Remote:
    """Push inputs with tar over ssh, start the job detached, then pull progress every few seconds."""

    def __init__(self, rd: Path, plan: dict):
        self.rd, self.host = rd, remote_host()
        self.ssh = shlex.split(os.environ.get("LANGEVIN_SSH", "ssh -o BatchMode=yes"))
        self.dir = f"{os.environ.get('LANGEVIN_REMOTE_DIR', '~/langevin-jobs')}/{rd.name}"
        py = os.environ.get("LANGEVIN_REMOTE_PYTHON", "python3")
        (rd / "plan.json").write_text(json.dumps(plan))
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            for n in INPUTS:
                t.add(rd / n, arcname=n)
            t.add(Path(sim.__file__), arcname="sim.py")
        d = self._q(self.dir)
        self._sh(f"mkdir -p {d} && tar -C {d} -xf -", buf.getvalue())
        # detached: the job must outlive this ssh session, so sim.py's parent-process check is switched off
        # only the redirected job is backgrounded, so nothing keeps ssh's output pipe (and this call) open
        self._sh(f'cd {d} && {{ LANGEVIN_DETACHED=1 nohup {py} "$PWD/sim.py" "$PWD" > job.log 2>&1 < /dev/null & }}', timeout=30)
        self.ticks, self.done = 0, False

    @staticmethod
    def _q(path):  # quote for the remote shell but keep a leading ~ expandable
        return "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)

    def _sh(self, cmd, stdin=None, timeout=120):
        r = subprocess.run(self.ssh + [self.host, cmd], input=stdin, capture_output=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"remote command failed ({r.returncode}): {r.stderr.decode(errors='replace')[-300:]}")
        return r.stdout

    def _pull(self, names):
        d = self._q(self.dir)
        listing = " ".join(shlex.quote(n) for n in names)
        data = self._sh(f"cd {d} && tar -cf - $(ls {listing} 2>/dev/null)", timeout=3600)
        if data:
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                for m in t.getmembers():
                    if m.isfile() and m.name in OUTPUTS:  # never let the remote write outside the run directory
                        t.extract(m, self.rd, filter="data")

    def alive(self):
        time.sleep(1.0)
        self.ticks += 1
        if self.ticks % 5 == 0:  # pull progress every ~5 s
            self._pull(["progress.csv", "status.json"])
            self.done = (self.rd / "status.json").exists()
        return not self.done

    def cancel(self):
        self._sh(f"touch {self._q(self.dir)}/cancel")

    def kill(self):
        self._sh(f"pkill -f {shlex.quote(self.rd.name + '/sim.py')} || true")  # the run id is in the command line

    def finish(self):
        self._pull(OUTPUTS)
        return "the remote job ended without a status record (see job.log)"


def start(rd: Path, plan: dict):
    return Remote(rd, plan) if remote_host() else Local(rd, plan)
