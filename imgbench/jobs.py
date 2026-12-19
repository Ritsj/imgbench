"""Job status for the Homepage dashboard, and the jobd GPU lease.

A run writes runs/status.json as it goes; `imgbench status --json` prints it,
marking a run whose process is gone as crashed. jobd (the desktop's GPU job
handler) hands out GPU memory; on a machine without it, lease() is a no-op.
"""
import contextlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
STATUS = RUNS / "status.json"
JOBD = Path.home() / "Projects/Personal/Home/homeNetwork/Pc/jobd"


@contextlib.contextmanager
def lease(name, **kw):
    if not (JOBD / "jobd.py").exists():
        yield type("NoLease", (), {"revoked": False, "progress": lambda *a, **k: None})()
        return
    if str(JOBD) not in sys.path:
        sys.path.insert(0, str(JOBD))
    import jobd
    with jobd.lease("imgbench", name, **kw) as held:
        yield held


def _read():
    try:
        return json.loads(STATUS.read_text())
    except (OSError, ValueError):
        return {}


def update(**fields):
    RUNS.mkdir(exist_ok=True)
    s = _read()
    s.update(fields, pid=os.getpid(), updated=time.time())
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(STATUS)


def finish(ok, result):
    s = _read()
    failures = 0 if ok else s.get("failures", 0) + 1  # consecutive failed runs
    update(state="idle" if ok else "failed", activity="", progress=1 if ok else s.get("progress", 0),
           eta_min=0, last_result=result, last_ok=ok, failures=failures, ended=time.time())


def status():
    s = _read() or {"state": "idle"}
    if s.get("state") == "running" and s.get("pid"):
        try:
            os.kill(s["pid"], 0)
        except ProcessLookupError:
            s["state"] = "crashed"
            s["last_result"] = f"process {s['pid']} died during: {s.get('activity', '?')}"
    out = {
        "state": s.get("state", "idle"),
        "activity": s.get("activity", ""),
        "progress": round(100 * s.get("progress", 0)),
        "eta_minutes": s.get("eta_min", 0),
        "run": s.get("run", ""),
        "last_result": s.get("last_result", ""),
        "failures": s.get("failures", 0),
    }
    if s.get("ended"):
        out["last_run"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(s["ended"]))
    return out
