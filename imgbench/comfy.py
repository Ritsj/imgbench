"""A small client for ComfyUI's HTTP API, plus a VRAM sampler.

ComfyUI runs as the systemd user service `comfyui`. start() brings it up if it
isn't running and remembers whether we did, so stop() only stops what we started.
"""
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

API = os.environ.get("IMGBENCH_COMFY", "http://127.0.0.1:8188")
SERVICE = "comfyui"


class ComfyError(RuntimeError):
    pass


def call(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw[:1] in (b"{", b"[") else raw


def up():
    try:
        call("/system_stats", timeout=3)
        return True
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


class Comfy:
    def __init__(self):
        self.started = False

    def start(self):
        if up():
            return
        subprocess.run(["systemctl", "--user", "start", SERVICE], check=True)
        self.started = True
        for _ in range(180):
            time.sleep(1)
            if up():
                return
        raise ComfyError(f"ComfyUI didn't come up: journalctl --user -u {SERVICE}")

    def unload(self):
        """Drop loaded models, so the next model's first image includes its load time."""
        try:
            call("/free", {"unload_models": True, "free_memory": True})
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(2)

    def stop(self):
        self.unload()
        if self.started:
            subprocess.run(["systemctl", "--user", "stop", SERVICE])
            self.started = False

    def pid(self):
        out = subprocess.run(["systemctl", "--user", "show", "-p", "MainPID", "--value", SERVICE],
                             capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() and out != "0" else None

    def missing_nodes(self, graph):
        known = call("/object_info", timeout=60)
        return sorted({n["class_type"] for n in graph.values()} - set(known))

    def run(self, graph, out_node):
        """Queue a graph and wait for it. Returns the first output image as PNG bytes."""
        pid = call("/prompt", {"prompt": graph, "client_id": str(uuid.uuid4())})["prompt_id"]
        while True:
            time.sleep(0.5)
            hist = call(f"/history/{pid}")
            if pid not in hist:
                continue
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                detail = msgs[0][1].get("exception_message", "") if msgs else json.dumps(status)[:400]
                raise ComfyError(detail.strip())
            img = entry["outputs"][out_node]["images"][0]
            q = urllib.parse.urlencode({k: img[k] for k in ("filename", "subfolder", "type")})
            return call(f"/view?{q}", timeout=60)


class VramSampler:
    """Polls nvidia-smi while a block runs and keeps the peak, in MiB.

    Prefers the per-process number for ComfyUI's PID. Some drivers report that as
    [N/A]; then it falls back to total GPU use minus what was in use at the start.
    """

    def __init__(self, pid, interval=0.25):
        self.pid, self.interval = pid, interval
        self.peak_proc = 0
        self.peak_total = 0
        self.base_total = self._total()
        self._stop = threading.Event()

    @staticmethod
    def _smi(args):
        try:
            return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def _total(self):
        out = self._smi(["--query-gpu=memory.used"]).strip().splitlines()
        return int(out[0]) if out and out[0].strip().isdigit() else 0

    def _loop(self):
        while not self._stop.is_set():
            for line in self._smi(["--query-compute-apps=pid,used_memory"]).splitlines():
                p, _, mem = line.partition(",")
                if p.strip() == str(self.pid) and mem.strip().isdigit():
                    self.peak_proc = max(self.peak_proc, int(mem))
            self.peak_total = max(self.peak_total, self._total())
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def peak_mb(self):
        return self.peak_proc or max(0, self.peak_total - self.base_total)
