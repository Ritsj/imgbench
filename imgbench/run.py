"""Generate the prompt set on each model and record time and VRAM.

Output in runs/<run>/: images/<model>/<prompt>_s<seed>.png with a .json beside
each, results.jsonl (one line per image) and vram.jsonl (peak per model
session). A run can be stopped and started again; finished images are skipped.
"""
import json
import time
from pathlib import Path

import yaml

from . import jobs
from .comfy import Comfy, VramSampler
from .models import MODELS, missing_files


def load_prompts(path, only=None):
    prompts = yaml.safe_load(Path(path).read_text())
    if only:
        prompts = [p for p in prompts if p["id"] in only]
    return prompts


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def generate(run_dir, model_names, prompts, seeds, width, height):
    run_dir.mkdir(parents=True, exist_ok=True)
    results = run_dir / "results.jsonl"
    done = {(r["model"], r["prompt_id"], r["seed"]) for r in read_jsonl(results)}
    (run_dir / "config.json").write_text(json.dumps(
        {"models": model_names, "seeds": seeds, "width": width, "height": height,
         "prompts": [p["id"] for p in prompts]}, indent=1))

    for m in model_names:
        if missing := missing_files(m):
            raise SystemExit(f"{m}: missing model files in ComfyUI/models: {', '.join(missing)}")

    total = len(model_names) * len(prompts) * len(seeds)
    count = len(done)
    warm = []  # seconds per warm image, for the ETA
    comfy = Comfy()
    jobs.update(state="running", run=run_dir.name, activity="starting", progress=count / total, eta_min=0)
    try:
        for name in model_names:
            spec = MODELS[name]
            todo = [(p, s) for p in prompts for s in seeds if (name, p["id"], s) not in done]
            out_dir = run_dir / "images" / name
            out_dir.mkdir(parents=True, exist_ok=True)
            while todo:
                with jobs.lease(f"{run_dir.name} {name}", gpu_mb=spec["gpu_mb"], size=len(todo),
                                services=["comfyui"]) as held:
                    comfy.start()
                    comfy.unload()  # so the first image measures this model's cold load
                    first_graph = spec["graph"](todo[0][0]["prompt"], todo[0][1], width, height)
                    if missing := comfy.missing_nodes(first_graph):
                        raise SystemExit(f"{name}: ComfyUI lacks nodes {missing}; update ComfyUI or install them")
                    cold = True
                    with VramSampler(comfy.pid()) as vram:
                        while todo and not held.revoked:
                            p, seed = todo[0]
                            graph = spec["graph"](p["prompt"], seed, width, height)
                            t0 = time.time()
                            png = comfy.run(graph, spec["out"])
                            dt = time.time() - t0
                            path = out_dir / f"{p['id']}_s{seed:04d}.png"
                            path.write_bytes(png)
                            row = {"model": name, "prompt_id": p["id"], "category": p["category"], "seed": seed,
                                   "prompt": p["prompt"], "seconds": round(dt, 2), "cold": cold,
                                   "steps": spec["steps"], "width": width, "height": height,
                                   "file": str(path.relative_to(run_dir))}
                            path.with_suffix(".json").write_text(json.dumps(
                                {**row, "model_label": spec["label"], "graph": graph}, indent=1))
                            append_jsonl(results, row)
                            todo.pop(0)
                            count += 1
                            if not cold:
                                warm.append(dt)
                            cold = False
                            left = total - count
                            avg = sum(warm) / len(warm) if warm else dt
                            print(f"[{count}/{total}] {name} {p['id']} s{seed} {dt:.1f}s", flush=True)
                            jobs.update(activity=f"{name}: {p['id']} (seed {seed})", progress=count / total,
                                        eta_min=round(left * avg / 60, 1))
                            held.progress((len(prompts) * len(seeds) - len(todo)) / (len(prompts) * len(seeds)),
                                          f"{name} {count}/{total}")
                    append_jsonl(run_dir / "vram.jsonl", {"model": name, "peak_mb": vram.peak_mb,
                                                           "per_process": bool(vram.peak_proc)})
                    if todo:  # revoked: the user needs the GPU. Give it back empty and wait for a new lease.
                        print(f"jobd wants the GPU back, pausing with {len(todo)} left for {name}", flush=True)
                        jobs.update(activity=f"paused: GPU in use ({name}, {len(todo)} left)")
                        comfy.stop()
    finally:
        comfy.stop()
