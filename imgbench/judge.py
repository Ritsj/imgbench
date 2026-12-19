"""A vision-language model as judge: answers each prompt's yes/no `checks`.

CLIP can't count or read; a VLM can, sometimes. Each check is one call to a
local model in Ollama, with structured output: the model writes what it sees
before it answers, which helps with counting. temperature 0, so reruns agree.

evaluate() measures the judge against labels.yaml (manual review), because a
judge nobody has measured is just another unverified model.
"""
import base64
import io
import json
import os
import time
import urllib.request

import yaml
from PIL import Image

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
DEFAULT_MODEL = "qwen2.5vl:7b"

SYSTEM = ("You check AI-generated images for errors. Look carefully and answer strictly. "
          "Count objects one by one when a question involves a number. Read text letter by letter "
          "when a question involves spelling. If you can't confirm that the statement holds, answer no.")
SCHEMA = {"type": "object", "properties": {
    "observation": {"type": "string", "description": "what you see that is relevant to the question"},
    "answer": {"type": "string", "enum": ["yes", "no"]}}, "required": ["observation", "answer"]}


def _image_b64(path, max_side=1024):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def ask(model, image_b64, question, prompt):
    body = {"model": model, "stream": False, "format": SCHEMA, "options": {"temperature": 0, "num_ctx": 4096},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "images": [image_b64],
                          "content": f"The image was generated from this prompt: \"{prompt}\"\n\nQuestion: {question}"}]}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        msg = json.loads(r.read())["message"]["content"]
    try:
        out = json.loads(msg)
    except ValueError:
        out = {"observation": msg[:300], "answer": "no"}
    return {"question": question, "answer": out.get("answer", "no"), "observation": out.get("observation", "")}


def judge_image(model, path, prompt, checks):
    b64 = _image_b64(path)
    answers = [ask(model, b64, q, prompt) for q in checks]
    return {"passed": all(a["answer"] == "yes" for a in answers), "checks": answers}


def judge_run(run_dir, prompts, model=DEFAULT_MODEL, only=None, progress=None):
    """Judge every image in a run (or only the (model, prompt, seed) keys in `only`).
    Results go to judge_<model>.jsonl; images already judged by this model are skipped."""
    from .run import read_jsonl, append_jsonl
    checks = {p["id"]: p.get("checks", []) for p in prompts}
    out = run_dir / f"judge_{model.replace(':', '_').replace('/', '_')}.jsonl"
    done = {(r["model"], r["prompt_id"], r["seed"]) for r in read_jsonl(out)}
    rows = [r for r in read_jsonl(run_dir / "results.jsonl")
            if checks.get(r["prompt_id"]) and (r["model"], r["prompt_id"], r["seed"]) not in done
            and (only is None or (r["model"], r["prompt_id"], r["seed"]) in only)]
    for i, r in enumerate(rows):
        t0 = time.time()
        v = judge_image(model, run_dir / r["file"], r["prompt"], checks[r["prompt_id"]])
        append_jsonl(out, {"model": r["model"], "prompt_id": r["prompt_id"], "seed": r["seed"],
                           "judge": model, "seconds": round(time.time() - t0, 1), **v})
        mark = "pass" if v["passed"] else "FAIL " + "; ".join(a["question"] for a in v["checks"] if a["answer"] != "yes")
        print(f"[{i + 1}/{len(rows)}] {r['model']} {r['prompt_id']} s{r['seed']}: {mark}", flush=True)
        if progress:
            progress(i + 1, len(rows))
    return out


def load_labels(path):
    data = yaml.safe_load(path.read_text()) or {}
    return {(m, pid, int(seed)): verdict == "pass"
            for m, prompts in data.items() for pid, seeds in prompts.items() for seed, verdict in seeds.items()}


def evaluate(judge_file, labels):
    """Judge vs human on the labelled images. 'Positive' = the image is bad."""
    from .run import read_jsonl
    verdicts = {(r["model"], r["prompt_id"], r["seed"]): r for r in read_jsonl(judge_file)}
    tp = fp = fn = tn = 0
    misses, false_rejects = [], []
    for key, human_ok in labels.items():
        if key not in verdicts:
            continue
        judge_ok = verdicts[key]["passed"]
        if not human_ok and not judge_ok:
            tp += 1
        elif human_ok and not judge_ok:
            fp += 1
            false_rejects.append((key, [a for a in verdicts[key]["checks"] if a["answer"] != "yes"]))
        elif not human_ok and judge_ok:
            fn += 1
            misses.append(key)
        else:
            tn += 1
    n = tp + fp + fn + tn
    secs = [r["seconds"] for r in verdicts.values()]
    return {"judge_file": judge_file.name, "labelled": n, "agreement": (tp + tn) / n if n else None,
            "caught": f"{tp}/{tp + fn}", "recall_bad": tp / (tp + fn) if tp + fn else None,
            "false_rejects": f"{fp}/{fp + tn}", "false_reject_rate": fp / (fp + tn) if fp + tn else None,
            "sec_per_image": sum(secs) / len(secs) if secs else None,
            "misses": [list(k) for k in misses],
            "false_reject_detail": [{"image": list(k), "failed": [a["question"] + " → " + a["observation"][:160]
                                                                  for a in f]} for k, f in false_rejects]}
