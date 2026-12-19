"""imgbench: benchmark local image models through ComfyUI, score the output, gate bad images.

    imgbench models                          which models are installed
    imgbench run [--models a,b] [--seeds 1,2] [--size 1344x768] [--prompts id,id] [--name NAME]
                                             generate, then score and write the report
    imgbench score RUN | imgbench report RUN redo one stage of a run
    imgbench judge RUN [--model M] [--labelled]  VLM judge answers each prompt's checks
    imgbench review RUN [--all]              human review page: pass/fail what the models can't settle
    imgbench evaluate RUN [--model M]        judge vs human verdicts (review + labels.yaml)
    imgbench gate IMAGE --prompt "..." [--check "Is ...?"]...
                                             pass/fail one image (exit 1 on fail), JSON out
    imgbench status [--json]                 job state for the dashboard
"""
import argparse
import json
import sys
import time
import traceback

from . import jobs
from .models import MODELS, missing_files

SCORE_GPU_MB = 2500


def run_dir(name):
    d = jobs.RUNS / name
    if not d.exists():
        sys.exit(f"no run {d}")
    return d


def do_score(d):
    from .score import Scorer, score_run
    jobs.update(state="running", run=d.name, activity="scoring: loading CLIP", progress=0, eta_min=0)
    with jobs.lease(f"{d.name} score", gpu_mb=SCORE_GPU_MB):
        scorer = Scorer()
        t0 = time.time()

        def progress(i, n):
            rate = (time.time() - t0) / i
            jobs.update(activity=f"scoring {i}/{n}", progress=i / n, eta_min=round((n - i) * rate / 60, 1))
        score_run(d, scorer, progress)


def do_report(d):
    from .report import build
    path, summary = build(d)
    for s in summary:
        print(f"{s['model']:16} pass {s['pass']:.0%}  CLIP {s['clip']:.1f}  aesthetic {s['aesthetic']:.2f}  "
              f"{(s['warm_s'] or 0):.1f} s/img  VRAM {(s['vram_gb'] or 0):.1f} GB")
    print(f"report: {path}")
    return summary


def do_judge(d, model, labelled):
    from .judge import judge_run, load_labels
    from .run import load_prompts
    only = set(load_labels(jobs.ROOT / "labels.yaml")) if labelled else None
    jobs.update(state="running", run=d.name, activity=f"judging with {model}", progress=0, eta_min=0)
    t0 = time.time()

    def progress(i, n):
        rate = (time.time() - t0) / i
        jobs.update(activity=f"judge {model} {i}/{n}", progress=i / n, eta_min=round((n - i) * rate / 60, 1))
    return judge_run(d, load_prompts(jobs.ROOT / "prompts.yaml"), model, only, progress)


def do_evaluate(d, model):
    from .judge import evaluate, load_labels
    f = d / f"judge_{model.replace(':', '_').replace('/', '_')}.jsonl"
    if not f.exists():
        sys.exit(f"no judge results {f.name}: run `imgbench judge {d.name} --model {model}` first")
    from .review import human_verdicts
    labels = load_labels(jobs.ROOT / "labels.yaml")
    labels.update({k: r["verdict"] == "pass" for k, r in human_verdicts(d).items()})  # this run's review wins
    e = evaluate(f, labels)
    (d / f"eval_{f.stem}.json").write_text(json.dumps(e, indent=1))
    print(f"{model}: agreement {e['agreement']:.0%} on {e['labelled']} labelled images, caught {e['caught']} bad images, "
          f"false rejects {e['false_rejects']}, {e['sec_per_image']:.1f} s/image")
    for m in e["misses"]:
        print(f"  missed: {' '.join(map(str, m))}")
    for fr in e["false_reject_detail"]:
        print(f"  false reject: {' '.join(map(str, fr['image']))}: {' | '.join(fr['failed'])}")
    return e


def main():
    ap = argparse.ArgumentParser(prog="imgbench", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models")
    r = sub.add_parser("run")
    r.add_argument("--models", default=",".join(MODELS))
    r.add_argument("--seeds", default="1,2")
    r.add_argument("--size", default="1344x768")
    r.add_argument("--prompts", help="only these prompt ids")
    r.add_argument("--prompt-file", default=str(jobs.ROOT / "prompts.yaml"))
    r.add_argument("--name", help="run name (default: date and time); reuse one to resume it")
    for c in ("score", "report"):
        sub.add_parser(c).add_argument("run")
    g = sub.add_parser("gate")
    g.add_argument("image")
    g.add_argument("--prompt", required=True)
    g.add_argument("--size", help="expected WxH")
    g.add_argument("--thresholds", help="gate.yaml to use")
    g.add_argument("--check", action="append", default=[], help="yes/no question for the VLM judge (repeatable)")
    g.add_argument("--judge-model", default="qwen2.5vl:7b")
    rv = sub.add_parser("review")
    rv.add_argument("run")
    rv.add_argument("--all", action="store_true", help="queue every image, not only the ones that need a person")
    rv.add_argument("--port", type=int, default=8765)
    rv.add_argument("--no-browser", action="store_true")
    for c in ("judge", "evaluate"):
        j = sub.add_parser(c)
        j.add_argument("run")
        j.add_argument("--model", default="qwen2.5vl:7b")
        if c == "judge":
            j.add_argument("--labelled", action="store_true", help="only the images in labels.yaml")
    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "models":
        for name, spec in MODELS.items():
            miss = missing_files(name)
            print(f"{name:16} {'ok' if not miss else 'MISSING ' + ', '.join(miss):40} {spec['label']} · {spec['license']}")
        return

    if a.cmd == "status":
        st = jobs.status()
        if a.json:
            print(json.dumps(st))
        else:
            print(f"{st['state']}  {st['activity']}  {st['progress']}%  eta {st['eta_minutes']} min\nlast: {st['last_result']}")
        return

    if a.cmd == "review":
        from .review import serve
        from .run import load_prompts
        serve(run_dir(a.run), load_prompts(jobs.ROOT / "prompts.yaml"), a.all, a.port, open_browser=not a.no_browser)
        return

    if a.cmd == "gate":
        from .gate import check, thresholds
        from .score import Scorer
        with jobs.lease("gate", gpu_mb=SCORE_GPU_MB):
            s, _ = Scorer().score(a.image, a.prompt)
        size = tuple(int(x) for x in a.size.split("x")) if a.size else None
        result = {**check(s, thresholds(a.thresholds), size), "scores": s}
        if a.check:
            from .judge import judge_image
            v = judge_image(a.judge_model, a.image, a.prompt, a.check)
            result["judge"] = v["checks"]
            result["reasons"] += [f"judge: no to '{c['question']}' ({c['observation'][:120]})"
                                  for c in v["checks"] if c["answer"] != "yes"]
            result["passed"] = not result["reasons"]
        print(json.dumps(result, indent=1))
        sys.exit(0 if result["passed"] else 1)

    try:
        if a.cmd == "run":
            from .run import generate, load_prompts
            models = [m.strip() for m in a.models.split(",") if m.strip()]
            if unknown := [m for m in models if m not in MODELS]:
                sys.exit(f"unknown models {unknown}; known: {', '.join(MODELS)}")
            w, h = (int(x) for x in a.size.split("x"))
            if w % 16 or h % 16:
                sys.exit("width and height must be multiples of 16")
            d = jobs.RUNS / (a.name or time.strftime("%Y-%m-%d_%H%M"))
            prompts = load_prompts(a.prompt_file, a.prompts.split(",") if a.prompts else None)
            generate(d, models, prompts, [int(x) for x in a.seeds.split(",")], w, h)
            do_score(d)
            summary = do_report(d)
        elif a.cmd in ("judge", "evaluate"):
            d = run_dir(a.run)
            if a.cmd == "judge":
                do_judge(d, a.model, a.labelled)
            e = do_evaluate(d, a.model)
            jobs.finish(True, f"judge {a.model}: agreement {e['agreement']:.0%}, caught {e['caught']}, "
                              f"false rejects {e['false_rejects']}")
            return
        elif a.cmd == "score":
            d = run_dir(a.run)
            do_score(d)
            summary = do_report(d)
        else:
            d = run_dir(a.run)
            summary = do_report(d)
        best = max(summary, key=lambda s: s["clip"])
        jobs.finish(True, f"{d.name}: {sum(s['n'] for s in summary)} images, best CLIP {best['model']} "
                          f"{best['clip']:.1f}")
    except BaseException as e:
        if not isinstance(e, SystemExit) or e.code not in (0, None):
            jobs.finish(False, f"{a.cmd} failed: {type(e).__name__}: {str(e)[:160]}")
            if not isinstance(e, (SystemExit, KeyboardInterrupt)):
                traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
