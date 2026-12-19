"""One static HTML page per run: runs/<run>/report/index.html (+ thumbnails)."""
import html
import json
import statistics as st
from collections import defaultdict

from PIL import Image

from .gate import check, thresholds
from .models import MODELS
from .run import load_prompts, read_jsonl
from .review import final_verdicts, human_verdicts, ROOT

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#e3e2dd;--card:#fff;--bad:#c4372b;--good:#2f7d4f;--best:#eef5ef}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mute:#9a9a93;--line:#2f2f2c;--card:#1e1e1c;
--bad:#ef6b5e;--good:#6cc08b;--best:#1f2b22}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:1280px;margin:0 auto;padding:32px 24px 80px}h1{font-size:28px;margin:0 0 4px}
h2{font-size:19px;margin:40px 0 12px}p.sub{color:var(--mute);margin:0 0 24px}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);font-variant-numeric:tabular-nums}
th,td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mute);font-size:13px}td.best{background:var(--best);font-weight:600}
.note{color:var(--mute);font-size:13px;margin:8px 0 0}
.prompt{margin:28px 0 8px}.prompt b{font-size:15px}.prompt span{color:var(--mute);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(var(--cols),1fr);gap:12px}
.col h3{font-size:13px;color:var(--mute);margin:0 0 6px;font-weight:600}
figure{margin:0 0 8px;background:var(--card);border:2px solid transparent;border-radius:4px;overflow:hidden}
figure.fail{border-color:var(--bad)}figure img{display:block;width:100%;height:auto}
figcaption{padding:4px 8px;font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}
figcaption .r{color:var(--bad);display:block}figcaption .j{color:var(--good);display:block}figcaption .a{color:#b07d1a;display:block;font-weight:600}
"""


def esc(s):
    return html.escape(str(s))


def build(run_dir):
    rows = {(r["model"], r["prompt_id"], r["seed"]): r for r in read_jsonl(run_dir / "results.jsonl")}
    scores = {(s["model"], s["prompt_id"], s["seed"]): s for s in read_jsonl(run_dir / "scores.jsonl")}
    if not scores:
        raise SystemExit(f"no scores in {run_dir}: run `imgbench score {run_dir.name}` first")
    diversity = json.loads((run_dir / "diversity.json").read_text()) if (run_dir / "diversity.json").exists() else []
    vram = defaultdict(int)
    for v in read_jsonl(run_dir / "vram.jsonl"):
        vram[v["model"]] = max(vram[v["model"]], v["peak_mb"])
    cfg = json.loads((run_dir / "config.json").read_text())
    t = thresholds()
    size = (cfg["width"], cfg["height"])
    gates = {k: check(s, t, size) for k, s in scores.items()}
    models = [m for m in cfg["models"] if any(k[0] == m for k in scores)]
    # VLM judge: prefer qwen3-vl if it has run, else any judge file
    jfiles = sorted(run_dir.glob("judge_*.jsonl"), key=lambda f: ("qwen3-vl" not in f.name, f.name))
    judge_name = jfiles[0].stem.removeprefix("judge_") if jfiles else None
    judged = {(r["model"], r["prompt_id"], r["seed"]): r for r in read_jsonl(jfiles[0])} if jfiles else {}
    evals = [json.loads(f.read_text()) for f in sorted(run_dir.glob("eval_judge_*.json"))]
    final = final_verdicts(run_dir, load_prompts(ROOT / "prompts.yaml"))
    human = human_verdicts(run_dir)

    out = run_dir / "report"
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    for k, s in scores.items():
        th = out / "thumbs" / f"{k[0]}_{k[1]}_s{k[2]:04d}.jpg"
        if not th.exists():
            im = Image.open(run_dir / s["file"]).convert("RGB")
            im.thumbnail((640, 640))
            im.save(th, quality=85)

    def per(model, key, src=scores):
        return [v[key] for k, v in src.items() if k[0] == model]

    summary = []
    for m in models:
        secs = [r["seconds"] for k, r in rows.items() if k[0] == m and not r["cold"]]
        cold = [r["seconds"] for k, r in rows.items() if k[0] == m and r["cold"]]
        g = [v["passed"] for k, v in gates.items() if k[0] == m]
        d = [x["diversity"] for x in diversity if x["model"] == m]
        summary.append({
            "model": m, "label": MODELS[m]["label"], "license": MODELS[m]["license"], "steps": MODELS[m]["steps"],
            "n": len(g), "warm_s": st.mean(secs) if secs else None, "cold_s": max(cold) if cold else None,
            "vram_gb": vram[m] / 1024 if vram[m] else None, "clip": st.mean(per(m, "clip")),
            "aesthetic": st.mean(per(m, "aesthetic")), "pass": sum(g) / len(g), "diversity": st.mean(d) if d else None,
            "judge_pass": (lambda j: sum(j) / len(j) if j else None)([v["passed"] for k, v in judged.items() if k[0] == m]),
            "final_pass": (lambda f: sum(f) / len(f) if f else None)([v[0] for k, v in final.items() if k[0] == m and v[0] is not None]),
            "awaiting": sum(1 for k, v in final.items() if k[0] == m and v[0] is None)})

    # best per column: lower is better for time and VRAM, higher for the rest
    lower = {"warm_s", "cold_s", "vram_gb"}
    best = {}
    for col in ("warm_s", "cold_s", "vram_gb", "clip", "aesthetic", "pass", "diversity", "judge_pass", "final_pass"):
        vals = [s[col] for s in summary if s[col] is not None]
        if vals:
            best[col] = (min if col in lower else max)(vals)

    def cell(s, col, fmt):
        v = s[col]
        if v is None:
            return "<td>–</td>"
        return f'<td class="{"best" if len(summary) > 1 and v == best.get(col) else ""}">{fmt.format(v)}</td>'

    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>imgbench · {esc(run_dir.name)}</title><style>{CSS}</style></head><body><main>",
         f"<h1>Image model benchmark</h1><p class='sub'>Run {esc(run_dir.name)} · {len(cfg['prompts'])} prompts × "
         f"{len(cfg['seeds'])} seeds · {size[0]}×{size[1]} · RTX 3070 Ti 8 GB · ComfyUI API</p>",
         "<h2>Summary</h2><table><tr><th>Model</th><th>License</th><th>Steps</th><th>Images</th>"
         "<th>Sec/image</th><th>First image (load)</th><th>Peak VRAM</th><th>CLIP score</th><th>Aesthetic</th>"
         "<th>Seed diversity</th><th>Gate pass</th><th>Judge pass</th><th>Final pass</th><th>Awaiting review</th></tr>"]
    for s in summary:
        h.append(f"<tr><td>{esc(s['label'])}</td><td>{esc(s['license'])}</td><td>{s['steps']}</td><td>{s['n']}</td>"
                 + cell(s, "warm_s", "{:.1f} s") + cell(s, "cold_s", "{:.0f} s") + cell(s, "vram_gb", "{:.1f} GB")
                 + cell(s, "clip", "{:.1f}") + cell(s, "aesthetic", "{:.2f}") + cell(s, "diversity", "{:.3f}")
                 + cell(s, "pass", "{:.0%}") + cell(s, "judge_pass", "{:.0%}")
                 + cell(s, "final_pass", "{:.0%}") + f"<td>{s['awaiting']}</td></tr>")
    h.append("</table><p class='note'>Sec/image excludes the first image per model, which includes loading. "
             "Peak VRAM is ComfyUI's process; ComfyUI offloads to RAM when the card is full. CLIP score = prompt "
             "adherence (100 × cosine, ViT-L/14). Aesthetic = LAION predictor, 1–10. Seed diversity = 1 − mean "
             "similarity between seeds of the same prompt. Judge pass = share of images where the VLM judge "
             f"({esc(judge_name or 'not run')}) answered yes to every check. Final pass = human verdict where there is one, else judge, else gate; "
             "images whose prompt has human checks wait for review (imgbench review). Best value per column highlighted.</p>")
    if evals:
        h.append("<h2>Judges measured against manual review</h2><table><tr><th>Judge</th><th>Labelled images</th>"
                 "<th>Agreement</th><th>Bad images caught</th><th>Good images rejected</th><th>Sec/image</th></tr>")
        for e in evals:
            h.append(f"<tr><td>{esc(e['judge_file'].removeprefix('judge_').removesuffix('.jsonl'))}</td><td>{e['labelled']}</td>"
                     f"<td>{e['agreement']:.0%}</td><td>{e['caught']}</td><td>{e['false_rejects']}</td>"
                     f"<td>{e['sec_per_image']:.1f}</td></tr>")
        h.append("</table><p class='note'>Labels: labels.yaml. A bad image = at least one check fails on manual review.</p>")

    cats = sorted({r["category"] for r in rows.values()})
    h.append("<h2>Prompt adherence by category (mean CLIP score)</h2><table><tr><th>Category</th>"
             + "".join(f"<th>{esc(MODELS[m]['label'].split(' (')[0])}</th>" for m in models) + "</tr>")
    for c in cats:
        vals = {m: [scores[k]["clip"] for k, r in rows.items() if k[0] == m and r["category"] == c and k in scores]
                for m in models}
        means = {m: st.mean(v) for m, v in vals.items() if v}
        top = max(means.values()) if means else None
        h.append(f"<tr><td>{esc(c)}</td>" + "".join(
            f"<td class='{'best' if len(models) > 1 and means.get(m) == top else ''}'>{means[m]:.1f}</td>"
            if m in means else "<td>–</td>" for m in models) + "</tr>")
    h.append("</table>")

    fails = defaultdict(int)
    for k, g in gates.items():
        for r in g["reasons"]:
            fails[(k[0], r.split(" (")[0])] += 1
    if fails:
        h.append("<h2>Gate rejections</h2><table><tr><th>Model</th><th>Reason</th><th>Images</th></tr>")
        for (m, r), n in sorted(fails.items()):
            h.append(f"<tr><td>{esc(MODELS[m]['label'])}</td><td>{esc(r)}</td><td>{n}</td></tr>")
        h.append("</table>")
    h.append("<p class='note'>Thresholds: " + ", ".join(f"{k} {v}" for k, v in t.items()) + " (gate.yaml).</p>")

    h.append("<h2>All images</h2><p class='note'>Red border = rejected by the threshold gate; red text under an image = a judge check failed. Under each image: CLIP · aesthetic · "
             "seconds.</p>")
    seen = []
    for r in rows.values():
        if r["prompt_id"] not in seen:
            seen.append(r["prompt_id"])
    for pid in seen:
        r0 = next(r for r in rows.values() if r["prompt_id"] == pid)
        h.append(f"<div class='prompt'><b>{esc(pid)}</b> <span>{esc(r0['category'])} · {esc(r0['prompt'])}</span></div>"
                 f"<div class='grid' style='--cols:{len(models)}'>")
        for m in models:
            h.append(f"<div class='col'><h3>{esc(MODELS[m]['label'])}</h3>")
            for k in sorted(k for k in scores if k[0] == m and k[1] == pid):
                s, g, r = scores[k], gates[k], rows[k]
                reasons = "".join(f"<span class='r'>{esc(x)}</span>" for x in g["reasons"])
                if k in judged:
                    no = [c["question"] for c in judged[k]["checks"] if c["answer"] != "yes"]
                    reasons += (f"<span class='r'>judge: no to {esc('; '.join(no))}</span>" if no
                                else "<span class='j'>judge: all checks yes</span>")
                fv, src = final.get(k, (None, ""))
                if k in human:
                    hv = human[k]
                    reasons += (f"<span class='{'j' if fv else 'r'}'><b>you: {esc(hv['verdict'])}</b>"
                                f"{' — ' + esc(hv['reason']) if hv.get('reason') else ''}</span>")
                elif fv is None:
                    reasons += "<span class='a'>awaiting human review</span>"
                h.append(f"<figure class='{'' if g['passed'] else 'fail'}'><a href='../{esc(s['file'])}'>"
                         f"<img loading='lazy' src='thumbs/{k[0]}_{k[1]}_s{k[2]:04d}.jpg' alt='{esc(pid)} seed {k[2]}'></a>"
                         f"<figcaption>seed {k[2]} · {s['clip']:.1f} · {s['aesthetic']:.2f} · {r['seconds']:.1f} s"
                         f"{reasons}</figcaption></figure>")
            h.append("</div>")
        h.append("</div>")
    h.append("</main></body></html>")
    (out / "index.html").write_text("\n".join(h))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return out / "index.html", summary
