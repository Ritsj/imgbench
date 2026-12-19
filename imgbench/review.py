"""Human review: the last word on the images the automatic steps can't settle.

An image goes to the review queue when:
- its prompt has `human_checks` (realism, taste: things a model shouldn't decide),
- the VLM judge failed it (confirm or overrule), or
- the threshold gate and the judge disagree.
`--all` queues every image.

`imgbench review RUN` serves a page on localhost with Pass/Fail buttons and a
reason field; verdicts go to runs/<run>/review.jsonl (the latest per image
wins). The final verdict is human > judge > gate, and `evaluate` uses the
human verdicts as labels.
"""
import html
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .gate import check, thresholds
from .run import append_jsonl, load_prompts, read_jsonl

ROOT = Path(__file__).resolve().parent.parent


def key_of(r):
    return (r["model"], r["prompt_id"], int(r["seed"]))


def judge_file(run_dir):
    files = sorted(run_dir.glob("judge_*.jsonl"), key=lambda f: ("qwen3-vl" not in f.name, f.name))
    return files[0] if files else None


def human_verdicts(run_dir):
    """Latest human verdict per image: key -> row."""
    out = {}
    for r in read_jsonl(run_dir / "review.jsonl"):
        out[key_of(r)] = r
    return out


def final_verdicts(run_dir, prompts):
    """key -> (passed, source) with source human, judge or gate. None passed = awaiting review."""
    rows = {key_of(r): r for r in read_jsonl(run_dir / "results.jsonl")}
    scores = {key_of(s): s for s in read_jsonl(run_dir / "scores.jsonl")}
    jf = judge_file(run_dir)
    judged = {key_of(r): r for r in read_jsonl(jf)} if jf else {}
    human = human_verdicts(run_dir)
    needs_human = {p["id"] for p in prompts if p.get("human_checks")}
    cfg = json.loads((run_dir / "config.json").read_text())
    t = thresholds()
    out = {}
    for k in rows:
        if k in human:
            out[k] = (human[k]["verdict"] == "pass", "human")
        elif k[1] in needs_human:
            out[k] = (None, "awaiting review")
        elif k in judged:
            out[k] = (judged[k]["passed"], "judge")
        elif k in scores:
            out[k] = (check(scores[k], t, (cfg["width"], cfg["height"]))["passed"], "gate")
    return out


def queue(run_dir, prompts, everything=False):
    rows = [r for r in read_jsonl(run_dir / "results.jsonl")]
    scores = {key_of(s): s for s in read_jsonl(run_dir / "scores.jsonl")}
    jf = judge_file(run_dir)
    judged = {key_of(r): r for r in read_jsonl(jf)} if jf else {}
    pmap = {p["id"]: p for p in prompts}
    cfg = json.loads((run_dir / "config.json").read_text())
    t = thresholds()
    items = []
    for r in rows:
        k = key_of(r)
        p = pmap.get(r["prompt_id"], {})
        gate = check(scores[k], t, (cfg["width"], cfg["height"])) if k in scores else None
        j = judged.get(k)
        why = []
        if p.get("human_checks"):
            why.append("human check")
        if j and not j["passed"]:
            why.append("judge failed")
        if gate and j and gate["passed"] != j["passed"]:
            why.append("gate and judge disagree")
        if why or everything:
            items.append({"key": k, "row": r, "prompt": p, "gate": gate, "judge": j, "why": why or ["all"]})
    return items


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#e3e2dd;--card:#fff;--bad:#c4372b;--good:#2f7d4f;--acc:#2b5fa8}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mute:#9a9a93;--line:#2f2f2c;--card:#1e1e1c;
--bad:#ef6b5e;--good:#6cc08b;--acc:#7aa7e8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 24px;z-index:2;
display:flex;gap:24px;align-items:center}header b{font-size:17px}header span{color:var(--mute)}
main{max-width:1100px;margin:0 auto;padding:16px 24px 120px}
.card{scroll-margin-top:64px;background:var(--card);border:1px solid var(--line);border-left:4px solid var(--line);margin:20px 0;padding:16px}
.card.pass{border-left-color:var(--good)}.card.fail{border-left-color:var(--bad)}.card.cur{outline:2px solid var(--acc)}
.card img{width:100%;height:auto;display:block;margin:8px 0}
.meta{color:var(--mute);font-size:13px}.why{font-size:12px;color:var(--acc);font-weight:600;text-transform:uppercase}
ul{margin:6px 0;padding-left:18px}li.no{color:var(--bad)}li.h{color:var(--acc)}
.act{display:flex;gap:8px;align-items:center;margin-top:10px}
button{font:inherit;padding:8px 18px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer;border-radius:4px}
button.p{border-color:var(--good);color:var(--good)}button.f{border-color:var(--bad);color:var(--bad)}
input{flex:1;font:inherit;padding:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:4px}
.state{font-weight:600;min-width:120px}
"""

JS = """
const cards=[...document.querySelectorAll('.card')];let cur=0;
function focus(i){cur=Math.max(0,Math.min(cards.length-1,i));cards.forEach(c=>c.classList.remove('cur'));
 cards[cur].classList.add('cur');cards[cur].scrollIntoView({block:'start',behavior:'smooth'});}
async function verdict(card,v){const reason=card.querySelector('input').value;
 const r=await fetch('verdict',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({key:card.dataset.key,verdict:v,reason})});
 if(!r.ok){alert('save failed: '+await r.text());return;}
 card.classList.remove('pass','fail');card.classList.add(v);
 card.querySelector('.state').textContent=v==='pass'?'✓ passed by you':'✗ failed by you';
 document.getElementById('done').textContent=document.querySelectorAll('.card.pass,.card.fail').length;
 const next=cards.findIndex((c,i)=>i>cards.indexOf(card)&&!c.classList.contains('pass')&&!c.classList.contains('fail'));
 if(next>=0)focus(next);}
cards.forEach((c,i)=>{c.querySelector('.p').onclick=()=>verdict(c,'pass');c.querySelector('.f').onclick=()=>verdict(c,'fail');
 c.onclick=e=>{if(e.target.tagName!=='INPUT'&&e.target.tagName!=='BUTTON')focus(i)}});
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'){if(e.key==='Escape')e.target.blur();return;}
 if(e.key==='p')verdict(cards[cur],'pass');else if(e.key==='f')verdict(cards[cur],'fail');
 else if(e.key==='j'||e.key==='ArrowDown'){e.preventDefault();focus(cur+1)}
 else if(e.key==='k'||e.key==='ArrowUp'){e.preventDefault();focus(cur-1)}
 else if(e.key==='r'){e.preventDefault();cards[cur].querySelector('input').focus()}});
const first=cards.findIndex(c=>!c.classList.contains('pass')&&!c.classList.contains('fail'));focus(first>=0?first:0);
"""


def esc(s):
    return html.escape(str(s))


def page(run_dir, items, human):
    done = sum(1 for it in items if it["key"] in human)
    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Review · {esc(run_dir.name)}</title>"
         f"<style>{CSS}</style></head><body><header><b>Human review · {esc(run_dir.name)}</b>"
         f"<span><span id='done'>{done}</span> / {len(items)} reviewed</span>"
         "<span>Keys: <b>p</b> pass · <b>f</b> fail · <b>r</b> reason · <b>j/k</b> next/previous</span></header><main>"]
    for it in items:
        k, r, p = it["key"], it["row"], it["prompt"]
        hv = human.get(k)
        cls = hv["verdict"] if hv else ""
        state = ("✓ passed by you" if hv["verdict"] == "pass" else "✗ failed by you") if hv else "not reviewed"
        lis = []
        for q in p.get("human_checks", []):
            lis.append(f"<li class='h'>You decide: {esc(q)}</li>")
        if it["judge"]:
            for c in it["judge"]["checks"]:
                lis.append(f"<li class='{'' if c['answer'] == 'yes' else 'no'}'>Judge: {esc(c['question'])} → "
                           f"<b>{esc(c['answer'])}</b> <span class='meta'>{esc(c['observation'][:220])}</span></li>")
        if it["gate"]:
            g = it["gate"]
            lis.append(f"<li class='{'' if g['passed'] else 'no'}'>Gate: {'pass' if g['passed'] else '; '.join(map(esc, g['reasons']))}</li>")
        data_key = esc("|".join(map(str, k)))
        h.append(f"<div class='card {cls}' data-key='{data_key}'><div class='why'>{esc(' · '.join(it['why']))}</div>"
                 f"<b>{esc(k[0])}</b> · {esc(k[1])} · seed {k[2]}<div class='meta'>{esc(r['prompt'])}</div>"
                 f"<img loading='lazy' src='img/{data_key}' alt=''><ul>{''.join(lis)}</ul>"
                 f"<div class='act'><button class='p'>Pass (p)</button><button class='f'>Fail (f)</button>"
                 f"<input placeholder='Reason (optional, r)' value='{esc(hv.get('reason', '') if hv else '')}'>"
                 f"<span class='state'>{state}</span></div></div>")
    h.append(f"</main><script>{JS}</script></body></html>")
    return "\n".join(h)


def serve(run_dir, prompts, everything=False, port=8765, reviewer="me", open_browser=True):
    items = queue(run_dir, prompts, everything)
    files = {"|".join(map(str, it["key"])): run_dir / it["row"]["file"] for it in items}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            from urllib.parse import unquote
            if self.path in ("/", "/index.html"):
                return self._send(200, page(run_dir, items, human_verdicts(run_dir)).encode())
            if self.path.startswith("/img/"):
                f = files.get(unquote(self.path[5:]))  # only images in the queue, never a free path
                if f and f.exists():
                    return self._send(200, f.read_bytes(), "image/png")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/verdict":
                return self._send(404, b"not found", "text/plain")
            try:
                d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if d["key"] not in files or d["verdict"] not in ("pass", "fail"):
                    raise ValueError("unknown image or verdict")
                m, pid, seed = d["key"].split("|")
                with lock:
                    append_jsonl(run_dir / "review.jsonl", {
                        "model": m, "prompt_id": pid, "seed": int(seed), "verdict": d["verdict"],
                        "reason": str(d.get("reason", ""))[:500], "reviewer": reviewer,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
                self._send(200, b"ok", "text/plain")
            except (ValueError, KeyError) as e:
                self._send(400, str(e).encode(), "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"{len(items)} images to review: {url}  (Ctrl+C when done)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    human = human_verdicts(run_dir)
    print(f"reviewed {sum(1 for it in items if it['key'] in human)}/{len(items)}; verdicts in {run_dir / 'review.jsonl'}")
