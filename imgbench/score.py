"""Automatic quality scores for generated images.

- clip: prompt adherence, 100 × cosine(image, prompt) with OpenAI CLIP ViT-L/14
  (the CLIPScore convention). Roughly: under 20 is off-prompt, 25–35 is normal.
- aesthetic: LAION improved aesthetic predictor (an MLP on the same CLIP image
  embedding), 1–10. Measures "looks like a nice photo", not correctness.
- sharpness: variance of the Laplacian on a 1024 px wide grayscale copy. Low = blurry.
- exposure: mean luma (0–255) and the share of crushed or blown pixels.
- diversity (per model and prompt): 1 − mean cosine similarity between the seeds'
  image embeddings. Near 0 means every seed gives almost the same picture.

What these can't see: wrong counts, misspelled text, extra fingers. That needs
a vision-model judge (the `checks` in prompts.yaml are for that).
"""
import json
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CACHE = Path.home() / ".cache/imgbench"
CLIP_ID = "openai/clip-vit-large-patch14"
AESTHETIC_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac+logos+ava1-l14-linearMSE.pth")


class AestheticMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(768, 1024), torch.nn.Dropout(0.2),
            torch.nn.Linear(1024, 128), torch.nn.Dropout(0.2),
            torch.nn.Linear(128, 64), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 16), torch.nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x)


def _features(out):
    # transformers 5 can return a ModelOutput where 4.x returned a tensor
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class Scorer:
    def __init__(self, device=None):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16 if self.device == "cuda"
                                               else torch.float32).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        weights = CACHE / "sac+logos+ava1-l14-linearMSE.pth"
        if not weights.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(AESTHETIC_URL, weights)
        self.aesthetic = AestheticMLP()
        self.aesthetic.load_state_dict(torch.load(weights, map_location="cpu"))
        self.aesthetic = self.aesthetic.to(self.device).eval()

    @torch.no_grad()
    def embed_image(self, img):
        px = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device, self.model.dtype)
        e = _features(self.model.get_image_features(pixel_values=px)).float()
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def embed_text(self, text):
        t = self.proc(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77)
        t = {k: v.to(self.device) for k, v in t.items()}
        e = _features(self.model.get_text_features(**t)).float()
        return e / e.norm(dim=-1, keepdim=True)

    def score(self, path, prompt):
        img = Image.open(path).convert("RGB")
        ie, te = self.embed_image(img), self.embed_text(prompt)
        with torch.no_grad():
            aes = self.aesthetic(ie).item()
        clip = max(0.0, 100 * (ie @ te.T).item())
        return {"clip": round(clip, 2), "aesthetic": round(aes, 2), **pixel_stats(img)}, ie.cpu().numpy()[0]


def pixel_stats(img):
    g = img.convert("L")
    if g.width > 1024:
        g = g.resize((1024, round(g.height * 1024 / g.width)), Image.LANCZOS)
    a = np.asarray(g, dtype=np.float32)
    lap = -4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
    clipped = float(((a <= 2) | (a >= 253)).mean())
    return {"sharpness": round(float(lap.var()), 1), "luma": round(float(a.mean()), 1),
            "clipped": round(clipped, 4), "width": img.width, "height": img.height}


def score_run(run_dir, scorer, progress=None):
    from .run import read_jsonl
    rows = read_jsonl(run_dir / "results.jsonl")
    out, embeds = [], {}
    for i, r in enumerate(rows):
        s, e = scorer.score(run_dir / r["file"], r["prompt"])
        out.append({"model": r["model"], "prompt_id": r["prompt_id"], "seed": r["seed"], "file": r["file"], **s})
        embeds.setdefault((r["model"], r["prompt_id"]), []).append(e)
        if progress:
            progress(i + 1, len(rows))
    diversity = []
    for (m, pid), es in embeds.items():
        if len(es) > 1:
            sims = [float(a @ b) for a, b in combinations(es, 2)]
            diversity.append({"model": m, "prompt_id": pid, "diversity": round(1 - sum(sims) / len(sims), 4)})
    (run_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    (run_dir / "diversity.json").write_text(json.dumps(diversity, indent=1))
    return out
