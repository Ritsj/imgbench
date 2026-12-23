# imgbench

Benchmark local image models through ComfyUI's HTTP API, score every image
automatically, and reject bad ones with a quality gate.

I built it to choose the image model for a video pipeline that runs on one 8 GB
GPU, and to stop bad generations from reaching the edit without me looking at
every image.

![Hands and RPG character prompts on three models](docs/characters.jpg)

## At a glance

- **Three models, same prompts and seeds:** Z-Image Turbo, FLUX.2 klein 4B and
  RealVisXL V5, on 16 prompts aimed at known weak spots, with time per image
  and peak VRAM measured.
- **Three layers of checks:** an automatic gate (CLIP and aesthetic scores), a
  local vision model as judge (qwen3-vl), and a review page where a person
  settles what the machines can't. Every verdict is saved with the run.
- **The judge is measured, not trusted:** against 49 human-reviewed images it
  agreed 88 % of the time, caught 20 of 26 bad images and rejected none of 23
  good ones.
- **What scores miss:** RealVisXL tied Z-Image on CLIP score but got 1 of 12
  prompts right. CLIP doesn't read text or count objects.
- **A decision:** final pass rate after review was 91 % for Z-Image, 81 % for
  klein and 47 % for RealVisXL. Z-Image became the main image model for
  [previz](https://github.com/Ritsj/previz).

## What it answers

It answers three questions:

1. **Which model fits?** Same prompts, same seeds, same size on each model;
   time per image, model load time and peak VRAM measured per model.
2. **Which model follows prompts best, and where does each one break?** 16
   prompts, each aimed at a known weak spot (counting, spatial layout, text in
   the image, hands, crowds, styles, hard light), scored per category.
3. **Is this image good enough to use?** A gate that returns pass/fail plus
   the reasons, usable from any pipeline: cheap thresholds, then a local
   vision-language model that answers yes/no checks about the image, itself
   measured against manual review.

## How it works

```
prompts.yaml ──► run: ComfyUI API (one graph per model) ──► images + timing + VRAM
                                                              │
                                 score: CLIP ViT-L/14 ◄───────┘
                                   prompt adherence, aesthetic, sharpness,
                                   exposure, seed diversity
                                                              │
                     gate.yaml ──► gate: pass / fail + reasons
                                                              │
                 prompts.yaml checks ──► judge: local VLM (Ollama) yes/no per check
                                                              │
     human_checks + judge fails ──► review: a person passes/fails on a local page
                                                              │
                                          final verdict = human > judge > gate
                                                              │
       review.jsonl + labels.yaml ──► evaluate: judge vs human verdicts
                                                              │
                                 report: one HTML page, tables + image grid
```

- **Generation** goes through ComfyUI's HTTP API with graphs written in code
  (`imgbench/models.py`), so every setting is versioned. Each model gets the
  same positive prompt, seed and resolution, plus its own recommended steps,
  CFG, sampler and negative prompt, because that is how each would actually be used.
- **Timing:** models are unloaded between runs, so the first image per model
  measures its cold load; the per-image average uses only warm images.
- **VRAM:** `nvidia-smi` is polled every 250 ms for ComfyUI's process during
  each model's session.
- **Scores** (`imgbench/score.py`):

  | Score | What it measures | Blind spot |
  |---|---|---|
  | CLIP score | 100 × cosine(image, prompt), OpenAI CLIP ViT-L/14 | Can't count, can't read text |
  | Aesthetic | LAION improved aesthetic predictor (MLP on the CLIP embedding), 1–10 | Rewards "pretty", not "correct" |
  | Sharpness | Laplacian variance at 1024 px width | Low for intentionally soft images |
  | Exposure | Mean luma and share of crushed/blown pixels | Dark styles need a low floor |
  | Seed diversity | 1 − mean similarity between seeds of one prompt | Needs ≥ 2 seeds |

- **Gate** (`gate.yaml`): thresholds on those scores plus expected size. The
  starting values are guesses; calibrate them on a run by comparing the
  gate's verdicts with your own picks.
- **Human review** (`imgbench review`): some questions shouldn't be left to a
  model, like "does this look like a real photograph?". Prompts can carry
  `human_checks`; those images, everything the judge failed, and cases where
  gate and judge disagree go to a local review page (keyboard: p/f/r/j/k).
  Verdicts are stored with a reason, override the automatic ones, and become
  labels for measuring the judge.
- **Resumable and polite with the GPU:** finished images are skipped on
  restart. On my desktop the work runs under a lease from a local GPU job
  handler, so it pauses when the GPU is needed elsewhere; elsewhere that is a no-op.

## Use

```bash
uv sync
imgbench models                      # which model files are installed
imgbench run                         # all models × prompts × seeds 1,2 at 1344×768
imgbench run --models flux2-klein-4b --prompts text-sign,text-poster --seeds 1,2,3,4
imgbench gate image.png --prompt "a lighthouse at dusk" --size 1920x1080   # exit 1 on fail
imgbench gate image.png --prompt "..." --check "Is there exactly one lighthouse?"  # + VLM judge
imgbench judge RUN --model qwen3-vl:8b   # VLM answers every prompt's checks
imgbench review RUN                  # human review page for what the models can't settle
imgbench evaluate RUN --model qwen3-vl:8b   # judge vs human verdicts (review + labels.yaml)
imgbench status --json               # job state (used by my dashboard)
```

The report lands in `runs/<run>/report/index.html`.

Requires a running ComfyUI (as a systemd user service called `comfyui`,
started on demand) with the
[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) node for Z-Image, and
the model files listed by `imgbench models`.

## Models tested

| Model | Files | License |
|---|---|---|
| Z-Image Turbo 6B | GGUF Q6_K + Qwen3-4B FP8 text encoder | Apache-2.0 |
| FLUX.2 klein 4B (distilled) | FP8 + the same Qwen3-4B encoder | Apache-2.0 |
| RealVisXL V5 (SDXL) | FP16 checkpoint | OpenRAIL++-M |

All three allow commercial use of the output, which was a requirement.

## Results

See [RESULTS.md](RESULTS.md).

## Next

- A watermark/logo check on every prompt, and a bigger labelled set.
- **Preference model** (PickScore or ImageReward) as a second opinion next to the aesthetic score.
- **Video:** the same harness for image-to-video models, scoring temporal consistency.
