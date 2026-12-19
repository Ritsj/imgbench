# Results: run 2026-12-19

16 prompts × 2 seeds × 3 models = 96 images at 1344×768 on an RTX 3070 Ti
(8 GB). The full HTML report (`runs/<run>/report/index.html`) isn't in the repo; the grids below show the hard prompts.

## Speed, memory and automatic scores

| Model | Sec/image (warm) | First image incl. load | Peak VRAM | CLIP score | Aesthetic | Seed diversity | Gate pass |
|---|---|---|---|---|---|---|---|
| Z-Image Turbo 6B, Q6_K, 9 steps | 20.0 s | 26 s | 6.2 GB | 29.6 | 5.72 | 0.043 | 94 % |
| FLUX.2 klein 4B, FP8, 4 steps | **5.1 s** | **11 s** | 6.6 GB | **30.4** | **5.84** | 0.047 | 94 % |
| RealVisXL V5 (SDXL), 30 steps | 13.6 s | 19 s | 6.6 GB | 29.6 | 5.81 | **0.098** | 94 % |

By the automatic scores, the three models are nearly level and FLUX.2 klein
wins on everything except variety between seeds. It's also 4× faster than Z-Image.

## Manual review of the hard prompts

I checked the 36 images from the six prompts that test things CLIP is known
to miss, against the yes/no `checks` in `prompts.yaml`:

| Prompt | What's checked | Z-Image | klein | RealVisXL |
|---|---|---|---|---|
| text-sign | Sign reads OPEN DAILY | 2/2 | 2/2 | 1/2 (garbled extra text; "Open Daily Daily") |
| text-poster | Poster reads NORDLYS | 2/2 | 2/2 | 0/2 ("MULIDY", "NRORJLLYS") |
| count-three | 3 red apples, 2 green pears | 1/2 | 0/2 | 0/2 |
| spatial | Blue mug left of yellow notebook, pencil on it | 2/2 | 2/2 | 0/2 (yellow mug, extra objects) |
| portrait-hands | Both hands holding knitting needles | 2/2 | 2/2 | 0/2 (wire, thread, no needles) |
| rpg-character | Dwarf, braided red beard, hammer, full body | 2/2 | 2/2* | 0/2 (a human, cropped) |
| **Total** | | **11/12** | **10/12** | **1/12** |

\* klein added fake watermark/logo text in the corners of both dwarf images.

![Text prompts: OPEN DAILY and NORDLYS](docs/text.jpg)

![Counting and spatial prompts](docs/composition.jpg)

![Hands and RPG character prompts](docs/characters.jpg)

## What the numbers missed

1. **CLIP score doesn't track correctness.** RealVisXL got 1 of 12 right, yet
   it tied Z-Image on mean CLIP score (29.6) and was only 0.7 behind on the
   text category, where it spelled NORDLYS wrong in both images. CLIP embeds
   "a poster with big letters over an aurora" and doesn't read the letters.
2. **The gate rejected the wrong images.** It rejected 6 images, and 5 of them
   are fine: all crowd scenes scored under the CLIP threshold (busy scenes
   spread the embedding), and a high-contrast poster tripped the clipped-pixel
   check. Every real failure in the table above passed.
3. **The aesthetic score rewards polish, not accuracy.** RealVisXL ranked
   second on it.

## Decisions

- **Model:** Z-Image Turbo stays the main model for correctness. FLUX.2 klein
  is the fast option (4× faster, nearly as accurate, best text rendering per
  second), but watch for invented watermarks. RealVisXL is dropped for
  prompt-following work.
- **Gate:** a single global CLIP threshold isn't useful. Next steps:
  1. A vision-language model judge that answers each prompt's `checks`; this is
     the only score here that could have caught the 14 failures above.
  2. Measure the judge against this manual review (36 labelled images now
     exist) before trusting it.
  3. Keep CLIP, sharpness and exposure only as cheap pre-filters, with
     per-category thresholds (crowd and graphic-design prompts need lower ones).

## Update: a vision-model judge

`imgbench judge` asks a local VLM (Ollama) each yes/no check in
`prompts.yaml`, one call per check, with structured output: the model
describes what it sees before it answers. `imgbench evaluate` compares the
verdicts with the manual review in `labels.yaml` (42 images, 14 of them bad).

| Gate | Bad images caught | Good images rejected | Agreement | Sec/image |
|---|---|---|---|---|
| CLIP + pixel thresholds | 0/14 | 6/28 | 52 % | < 1 |
| qwen2.5vl:7b judge | 9/14 | 1/28 | 86 % | 3.5 |
| **qwen3-vl:8b judge** | **13/14** | **0/28** | **98 %** | 7.7–12.5 |

**One check was changed after seeing results.** "Do the faces look natural?"
(crowd prompt) was rejected for every crowd image by both judges. The judge is
told the images are AI-generated, and with faces a few pixels tall, "natural"
has no objective answer. It was replaced with "Are there people walking between
market stalls?". Before the change qwen3-vl had 6 false rejects, all from that
check. Lesson: a check has to be answerable from the pixels.

**Spot check outside the labelled set.** On the 54 unlabelled images qwen3-vl
flagged 7. By eye, 6 are real errors (two lamps instead of one; no cyclist;
flat-backed guitars where the prompt asked for a lute) and 1 is debatable
(a lute-like instrument). One error went unflagged (a second night-city image
without a cyclist).

**Caveats:** 42 labelled images is a small sample, and the labels come from a
single reviewer. The judge is the slowest step (about 8 s/image vs 5 s to
generate with klein), so in a pipeline it runs on the candidates you're about
to use, not on everything.

**Next:** add a check for invented watermarks/logos to every prompt (klein put
fake logos in the corners of 4 fantasy images), and grow the labelled set.

## Update: a human review step

Some things a judge shouldn't decide alone, like whether a knitting portrait
looks like a real photograph or whether distant crowd faces hold up. These
prompts now have `human_checks` in `prompts.yaml`. `imgbench review RUN` opens
a local page with every image that needs a person: images with human checks,
images the judge failed, and images where gate and judge disagree (32 of 96
in this run). Verdicts are saved to `runs/<run>/review.jsonl` and win over
judge and gate.

Final pass rate after review (run `2026-12-19_validate`, 32 images per model):

| Model | Gate | Judge (qwen3-vl) | Final, after human review |
|---|---|---|---|
| Z-Image Turbo | 94 % | 94 % | **91 %** |
| FLUX.2 klein 4B | 94 % | 88 % | **81 %** |
| RealVisXL V5 | 94 % | 56 % | **47 %** |

**The judge measured against the human review** (49 images, labels.yaml plus
the review, the review wins where both exist): 20/26 bad images caught, 0/23
good images rejected, 88 % agreement. Five of the six misses are exactly the
human-check cases: crowd faces (klein and RealVisXL, both seeds) and one
RealVisXL knitting portrait where she isn't knitting. The judge isn't asked
those questions, so this is the gap the review step covers. The sixth miss is
a Z-Image poster the reviewer called borderline.

**What the human review changed:** klein loses both crowd images to bad
distant faces; Z-Image's crowd images pass. That moves the ranking for scenes
with people: Z-Image first, klein second.
