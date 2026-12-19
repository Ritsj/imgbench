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
