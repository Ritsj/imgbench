"""The quality gate: pass/fail per image, with the reasons.

Thresholds live in gate.yaml. They start as rough guesses; calibrate them
against your own picks from a benchmark run (the report shows where the
images you'd reject fall).
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = {"min_clip": 24.0, "min_aesthetic": 4.5, "min_sharpness": 40.0, "max_clipped": 0.15,
            "min_luma": 12.0, "max_luma": 240.0}


def thresholds(path=None):
    p = Path(path) if path else ROOT / "gate.yaml"
    return {**DEFAULTS, **(yaml.safe_load(p.read_text()) or {})} if p.exists() else dict(DEFAULTS)


def check(s, t, expected_size=None):
    reasons = []
    if s["clip"] < t["min_clip"]:
        reasons.append(f"off-prompt (CLIP {s['clip']} < {t['min_clip']})")
    if s["aesthetic"] < t["min_aesthetic"]:
        reasons.append(f"low aesthetic ({s['aesthetic']} < {t['min_aesthetic']})")
    if s["sharpness"] < t["min_sharpness"]:
        reasons.append(f"blurry (sharpness {s['sharpness']} < {t['min_sharpness']})")
    if s["clipped"] > t["max_clipped"]:
        reasons.append(f"crushed/blown pixels ({s['clipped']:.0%} > {t['max_clipped']:.0%})")
    if not t["min_luma"] <= s["luma"] <= t["max_luma"]:
        reasons.append(f"exposure out of range (mean luma {s['luma']})")
    if expected_size and (s["width"], s["height"]) != tuple(expected_size):
        reasons.append(f"wrong size {s['width']}×{s['height']}, expected {expected_size[0]}×{expected_size[1]}")
    return {"passed": not reasons, "reasons": reasons}
