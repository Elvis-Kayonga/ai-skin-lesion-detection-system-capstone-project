"""Check the skin gate on the images in this repository and write docs/results/skin_gate_check.csv.

Skin photos:     sample_images/*.jpg, sample_images/dark_skin/*.jpg and the 35 HAM10000 tiles cut out of
                 docs/figures/fig_samples.png (5 per class).
Non-skin photos: sample_images/not_skin/*.jpg (scikit-image test pictures: a cat, coffee, a rocket, coins,
                 text...), the architecture diagrams and the result charts (screenshot-like images), and a few
                 generated pictures (sky, grass, white paper).

Run from backend/:  python scripts/check_skin_gate.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from app.ml.skin_gate import ObjectRecogniser, SkinGate  # noqa: E402

WEIGHTS = BACKEND / "model" / "gate" / "mobilenet_v3_large_imagenet.pth"


def ham_tiles():
    sheet = Image.open(REPO / "docs" / "figures" / "fig_samples.png").convert("RGB")
    k = sheet.width / 1529                                   # tile grid measured on a 1529 px wide copy
    for r, y in enumerate([57, 337, 617, 898, 1178, 1459, 1740]):
        for c, x in enumerate([18, 326, 635, 943, 1252]):
            box = tuple(round(v * k) for v in (x + 4, y + 4, x + 281, y + 208))
            yield f"fig_samples_r{r}c{c}", sheet.crop(box)


def generated():
    rng = np.random.default_rng(0)
    sky = np.zeros((300, 400, 3), np.uint8)
    sky[..., 2] = 230
    sky[..., 1] = np.linspace(120, 200, 300)[:, None]
    grass = np.clip(rng.normal([60, 140, 50], 25, (300, 400, 3)), 0, 255).astype(np.uint8)
    paper = np.clip(rng.normal(245, 6, (300, 400, 3)), 0, 255).astype(np.uint8)
    for name, a in [("generated_sky", sky), ("generated_grass", grass), ("generated_paper", paper)]:
        yield name, Image.fromarray(a)


def main():
    gate = SkinGate(ObjectRecogniser(WEIGHTS))
    sets = [("skin", [(p.name, Image.open(p)) for p in sorted((REPO / "sample_images").glob("*.jpg"))]),
            ("skin", [(p.name, Image.open(p)) for p in sorted((REPO / "sample_images" / "dark_skin").glob("*.jpg"))]),
            ("skin", list(ham_tiles())),
            ("not_skin", [(p.name, Image.open(p)) for p in sorted((REPO / "sample_images" / "not_skin").glob("*.jpg"))]),
            ("not_skin", [(p.name, Image.open(p)) for p in sorted((REPO / "docs" / "architecture").glob("*.png"))]),
            ("not_skin", [(p.name, Image.open(p)) for p in sorted((REPO / "docs" / "figures").glob("*.png"))
                          if p.stem not in {"fig_samples", "fig_gradcam_examples"}]),
            ("not_skin", list(generated()))]
    rows, tally = [], {}
    for truth, items in sets:
        for name, img in items:
            v = gate.assess(img.convert("RGB"))
            ok = v.is_skin == (truth == "skin")
            tally.setdefault(truth, [0, 0])[0 if ok else 1] += 1
            rows.append({"image": name, "truth": truth, "gate_says_skin": v.is_skin, "correct": ok,
                         "skin_colour_ratio": round(v.skin_colour_ratio, 3),
                         "object_score": round(v.object_score, 3), "reason": v.reason})
    out = REPO / "docs" / "results" / "skin_gate_check.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for truth, (good, bad) in tally.items():
        print(f"{truth:9s}: {good} of {good + bad} handled correctly")
    for r in rows:
        if not r["correct"]:
            print("  wrong:", r["truth"], r["image"], r["reason"])
    print("written", out.relative_to(REPO))


if __name__ == "__main__":
    main()
