"""Skin gate: decides whether an uploaded photo shows skin at all, before the lesion model sees it.

Why this exists: the lesion classifier always answers with one of its 7 classes, even for a photo of a cat,
a cup of coffee or a screenshot. The defence panel asked for photos that are not skin to be blocked. This
module does that with two independent signals, so that one weak signal cannot let a wrong photo through:

1. Colour signal (cheap, no model). The share of pixels whose colour falls inside a wide skin range in the
   YCrCb colour space. The range covers light to very dark skin (Fitzpatrick I to VI); near-black pixels
   are ignored so the dark corners of dermoscopy photos do not count against the image. Screenshots,
   documents, sky, grass and most objects score close to zero.

2. Object signal (a small pretrained model). A MobileNetV3-Large trained on ImageNet looks at the photo.
   ImageNet has 1,000 everyday object classes but no "skin" class. Skin photos therefore get a low, spread
   out score, often landing on look-alike classes such as "tick" or "Band Aid". A photo of a real object
   (a cat, a car, a cup) gets a confident score for that object. If the model is confident that the photo
   shows something that is not on a short list of skin look-alike classes, the photo is rejected.

Both thresholds were set on the sample images in this repository (32 skin photos, including 29 dark-skin
photos, against 40 non-skin photos); see docs/results/skin_gate_check.csv. The gate is a safety net, not a
proof: a close-up of a skin-coloured object can still pass, and an unusual skin photo can be stopped.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("ml")

# ImageNet classes that skin and lesion photos commonly fall into. Being confident about one of these
# is not evidence that the photo is something other than skin, so they never trigger the object veto.
SKIN_LOOKALIKE_CLASSES = frozenset({
    "tick", "isopod", "flatworm", "pomegranate", "Band Aid", "hog", "hippopotamus", "nipple", "chiton",
    "lipstick", "dough", "fig", "hip", "wig", "wool", "sunscreen", "face powder", "mask", "bolete",
    "conch", "acorn", "butternut squash", "chimpanzee", "macaque", "proboscis monkey", "scorpion",
    "ant", "cockroach", "snail", "hermit crab", "thunder snake", "electric ray", "lens cap", "French loaf",
    "Mexican hairless",
})

# Groups of ImageNet indices that split one real-world object over several classes (for example a cat is
# spread over "tabby", "tiger cat" and "Egyptian cat"). Their probabilities are added up before comparing.
CLASS_GROUPS = {
    "a dog": range(151, 269),
    "a cat": range(281, 286),
}


@dataclass(frozen=True)
class SkinVerdict:
    is_skin: bool
    skin_colour_ratio: float
    object_label: str | None      # what the photo looks like, when the object veto fired
    object_score: float
    reason: str


def skin_colour_ratio(image: Image.Image, side_px: int = 256) -> float:
    """Share of non-black pixels whose colour is inside a wide skin range (YCrCb)."""
    rgb = np.asarray(image.convert("RGB").resize((side_px, side_px)))
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    value = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2]
    cr, cb = ycc[..., 1], ycc[..., 2]
    lit = value > 25                                       # ignore near-black vignette and shadows
    skin = lit & (cr >= 133) & (cr <= 180) & (cb >= 70) & (cb <= 135)
    return float(skin.sum()) / max(int(lit.sum()), 1)


class ObjectRecogniser:
    """MobileNetV3-Large (ImageNet). Loaded lazily, once. If the weights are missing, it reports that and
    the gate falls back to the colour signal only, so the app still runs."""

    def __init__(self, weights_path: Path | None):
        self.weights_path = weights_path
        self._model = None
        self._transform = None
        self._categories: list[str] = []
        self.available = False
        self._tried = False

    def load(self) -> None:
        """Load the weights once (called at start-up by the warm-up, or on first use)."""
        if self._tried:
            return
        self._tried = True
        try:
            import torch
            import torchvision
            w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
            model = torchvision.models.mobilenet_v3_large(weights=None)
            if self.weights_path is None or not Path(self.weights_path).exists():
                log.warning("skin gate: object model weights not found at %s; using the colour check only",
                            self.weights_path)
                return
            model.load_state_dict(torch.load(self.weights_path, map_location="cpu", weights_only=True))
            self._model = model.eval()
            self._transform = w.transforms()
            self._categories = list(w.meta["categories"])
            self.available = True
        except Exception:                                   # never take the API down because of the gate
            log.exception("skin gate: could not load the object model; using the colour check only")

    def most_likely_object(self, image: Image.Image) -> tuple[str, float]:
        """Return (label, probability) of the most likely object, with grouped classes added up."""
        self.load()
        if not self.available:
            return "", 0.0
        import torch
        with torch.inference_mode():
            p = torch.softmax(self._model(self._transform(image.convert("RGB")).unsqueeze(0)), dim=1)[0]
        best_label, best_score = "", 0.0
        for label, idx in CLASS_GROUPS.items():
            score = float(p[list(idx)].sum())
            if score > best_score:
                best_label, best_score = label, score
        top_score, top_idx = (float(v) for v in p.max(dim=0))
        top_label = self._categories[int(top_idx)]
        if top_label not in SKIN_LOOKALIKE_CLASSES and top_score > best_score:
            best_label, best_score = top_label, top_score
        return best_label, best_score


class SkinGate:
    def __init__(self, recogniser: ObjectRecogniser | None, min_colour_ratio: float = 0.30,
                 object_veto: float = 0.50):
        self.recogniser = recogniser
        self.min_colour_ratio = min_colour_ratio
        self.object_veto = object_veto

    def assess(self, image: Image.Image) -> SkinVerdict:
        ratio = skin_colour_ratio(image)
        if ratio < self.min_colour_ratio:
            return SkinVerdict(False, ratio, None, 0.0,
                               f"only {ratio:.0%} of the photo has skin colours "
                               f"(at least {self.min_colour_ratio:.0%} is needed)")
        label, score = self.recogniser.most_likely_object(image) if self.recogniser else ("", 0.0)
        if label and score >= self.object_veto:
            return SkinVerdict(False, ratio, label, score, f"it looks like {label} ({score:.0%} confident)")
        return SkinVerdict(True, ratio, None, score, "looks like skin")
