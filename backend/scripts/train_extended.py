"""Extended training run for EfficientNet-B3 on HAM10000 (requested by the defence panel).

The first training run (notebooks/skin_lesion_training.ipynb) used 15 epochs and stopped early at
epoch 14. Its training loss fell to 0.05 while validation macro F1 levelled off near 0.74, which means
the model was starting to memorise the training images. Simply training longer with the same settings
would mostly make that worse, so this run trains longer AND regularises harder:

  * up to 40 epochs, 2 warm-up epochs then a cosine schedule, early stopping with patience 8
  * label smoothing 0.1 on the class-weighted loss
  * stronger augmentation: random resized crop (scale 0.7 to 1), flips, rotation, colour jitter
  * a smaller learning rate for the pretrained backbone than for the new head
  * evaluation with and without test-time augmentation (4 flips averaged)

It uses exactly the same lesion-level train / validation / test split as the report
(docs/results/split_*.csv), so the results can be compared directly with Table 4.1.

Needs a GPU (Google Colab or Kaggle, about 1 to 2 hours on a T4). Usage:

    pip install torch torchvision scikit-learn pandas pillow
    python backend/scripts/train_extended.py --images /path/to/ham10000/images --out runs/extended

`--images` is a folder that contains the HAM10000 .jpg files (sub-folders are searched too).
Outputs in --out: best weights, the training history (CSV), test metrics (JSON) and a model_config.json
that the API can load. Nothing in backend/model is overwritten.
"""
import argparse
import glob
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

REPO = Path(__file__).resolve().parents[2]
SPLITS = REPO / "docs" / "results"
CLASS_CODES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MEL = CLASS_CODES.index("mel")
INPUT, MEAN, STD = 300, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def args():
    a = argparse.ArgumentParser()
    a.add_argument("--images", required=True)
    a.add_argument("--out", default="runs/extended")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--patience", type=int, default=8)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--lr-head", type=float, default=1e-3)
    a.add_argument("--lr-backbone", type=float, default=2e-4)
    a.add_argument("--label-smoothing", type=float, default=0.1)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--limit", type=int, default=0, help="use only N images per split (quick smoke test)")
    return a.parse_args()


class HAM(Dataset):
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = df["path"].values, df["label"].values, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.labels[i])


def load_split(name, index):
    df = pd.read_csv(SPLITS / f"split_{name}.csv")
    df["path"] = df["image_id"].map(index)
    missing = df["path"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} images of the {name} split were not found under --images")
    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASS_CODES)})
    return df


def metrics(y, p):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_precision=pr, macro_recall=rc, macro_f1=f1,
                macro_auc_ovr=roc_auc_score(y, p, multi_class="ovr", average="macro"),
                melanoma_sensitivity=float(((pred == MEL) & (y == MEL)).sum() / max((y == MEL).sum(), 1)))


@torch.no_grad()
def predict(model, dl, device, tta=False):
    model.eval()
    P, Y = [], []
    for x, y in dl:
        x = x.to(device)
        views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
        P.append(torch.stack([F.softmax(model(v).float(), 1) for v in views]).mean(0).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def main():
    a = args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("device:", device)

    index = {Path(p).stem: p for p in glob.glob(os.path.join(a.images, "**", "*.jpg"), recursive=True)}
    train_df, val_df, test_df = (load_split(n, index) for n in ("train", "val", "test"))
    if a.limit:
        train_df, val_df, test_df = (d.groupby("dx").head(max(1, a.limit // 7)) for d in (train_df, val_df, test_df))

    counts = train_df["label"].value_counts().sort_index().values
    class_w = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32, device=device)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(INPUT, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([transforms.Resize((INPUT, INPUT)), transforms.ToTensor(),
                                  transforms.Normalize(MEAN, STD)])
    kw = dict(num_workers=2, pin_memory=device.type == "cuda")
    train_dl = DataLoader(HAM(train_df, train_tf), a.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(HAM(val_df, eval_tf), a.batch, **kw)
    test_dl = DataLoader(HAM(test_df, eval_tf), a.batch, **kw)

    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_CODES))
    model.to(device)
    opt = torch.optim.AdamW([{"params": model.features.parameters(), "lr": a.lr_backbone},
                             {"params": model.classifier.parameters(), "lr": a.lr_head}], weight_decay=1e-4)
    steps = a.epochs * len(train_dl)
    warm = max(1, min(2 * len(train_dl), steps // 10))   # 2 warm-up epochs (fewer on very short runs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=a.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
        P, Y = predict(model, val_dl, device)
        m = metrics(Y, P)
        hist.append(dict(epoch=ep, train_loss=total / (len(train_dl) * a.batch), **{f"val_{k}": v for k, v in m.items()}))
        print(f"ep {ep}/{a.epochs} loss {hist[-1]['train_loss']:.4f} val acc {m['accuracy']:.4f} "
              f"val macroF1 {m['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            torch.save(model.state_dict(), out / "efficientnet_b3_extended_best.pth")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break
    pd.DataFrame(hist).to_csv(out / "efficientnet_b3_extended_history.csv", index=False)

    model.load_state_dict(torch.load(out / "efficientnet_b3_extended_best.pth", map_location=device))
    P, Y = predict(model, test_dl, device)
    Pt, _ = predict(model, test_dl, device, tta=True)
    results = dict(best_epoch=int(pd.DataFrame(hist)["val_macro_f1"].idxmax()) + 1, epochs_run=len(hist),
                   settings=vars(a), test=metrics(Y, P), test_with_tta=metrics(Y, Pt))
    (out / "extended_test_metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))

    cfg = json.loads((REPO / "backend" / "model" / "original" / "model_config.json").read_text())
    cfg.update(model_name="efficientnet_b3_extended", test_metrics=results["test"])
    cfg["notes"] = ("Extended HAM10000 run. Re-check the entropy threshold on validation data "
                    "before deploying (see the notebook, MC Dropout section).")
    (out / "model_config.json").write_text(json.dumps(cfg, indent=2, default=float))
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
