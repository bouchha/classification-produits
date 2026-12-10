"""Fine-tuning d'un modèle image avec un protocole commun (module B1).

Le même protocole sert à la baseline CNN et au Vision Transformer :
augmentations, perte pondérée (1/n) + label smoothing, AdamW, warmup + cosinus, fp16,
sélection du meilleur modèle sur le F1 pondéré de validation, early stopping.

Usage :
    python -m src.vision.train --model resnet   # baseline ResNet-50
    python -m src.vision.train --model vit      # ViT-B/16
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import AutoModelForImageClassification, get_cosine_schedule_with_warmup

from src.utils import chemin, evaluer_predictions, load_config, load_splits
from src.vision.dataset import make_loaders


def evaluer(model, loader, device):
    model.eval()
    probs, ys = [], []
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        for x, y in loader:
            logits = model(pixel_values=x.to(device)).logits
            probs.append(torch.softmax(logits.float(), -1).cpu())
            ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def entrainer(m, loaders, n_classes, poids, vcfg, device):
    dl_tr, dl_va = loaders
    model = AutoModelForImageClassification.from_pretrained(
        m["checkpoint"], num_labels=n_classes, ignore_mismatched_sizes=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    steps = m["epochs"] * len(dl_tr)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(weight=poids.to(device), label_smoothing=vcfg["label_smoothing"])

    best_f1, best_state, attente, hist = -1, None, 0, []
    for ep in range(1, m["epochs"] + 1):
        model.train()
        t0, total = time.time(), 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(pixel_values=x).logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
        p, yv = evaluer(model, dl_va, device)
        f1 = f1_score(yv, p.argmax(1), average="weighted")
        hist.append({"époque": ep, "perte_train": round(total / len(dl_tr.dataset), 4),
                     "f1_val": round(f1, 4), "acc_val": round(accuracy_score(yv, p.argmax(1)), 4),
                     "minutes": round((time.time() - t0) / 60, 1)})
        print(hist[-1])
        if f1 > best_f1:
            best_f1, best_state, attente = f1, copy.deepcopy(model.state_dict()), 0
        else:
            attente += 1
            if attente >= vcfg["early_stopping_patience"]:
                print("Early stopping")
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["resnet", "vit"], required=True)
    args = ap.parse_args()
    cfg = load_config()
    vcfg = cfg["vision"]
    m = vcfg["models"][args.model]
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, test, codes = load_splits(cfg)
    dl_tr, dl_va, dl_te = make_loaders(train, val, test, chemin(cfg["paths"]["image_dir"]),
                                       m["mean"], m["std"], m["batch_size"], vcfg["batch_workers"])
    counts = np.bincount(train["label"], minlength=len(codes))
    w = (1.0 / counts) ** vcfg["class_weight_power"]
    poids = torch.tensor(w / w.mean(), dtype=torch.float32)

    model, hist = entrainer(m, (dl_tr, dl_va), len(codes), poids, vcfg, device)
    out = chemin(cfg["paths"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    hist.to_csv(out / f"b1_{args.model}_historique.csv", index=False)
    model.save_pretrained(out / f"{args.model}_final")

    probs, yt = evaluer(model, dl_te, device)
    pred = probs.argmax(1)
    evaluer_predictions(yt, pred, codes, args.model,
                        chemin(cfg["paths"]["figures_dir"]) / f"b1_{args.model}_confusion.png")
    pd.DataFrame({"label": yt, f"pred_{args.model}": pred, f"conf_{args.model}": probs.max(1)},
                 index=test.index).to_csv(out / f"b1_{args.model}_pred.csv")


if __name__ == "__main__":
    main()
