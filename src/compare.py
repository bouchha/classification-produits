"""Comparaison de deux modèles sur le même test : métriques, F1 par classe, McNemar.

Usage :
    python -m src.compare --task nlp      # baseline TF-IDF vs CamemBERT
    python -m src.compare --task vision   # ResNet-50 vs ViT
"""
import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.utils import chemin, load_config, mcnemar

PAIRES = {"nlp": (("b2_baseline_pred.csv", "pred_base"), ("b2_camembert_pred.csv", "pred_cam")),
          "vision": (("b1_resnet_pred.csv", "pred_resnet"), ("b1_vit_pred.csv", "pred_vit"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(PAIRES), required=True)
    args = ap.parse_args()
    cfg = load_config()
    out = chemin(cfg["paths"]["outputs_dir"])
    (fa, ca), (fb, cb) = PAIRES[args.task]
    a = pd.read_csv(out / fa, index_col=0)
    b = pd.read_csv(out / fb, index_col=0).loc[a.index]

    lignes = []
    for nom, df, col in ((ca, a, ca), (cb, b, cb)):
        lignes.append({"modèle": nom,
                       "accuracy": accuracy_score(df["label"], df[col]),
                       "f1_pondéré": f1_score(df["label"], df[col], average="weighted"),
                       "f1_macro": f1_score(df["label"], df[col], average="macro")})
    print(pd.DataFrame(lignes).round(4).to_string(index=False))
    print("McNemar :", mcnemar((a[ca] == a["label"]).values, (b[cb] == b["label"]).values))


if __name__ == "__main__":
    main()
