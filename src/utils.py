"""Fonctions communes : configuration, métriques, matrice de confusion, McNemar."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from scipy.stats import chi2
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

ROOT = Path(__file__).resolve().parents[1]


def load_config(path="configs/config.yaml"):
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chemin(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_splits(cfg):
    d = chemin(cfg["paths"]["splits_dir"])
    train, val, test = (pd.read_csv(d / f"{s}.csv", index_col=0) for s in ("train", "val", "test"))
    codes = sorted(train["prdtypecode"].unique())
    return train, val, test, codes


def evaluer_predictions(y_true, y_pred, codes, titre, fichier_png):
    """Accuracy, F1 pondéré, F1 macro, F1 par classe et matrice de confusion normalisée."""
    noms = [str(c) for c in codes]
    scores = {"accuracy": accuracy_score(y_true, y_pred),
              "f1_pondere": f1_score(y_true, y_pred, average="weighted"),
              "f1_macro": f1_score(y_true, y_pred, average="macro")}
    print({k: round(v, 4) for k, v in scores.items()})
    print(classification_report(y_true, y_pred, target_names=noms, digits=3, zero_division=0))

    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=noms, normalize="true",
                                            values_format=".2f", cmap="Blues", ax=ax,
                                            colorbar=False, xticks_rotation=90)
    for t in ax.texts:
        t.set_fontsize(6)
    ax.set_title(f"{titre} – matrice de confusion (test)")
    plt.tight_layout()
    Path(fichier_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fichier_png, dpi=150)
    plt.close(fig)
    return scores


def mcnemar(juste_a, juste_b):
    """Test de McNemar (avec correction de continuité) entre deux modèles."""
    b = int((juste_a & ~juste_b).sum())
    c = int((~juste_a & juste_b).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {"A_juste_B_faux": b, "A_faux_B_juste": c, "chi2": stat, "p_value": float(chi2.sf(stat, 1))}
