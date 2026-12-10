"""Sous-échantillonnage et découpage stratifiés, communs aux modules B1 et B2.

Usage : python -m src.data.prepare
Sortie : data/splits/train.csv, val.csv, test.csv (14 000 / 3 000 / 3 000 produits)
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.nlp.preprocess import build_text
from src.utils import chemin, load_config


def main():
    cfg = load_config()
    seed = cfg["seed"]
    X = pd.read_csv(chemin(cfg["paths"]["x_csv"]), index_col=0)
    y = pd.read_csv(chemin(cfg["paths"]["y_csv"]), index_col=0)
    df = X.join(y)

    # nom du fichier image de chaque produit
    df["image_file"] = ("image_" + df["imageid"].astype(str) +
                        "_product_" + df["productid"].astype(str) + ".jpg")

    # 1) sous-échantillon stratifié de 20 000 produits
    sample, _ = train_test_split(df, train_size=cfg["data"]["sample_size"],
                                 stratify=df["prdtypecode"], random_state=seed)

    # 2) codes produits -> numéros de classe 0..26
    codes = sorted(sample["prdtypecode"].unique())
    sample["label"] = sample["prdtypecode"].map({c: i for i, c in enumerate(codes)})

    # 3) test = 15 %, puis validation = 15 % du total
    test_size, val_size = cfg["data"]["test_size"], cfg["data"]["val_size"]
    train_val, test = train_test_split(sample, test_size=test_size,
                                       stratify=sample["label"], random_state=seed)
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size),
                                  stratify=train_val["label"], random_state=seed)

    # 4) texte nettoyé (titre + description) utilisé par le module B2
    for part in (train, val, test):
        part["text"] = [build_text(a, b) for a, b in zip(part["designation"], part["description"])]

    out = chemin(cfg["paths"]["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv")
    val.to_csv(out / "val.csv")
    test.to_csv(out / "test.csv")
    print("train :", len(train), "| val :", len(val), "| test :", len(test))
    print("Plus petite classe dans le test :", test["prdtypecode"].value_counts().min(), "produits")


if __name__ == "__main__":
    main()
