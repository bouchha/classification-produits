"""Baseline texte : TF-IDF (mots et paires de mots) + SVM linéaire (module B2).

Usage : python -m src.nlp.baseline
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.utils import chemin, evaluer_predictions, load_config, load_splits


def make_baseline(C, seed=42):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                                  ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("svm", LinearSVC(C=C, class_weight="balanced", random_state=seed)),
    ])


def termes_discriminants(pipe, codes, k=8):
    mots = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["svm"].coef_
    return {code: ", ".join(mots[np.argsort(coef[i])[::-1][:k]]) for i, code in enumerate(codes)}


def main():
    cfg = load_config()
    train, val, test, codes = load_splits(cfg)

    # choix de C sur la validation (le test n'est utilisé qu'à la fin)
    scores = {}
    for C in cfg["nlp"]["baseline"]["C_grid"]:
        m = make_baseline(C, cfg["seed"]).fit(train["text"], train["label"])
        scores[C] = f1_score(val["label"], m.predict(val["text"]), average="weighted")
        print(f"C = {C:<4} -> F1 pondéré validation = {scores[C]:.4f}")
    best_C = max(scores, key=scores.get)

    baseline = make_baseline(best_C, cfg["seed"]).fit(train["text"], train["label"])
    pred = baseline.predict(test["text"])
    fig_dir = chemin(cfg["paths"]["figures_dir"])
    evaluer_predictions(test["label"], pred, codes, "Baseline TF-IDF + SVM",
                        fig_dir / "b2_baseline_confusion.png")

    top = termes_discriminants(baseline, codes)
    for code, mots in top.items():
        print(f"{code:>5} : {mots}")
    pd.Series(top, name="termes").to_csv(fig_dir / "b2_top_termes.csv")

    out = chemin(cfg["paths"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": test["label"], "pred_base": pred}, index=test.index).to_csv(out / "b2_baseline_pred.csv")


if __name__ == "__main__":
    main()
