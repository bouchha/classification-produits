"""Fine-tuning de CamemBERT sur le texte (module B2).

- longueur : troncature à max_length = 256 tokens (titre placé en tête), padding dynamique
- déséquilibre : entropie croisée pondérée, poids = (1/n)^power
- sélection du meilleur modèle sur le F1 pondéré de validation + early stopping

Usage : python -m src.nlp.camembert   (GPU recommandé)
"""
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

from src.utils import chemin, evaluer_predictions, load_config, load_splits


def longueurs_tokens(tok, textes):
    lens = np.array([len(x) for x in tok(textes)["input_ids"]])
    res = {f"p{p}": int(np.percentile(lens, p)) for p in (50, 75, 90, 95, 99)}
    res.update({f"pct_coupes_{L}": round((lens > L).mean() * 100, 1) for L in (128, 256, 512)})
    return res


def poids_classes(labels, n_classes, power):
    counts = np.bincount(labels, minlength=n_classes)
    w = (1.0 / counts) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = nn.functional.cross_entropy(outputs.logits, labels,
                                           weight=self.class_weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(p):
    preds = p.predictions.argmax(-1)
    return {"f1_weighted": f1_score(p.label_ids, preds, average="weighted"),
            "accuracy": accuracy_score(p.label_ids, preds)}


def main():
    cfg = load_config()
    c = cfg["nlp"]["camembert"]
    train, val, test, codes = load_splits(cfg)
    tok = AutoTokenizer.from_pretrained(c["checkpoint"])
    print("Longueurs en tokens :", longueurs_tokens(tok, train["text"].tolist()))

    def to_dataset(df):
        ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label"].astype(int).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=c["max_length"]),
                      batched=True, remove_columns=["text"])

    ds_train, ds_val, ds_test = to_dataset(train), to_dataset(val), to_dataset(test)
    model = AutoModelForSequenceClassification.from_pretrained(c["checkpoint"], num_labels=len(codes))

    args = TrainingArguments(
        output_dir=str(chemin(cfg["paths"]["outputs_dir"]) / "camembert_ckpt"),
        num_train_epochs=c["epochs"],
        per_device_train_batch_size=c["batch_size"],
        per_device_eval_batch_size=64,
        learning_rate=c["lr"],
        weight_decay=c["weight_decay"],
        warmup_steps=int(c["warmup_ratio"] * c["epochs"] * len(ds_train) / c["batch_size"]),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=cfg["seed"],
    )
    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=c["early_stopping_patience"])],
        class_weights=poids_classes(train["label"].values, len(codes), c["class_weight_power"]),
    )
    trainer.train()

    probs = torch.softmax(torch.tensor(trainer.predict(ds_test).predictions, dtype=torch.float32), -1).numpy()
    pred = probs.argmax(1)
    evaluer_predictions(test["label"], pred, codes, "CamemBERT",
                        chemin(cfg["paths"]["figures_dir"]) / "b2_camembert_confusion.png")
    out = chemin(cfg["paths"]["outputs_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": test["label"], "pred_cam": pred, "conf_cam": probs.max(1)},
                 index=test.index).to_csv(out / "b2_camembert_pred.csv")


if __name__ == "__main__":
    main()
