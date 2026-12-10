"""Cartes d'attention du ViT par attention rollout (module B1).

Pour chaque couche : moyenne des têtes + identité (connexions résiduelles), normalisation,
puis produit des matrices de toutes les couches. On garde l'attention du token CLS vers
les 14 x 14 patchs, agrandie à la taille de l'image.

Usage : python -m src.vision.attention   (après python -m src.vision.train --model vit)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T
from transformers import AutoModelForImageClassification

from src.utils import chemin, load_config, load_splits


def attention_rollout(attentions):
    res = None
    for a in attentions:
        a = a[0].mean(0)
        a = a + torch.eye(a.size(-1), device=a.device)
        a = a / a.sum(-1, keepdim=True)
        res = a if res is None else a @ res
    m = res[0, 1:].reshape(14, 14).cpu().numpy()
    return (m - m.min()) / (m.max() - m.min())


def main(n_justes=3, n_erreurs=3):
    cfg = load_config()
    out = chemin(cfg["paths"]["outputs_dir"])
    img_dir = chemin(cfg["paths"]["image_dir"])
    _, _, test, codes = load_splits(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vit = AutoModelForImageClassification.from_pretrained(out / "vit_final",
                                                          attn_implementation="eager").to(device).eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    pred = pd.read_csv(out / "b1_vit_pred.csv", index_col=0)
    test = test.join(pred[["pred_vit", "conf_vit"]])
    justes = (test[test["pred_vit"] == test["label"]].sort_values("conf_vit", ascending=False)
              .drop_duplicates("label").head(n_justes).assign(statut="correct"))
    erreurs = (test[test["pred_vit"] != test["label"]].sort_values("conf_vit", ascending=False)
               .drop_duplicates("label").head(n_erreurs).assign(statut="erreur"))
    choix = pd.concat([justes, erreurs])

    fig, axes = plt.subplots(len(choix), 2, figsize=(8, 4 * len(choix)))
    for k, (_, r) in enumerate(choix.iterrows()):
        img = Image.open(img_dir / r["image_file"]).convert("RGB")
        with torch.no_grad():
            att = vit(pixel_values=tf(img).unsqueeze(0).to(device), output_attentions=True).attentions
        carte = attention_rollout(att)
        carte = np.array(Image.fromarray((carte * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255
        img224 = np.array(img.resize((224, 224)))
        axes[k, 0].imshow(img224)
        axes[k, 0].set_title(f"#{k + 1} [{r['statut']}] vrai {codes[r['label']]}", fontsize=10)
        axes[k, 1].imshow(img224)
        axes[k, 1].imshow(carte, cmap="jet", alpha=0.45)
        axes[k, 1].set_title(f"prédit {codes[int(r['pred_vit'])]} (confiance {r['conf_vit']:.2f})", fontsize=10)
        for a in axes[k]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(chemin(cfg["paths"]["figures_dir"]) / "b1_cartes_attention.png", dpi=120)


if __name__ == "__main__":
    main()
