# Classification de produits Rakuten – Rattrapage MD5 (B1 Vision, B2 NLP)

Classification de produits e-commerce Rakuten France en 27 catégories (`prdtypecode`) :

- **B1 – Computer Vision** : à partir de l'image seule. Baseline ResNet-50 et Vision Transformer (ViT-B/16).
- **B2 – NLP** : à partir du texte seul (titre + description). Baseline TF-IDF + SVM linéaire et CamemBERT.

Les deux modules utilisent **le même découpage stratifié** : 20 000 produits tirés des 84 916 du
jeu d'entraînement étiqueté, répartis en 14 000 (train) / 3 000 (validation) / 3 000 (test).

## Résultats (test, 3 000 produits)

| Module | Modèle | Accuracy | F1 pondéré | F1 macro |
|---|---|---|---|---|
| B2 | Baseline TF-IDF + SVM | 0,775 | 0,773 | 0,759 |
| B2 | CamemBERT (poids 1/n, 5 époques) | **0,833** | **0,833** | **0,817** |
| B1 | ResNet-50 | 0,595 | 0,597 | 0,549 |
| B1 | ViT-B/16 | **0,645** | **0,644** | **0,599** |

## Organisation

```
├── README.md
├── .env.example
├── requirements.txt
├── configs/config.yaml      <- hyperparamètres et chemins
├── data/                    <- données (non versionnées)
├── notebooks/
│   └── rattrapage_B1_B2.ipynb   <- notebook complet exécuté sur Colab (GPU T4)
├── src/
│   ├── data/prepare.py      <- sous-échantillonnage et découpage stratifiés
│   ├── nlp/                 <- B2 : prétraitement, baseline TF-IDF, CamemBERT
│   ├── vision/              <- B1 : images, entraînement ResNet / ViT, cartes d'attention
│   ├── compare.py           <- comparaison de deux modèles + test de McNemar
│   ├── training/, api/      <- module B3 (non traité)
├── docker/                  <- module B3 (non traité)
├── tests/                   <- tests du prétraitement
└── reports/                 <- rapports PDF et figures
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données

Télécharger le challenge n° 35 « Rakuten France Multimodal Product Data Classification »
sur challengedata.ens.fr (compte requis), puis placer :

```
data/raw/X_train_update.csv
data/raw/Y_train_CVw08PX.csv
data/raw/images/image_train/   (images décompressées)
```

Seul le jeu d'entraînement étiqueté est utilisé : le jeu de test officiel n'a pas d'étiquettes.

## Reproduction

Tous les paramètres sont dans `configs/config.yaml` (graine 42).

```bash
python -m src.data.prepare               # découpage commun B1/B2

# B2 – NLP
python -m src.nlp.baseline               # TF-IDF + SVM, termes discriminants
python -m src.nlp.camembert              # CamemBERT (GPU)
python -m src.compare --task nlp

# B1 – Vision (GPU)
python -m src.vision.train --model resnet
python -m src.vision.train --model vit
python -m src.compare --task vision
python -m src.vision.attention           # cartes d'attention (attention rollout)

pytest -q                                # tests
```

Le notebook `notebooks/rattrapage_B1_B2.ipynb` contient l'ensemble du travail exécuté
(résultats, figures, analyses d'erreurs commentées) sur Google Colab avec un GPU T4.
