# Projet Machine Learning (TEK5)

Ce dépôt regroupe des exercices et notebooks de Machine Learning, organisés en deux parties.

## Structure

```
machine learning/
├── Part1/                      # Exercices 1.x (scripts + notebooks + vérifications)
│   ├── *.ipynb
│   ├── *.py
│   ├── data/MNIST/             # Données MNIST (fichiers bruts)
│   └── README.md               # Détails complets de la partie 1
├── Part2/                      # Notebooks 2.x
│   └── *.ipynb
└── data/                       # Jeux de données (npy/csv) utilisés par certaines parties
```

## Prérequis

- Python 3.8+ (recommandé : environnement virtuel)
- Principales libs : `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`
- Selon les notebooks :
  - `jupyter` (si vous ouvrez les `.ipynb`)
  - `torch`, `torchvision` (MNIST / deep learning)
  - `xgboost` (Part2, optionnel selon notebook)

Installation rapide :

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

## Lancer les notebooks

Depuis la racine du dépôt :

```bash
jupyter notebook
```

Puis ouvrir un notebook dans `Part1/` ou `Part2/`.

## Exécuter les scripts (Part1)

Exemples depuis la racine :

```bash
python Part1\generate_artificial_dataset.py
python Part1\verify_requirements.py
python Part1\verify_1_2_1.py
```

## Données

- Les jeux de données fournis sont dans `data/` (classification, régression, clustering, réduction de dimension).
- MNIST est stocké dans `Part1/data/MNIST/raw/`.
- Les notebooks de `Part2/` utilisent un fichier `star_classification.csv` à placer à la racine (il est ignoré par git via `.gitignore`).

## Références

- Détails de la partie 1 : voir [README.md](file:///c:/Users/decel/Documents/machine%20learning/Part1/README.md) dans `Part1/`.
