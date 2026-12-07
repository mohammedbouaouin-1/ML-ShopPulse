# ShopPulse ILIA 2026 – Prédiction de la probabilité d'achat en e-commerce

Projet réalisé dans le cadre du challenge **ShopPulse ILIA 2026** (Module Machine Learning, 2ᵉ année ILIA – ENSA Fès, Pr. Hiba Chougrad) par le **Groupe 2**.

L'objectif est d'estimer la probabilité `Purchased_Probability` ∈ `[0, 1]` qu'une session de navigation sur un site e-commerce se conclue par un achat, dans un contexte de classes déséquilibrées (**15,34 %** d'achats) évalué principalement par l'**Average Precision (AP)**.

---

## Structure du dépôt

```text
ShopPulse_ILIA_2026/
├── 01_Donnees/                  # Jeux de données et dictionnaire des variables
│   ├── train.csv                # 11 700 sessions étiquetées
│   ├── test.csv                 # 6 300 sessions à prédire
│   ├── sample_submission.csv    # Format attendu pour la soumission
│   └── data_dictionary.csv      # Description des 17 variables d'entrée
├── 02_Enonce/
│   └── Projet_Colle_ShopPulse_ILIA_2026_Enonce.pdf
├── solution/
│   ├── ShopPulse.ipynb          # Notebook complet (EDA, pipeline, CV, évaluation, export)
│   ├── features.py              # Module externe : fonction ajouter(X) (9 variables métier)
│   ├── predict.py               # Script d'inférence autonome à partir du .joblib
│   ├── G02_pipeline.joblib      # Pipeline final réentraîné sur 100 % de train.csv
│   ├── G02_submission.csv       # Prédictions finales sur test.csv (6 300 lignes)
│   ├── resultats.csv            # Tableau comparatif en CV stratifiée répétée 5×5
│   ├── requirements.txt         # Versions exactes des bibliothèques Python
│   └── README.md                # Guide d'exécution rapide dans solution/
├── LISEZ_MOI.txt
└── README.md
```

---

## Méthodologie et modèle retenu

1. **Contrôles qualité et découpage préalable** : vérification de l'absence de valeurs manquantes, de doublons et de dérive train/test (tests de Kolmogorov–Smirnov), puis découpage stratifié préalable 80/20 (`X_dev` = 9 360 sessions, `X_test` = 2 340 sessions réservées à un unique contrôle final).
2. **Ingénierie des variables et prétraitement sans fuite** :
   - 9 variables métier calculées ligne par ligne dans `solution/features.py` (`total_pages`, `total_time`, `time_per_page`, `time_per_catalog_page`, `engagement_per_page`, `catalog_page_share`, `catalog_time_share`, `exit_minus_bounce`, `has_engagement`).
   - Encapsulation dans un `Pipeline` scikit-learn (`SimpleImputer` + `log(1 + x)` sur les 12 variables positives à queue lourde + `StandardScaler` + `OneHotEncoder(min_frequency=30)`).
   - Comparaison entre le préprocesseur complet `pre` (76 colonnes) et `pre_simple` (28 colonnes, sans les 4 codes techniques bruités `DeviceOS`, `BrowserCode`, `GeoZone`, `EntryChannel`).
3. **Protocole de validation** : validation croisée stratifiée 5 plis (`GridSearchCV` optimisant l'AP), suivie d'une validation croisée stratifiée répétée **5×5 (25 plis)** sur 4 métriques (**AP**, **ROC-AUC**, **LogLoss**, **Brier**).
4. **Modèle final** : **Soft Voting** à poids égaux combinant deux familles complémentaires sur `pre_simple` :
   - **Régression logistique L1** (`C = 0,03`) — modèle paramétrique lisse avec sélection automatique des variables ;
   - **HistGradientBoosting additif** (`max_depth = 1`, `learning_rate = 0,05`, `l2_regularization = 1,0`, `max_iter = 250`, `min_samples_leaf = 30`) — capture des effets de seuils sans surapprendre le bruit.

---

## Résultats principaux

### Comparaison en validation croisée stratifiée répétée 5×5 (`X_dev`, 25 plis)

| Modèle | AP moy (± std) | ROC-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: | :---: |
| **Soft Voting (LR L1 + HistGB)** | **0,4379 (±0,0274)** | **0,7779** | **0,3561** | **0,1079** |
| Stacking (LR L1 + HistGB → LR) | 0,4378 (±0,0275) | 0,7779 | 0,3600 | 0,1084 |
| LR L1 réglée (`C = 0,03`) | 0,4356 (±0,0274) | 0,7770 | 0,3572 | 0,1082 |
| HistGradientBoosting réglé (`d = 1`) | 0,4349 (±0,0264) | 0,7764 | 0,3566 | 0,1081 |
| LR L2 réglée (`C = 0,01`) | 0,4310 (±0,0272) | 0,7763 | 0,3573 | 0,1085 |
| Random Forest réglé (`d = 6`) | 0,4262 (±0,0223) | 0,7734 | 0,3587 | 0,1088 |
| KNN réglé (`k = 600`) | 0,4168 (±0,0250) | 0,7729 | 0,3647 | 0,1117 |
| Arbre de décision réglé (`d = 8`) | 0,3853 (±0,0200) | 0,7531 | 0,3981 | 0,1120 |
| Dummy (plancher) | 0,1534 (±0,0002) | 0,5000 | 0,4286 | 0,1299 |

### Contrôle final unique sur `X_test` (2 340 sessions inédites)

- **AP** : `0,4314` *(cohérent avec l'AP hors pli de `0,4316` sur `X_dev`)*
- **ROC-AUC** : `0,7984`
- **LogLoss** : `0,3472`
- **Score de Brier** : `0,1061`

Après validation, le pipeline a été réentraîné sur 100 % de `train.csv` (11 700 sessions) pour produire `solution/G02_pipeline.joblib` et `solution/G02_submission.csv` (6 300 probabilités dans `[0,0077 ; 0,7582]`, moyenne `0,1534`).

---

## Installation et exécution

```bash
pip install -r solution/requirements.txt
```

### 1. Relancer toute l'analyse et l'entraînement
Ouvrir et exécuter `solution/ShopPulse.ipynb` dans Jupyter ou VS Code (en gardant `solution/` comme dossier de travail).

### 2. Générer directement les prédictions depuis le modèle sauvegardé
```bash
cd solution
python predict.py ../01_Donnees/test.csv G02_pipeline.joblib G02_submission.csv
```
