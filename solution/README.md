# ShopPulse ILIA 2026 - Groupe 2

Projet de classification binaire visant a estimer la probabilite d'achat par session de navigation e-commerce (metrique principale : Average Precision).

## Contenu

- `ShopPulse.ipynb` : exploration, pretraitement, comparaison des modeles, validation croisee, controle final sur `X_test` et generation des sorties.
- `features.py` : fonction `ajouter(X)` utilisee par le pipeline (doit rester dans le meme dossier pour charger le `.joblib`).
- `predict.py` : script simple pour predire `test.csv` a partir du modele sauvegarde.
- `G02_pipeline.joblib` : pipeline final entraine sur tout `train.csv`.
- `resultats.csv` : tableau des scores en validation croisee repetee (5x5).
- `requirements.txt` : versions des bibliotheques Python utilisees.

## Installation

```bash
pip install -r requirements.txt
```

## Execution

1. Placer `train.csv`, `test.csv` et `sample_submission.csv` dans `../01_Donnees/` (ou dans le dossier courant).
2. Ouvrir et executer `ShopPulse.ipynb` dans Jupyter ou VS Code.

Pour regenerer directement les predictions depuis le modele `.joblib` :

```bash
python predict.py ../01_Donnees/test.csv G02_pipeline.joblib G02_submission.csv
```
