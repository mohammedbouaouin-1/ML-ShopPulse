"""Genere les predictions sur test.csv a partir de G02_pipeline.joblib."""

import os
import sys
import joblib
import pandas as pd

dossier = os.path.dirname(os.path.abspath(__file__))
if dossier not in sys.path:
    sys.path.insert(0, dossier)

test_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(dossier, "..", "01_Donnees", "test.csv")
if not os.path.exists(test_file):
    test_file = os.path.join(dossier, "test.csv")

model_file = sys.argv[2] if len(sys.argv) > 2 else os.path.join(dossier, "G02_pipeline.joblib")
out_file = sys.argv[3] if len(sys.argv) > 3 else os.path.join(dossier, "G02_submission.csv")

test = pd.read_csv(test_file)
pipe = joblib.load(model_file)
probas = pipe.predict_proba(test)[:, 1]

sub = pd.DataFrame({
    "SessionId": test["SessionId"],
    "Purchased_Probability": probas,
})
sub.to_csv(out_file, index=False)
print("Predictions enregistrees dans", out_file, "| lignes :", len(sub), "| moyenne :", round(probas.mean(), 4))
