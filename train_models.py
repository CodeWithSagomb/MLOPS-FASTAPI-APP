# train_models.py
import pickle
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1. Configuration des chemins (Best Practice MLOps)
# On récupère le dossier courant et on pointe vers le dossier 'models'
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Création du dossier s'il n'existe pas (sécurité)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def train_and_save():
    print("🌸 Chargement des données Iris...")
    iris = load_iris()
    X, y = iris.data, iris.target

    # --- Modèle 1 : Logistic Regression ---
    print("🚀 Entraînement Logistic Regression...")
    logreg_model = LogisticRegression(max_iter=200)
    logreg_model.fit(X, y)
    
    logreg_path = MODEL_DIR / "logistic_regression.pkl"
    with open(logreg_path, "wb") as f:
        pickle.dump(logreg_model, f)
    print(f"✅ Modèle sauvegardé : {logreg_path}")

    # --- Modèle 2 : Random Forest ---
    print("🌲 Entraînement Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y)

    rf_path = MODEL_DIR / "random_forest.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump(rf_model, f)
    print(f"✅ Modèle sauvegardé : {rf_path}")

if __name__ == "__main__":
    train_and_save()