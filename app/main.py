# app/main.py
import os
import pickle
from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException
from dotenv import load_dotenv
from app.schemas import IrisInput, PredictionOutput 
import json
import time
from fastapi import FastAPI, HTTPException, BackgroundTasks # <--- Ajout de BackgroundTasks

from fastapi import Security, Depends
from fastapi.security.api_key import APIKeyHeader
from starlette.status import HTTP_403_FORBIDDEN

# 1. Charger les variables d'environnement au tout début
load_dotenv()

# Dictionnaire global pour stocker les modèles en mémoire RAM
ml_models = {}
# Mapping pour rendre la prédiction lisible (0, 1, 2 -> Noms de fleurs)
IRIS_CLASSES = {0: "setosa", 1: "versicolor", 2: "virginica"}

# Définition du nom du header attendu
API_KEY_NAME = "X-API-Key"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

async def get_api_key(api_key_header: str = Security(api_key_header)):
    """Vérifie si la clé API fournie correspond à celle du .env"""
    expected_key = os.getenv("API_KEY")
    if api_key_header == expected_key:
        return api_key_header
    else:
        raise HTTPException(
            status_code=HTTP_403_FORBIDDEN, detail="Accès interdit : Clé API invalide ou manquante"
        )

def log_prediction_to_file(data: dict):
    """Simule une écriture lente dans une base de données ou un fichier."""
    time.sleep(2) # On simule un délai de 2 secondes (ex: connexion BDD lente)
    
    # Écriture dans un fichier log.txt à la racine
    with open("prediction_logs.txt", "a") as f:
        f.write(json.dumps(data) + "\n")
    print("📝 Log écrit en arrière-plan (sans ralentir l'utilisateur).")

def load_model_from_disk(path: str):
    """Fonction utilitaire pour charger un fichier pickle."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"❌ Erreur : Le fichier modèle {path} est introuvable.")
        return None

# 2. Le LIFESPAN : C'est ici qu'on gère le démarrage et l'arrêt
@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Au démarrage (Startup) ---
    print("🔄 Démarrage de l'API : Chargement des modèles...")
    
    # Récupération des chemins depuis le .env
    log_path = os.getenv("LOGISTIC_MODEL_PATH")
    rf_path = os.getenv("RANDOM_FOREST_MODEL_PATH")

    # Chargement
    ml_models["logistic"] = load_model_from_disk(log_path)
    ml_models["random_forest"] = load_model_from_disk(rf_path)
    
    # Vérification
    model_count = sum(1 for m in ml_models.values() if m is not None)
    print(f"✅ {model_count} modèle(s) chargé(s) en mémoire.")

    yield # L'application tourne ici...

    # --- À l'arrêt (Shutdown) ---
    print("🛑 Arrêt de l'API : Nettoyage de la mémoire...")
    ml_models.clear()

# 3. Création de l'application avec le lifespan
app = FastAPI(title="MLOps Iris API", lifespan=lifespan)

# --- Routes de base ---

@app.get("/health")
async def health_check():
    return {"status": "healthy", "models_loaded": list(ml_models.keys())}

@app.get("/")
async def root():
    return {"message": "Bienvenue sur l'API de prédiction Iris"}

@app.get("/models")
async def list_models():
    """Liste les modèles disponibles pour la prédiction."""
    # On filtre pour ne renvoyer que les modèles qui ont bien été chargés (pas None)
    available = [name for name, model in ml_models.items() if model is not None]
    return {"available_models": available}


@app.post("/predict/{model_name}", response_model=PredictionOutput)
async def predict(
    model_name: str, 
    input_data: IrisInput, 
    background_tasks: BackgroundTasks,
    token: str = Depends(get_api_key) # <--- VERROU DE SÉCURITÉ ICI
):
    # 1. Validation
    if model_name not in ml_models or ml_models[model_name] is None:
        raise HTTPException(status_code=404, detail=f"Modèle '{model_name}' introuvable.")
    
    selected_model = ml_models[model_name]

    # 2. Préparation
    features = [[input_data.sepal_length, input_data.sepal_width, input_data.petal_length, input_data.petal_width]]

    # 3. Inférence
    try:
        prediction_raw = selected_model.predict(features)
        prediction_class = int(prediction_raw[0])
        class_name = IRIS_CLASSES.get(prediction_class, "unknown")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur prédiction: {str(e)}")

    # 4. Préparation du log
    log_data = {
        "timestamp": time.time(),
        "model": model_name,
        "input": input_data.model_dump(), # model_dump() convertit l'objet Pydantic en dict
        "prediction": class_name
    }

    # 5. AJOUT DE LA TÂCHE DE FOND (C'est ici la magie)
    # L'API répondra TOUT DE SUITE, et exécutera log_prediction_to_file APRES.
    background_tasks.add_task(log_prediction_to_file, log_data)

    # 6. Réponse immédiate
    return {
        "model": model_name,
        "prediction": prediction_class,
        "label": class_name
    }