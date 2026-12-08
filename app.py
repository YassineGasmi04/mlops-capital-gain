"""Atelier 4 : exposition de la fonction predict() via FastAPI.

Lancer : uvicorn app:app --reload --host 0.0.0.0 --port 8000
Docs   : http://127.0.0.1:8000/docs
UI web : http://127.0.0.1:8000/ui  (Atelier 6, excellence)

Atelier 6 : si la variable MODEL_URI est définie (ex. dossier d'artefacts MLflow
copié dans l'image Docker), le modèle est chargé avec MLflow ; sinon avec joblib.
"""

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

import model_pipeline

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
DATA_PATH = os.getenv("DATA_PATH", "adult.data")
MODEL_URI = os.getenv("MODEL_URI")  # ex. /app/model ou models:/capital-gain/1
DOSSIER_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

app = FastAPI(title="API de prédiction des gains en capital", version="0.1.0")

# Le modèle est stocké ici pour pouvoir être remplacé après un réentraînement.
ETAT = {"modele": None}


def charger_modele():
    """Charge le modèle : artefact MLflow (MODEL_URI) en priorité, sinon fichier joblib."""
    if MODEL_URI:
        try:
            import mlflow.sklearn  # pylint: disable=import-outside-toplevel

            ETAT["modele"] = mlflow.sklearn.load_model(MODEL_URI)
            print(f"Model loaded from MLflow artifacts: {MODEL_URI}")
            return
        except Exception as erreur:  # pylint: disable=broad-except
            print(f"ERREUR : chargement MLflow impossible ({MODEL_URI}) : {erreur}")
    try:
        ETAT["modele"] = model_pipeline.load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        ETAT["modele"] = None
        print(f"ERREUR : modèle introuvable ({MODEL_PATH}). Vérifiez MODEL_PATH.")


charger_modele()


class Profil(BaseModel):
    """Caractéristiques d'une personne (les 6 variables attendues par le modèle)."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "education_groupe": "4-Bachelors",
                    "tranche_age": "36-45",
                    "occupation": "Exec-managerial",
                    "workclass": "Private",
                    "est_marie": 1,
                    "hours-per-week": 45,
                }
            ]
        },
    )

    education_groupe: Literal[
        "1-Sans diplome secondaire",
        "2-HS-grad",
        "3-Etudes sup. courtes",
        "4-Bachelors",
        "5-Master et plus",
    ]
    tranche_age: Literal["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]
    occupation: str
    workclass: str
    est_marie: int = Field(..., ge=0, le=1)
    hours_per_week: int = Field(..., alias="hours-per-week", ge=0, le=168)


class ParamsRetrain(BaseModel):
    """Hyperparamètres du Random Forest pour le réentraînement."""

    n_estimators: int = Field(300, ge=10, le=1000)
    max_depth: int = Field(10, ge=1, le=50)


@app.get("/")
def index():
    """Page d'accueil de l'API."""
    return {"message": "API opérationnelle. Documentation sur /docs, interface sur /ui"}


@app.get("/health")
def health():
    """Vérifie que l'API tourne et que le modèle est chargé (utile pour Docker)."""
    return {"status": "ok", "modele_charge": ETAT["modele"] is not None}


@app.get("/ui", include_in_schema=False)
def interface_web():
    """Interface web simple pour tester la prédiction (piste d'excellence)."""
    return FileResponse(os.path.join(DOSSIER_STATIC, "index.html"))


@app.post("/predict")
def predict(profil: Profil):
    """Effectue une prédiction en fonction des caractéristiques fournies.

    Returns:
        dict: la prédiction du modèle (1 = a des gains en capital, 0 = non).
    Raises:
        HTTPException: si le modèle n'est pas chargé ou si la prédiction échoue.
    """
    modele = ETAT["modele"]
    if modele is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé (vérifiez MODEL_PATH).")
    try:
        resultat = model_pipeline.predict(modele, [profil.model_dump(by_alias=True)])
        prediction = int(resultat[0])
    except Exception as erreur:  # pylint: disable=broad-except
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {erreur}") from erreur
    return {"prediction": prediction}


@app.post("/retrain")
def retrain(params: ParamsRetrain):
    """Réentraîne le modèle avec de nouveaux hyperparamètres et le sauvegarde."""
    try:
        X_train, X_test, y_train, y_test = model_pipeline.prepare_data(DATA_PATH)
        modele = model_pipeline.build_model()
        modele.set_params(
            modele__n_estimators=params.n_estimators,
            modele__max_depth=params.max_depth,
        )
        modele.fit(X_train, y_train)
        metriques = model_pipeline.evaluate_model(modele, X_test, y_test)
        model_pipeline.save_model(modele, MODEL_PATH)
    except Exception as erreur:  # pylint: disable=broad-except
        raise HTTPException(status_code=500, detail=f"Erreur de réentraînement : {erreur}") from erreur
    ETAT["modele"] = modele
    return {"message": "Modèle réentraîné et sauvegardé", "params": params.model_dump(),
            "metriques": metriques}
