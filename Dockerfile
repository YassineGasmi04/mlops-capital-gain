# Atelier 6 : image Docker de l'API FastAPI + modèle issu des artefacts MLflow
FROM python:3.14-slim

# Pas de fichiers .pyc, logs affichés directement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) Dépendances d'abord (couche mise en cache tant que le fichier ne change pas)
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2) Code de l'application
COPY app.py model_pipeline.py ./
COPY static/ ./static/

# 3) Artefacts MLflow du modèle (MLmodel + model.skops)
#    Changer MODEL_DIR au build pour embarquer un autre modèle :
#    docker build --build-arg MODEL_DIR=mlruns/1/models/<id>/artifacts ...
ARG MODEL_DIR=mlruns/1/models/m-d95a0c49c90d4065966e24ae3e6240e3/artifacts
COPY ${MODEL_DIR}/ ./model/

# 4) Données (utilisées uniquement par /retrain)
COPY adult.data .

ENV MODEL_URI=/app/model \
    MODEL_PATH=/app/model.joblib \
    DATA_PATH=/app/adult.data \
    MLFLOW_DISABLE_AGENT_HINT=1

# Utilisateur non root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
