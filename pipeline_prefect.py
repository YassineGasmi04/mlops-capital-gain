"""Orchestration du pipeline ML avec Prefect.

Tasks : installation des dépendances, formatage, qualité, sécurité, tests unitaires,
préparation des données, entraînement, sauvegarde, chargement, évaluation, prédiction.
Les tasks ML font appel aux fonctions du fichier main.py.

Flows :
    python pipeline_prefect.py --flow all        # code + données + modèle + prédiction
    python pipeline_prefect.py --flow code       # formatage, qualité, sécurité, tests
    python pipeline_prefect.py --flow train      # préparation + entraînement (+ sauvegarde)
    python pipeline_prefect.py --flow evaluate   # chargement du modèle + évaluation
    python pipeline_prefect.py --flow predict    # chargement du modèle + prédiction
    python pipeline_prefect.py --flow api        # lance l'API FastAPI
    python pipeline_prefect.py --flow docker     # build + lancement + test du conteneur
    python pipeline_prefect.py --flow cd         # build + test + tag + push Docker Hub + run

Variables d'environnement (Atelier 6) :
    IMAGE_NAME      nom de l'image (prenom_nom_classe_mlops)
    DOCKERHUB_USER  identifiant Docker Hub (faire « docker login » avant le flow cd)
    IMAGE_TAG       tag de l'image (défaut : latest)
"""

import argparse
import os
import subprocess  # nosec B404 : commandes fixes, sans entrée utilisateur
import sys
import time
import urllib.request

from prefect import flow, get_run_logger, task

import main
import model_pipeline

PYTHON = sys.executable
FICHIERS_PROJET = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DOSSIER_TESTS = "tests"

# ------------------------------------------------------------ Atelier 6 : Docker
IMAGE_NAME = os.getenv("IMAGE_NAME", "yassine_gasmi_classe_mlops")
IMAGE_TAG = os.getenv("IMAGE_TAG", "latest")
DOCKERHUB_USER = os.getenv("DOCKERHUB_USER", "")
NOM_CONTENEUR = "api-capital-gain"
PORT_API = 8000


def _run(commande):
    """Exécute une commande, affiche sa sortie et lève une erreur si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(commande))
    resultat = subprocess.run(  # nosec B603 : liste d'arguments fixe, pas de shell
        commande, capture_output=True, text=True, check=False
    )
    if resultat.stdout.strip():
        logger.info(resultat.stdout.strip())
    if resultat.returncode != 0:
        logger.error(resultat.stderr.strip())
        raise RuntimeError(f"Échec de la commande : {' '.join(commande)}")
    return resultat.stdout


# ---------------------------------------------------------------- tasks : code
@task(name="fetch-project")
def fetch_project():
    """Récupère la dernière version du projet depuis le dépôt GitHub (git pull)."""
    if not os.path.isdir(".git"):
        get_run_logger().warning("Pas de dépôt git ici : récupération ignorée.")
        return
    _run(["git", "pull", "--ff-only"])
    get_run_logger().info("Projet à jour avec le dépôt distant.")


@task(name="install-dependencies")
def install_dependencies():
    """Installe les bibliothèques listées dans requirements.txt."""
    _run([PYTHON, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    get_run_logger().info("Dépendances installées.")


@task(name="format-code")
def format_code():
    """Formate le code avec black (uniquement les fichiers du projet)."""
    _run([PYTHON, "-m", "black", "--line-length", "100", *FICHIERS_PROJET, DOSSIER_TESTS])
    get_run_logger().info("Code formaté.")


@task(name="code-quality")
def check_quality():
    """Vérifie la qualité du code avec flake8 et pylint."""
    _run([PYTHON, "-m", "flake8", *FICHIERS_PROJET])
    _run([PYTHON, "-m", "pylint", *FICHIERS_PROJET])
    get_run_logger().info("Qualité du code vérifiée.")


@task(name="code-security")
def check_security():
    """Analyse la sécurité du code avec bandit (sévérité moyenne et haute)."""
    _run([PYTHON, "-m", "bandit", "-ll", "-q", *FICHIERS_PROJET])
    get_run_logger().info("Aucune faille de sécurité moyenne ou haute.")


@task(name="unit-tests")
def run_tests():
    """Exécute les tests unitaires avec pytest."""
    _run([PYTHON, "-m", "pytest", "-q", DOSSIER_TESTS])
    get_run_logger().info("Tests unitaires réussis.")


# ---------------------------------------------------------- tasks : données / modèle
@task(name="prepare-data")
def prepare_data():
    """Prépare les données (appel à main.etape_prepare)."""
    return main.etape_prepare(main.CHEMIN_DONNEES)


@task(name="train-model")
def train_model(X_train, y_train):
    """Entraîne le modèle (appel à main.etape_train)."""
    return main.etape_train(X_train, y_train)


@task(name="save-model")
def save_model(modele):
    """Sauvegarde le modèle (appel à main.etape_save)."""
    return main.etape_save(modele, main.CHEMIN_MODELE)


@task(name="load-model")
def load_model():
    """Charge le modèle sauvegardé (appel à main.etape_load)."""
    return main.etape_load(main.CHEMIN_MODELE)


@task(name="evaluate-model")
def evaluate_model(modele, X_test, y_test):
    """Évalue le modèle (appel à main.etape_evaluate)."""
    resultats = main.etape_evaluate(modele, X_test, y_test)
    get_run_logger().info("Accuracy sur le test : %.3f", resultats["accuracy"])
    run_id = model_pipeline.track_experiment(modele, resultats)
    get_run_logger().info("Run MLflow enregistré : %s", run_id)
    return resultats


@task(name="predict")
def make_prediction(modele):
    """Prédit pour un profil exemple (appel à main.etape_predict)."""
    return main.etape_predict(modele)


# ---------------------------------------------------------------------- flows
@flow(name="code", log_prints=True)
def flow_code():
    """Dépendances, formatage, qualité, sécurité et tests unitaires."""
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train", log_prints=True)
def flow_train():
    """Préparation des données, entraînement et sauvegarde du modèle."""
    X_train, X_test, y_train, y_test = prepare_data()
    modele = train_model(X_train, y_train)
    save_model(modele)
    evaluate_model(modele, X_test, y_test)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Chargement du modèle sauvegardé et évaluation."""
    _, X_test, _, y_test = prepare_data()
    modele = load_model()
    return evaluate_model(modele, X_test, y_test)


@flow(name="predict", log_prints=True)
def flow_predict():
    """Chargement du modèle sauvegardé et prédiction."""
    return make_prediction(load_model())


@flow(name="all", log_prints=True)
def flow_all():
    """Pipeline complet : code, puis préparation, entraînement, sauvegarde,
    évaluation et prédiction."""
    flow_code()
    X_train, X_test, y_train, y_test = prepare_data()
    modele = train_model(X_train, y_train)
    save_model(modele)
    resultats = evaluate_model(modele, X_test, y_test)
    make_prediction(modele)
    return resultats


@task(name="launch-api")
def launch_api():
    """Démarre l'API FastAPI (reste active jusqu'à Ctrl+C)."""
    get_run_logger().info("API disponible sur http://127.0.0.1:8000/docs")
    subprocess.run(  # nosec B603 : liste d'arguments fixe, pas de shell
        [PYTHON, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"],
        check=False,
    )


@flow(name="api", log_prints=True)
def flow_api():
    """Lance l'API FastAPI."""
    launch_api()


@task(name="launch-mlflow")
def launch_mlflow():
    """Démarre l'interface MLflow (reste active jusqu'à Ctrl+C)."""
    get_run_logger().info("Interface MLflow : http://127.0.0.1:5000")
    subprocess.run(  # nosec B603 : liste d'arguments fixe, pas de shell
        [PYTHON, "-m", "mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db",
         "--host", "0.0.0.0", "--port", "5000"],
        check=False,
    )


@flow(name="mlflow", log_prints=True)
def flow_mlflow():
    """Lance l'interface MLflow."""
    launch_mlflow()


# ------------------------------------------------------- tasks : Docker (Atelier 6)
def _image_locale():
    return f"{IMAGE_NAME}:{IMAGE_TAG}"


def _image_hub():
    if not DOCKERHUB_USER:
        raise ValueError("Définir DOCKERHUB_USER (identifiant Docker Hub).")
    return f"{DOCKERHUB_USER}/{IMAGE_NAME}:{IMAGE_TAG}"


@task(name="docker-build")
def docker_build():
    """Construit l'image Docker à partir du Dockerfile."""
    _run(["docker", "build", "-t", _image_locale(), "."])
    _run(["docker", "images", IMAGE_NAME])
    get_run_logger().info("Image construite : %s", _image_locale())
    return _image_locale()


@task(name="docker-run")
def docker_run(image):
    """(Re)lance le conteneur en arrière-plan sur le port 8000."""
    subprocess.run(  # nosec B603 B607 : arguments fixes
        ["docker", "rm", "-f", NOM_CONTENEUR], capture_output=True, check=False
    )
    _run(["docker", "run", "-d", "--name", NOM_CONTENEUR,
          "-p", f"{PORT_API}:8000", image])
    get_run_logger().info("API : http://127.0.0.1:%s/docs  |  UI : /ui", PORT_API)


@task(name="docker-test", retries=2, retry_delay_seconds=5)
def docker_test():
    """Vérifie que le conteneur répond et que le modèle est chargé."""
    url = f"http://127.0.0.1:{PORT_API}"
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as rep:  # nosec B310
                etat = rep.read().decode()
            break
        except OSError:
            time.sleep(2)
    else:
        raise RuntimeError("Le conteneur ne répond pas sur /health.")
    if '"modele_charge":true' not in etat.replace(" ", ""):
        raise RuntimeError(f"Modèle non chargé dans le conteneur : {etat}")
    requete = urllib.request.Request(  # nosec B310 : URL locale fixe
        f"{url}/predict",
        data=b'{"education_groupe":"4-Bachelors","tranche_age":"36-45",'
        b'"occupation":"Exec-managerial","workclass":"Private",'
        b'"est_marie":1,"hours-per-week":45}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(requete, timeout=10) as rep:  # nosec B310
        resultat = rep.read().decode()
    get_run_logger().info("Test /predict : %s", resultat)
    return resultat


@task(name="docker-tag")
def docker_tag(image):
    """Tague l'image locale avec le nom Docker Hub (utilisateur/image:tag)."""
    cible = _image_hub()
    _run(["docker", "tag", image, cible])
    return cible


@task(name="docker-push")
def docker_push(image_hub):
    """Pousse l'image sur Docker Hub (nécessite « docker login » au préalable)."""
    _run(["docker", "push", image_hub])
    get_run_logger().info("Image publiée : https://hub.docker.com/r/%s",
                          image_hub.split(":")[0])


@flow(name="docker", log_prints=True)
def flow_docker():
    """Construit l'image, lance le conteneur et teste l'API."""
    image = docker_build()
    docker_run(image)
    docker_test()


@flow(name="cd", log_prints=True)
def flow_cd():
    """Déploiement continu : build, lancement + test, tag, push sur Docker Hub."""
    image = docker_build()
    docker_run(image)
    docker_test()
    image_hub = docker_tag(image)
    docker_push(image_hub)


FLOWS = {
    "docker": flow_docker,
    "cd": flow_cd,
    "all": flow_all,
    "api": flow_api,
    "mlflow": flow_mlflow,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML orchestré avec Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all", help="flow à exécuter")
    FLOWS[parser.parse_args().flow]()
