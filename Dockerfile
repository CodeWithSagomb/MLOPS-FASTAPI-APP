# 1. Image de base : Python 3.11 version légère (slim)
FROM python:3.11-slim

# 2. On définit le dossier de travail dans le conteneur
WORKDIR /code

# 3. Optimisation du cache : On copie d'abord les requirements
# Si tu changes ton code mais pas tes libs, Docker ne réinstallera pas tout.
COPY ./requirements.txt /code/requirements.txt

# 4. Installation des dépendances
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# 5. Copie du code de l'application et des modèles
COPY ./app /code/app
COPY ./models /code/models

# 6. Commande de démarrage
# On écoute sur 0.0.0.0 (toutes les IPs) car on est dans un conteneur
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]