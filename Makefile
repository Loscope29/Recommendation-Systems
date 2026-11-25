#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = recommendationsystem
PYTHON_VERSION = 3.11.9
PYTHON_INTERPRETER = python
NOTEBOOKS = $(sort $(wildcard notebooks/0*.ipynb))

#################################################################################
# ENVIRONNEMENT                                                                 #
#################################################################################

## Installer les dépendances complètes (notebooks, entraînement, tests)
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

## Supprimer les fichiers Python compilés
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Vérifier le style (ruff)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Formater le code (ruff)
.PHONY: format
format:
	ruff check --fix
	ruff format

## Lancer les tests (données synthétiques, aucune donnée réelle requise)
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest tests -v

#################################################################################
# PIPELINE                                                                      #
#################################################################################

## Nettoyer les données brutes (data/raw -> data/processed)
.PHONY: data
data:
	$(PYTHON_INTERPRETER) -m recommendationsystem.dataset

## Entraîner et exporter le modèle servi (models/recommender)
.PHONY: train
train:
	$(PYTHON_INTERPRETER) -m recommendationsystem.modeling.train

## Entraîner sur données synthétiques (démo / CI)
.PHONY: train-synthetic
train-synthetic:
	$(PYTHON_INTERPRETER) -m recommendationsystem.modeling.train --synthetic

## Réexécuter tous les notebooks dans l'ordre (≈ 30 min)
.PHONY: notebooks
notebooks:
	$(foreach nb,$(NOTEBOOKS),jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 $(nb) &&) true

## Pipeline complet : données -> notebooks -> modèle servi
.PHONY: all
all: data notebooks train

#################################################################################
# SERVICES                                                                      #
#################################################################################

## Lancer l'API (http://localhost:8000/docs)
.PHONY: api
api:
	uvicorn api.main:app --reload --port 8000

## Lancer le tableau de bord Streamlit (http://localhost:8501)
.PHONY: streamlit
streamlit:
	streamlit run streamlit_app/app.py

## Construire et lancer API + Streamlit avec Docker Compose
.PHONY: docker-up
docker-up:
	docker compose up --build -d

## Arrêter les conteneurs
.PHONY: docker-down
docker-down:
	docker compose down

## Interface MLflow (expériences des notebooks et du pipeline)
.PHONY: mlflow
mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
