# Système de recommandation e-commerce — RetailRocket

Bloc **« Vous aimerez aussi »** : pendant qu'un visiteur navigue, quels 10 produits lui montrer pour qu'il trouve
— et mette au panier — un produit qu'il n'aurait pas trouvé seul ?

Projet complet : analyse → protocole d'évaluation → modèles → test final → simulation d'impact business →
rapport décisionnel → API, tableau de bord, Docker, CI/CD, CML.

---

## Résultats (test sur les 14 derniers jours, évalué une seule fois)

| Modèle | hit@10 | produits ensuite mis au panier | produits achetés |
|---|---|---|---|
| Popularité globale | 0,6 % | 0,9 % | 1,3 % |
| ALS (factorisation implicite) | 3,7 % | 2,5 % | 2,4 % |
| Popularité de la catégorie (règle métier) | 13,6 % | 12,1 % | 8,6 % |
| Co-visitation de session | 26,3 % | 22,1 % | 22,1 % |
| **Ranker LightGBM (deux étages)** | **30,6 %** | **25,6 %** | **25,0 %** |

*hit@10 : le prochain produit **nouveau** consulté par le visiteur figurait dans le bloc de 10.*
Ranker − co-visitation : **+4,3 pts**, IC 95 % [4,0 ; 4,6] (bootstrap par session) ; significatif aussi sur les
achats (+2,9 pts, IC [1,2 ; 4,8]). Écart validation → test < 1 point.

**Impact business simulé** (notebook 07) : **+0,84 % d'achats** vs la règle de catégorie (P10–P90 : 0,37 – 1,42 %),
≈ 30 achats/mois. L'incertitude porte sur l'incrémentalité, qu'un A/B test doit mesurer — et qui doit être jugé
**au niveau du bloc** (2 à 19 jours) : sur les achats globaux, il faudrait plus de 5 000 jours.

→ Synthèse pour la direction : [docs/rapport_decisionnel_recommandation.md](docs/rapport_decisionnel_recommandation.md)

---

## Pourquoi ce modèle et pas un autre

| Constat (notebooks 01–02) | Décision |
|---|---|
| 71 % des visiteurs n'ont qu'un événement ; 11 % des acheteurs ont un historique | recommandation **par session**, pas par profil — l'ALS est testée et fait 4× moins bien qu'une règle métier |
| 68 % des paniers portent sur un produit déjà vu dans la session | cible = **prochain produit nouveau** ; les produits vus ne comptent jamais comme succès |
| 74 % des transitions restent dans la même catégorie | baseline métier « populaires de la catégorie », et feature du ranker |
| 129 comptes à très fort volume = 14 % des achats | retirés (filtre par journée, causal) ; segment traité à part |
| `available = 0` sur 6 % de produits pourtant achetés | pas de filtre dur ; simple feature |

**Architecture du modèle** : 50 candidats (40 voisins de co-visitation symétrique + séquentielle, 10 populaires
de la catégorie) re-classés par **LightGBM LambdaRank** (21 features ; pertinence 2 si le produit est mis au panier,
1 s'il est seulement consulté). L'ALS a été retirée du ranker par une règle d'ablation fixée à l'avance.

## Protocole

- Découpage **temporel** : historique → validation 14 j (coupée A/B **par visiteur**) → test 14 j.
- Tout réglage (co-visitation, filtre, features, nombre d'itérations) est fixé sur la validation ; le test n'est
  touché qu'au notebook 06. Les propriétés produits sont lues au dernier instantané **antérieur** à la décision.
- Chaque fichier écrit est relu et vérifié par assertion (positions, résultats, modèle sauvegardé, artefact servi).

---

## Notebooks

| # | Notebook | Question |
|---|---|---|
| 01 | [qualité des données et nettoyage](notebooks/01_qualite_donnees_nettoyage.ipynb) | que faut-il corriger, et pourquoi ? |
| 02 | [analyse exploratoire](notebooks/02_analyse_exploratoire.ipynb) | quelles décisions de modélisation les données imposent-elles ? |
| 03 | [protocole et baselines](notebooks/03_protocole_baselines.ipynb) | comment mesurer, et quelle barre franchir ? |
| 04 | [modèles candidats](notebooks/04_modeles_candidats.ipynb) | co-visitation vs ALS, réglage, filtre `available` |
| 05 | [ranker LightGBM](notebooks/05_ranker_lightgbm.ipynb) | deux étages, importance, ablations |
| 06 | [évaluation finale (test)](notebooks/06_evaluation_finale_test.ipynb) | résultats, IC, stabilité, segments, sensibilité à K |
| 07 | [simulation d'impact business](notebooks/07_simulation_impact_business.ipynb) | du score hors ligne à l'impact réel ; recommandations |

---

## Démarrage

Données : [RetailRocket e-commerce dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
(`events.csv`, `item_properties_part1.csv`, `item_properties_part2.csv`, `category_tree.csv`) dans `data/raw/`.

```bash
make requirements        # environnement complet (Python 3.11)
make data                # nettoyage -> data/processed/events.parquet
make notebooks           # exécute 01 -> 07 (~30 min)
make train               # entraîne et exporte models/recommender (~6 min)
make test                # 30 tests, sur données synthétiques
make api                 # http://localhost:8000/docs
make streamlit           # http://localhost:8501
make docker-up           # API + Streamlit en conteneurs
make mlflow              # expériences suivies
```

Sans les données réelles : `make train-synthetic` construit un modèle de démonstration (sans valeur métier).

### API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/recommend` | `{"items": [...], "visitorid": null, "k": 10}` → produits recommandés, avec la raison |
| `GET` | `/similar/{itemid}` | bloc d'une fiche produit |
| `GET` | `/popular?k=&categoryid=` | populaires (7 jours), repli sans contexte |
| `GET` | `/health`, `/model/info` | état, version, métriques de test |

Latence mesurée : ~50 ms (p50), ~65 ms (p95) par requête, artefact de 36 Mo.

### Tableau de bord Streamlit

Démo interactive d'une session, performances avec intervalles de confiance et courbe en K, **simulateur d'impact**
(incrémentalité, visibilité, nombre d'emplacements) et calculateur de durée d'A/B test.

---

## Industrialisation

| Élément | Fichier | Rôle |
|---|---|---|
| CI | `.github/workflows/ci.yaml` | ruff, tests, pipeline d'entraînement synthétique de bout en bout |
| CD | `.github/workflows/cd.yaml` | build des images, **smoke test** de l'API conteneurisée, push Docker Hub |
| CML | `.github/workflows/cml.yaml` | réentraîne à chaque PR et publie les métriques de test en commentaire (données Kaggle si secrets `KAGGLE_USERNAME`/`KAGGLE_KEY`, sinon synthétiques — signalé) |
| Docker | `Dockerfile`, `Dockerfile.streamlit`, `docker-compose.yml` | images minimales (`requirements-serve.txt`), utilisateur non-root, healthcheck |
| Suivi | MLflow (`mlflow.db`) | validation B, test final, pipeline |

Secrets attendus : `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` (CD) ; `KAGGLE_USERNAME`, `KAGGLE_KEY` (CML, facultatifs).
Les workflows supposent que **ce dossier est la racine du dépôt GitHub**.

---

## Organisation

```
├── api/                        FastAPI (main.py, schemas.py)
├── streamlit_app/app.py        tableau de bord
├── recommendationsystem/       code partagé par notebooks, pipeline, API
│   ├── config.py               chemins, protocole, hyperparamètres retenus (et notebook qui les fixe)
│   ├── dataset.py              nettoyage, sessions, instantanés produits sans fuite
│   ├── sessions.py             fenêtres temporelles, positions d'évaluation
│   ├── features.py             candidats et features du ranker
│   ├── evaluation.py           hit/MRR/NDCG, couverture, bootstrap par session
│   ├── simulation.py           impact business, taille d'échantillon A/B
│   ├── synthetic.py            jeu synthétique (tests, CI, démo)
│   ├── pipeline.py, tracking.py, plots.py
│   └── modeling/               models.py, ranker.py, train.py, artifacts.py, predict.py
├── notebooks/                  01 → 07
├── models/recommender/         artefact servi (manifest, matrices, ranker)
├── reports/metrics/            métriques JSON produites par les notebooks et le pipeline
├── reports/figures/            graphiques des notebooks
├── docs/                       rapport décisionnel, parcours d'apprentissage
└── tests/                      données, modèles, API
```

## Limites

- Données de 2015, propriétés hachées ; la propriété `790` est un **indicateur de prix d'échelle inconnue**,
  utilisé uniquement en valeur relative.
- Évaluation hors ligne : elle mesure ce que le visiteur a fait *sans* le nouveau bloc (biais d'exposition).
  Seul l'A/B test proposé mesure l'effet causal.
- Plafond : la cible n'est parmi les 50 candidats que dans 41 % des cas ; c'est le premier levier d'amélioration.
