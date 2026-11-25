# Système de recommandation RetailRocket

Bloc « Vous aimerez aussi » : recommandation de produits en cours de session, pour des visiteurs
majoritairement anonymes.

## Documents

- **Rapport décisionnel** (direction) : `docs/rapport_decisionnel_recommandation.md`
- **Parcours d'apprentissage** (data scientist junior) : `docs/parcours_apprentissage.md`
- **Notebooks** 01 → 07 : de la qualité des données à la simulation d'impact business

## Commandes

| Commande | Effet |
|---|---|
| `make data` | nettoie `data/raw` → `data/processed/events.parquet` |
| `make notebooks` | exécute les notebooks 01 → 07 |
| `make train` | entraîne et exporte `models/recommender` |
| `make test` | tests sur données synthétiques |
| `make api` / `make streamlit` | lance l'API / le tableau de bord |
| `make docker-up` | API + Streamlit en conteneurs |
