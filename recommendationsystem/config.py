"""Configuration centrale : chemins et paramètres du protocole.

Tous les paramètres qui conditionnent un résultat chiffré sont ici, pas dans les
notebooks : un notebook qui change un seuil « en local » produit un chiffre que
personne ne peut reproduire.
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- chemins
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"
ARTIFACT_DIR = MODELS_DIR / "recommender"  # artefact servi par l'API

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

# --------------------------------------------------------------------------- données
EVENT_TYPES = ("view", "addtocart", "transaction")
# Poids d'un événement dans les matrices de co-visitation et l'ALS.
EVENT_WEIGHTS = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}

# Journées visiteur au-delà de ce volume = robots / comptes de revente.
# Choisi dans le notebook 01 (99,99e centile des journées-visiteur ≈ 142).
MAX_EVENTS_PER_VISITOR_DAY = 100

SESSION_GAP_MINUTES = 30

# --------------------------------------------------------------------------- protocole
# Découpage temporel : [début, val_start) = historique d'entraînement,
# [val_start, test_start) = validation, [test_start, fin] = test (touché une fois).
VAL_DAYS = 14
TEST_DAYS = 14

K = 10  # nombre d'emplacements du bloc « Vous aimerez aussi »
N_CANDIDATES = 50  # candidats transmis au ranker
COVIS_TOP_N = 50  # voisins conservés par produit
PREFIX_MAX_ITEMS = 5  # derniers produits de la session utilisés comme contexte
POPULARITY_DAYS = 7

# Hyperparamètres retenus — chacun est fixé par un notebook, sur la validation seule.
COVIS_ALPHA = 0.0  # notebook 04 : grille alpha x seq_weight sur la validation A
COVIS_SEQ_WEIGHT = 1.0  # notebook 04
EXCLUDE_UNAVAILABLE = False  # notebook 04 : `available` est périmé, le filtre coûte des cibles
USE_ALS_FEATURE = False  # notebook 05 : retirer l'ALS du ranker ne coûte rien (règle : ≥ 0,5 pt)
ALS_FACTORS = 128  # notebook 04 : 32 / 64 / 128 testés sur la validation A

RANDOM_STATE = 42

try:  # la console Windows (cp1252) casse les accents des logs
    import sys

    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass
