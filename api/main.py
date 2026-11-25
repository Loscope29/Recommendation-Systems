"""API de recommandation « Vous aimerez aussi ».

uvicorn api.main:app --port 8000
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PopularResponse,
    RecommendRequest,
    RecommendResponse,
)
from recommendationsystem.config import ARTIFACT_DIR
from recommendationsystem.modeling.predict import RecommenderService

service: RecommenderService | None = None


def artifact_dir() -> Path:
    return Path(os.getenv("ARTIFACT_DIR", str(ARTIFACT_DIR)))


def load_service() -> RecommenderService | None:
    global service
    try:
        service = RecommenderService(artifact_dir())
        logger.info(f"Modèle chargé : version {service.manifest.get('version')}")
    except FileNotFoundError as e:
        logger.error(f"Artefact introuvable : {e}")
        service = None
    return service


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_service()
    yield


app = FastAPI(
    title="RetailRocket — API de recommandation",
    description="""
Recommande les produits à afficher dans le bloc **« Vous aimerez aussi »** pendant la navigation.

**Modèle** : deux étages — candidats par co-visitation de session et popularité de catégorie,
re-classés par un LightGBM LambdaRank. Fonctionne pour un visiteur **anonyme dès le premier produit vu**.

**Performance sur le test (14 jours, touché une fois)** : `GET /model/info`.

Les produits déjà présents dans la session ne sont jamais recommandés.
""",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _require_service() -> RecommenderService:
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Le modèle n'est pas chargé (artefact absent).",
        )
    return service


@app.get("/", tags=["Info"])
def root():
    return {
        "service": "RetailRocket Recommendation API",
        "status": "online",
        "documentation": "/docs",
        "health_check": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    if service is None:
        return HealthResponse(status="unhealthy", model_loaded=False)
    m = service.manifest
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_version=m.get("version"),
        trained_until=m.get("trained_until"),
        n_items=m.get("n_items"),
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Info"])
def model_info():
    m = _require_service().manifest
    return ModelInfoResponse(
        model_version=m["version"],
        trained_until=m["trained_until"],
        k=m["k"],
        n_items=m["n_items"],
        n_visitors=m["n_visitors"],
        n_iterations=m["n_iterations"],
        features=m["features"],
        metrics_test=m["metrics_test"],
    )


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommandation"])
def recommend(req: RecommendRequest):
    """Recommandations pour une session en cours (et/ou un visiteur connu)."""
    svc = _require_service()
    return svc.recommend(req.items, visitorid=req.visitorid, k=req.k)


@app.get("/similar/{itemid}", response_model=RecommendResponse, tags=["Recommandation"])
def similar(itemid: int, k: int = Query(10, ge=1, le=50)):
    """Produits à afficher sur la fiche d'un produit (session réduite à ce produit)."""
    return _require_service().recommend([itemid], k=k)


@app.get("/popular", response_model=PopularResponse, tags=["Recommandation"])
def popular(k: int = Query(10, ge=1, le=50), categoryid: int | None = None):
    """Produits populaires (7 derniers jours), éventuellement dans une catégorie."""
    return PopularResponse(
        categoryid=categoryid, recommendations=_require_service().popular(k, categoryid)
    )
