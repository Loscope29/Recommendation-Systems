from pydantic import BaseModel, ConfigDict, Field


class RecommendRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"items": [355908, 248676], "visitorid": None, "k": 10}}
    )

    items: list[int] = Field(
        default_factory=list,
        max_length=200,
        description="Produits consultés dans la session, du plus ancien au plus récent.",
    )
    visitorid: int | None = Field(
        default=None, ge=0, description="Identifiant visiteur (facultatif)."
    )
    k: int = Field(default=10, ge=1, le=50, description="Nombre de produits à recommander.")


class Recommendation(BaseModel):
    rank: int
    itemid: int
    score: float
    categoryid: int
    reason: str


class RecommendResponse(BaseModel):
    strategy: str = Field(description="ranker_lgbm, ou popularite si aucun contexte.")
    context: list[int] = Field(description="Produits réellement utilisés comme contexte.")
    context_source: str | None = None
    unknown_context_items: list[int] = Field(default_factory=list)
    recommendations: list[Recommendation]
    latency_ms: float


class PopularResponse(BaseModel):
    categoryid: int | None
    recommendations: list[Recommendation]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    trained_until: str | None = None
    n_items: int | None = None


class ModelInfoResponse(BaseModel):
    model_version: str
    trained_until: str
    k: int
    n_items: int
    n_visitors: int
    n_iterations: int
    features: list[str]
    metrics_test: dict
