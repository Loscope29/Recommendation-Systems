# Image API — FastAPI + modèle de recommandation
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    ARTIFACT_DIR=/app/models/recommender

WORKDIR /app

# libgomp1 : runtime OpenMP requis par LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY recommendationsystem/ recommendationsystem/
COPY api/ api/
COPY models/ models/

# Sans artefact entraîné sur les vraies données, on construit un modèle de démonstration
# sur données synthétiques (les recommandations n'ont alors aucune valeur métier).
RUN test -f models/recommender/manifest.json \
    || python -m recommendationsystem.modeling.train --synthetic --metrics-dir /tmp/metrics

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
