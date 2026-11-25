"""Modèles, métriques, simulation et artefact."""

import json

import numpy as np
import pandas as pd
import pytest

from recommendationsystem.dataset import item_snapshot
from recommendationsystem.evaluation import bootstrap_diff, per_position_metrics, ranks
from recommendationsystem.modeling.artifacts import FILES
from recommendationsystem.modeling.models import (
    CategoryPopularityRecommender,
    CovisitationRecommender,
    PopularityRecommender,
)
from recommendationsystem.modeling.predict import RecommenderService
from recommendationsystem.sessions import build_positions, temporal_windows
from recommendationsystem.simulation import ab_test_sample_size, captured_delta_by_session


@pytest.fixture(scope="module")
def fitted(synthetic_project, events):
    props = pd.read_parquet(synthetic_project / "interim" / "item_properties.parquet")
    w = temporal_windows(events, 14, 14)
    hist = events[events.ts < w.val_start]
    snap = item_snapshot(props, w.val_start)
    pos = build_positions(events, w.val_start, w.test_start)
    models = {
        "pop": PopularityRecommender().fit(hist, snap, w.val_start),
        "cat": CategoryPopularityRecommender().fit(hist, snap, w.val_start),
        "cov": CovisitationRecommender().fit(hist, snap, w.val_start),
    }
    return models, pos


def test_ranks_and_metrics():
    recs = np.array([[5, 6, 7], [1, 2, 3], [9, 9, 9]])
    r = ranks(recs, np.array([6, 4, 9]))
    assert r.tolist() == [2, 0, 1]
    m = per_position_metrics(recs, np.array([6, 4, 9]))
    assert m.hit.tolist() == [1, 0, 1]
    assert m.mrr.tolist() == [0.5, 0, 1]


@pytest.mark.parametrize("name", ["pop", "cat", "cov"])
def test_recommendations_exclude_prefix_and_are_unique(fitted, name):
    models, pos = fitted
    recs = models[name].recommend(list(pos.prefix[:300]), 10)
    assert recs.shape == (min(300, len(pos)), 10)
    for p, r in zip(pos.prefix[:300], recs):
        r = r[r >= 0]
        assert not set(p) & set(r.tolist())
        assert len(set(r.tolist())) == len(r)


def test_covisitation_beats_popularity_on_synthetic(fitted):
    models, pos = fitted
    hit = {
        k: (ranks(m.recommend(list(pos.prefix), 10), pos.target.to_numpy()) > 0).mean()
        for k, m in models.items()
    }
    assert hit["cov"] > hit["cat"] > hit["pop"]


def test_covisitation_set_params_does_not_refit(fitted):
    models, _ = fitted
    cov = models["cov"]
    nnz = cov.sym_raw.nnz
    cov.set_params(alpha=0.5)
    assert cov.sym_raw.nnz == nnz and cov.alpha == 0.5
    cov.set_params(alpha=0.0)


def test_bootstrap_ci_contains_difference():
    pos = pd.DataFrame({"session_id": np.repeat(np.arange(200), 3)})
    rng = np.random.default_rng(0)
    a, b = rng.random(600) < 0.4, rng.random(600) < 0.3
    ci = bootstrap_diff(pos, a.astype(float), b.astype(float), n_boot=300)
    assert ci["ci_low"] <= ci["diff"] <= ci["ci_high"]


def test_ab_sample_size_grows_when_effect_shrinks():
    assert ab_test_sample_size(0.01, 0.05) > ab_test_sample_size(0.01, 0.20) > 0


def test_captured_delta_counts_only_purchases():
    res = pd.DataFrame(
        {
            "session_id": [1, 1, 2],
            "target_bought": [1, 0, 1],
            "rank_a": [1, 1, 0],
            "rank_b": [0, 0, 3],
        }
    )
    d = captured_delta_by_session(res, "a", "b", k=10)
    assert d.sum() == 0  # +1 (session 1, achat) -1 (session 2) ; la vue ne compte pas
    assert captured_delta_by_session(res, "a", None, k=10).sum() == 1


def test_artifact_is_complete_and_reloadable(trained_artifact):
    for f in FILES:
        assert (trained_artifact / f).exists(), f
    manifest = json.loads((trained_artifact / "manifest.json").read_text())
    assert manifest["features"] and "metrics_test" in manifest
    svc = RecommenderService(trained_artifact)
    some_item = int(svc.bundle.items.query("pop > 0").itemid.iloc[0])
    out = svc.recommend([some_item], k=5)
    assert out["strategy"] == "ranker_lgbm"
    assert len(out["recommendations"]) == 5
    assert some_item not in [r["itemid"] for r in out["recommendations"]]


def test_service_fallbacks(trained_artifact):
    svc = RecommenderService(trained_artifact)
    assert svc.recommend([], k=3)["strategy"] == "popularite"
    unknown = svc.recommend([123456789012], k=3)
    assert unknown["unknown_context_items"] == [123456789012]
    assert len(unknown["recommendations"]) == 3
    vid = next(iter(svc.bundle.visitors))
    assert svc.recommend([], visitorid=vid, k=3)["context_source"] == "historique_visiteur"
