"""Orchestration partagée par les notebooks, le script d'entraînement et la CML."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from recommendationsystem.config import (
    EXCLUDE_UNAVAILABLE,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    USE_ALS_FEATURE,
)
from recommendationsystem.dataset import item_snapshot
from recommendationsystem.features import CandidateFeatureBuilder
from recommendationsystem.modeling.models import (
    ALSRecommender,
    CategoryPopularityRecommender,
    CovisitationRecommender,
    PopularityRecommender,
)


@dataclass
class Data:
    events: pd.DataFrame
    props: pd.DataFrame
    tree: pd.DataFrame


def load_data(processed_dir=PROCESSED_DATA_DIR, interim_dir=INTERIM_DATA_DIR) -> Data:
    return Data(
        events=pd.read_parquet(processed_dir / "events.parquet"),
        props=pd.read_parquet(interim_dir / "item_properties.parquet"),
        tree=pd.read_parquet(interim_dir / "category_tree.parquet"),
    )


@dataclass
class Generators:
    ref_time: pd.Timestamp
    history: pd.DataFrame
    snapshot: pd.DataFrame
    popularity: PopularityRecommender
    category: CategoryPopularityRecommender
    covis: CovisitationRecommender
    als: ALSRecommender | None
    builder: CandidateFeatureBuilder


def fit_generators(
    data: Data,
    ref_time: pd.Timestamp,
    with_als: bool = USE_ALS_FEATURE,
    exclude_unavailable: bool = EXCLUDE_UNAVAILABLE,
) -> Generators:
    """Ajuste tous les générateurs sur les événements **strictement antérieurs** à ref_time."""
    history = data.events[data.events["ts"] < ref_time]
    snapshot = item_snapshot(data.props, ref_time)
    kw = {"exclude_unavailable": exclude_unavailable}
    pop = PopularityRecommender(**kw).fit(history, snapshot, ref_time)
    cat = CategoryPopularityRecommender(**kw).fit(history, snapshot, ref_time)
    cov = CovisitationRecommender(**kw).fit(history, snapshot, ref_time)
    als = ALSRecommender(**kw).fit(history, snapshot, ref_time) if with_als else None
    builder = CandidateFeatureBuilder(cov, cat, als, history, data.tree, ref_time)
    return Generators(ref_time, history, snapshot, pop, cat, cov, als, builder)
