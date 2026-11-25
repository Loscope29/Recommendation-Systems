"""Export / chargement de l'artefact servi par l'API.

Format volontairement explicite (pas de pickle) : on peut ouvrir chaque fichier et
vérifier ce qu'il contient.

    models/recommender/
      manifest.json        version, date de coupure, features, métriques de test
      items.parquet        une ligne par produit (index dense) : catégorie, stats, popularité
      covis_matrix.npz     co-visitation combinée (CSR, top-N voisins)
      covis_sym.npz        co-visitation symétrique
      covis_seq.npz        transitions ordonnées
      ranker.txt           modèle LightGBM
      visitors.parquet     derniers produits vus des visiteurs récents (contexte d'un visiteur connu)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd
import scipy.sparse as sp

from recommendationsystem.config import N_CANDIDATES, PREFIX_MAX_ITEMS
from recommendationsystem.features import CandidateFeatureBuilder
from recommendationsystem.modeling.models import (
    CategoryPopularityRecommender,
    CovisitationRecommender,
    ItemIndex,
)
from recommendationsystem.modeling.ranker import LGBMRanker

FILES = [
    "manifest.json",
    "items.parquet",
    "covis_matrix.npz",
    "covis_sym.npz",
    "covis_seq.npz",
    "ranker.txt",
    "visitors.parquet",
]


def recent_visitor_history(
    events: pd.DataFrame, ref_time, days: int = 30, n_items: int = PREFIX_MAX_ITEMS
) -> pd.DataFrame:
    """Derniers produits distincts des visiteurs actifs sur les `days` derniers jours."""
    recent = events[events["ts"] >= ref_time - pd.Timedelta(days=days)]
    last = (
        recent.sort_values("ts")
        .drop_duplicates(["visitorid", "itemid"], keep="last")
        .groupby("visitorid")
        .tail(n_items)
    )
    return last[["visitorid", "itemid", "ts"]].reset_index(drop=True)


def export(gen, ranker: LGBMRanker, out_dir: Path, manifest: dict, visitors: pd.DataFrame) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b, cov = gen.builder, gen.covis
    items = pd.DataFrame(
        {
            "itemid": cov.index.ids,
            "categoryid": b.cat,
            "root_category": b.root,
            "available": cov.snapshot["available"].to_numpy(),
            "pop": cov.pop,
            "session_pop": cov.session_pop,
            "cat_rank": b.cat_rank,
            **{c: b.stats[c].to_numpy() for c in b.stats.columns},
        }
    )
    items.to_parquet(out_dir / "items.parquet", index=False)
    sp.save_npz(out_dir / "covis_matrix.npz", cov.matrix.tocsr())
    sp.save_npz(out_dir / "covis_sym.npz", cov.sym.tocsr())
    sp.save_npz(out_dir / "covis_seq.npz", cov.seq.tocsr())
    ranker.save(out_dir / "ranker.txt")
    visitors.to_parquet(out_dir / "visitors.parquet", index=False)
    manifest = {
        **manifest,
        "features": ranker.features,
        "n_candidates": b.n_candidates,
        "n_category": b.n_category,
        "covis": {"alpha": cov.alpha, "seq_weight": cov.seq_weight, "top_n": cov.top_n},
        "stats_columns": list(b.stats.columns),
        "n_items": len(items),
        "n_visitors": int(visitors["visitorid"].nunique()),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


@dataclass
class Bundle:
    manifest: dict
    builder: CandidateFeatureBuilder
    ranker: LGBMRanker
    items: pd.DataFrame
    visitors: dict  # visitorid -> tuple(itemid, ...) du plus ancien au plus récent


def load(art_dir: Path) -> Bundle:
    art_dir = Path(art_dir)
    missing = [f for f in FILES if not (art_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"artefact incomplet dans {art_dir} : {missing}")
    manifest = json.loads((art_dir / "manifest.json").read_text())
    items = pd.read_parquet(art_dir / "items.parquet")
    index = ItemIndex(items["itemid"].to_numpy())
    assert (index.ids == items["itemid"].to_numpy()).all(), (
        "items.parquet doit être trié par itemid"
    )
    snapshot = items.set_index("itemid")[["categoryid", "available"]]

    cov = CovisitationRecommender(**manifest["covis"])
    cov._restore_common(index, items["pop"].to_numpy(), snapshot)
    cov.matrix = sp.load_npz(art_dir / "covis_matrix.npz").tocsr()
    cov.sym = sp.load_npz(art_dir / "covis_sym.npz").tocsr()
    cov.seq = sp.load_npz(art_dir / "covis_seq.npz").tocsr()
    cov.session_pop = items["session_pop"].to_numpy()

    cat = CategoryPopularityRecommender()
    cat._restore_common(index, items["pop"].to_numpy(), snapshot)
    cat._index_categories()

    builder = CandidateFeatureBuilder.from_parts(
        cov,
        cat,
        stats=items[manifest["stats_columns"]].reset_index(drop=True),
        cat=items["categoryid"].to_numpy(),
        root=items["root_category"].to_numpy(),
        available=items["available"].fillna(-1).to_numpy(),
        cat_rank=items["cat_rank"].to_numpy(),
        n_candidates=manifest.get("n_candidates", N_CANDIDATES),
        n_category=manifest.get("n_category", 10),
    )
    ranker = LGBMRanker.load(art_dir / "ranker.txt", manifest["features"])
    v = pd.read_parquet(art_dir / "visitors.parquet").sort_values("ts")
    visitors = v.groupby("visitorid", sort=False)["itemid"].agg(tuple).to_dict()
    return Bundle(manifest, builder, ranker, items, visitors)
