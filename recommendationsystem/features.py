"""Génération de candidats et features pour le ranker (étape 2 du modèle deux-étages).

Toutes les statistiques produit sont calculées sur l'historique < ref_time : un
ranker entraîné sur la fenêtre de validation et appliqué au test voit des features
construites de la même façon, avec le même décalage temporel.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recommendationsystem.config import EVENT_WEIGHTS, N_CANDIDATES
from recommendationsystem.modeling.models import (
    ALSRecommender,
    CategoryPopularityRecommender,
    CovisitationRecommender,
    prefix_matrix,
    topk_from_sparse_rows,
)

FEATURES = [
    "covis_score",
    "covis_rank",
    "sym_last",
    "seq_last",
    "sym_prefix",
    "seq_prefix",
    "als_sim_last",
    "log_pop_7d",
    "log_pop_30d",
    "log_carts_30d",
    "log_tx_30d",
    "conv_rate",
    "log_session_pop",
    "days_since_last_event",
    "item_age_days",
    "same_cat_last",
    "same_root_last",
    "cat_pop_rank",
    "available",
    "prefix_len",
    "step",
    "returning",
]


def item_stats(history: pd.DataFrame, index, ref_time) -> pd.DataFrame:
    """Statistiques produit à `ref_time`, alignées sur `index.ids`."""
    h = history[["ts", "itemid", "event"]].copy()
    h["idx"] = index.to_idx(h["itemid"])
    h = h[h["idx"] >= 0]
    n = len(index)

    def count(mask, weights=None):
        sub = h[mask]
        w = None if weights is None else weights[mask]
        return np.bincount(sub["idx"], weights=w, minlength=n)

    w = h["event"].map(EVENT_WEIGHTS).astype(float).to_numpy()
    last7 = (h["ts"] >= ref_time - pd.Timedelta(days=7)).to_numpy()
    last30 = (h["ts"] >= ref_time - pd.Timedelta(days=30)).to_numpy()
    view = (h["event"] == "view").to_numpy()
    cart = (h["event"] == "addtocart").to_numpy()
    tx = (h["event"] == "transaction").to_numpy()
    views_all = count(view)
    carts_all = count(cart)
    first = h.groupby("idx")["ts"].min()
    last = h.groupby("idx")["ts"].max()
    stats = pd.DataFrame(
        {
            "log_pop_7d": np.log1p(count(last7, w)),
            "log_pop_30d": np.log1p(count(last30, w)),
            "log_carts_30d": np.log1p(count(last30 & cart)),
            "log_tx_30d": np.log1p(count(last30 & tx)),
            # taux de mise au panier lissé (prior bêta : 1 panier pour 40 vues)
            "conv_rate": (carts_all + 1.0) / (views_all + 40.0),
        }
    )
    days_last = np.full(n, 999.0)
    days_last[last.index] = (ref_time - last).dt.total_seconds().to_numpy() / 86400
    age = np.full(n, -1.0)
    age[first.index] = (ref_time - first).dt.total_seconds().to_numpy() / 86400
    stats["days_since_last_event"] = days_last
    stats["item_age_days"] = age
    return stats


class CandidateFeatureBuilder:
    """Assemble co-visitation + popularité de catégorie (+ ALS) en candidats et features."""

    def __init__(
        self,
        covis: CovisitationRecommender,
        catpop: CategoryPopularityRecommender,
        als: ALSRecommender | None,
        history: pd.DataFrame,
        tree: pd.DataFrame,
        ref_time,
        n_candidates: int = N_CANDIDATES,
        n_category: int = 10,
    ):
        self.covis, self.catpop, self.als = covis, catpop, als
        self.index = covis.index
        self.n_candidates, self.n_category = n_candidates, n_category
        self.stats = item_stats(history, self.index, ref_time)
        cat = covis.snapshot["categoryid"].fillna(-1).astype(np.int64).to_numpy()
        root_map = dict(zip(tree["categoryid"], tree["root_category"]))
        self.cat = cat
        self.root = np.array([root_map.get(c, -1) for c in cat], dtype=np.int64)
        self.available = covis.snapshot["available"].fillna(-1).to_numpy()
        # rang de popularité de chaque produit dans sa catégorie
        df = pd.DataFrame({"cat": cat, "pop": catpop.pop})
        self.cat_rank = df.groupby("cat")["pop"].rank(ascending=False, method="first").to_numpy()

    @classmethod
    def from_parts(
        cls, covis, catpop, stats, cat, root, available, cat_rank, n_candidates, n_category
    ):
        """Reconstruit un builder à partir d'artefacts (sans historique)."""
        self = cls.__new__(cls)
        self.covis, self.catpop, self.als = covis, catpop, None
        self.index = covis.index
        self.n_candidates, self.n_category = n_candidates, n_category
        self.stats, self.cat, self.root = stats, cat, root
        self.available, self.cat_rank = available, cat_rank
        return self

    # ------------------------------------------------------------------ candidats
    def candidates(self, prefixes) -> list[np.ndarray]:
        excl = self.covis._exclusions(prefixes)
        S = self.covis._mask(self.covis.score_matrix(prefixes))
        cov = topk_from_sparse_rows(
            S, excl, self.n_candidates - self.n_category, np.array([], dtype=np.int64)
        )
        cat_ids = self.catpop.recommend(prefixes, self.n_category)
        cat_idx = self.index.to_idx(cat_ids.ravel()).reshape(cat_ids.shape)
        out = []
        for r in range(len(prefixes)):
            c = np.concatenate([cov[r][cov[r] >= 0], cat_idx[r][cat_idx[r] >= 0]])
            _, first = np.unique(c, return_index=True)
            c = c[np.sort(first)]
            if len(c) < self.n_candidates:
                fill = self.covis.pop_order[~np.isin(self.covis.pop_order, np.r_[c, excl[r]])]
                c = np.concatenate([c, fill[: self.n_candidates - len(c)]])
            out.append(c[: self.n_candidates])
        return out

    # ------------------------------------------------------------------ features
    def build(self, positions: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Une ligne par (position, candidat). Retourne (features, group_sizes)."""
        prefixes = list(positions["prefix"])
        cands = self.candidates(prefixes)
        sizes = np.array([len(c) for c in cands])
        row = np.repeat(np.arange(len(prefixes)), sizes)
        cand = np.concatenate(cands)

        P = prefix_matrix(prefixes, self.index)
        last_idx = self.index.to_idx(positions["last_item"].to_numpy())
        L = sp.csr_matrix(
            (
                np.ones((last_idx >= 0).sum()),
                (np.flatnonzero(last_idx >= 0), last_idx[last_idx >= 0]),
            ),
            shape=P.shape,
        )

        def pick(M):
            return np.asarray(M[row, cand]).ravel().astype(np.float32)

        covis_score = pick(P @ self.covis.matrix)
        f = pd.DataFrame(
            {
                "pos": row,
                "cand_idx": cand,
                "covis_score": covis_score,
                "sym_last": pick(L @ self.covis.sym),
                "seq_last": pick(L @ self.covis.seq),
                "sym_prefix": pick(P @ self.covis.sym),
                "seq_prefix": pick(P @ self.covis.seq),
            }
        )
        f["covis_rank"] = (
            f.groupby("pos")["covis_score"].rank(ascending=False, method="first").astype(float)
        )
        f.loc[f["covis_score"] <= 0, "covis_rank"] = 999.0
        lr = last_idx[row]
        f["als_sim_last"] = self.als.similarity(lr, cand) if self.als is not None else 0.0
        for col in self.stats.columns:
            f[col] = self.stats[col].to_numpy()[cand]
        f["log_session_pop"] = np.log1p(self.covis.session_pop[cand])
        last_cat = np.where(lr >= 0, self.cat[np.maximum(lr, 0)], -2)
        last_root = np.where(lr >= 0, self.root[np.maximum(lr, 0)], -2)
        f["same_cat_last"] = ((self.cat[cand] == last_cat) & (last_cat >= 0)).astype(np.int8)
        f["same_root_last"] = ((self.root[cand] == last_root) & (last_root >= 0)).astype(np.int8)
        f["cat_pop_rank"] = np.where(f["same_cat_last"] == 1, self.cat_rank[cand], 9999.0)
        f["available"] = self.available[cand]
        f["prefix_len"] = positions["prefix"].map(len).to_numpy()[row]
        f["step"] = positions["step"].to_numpy()[row] if "step" in positions else 1
        f["returning"] = positions["returning"].to_numpy()[row] if "returning" in positions else 0
        f["itemid"] = self.index.ids[cand]
        if "target" in positions:
            tgt = positions["target"].to_numpy()[row]
            conv = positions["target_conv"].to_numpy()[row]
            # pertinence graduée : produit ensuite mis au panier/acheté = 2, consulté = 1
            f["label"] = np.where(f["itemid"].to_numpy() == tgt, 1 + conv, 0).astype(np.int8)
        return f, sizes


def candidate_recall(features: pd.DataFrame, n_positions: int) -> float:
    """Part des positions dont la cible figure parmi les candidats (plafond du ranker)."""
    return features.loc[features["label"] > 0, "pos"].nunique() / n_positions
