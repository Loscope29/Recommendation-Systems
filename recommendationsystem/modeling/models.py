"""Générateurs de recommandations « produit → produits » pour une session en cours.

Tous les modèles exposent la même interface :

    model.fit(history, snapshot, ref_time)    # history = événements < ref_time UNIQUEMENT
    model.recommend(prefixes, k)               # -> np.ndarray (n, k) d'itemid, -1 si vide

Les produits du préfixe ne sont jamais recommandés (cf. sessions.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from recommendationsystem.config import (
    ALS_FACTORS,
    COVIS_ALPHA,
    COVIS_SEQ_WEIGHT,
    COVIS_TOP_N,
    EVENT_WEIGHTS,
    POPULARITY_DAYS,
    RANDOM_STATE,
)
from recommendationsystem.sessions import session_items

PREFIX_DECAY = 0.5  # poids d'un produit du préfixe = 0.5 ** (distance au dernier)


# --------------------------------------------------------------------------- utilitaires
class ItemIndex:
    """Correspondance itemid <-> indice dense."""

    def __init__(self, itemids):
        self.ids = np.unique(np.asarray(itemids, dtype=np.int64))
        self._index = pd.Index(self.ids)

    def __len__(self) -> int:
        return len(self.ids)

    def to_idx(self, itemids) -> np.ndarray:
        return self._index.get_indexer(np.asarray(itemids, dtype=np.int64))

    def to_ids(self, idx) -> np.ndarray:
        idx = np.asarray(idx)
        out = np.full(idx.shape, -1, dtype=np.int64)
        ok = idx >= 0
        out[ok] = self.ids[idx[ok]]
        return out


def event_weight(df: pd.DataFrame) -> np.ndarray:
    w = np.full(len(df), EVENT_WEIGHTS["view"])
    w[df["carted"].to_numpy()] = EVENT_WEIGHTS["addtocart"]
    w[df["bought"].to_numpy()] = EVENT_WEIGHTS["transaction"]
    return w


def prefix_matrix(prefixes, index: ItemIndex) -> sp.csr_matrix:
    """Matrice (n_positions x n_items) des poids des produits du préfixe."""
    rows, cols, vals = [], [], []
    for r, p in enumerate(prefixes):
        idx = index.to_idx(p)
        L = len(idx)
        for j, c in enumerate(idx):
            if c >= 0:
                rows.append(r)
                cols.append(c)
                vals.append(PREFIX_DECAY ** (L - 1 - j))
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(prefixes), len(index)))


def keep_top_n_per_row(m: sp.csr_matrix, n: int) -> sp.csr_matrix:
    m = m.tocsr()
    m.sum_duplicates()
    indptr, indices, data = m.indptr, m.indices, m.data
    new_ind, new_dat, new_ptr = [], [], [0]
    for r in range(m.shape[0]):
        a, b = indptr[r], indptr[r + 1]
        d = data[a:b]
        if b - a > n:
            keep = np.argpartition(-d, n)[:n]
            new_ind.append(indices[a:b][keep])
            new_dat.append(d[keep])
        else:
            new_ind.append(indices[a:b])
            new_dat.append(d)
        new_ptr.append(new_ptr[-1] + len(new_ind[-1]))
    ind = np.concatenate(new_ind) if new_ind else np.array([], dtype=np.int32)
    dat = np.concatenate(new_dat) if new_dat else np.array([], dtype=np.float32)
    return sp.csr_matrix((dat.astype(np.float32), ind, np.array(new_ptr)), shape=m.shape)


def topk_from_sparse_rows(
    scores: sp.csr_matrix, exclude: list[np.ndarray], k: int, fallback: np.ndarray
) -> np.ndarray:
    """Top-k indices par ligne d'une matrice de scores creuse, complétés par `fallback`."""
    scores = scores.tocsr()
    out = np.full((scores.shape[0], k), -1, dtype=np.int64)
    for r in range(scores.shape[0]):
        a, b = scores.indptr[r], scores.indptr[r + 1]
        ind, dat = scores.indices[a:b], scores.data[a:b]
        excl = exclude[r]
        if len(excl):
            m = ~np.isin(ind, excl)
            ind, dat = ind[m], dat[m]
        if len(ind) > k:
            part = np.argpartition(-dat, k)[:k]
            ind, dat = ind[part], dat[part]
        chosen = ind[np.argsort(-dat, kind="stable")]
        if len(chosen) < k:
            fill = fallback[~np.isin(fallback, np.concatenate([excl, chosen]))]
            chosen = np.concatenate([chosen, fill[: k - len(chosen)]])
        out[r, : len(chosen)] = chosen
    return out


def popularity_scores(history: pd.DataFrame, index: ItemIndex, ref_time, days: int) -> np.ndarray:
    recent = history[history["ts"] >= ref_time - pd.Timedelta(days=days)]
    w = recent["event"].map(EVENT_WEIGHTS).astype(float).to_numpy()
    idx = index.to_idx(recent["itemid"])
    ok = idx >= 0
    return np.bincount(idx[ok], weights=w[ok], minlength=len(index))


# --------------------------------------------------------------------------- modèles
@dataclass
class BaseRecommender:
    name: str = "base"
    exclude_unavailable: bool = False
    index: ItemIndex | None = field(default=None, repr=False)
    pop: np.ndarray | None = field(default=None, repr=False)
    allowed: np.ndarray | None = field(default=None, repr=False)

    def _fit_common(self, history, snapshot, ref_time, catalog=None):
        ids = np.concatenate([history["itemid"].unique(), np.asarray(snapshot.index)])
        if catalog is not None:
            ids = np.concatenate([ids, np.asarray(catalog)])
        index = ItemIndex(ids)
        pop = popularity_scores(history, index, ref_time, POPULARITY_DAYS)
        self._restore_common(index, pop, snapshot.reindex(index.ids))

    def _restore_common(self, index: ItemIndex, pop: np.ndarray, snapshot: pd.DataFrame):
        """État commun, reconstructible sans historique (chargement d'artefacts)."""
        self.index, self.pop, self.snapshot = index, np.asarray(pop, dtype=float), snapshot
        self.allowed = np.ones(len(self.index), dtype=bool)
        if self.exclude_unavailable:
            self.allowed &= self.snapshot["available"].to_numpy() != 0
        order = np.argsort(-self.pop, kind="stable")
        self.pop_order = order[(self.pop[order] > 0) & self.allowed[order]]

    def _exclusions(self, prefixes) -> list[np.ndarray]:
        out = []
        for p in prefixes:
            idx = self.index.to_idx(p)
            out.append(idx[idx >= 0])
        return out

    def _mask(self, scores: sp.csr_matrix) -> sp.csr_matrix:
        """Retire les produits interdits (règle métier) d'une matrice de scores."""
        if self.allowed.all():
            return scores
        return scores @ sp.diags(self.allowed.astype(np.float32))


@dataclass
class PopularityRecommender(BaseRecommender):
    """Baseline : les produits les plus populaires des 7 derniers jours, pour tout le monde."""

    name: str = "popularite"

    def fit(self, history, snapshot, ref_time, catalog=None):
        self._fit_common(history, snapshot, ref_time, catalog)
        return self

    def recommend(self, prefixes, k: int) -> np.ndarray:
        empty = sp.csr_matrix((len(prefixes), len(self.index)))
        idx = topk_from_sparse_rows(empty, self._exclusions(prefixes), k, self.pop_order)
        return self.index.to_ids(idx)


@dataclass
class CategoryPopularityRecommender(BaseRecommender):
    """Baseline métier : les produits populaires de la catégorie du dernier produit vu."""

    name: str = "popularite_categorie"

    def fit(self, history, snapshot, ref_time, catalog=None):
        self._fit_common(history, snapshot, ref_time, catalog)
        self._index_categories()
        return self

    def _index_categories(self):
        cat = self.snapshot["categoryid"].fillna(-1).astype(np.int64).to_numpy()
        self.item_cat = cat
        rows = cat.copy()
        ok = (rows >= 0) & (self.pop > 0)
        cats, inv = np.unique(rows[ok], return_inverse=True)
        self.cat_pos = {c: i for i, c in enumerate(cats)}
        self.cat_matrix = sp.csr_matrix(
            (self.pop[ok], (inv, np.flatnonzero(ok))), shape=(len(cats), len(self.index))
        )

    def recommend(self, prefixes, k: int) -> np.ndarray:
        last = self.index.to_idx([p[-1] for p in prefixes])
        rows = [self.cat_pos.get(self.item_cat[i], -1) if i >= 0 else -1 for i in last]
        rows = np.array(rows)
        valid = rows >= 0
        sel = sp.csr_matrix((len(prefixes), len(self.index)))
        if valid.any():
            pick = sp.csr_matrix(
                (np.ones(valid.sum()), (np.flatnonzero(valid), rows[valid])),
                shape=(len(prefixes), self.cat_matrix.shape[0]),
            )
            sel = pick @ self.cat_matrix
        idx = topk_from_sparse_rows(self._mask(sel), self._exclusions(prefixes), k, self.pop_order)
        return self.index.to_ids(idx)


@dataclass
class CovisitationRecommender(BaseRecommender):
    """Co-visitation de session (symétrique) + transitions ordonnées (séquentielles).

    score(i -> j) = [ Σ_sessions w_j / log2(1 + n_session) ] / pop_session(j) ** alpha
    """

    name: str = "covisitation"
    alpha: float = COVIS_ALPHA  # pénalité de popularité (0 = brut, 1 = très normalisé)
    seq_weight: float = COVIS_SEQ_WEIGHT  # poids des transitions i avant j
    max_session_items: int = 30
    top_n: int = COVIS_TOP_N

    def fit(self, history, snapshot, ref_time, catalog=None):
        self._fit_common(history, snapshot, ref_time, catalog)
        si = session_items(history)
        n = si.groupby("session_id")["itemid"].transform("size")
        si = si[(n >= 2) & (si["rank"] >= n - self.max_session_items)].copy()
        si["idx"] = self.index.to_idx(si["itemid"])
        si["w"] = event_weight(si)
        si["n"] = si.groupby("session_id")["itemid"].transform("size")
        base = si[["session_id", "idx", "rank", "w", "n"]]

        rows_all, cols_all, sym_all, seq_all = [], [], [], []
        # fusion par blocs de sessions pour borner la mémoire
        sids = base["session_id"].unique()
        for chunk in np.array_split(sids, max(1, len(sids) // 50_000)):
            b = base[base["session_id"].isin(chunk)]
            pairs = b.merge(b, on="session_id", suffixes=("_i", "_j"))
            pairs = pairs[pairs["idx_i"] != pairs["idx_j"]]
            damp = 1.0 / np.log2(1.0 + pairs["n_i"].to_numpy())
            sym = pairs["w_j"].to_numpy() * damp
            gap = (pairs["rank_j"] - pairs["rank_i"]).to_numpy()
            seq = np.where(gap > 0, pairs["w_j"].to_numpy() / np.maximum(gap, 1), 0.0)
            rows_all.append(pairs["idx_i"].to_numpy())
            cols_all.append(pairs["idx_j"].to_numpy())
            sym_all.append(sym)
            seq_all.append(seq)
        n_items = len(self.index)
        r, c = np.concatenate(rows_all), np.concatenate(cols_all)
        self.sym_raw = sp.csr_matrix((np.concatenate(sym_all), (r, c)), shape=(n_items, n_items))
        self.seq_raw = sp.csr_matrix((np.concatenate(seq_all), (r, c)), shape=(n_items, n_items))
        self.sym_raw.eliminate_zeros()
        self.seq_raw.eliminate_zeros()
        self.session_pop = np.bincount(base["idx"], minlength=n_items).astype(float)
        self._finalize()
        return self

    def _finalize(self):
        norm = sp.diags(1.0 / np.maximum(self.session_pop, 1.0) ** self.alpha)
        self.sym = keep_top_n_per_row(self.sym_raw @ norm, self.top_n)
        self.seq = keep_top_n_per_row(self.seq_raw @ norm, self.top_n)
        self.matrix = keep_top_n_per_row(self.sym + self.seq_weight * self.seq, self.top_n)

    def set_params(self, alpha=None, seq_weight=None):
        """Change alpha / seq_weight sans recompter les paires (réglage rapide)."""
        if alpha is not None:
            self.alpha = alpha
        if seq_weight is not None:
            self.seq_weight = seq_weight
        self._finalize()
        return self

    def score_matrix(self, prefixes) -> sp.csr_matrix:
        return prefix_matrix(prefixes, self.index) @ self.matrix

    def recommend(self, prefixes, k: int) -> np.ndarray:
        idx = topk_from_sparse_rows(
            self._mask(self.score_matrix(prefixes)), self._exclusions(prefixes), k, self.pop_order
        )
        return self.index.to_ids(idx)


@dataclass
class ALSRecommender(BaseRecommender):
    """Factorisation matricielle implicite (ALS) visiteur x produit, voisinage par cosinus.

    C'est le modèle « de cours ». Il est ici pour être comparé, pas parce qu'on le
    suppose meilleur : 71 % des visiteurs n'ont qu'un événement.
    """

    name: str = "als"
    factors: int = ALS_FACTORS
    regularization: float = 0.05
    iterations: int = 15
    min_item_events: int = 3

    def fit(self, history, snapshot, ref_time, catalog=None):
        import warnings

        from implicit.cpu.als import AlternatingLeastSquares
        from threadpoolctl import threadpool_limits

        self._fit_common(history, snapshot, ref_time, catalog)
        h = history.copy()
        h["idx"] = self.index.to_idx(h["itemid"])
        h["w"] = h["event"].map(EVENT_WEIGHTS).astype(float)
        users, uinv = np.unique(h["visitorid"].to_numpy(), return_inverse=True)
        ui = sp.csr_matrix((h["w"], (uinv, h["idx"])), shape=(len(users), len(self.index)))
        ui.data = np.log1p(ui.data).astype(np.float32)  # écrase les visiteurs très actifs
        with threadpool_limits(1, "blas"), warnings.catch_warnings():
            warnings.simplefilter(
                "ignore", RuntimeWarning
            )  # alerte OpenBLAS : threads déjà limités
            model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=RANDOM_STATE,
            )
            model.fit(ui, show_progress=False)
        f = np.asarray(model.item_factors, dtype=np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
        counts = np.bincount(h["idx"], minlength=len(self.index))
        self.eligible = np.flatnonzero((counts >= self.min_item_events) & self.allowed)
        self.item_factors = f
        return self

    def similarity(self, item_idx: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
        """Cosinus entre deux vecteurs d'indices (même longueur)."""
        ok = (item_idx >= 0) & (cand_idx >= 0)
        out = np.zeros(len(item_idx), dtype=np.float32)
        out[ok] = np.einsum(
            "ij,ij->i", self.item_factors[item_idx[ok]], self.item_factors[cand_idx[ok]]
        )
        return out

    def recommend(self, prefixes, k: int, chunk: int = 512) -> np.ndarray:
        P = prefix_matrix(prefixes, self.index)
        F = self.item_factors[self.eligible]
        excl = self._exclusions(prefixes)
        out = np.full((len(prefixes), k), -1, dtype=np.int64)
        for a in range(0, len(prefixes), chunk):
            v = P[a : a + chunk] @ self.item_factors  # (c, f)
            s = v @ F.T  # (c, n_eligible)
            for r in range(s.shape[0]):
                row = s[r]
                top = np.argpartition(-row, k + 10)[: k + 10]
                top = top[np.argsort(-row[top])]
                cand = self.eligible[top]
                cand = cand[~np.isin(cand, excl[a + r])][:k]
                if not np.any(v[r]):  # préfixe inconnu : popularité
                    cand = self.pop_order[~np.isin(self.pop_order, excl[a + r])][:k]
                out[a + r, : len(cand)] = cand
        return self.index.to_ids(out)
