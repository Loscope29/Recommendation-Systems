"""Métriques hors ligne pour une liste de K recommandations et une cible unique.

- hit@K     : la cible est dans la liste (≈ « le visiteur aurait vu le produit qu'il a choisi »)
- mrr@K     : 1 / rang de la cible (0 si absente)
- ndcg@K    : 1 / log2(rang + 1)
- *_conv    : même métrique restreinte aux positions dont la cible est ensuite mise au
              panier ou achetée — c'est la métrique qui porte la valeur business.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ranks(recs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Rang 1-indexé de la cible dans chaque liste, 0 si absente."""
    match = recs == np.asarray(targets)[:, None]
    found = match.any(axis=1)
    r = match.argmax(axis=1) + 1
    return np.where(found, r, 0)


def per_position_metrics(recs: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    r = ranks(recs, targets)
    hit = (r > 0).astype(float)
    with np.errstate(divide="ignore"):
        mrr = np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)
        ndcg = np.where(r > 0, 1.0 / np.log2(r + 1.0), 0.0)
    return pd.DataFrame({"rank": r, "hit": hit, "mrr": mrr, "ndcg": ndcg})


def summarize(positions: pd.DataFrame, recs: np.ndarray, k: int | None = None) -> dict:
    k = k or recs.shape[1]
    m = per_position_metrics(recs[:, :k], positions["target"].to_numpy())
    conv = positions["target_conv"].to_numpy() == 1
    bought = positions["target_bought"].to_numpy() == 1
    return {
        f"hit@{k}": m["hit"].mean(),
        f"mrr@{k}": m["mrr"].mean(),
        f"ndcg@{k}": m["ndcg"].mean(),
        f"hit@{k}_conv": m.loc[conv, "hit"].mean() if conv.any() else np.nan,
        f"hit@{k}_achat": m.loc[bought, "hit"].mean() if bought.any() else np.nan,
        "n_positions": len(positions),
        "n_conv": int(conv.sum()),
    }


def catalog_metrics(recs: np.ndarray, popularity: pd.Series, n_catalog: int) -> dict:
    """Couverture et biais de popularité des listes servies.

    `popularity` : série itemid -> score de popularité (historique uniquement).
    """
    flat = recs[recs >= 0]
    top1pct = set(popularity.sort_values(ascending=False).index[: max(1, len(popularity) // 100)])
    return {
        "coverage": len(np.unique(flat)) / n_catalog,
        "share_top1pct": float(np.isin(flat, list(top1pct)).mean()),
    }


def bootstrap_diff(
    positions: pd.DataFrame,
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """IC à 95 % de mean(a) - mean(b), rééchantillonnage **par session** (positions corrélées)."""
    rng = np.random.default_rng(seed)
    sess = positions["session_id"].to_numpy()
    uniq, inv = np.unique(sess, return_inverse=True)
    diff = metric_a - metric_b
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, len(uniq), len(uniq))
        boots[i] = sums[s].sum() / cnts[s].sum()
    return {
        "diff": float(diff.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
    }
