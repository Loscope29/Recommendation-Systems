"""Service de recommandation : charge l'artefact et répond à une requête de session.

Usage CLI :
    python -m recommendationsystem.modeling.predict 355908 248676 --k 10
"""

from __future__ import annotations

from pathlib import Path
import time

import pandas as pd
import typer

from recommendationsystem.config import ARTIFACT_DIR, PREFIX_MAX_ITEMS, K
from recommendationsystem.modeling import artifacts

app = typer.Typer()


def _dedupe_keep_last(items) -> list[int]:
    """Produits distincts dans l'ordre de **dernière** consultation."""
    seen, out = set(), []
    for it in reversed([int(i) for i in items]):
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out[::-1]


class RecommenderService:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        self.bundle = artifacts.load(artifact_dir)
        self.manifest = self.bundle.manifest
        items = self.bundle.items
        self.item_category = dict(zip(items["itemid"], items["categoryid"]))
        self.known_items = set(items["itemid"].tolist())

    # ------------------------------------------------------------------ requêtes
    def context_for(self, items, visitorid: int | None) -> tuple[list[int], int, bool, str]:
        """Préfixe utilisé : session en cours, sinon derniers produits du visiteur.

        Retourne (préfixe tronqué, nombre de produits distincts vus, visiteur connu, source).
        """
        returning = visitorid is not None and visitorid in self.bundle.visitors
        prefix = _dedupe_keep_last(items or [])
        source = "session"
        if not prefix and returning:
            prefix = list(self.bundle.visitors[visitorid])
            source = "historique_visiteur"
        return prefix[-PREFIX_MAX_ITEMS:], len(prefix), returning, source

    def recommend(self, items=None, visitorid: int | None = None, k: int = K) -> dict:
        t0 = time.perf_counter()
        prefix, step, returning, source = self.context_for(items, visitorid)
        if not prefix:
            recs = self.popular(k)
            return {
                "strategy": "popularite",
                "context": [],
                "recommendations": recs,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        pos = pd.DataFrame(
            {
                "prefix": [tuple(prefix)],
                "last_item": [prefix[-1]],
                "step": [step],
                "returning": [int(returning)],
            }
        )
        feats, _ = self.bundle.builder.build(pos)
        feats["score"] = self.bundle.ranker.score(feats)
        top = feats.sort_values("score", ascending=False, kind="mergesort").head(k)
        recs = [
            {
                "rank": r + 1,
                "itemid": int(row.itemid),
                "score": round(float(row.score), 4),
                "categoryid": int(self.item_category.get(int(row.itemid), -1)),
                "reason": self._reason(row),
            }
            for r, row in enumerate(top.itertuples())
        ]
        unknown = [i for i in prefix if i not in self.known_items]
        return {
            "strategy": "ranker_lgbm",
            "context": prefix,
            "context_source": source,
            "unknown_context_items": unknown,
            "recommendations": recs,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def popular(self, k: int = K, categoryid: int | None = None) -> list[dict]:
        items = self.bundle.items
        if categoryid is not None:
            items = items[items["categoryid"] == categoryid]
        top = items[items["pop"] > 0].nlargest(k, "pop")
        return [
            {
                "rank": r + 1,
                "itemid": int(row.itemid),
                "score": round(float(row.pop), 4),
                "categoryid": int(row.categoryid),
                "reason": "populaire (7 derniers jours)",
            }
            for r, row in enumerate(top.itertuples())
        ]

    @staticmethod
    def _reason(row) -> str:
        if row.seq_last > 0:
            return "souvent consulté juste après ce produit"
        if row.sym_prefix > 0:
            return "souvent consulté avec les produits de la session"
        if row.same_cat_last == 1:
            return "populaire dans la même catégorie"
        return "populaire"


@app.command()
def main(items: list[int], k: int = K, artifact_dir: Path = ARTIFACT_DIR):
    svc = RecommenderService(artifact_dir)
    out = svc.recommend(items, k=k)
    print(pd.DataFrame(out["recommendations"]).to_string(index=False))
    print(f"stratégie={out['strategy']} latence={out['latency_ms']} ms")


if __name__ == "__main__":
    app()
