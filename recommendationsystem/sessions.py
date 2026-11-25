"""Découpage temporel et construction des positions d'évaluation.

Une **position** = un instant d'une session où le visiteur a déjà vu un préfixe de
produits distincts et va découvrir un produit qu'il n'a pas encore vu dans cette
session. C'est exactement le moment où le bloc « Vous aimerez aussi » s'affiche.

- `target`      : le prochain produit *nouveau* consulté (ce qu'on cherche à prédire)
- `target_conv` : 1 si ce produit est ensuite ajouté au panier ou acheté dans la session

Les produits déjà vus dans la session ne sont jamais des cibles : les remontrer
n'apprend rien au visiteur (c'est le rôle d'un bloc « Récemment consultés »).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recommendationsystem.config import PREFIX_MAX_ITEMS, TEST_DAYS, VAL_DAYS


@dataclass(frozen=True)
class Windows:
    start: pd.Timestamp
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    end: pd.Timestamp  # exclusif

    def as_dict(self) -> dict:
        return {k: str(v) for k, v in self.__dict__.items()}


def temporal_windows(
    events: pd.DataFrame, val_days: int = VAL_DAYS, test_days: int = TEST_DAYS
) -> Windows:
    end = events["ts"].max() + pd.Timedelta(seconds=1)
    test_start = end.normalize() - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    return Windows(events["ts"].min(), val_start, test_start, end)


def session_items(events: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (session, produit distinct), dans l'ordre de première apparition."""
    ev = events[["session_id", "visitorid", "itemid", "ts", "event"]].copy()
    ev["is_cart"] = (ev["event"] == "addtocart").to_numpy()
    ev["is_tx"] = (ev["event"] == "transaction").to_numpy()
    g = ev.groupby(["session_id", "itemid"], sort=False, observed=True)
    out = g.agg(
        visitorid=("visitorid", "first"),
        ts=("ts", "min"),
        n_events=("ts", "size"),
        carted=("is_cart", "any"),
        bought=("is_tx", "any"),
    ).reset_index()
    out = out.sort_values(["session_id", "ts", "itemid"], kind="mergesort").reset_index(drop=True)
    out["rank"] = out.groupby("session_id").cumcount()
    return out


def build_positions(
    events: pd.DataFrame,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    max_prefix: int = PREFIX_MAX_ITEMS,
) -> pd.DataFrame:
    """Positions d'évaluation des sessions **commencées** dans [window_start, window_end).

    `returning` est calculé uniquement avec les événements antérieurs à `window_start`.
    """
    first_ts = events.groupby("session_id")["ts"].min()
    sids = first_ts[(first_ts >= window_start) & (first_ts < window_end)].index
    win = events[events["session_id"].isin(sids)]
    si = session_items(win)

    n_items = si.groupby("session_id")["itemid"].transform("size")
    si = si[n_items >= 2]

    past_visitors = events.loc[events["ts"] < window_start, "visitorid"].unique()

    rows = []
    for sid, grp in si.groupby("session_id", sort=False):
        items = grp["itemid"].to_numpy()
        conv = (grp["carted"].to_numpy() | grp["bought"].to_numpy()).astype(np.int8)
        bought = grp["bought"].to_numpy().astype(np.int8)
        ts = grp["ts"].to_numpy()
        vid = int(grp["visitorid"].iloc[0])
        for t in range(1, len(items)):
            prefix = items[max(0, t - max_prefix) : t]
            rows.append(
                (sid, vid, t, tuple(prefix.tolist()), int(items[t]), conv[t], bought[t], ts[t])
            )
    pos = pd.DataFrame(
        rows,
        columns=[
            "session_id",
            "visitorid",
            "step",
            "prefix",
            "target",
            "target_conv",
            "target_bought",
            "ts",
        ],
    )
    pos["returning"] = pos["visitorid"].isin(past_visitors).astype(np.int8)
    pos["last_item"] = pos["prefix"].map(lambda p: p[-1])
    return pos.reset_index(drop=True)


def validation_halves(positions: pd.DataFrame, share_a: float = 0.7) -> np.ndarray:
    """Masque booléen « moitié A » de la validation, découpée **par visiteur**.

    A sert à régler / entraîner, B à comparer et arrêter l'entraînement. Un même visiteur
    n'est jamais des deux côtés (ses sessions sont corrélées).
    """
    h = pd.util.hash_array(positions["visitorid"].to_numpy(), categorize=False)
    return (h % 1000) < int(share_a * 1000)


def save_positions(pos: pd.DataFrame, path) -> None:
    out = pos.copy()
    out["prefix"] = out["prefix"].map(list)
    out.to_parquet(path, index=False)


def load_positions(path) -> pd.DataFrame:
    pos = pd.read_parquet(path)
    pos["prefix"] = pos["prefix"].map(lambda a: tuple(int(x) for x in a))
    return pos


def repeat_conversion_share(events: pd.DataFrame) -> dict:
    """Part des ajouts au panier portant sur un produit déjà vu plus tôt dans la session."""
    ev = events.sort_values(["session_id", "ts"], kind="mergesort")
    carts = ev[ev["event"] == "addtocart"]
    first_view = ev[ev["event"] == "view"].groupby(["session_id", "itemid"])["ts"].min()
    j = carts.join(first_view.rename("first_view"), on=["session_id", "itemid"])
    seen_before = (j["first_view"] < j["ts"]).fillna(False)
    return {"carts": len(carts), "share_on_item_already_viewed": float(seen_before.mean())}
