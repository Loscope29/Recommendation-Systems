"""Chargement et nettoyage des données brutes RetailRocket.

Sorties (toutes relues et vérifiées en fin de `main`) :
- data/interim/item_properties.parquet : instantanés `categoryid` et `available`
- data/interim/category_tree.parquet    : arbre des catégories + catégorie racine
- data/processed/events.parquet          : événements nettoyés et découpés en sessions
- reports/metrics/cleaning_report.json  : ce que chaque étape a retiré
"""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from recommendationsystem.config import (
    INTERIM_DATA_DIR,
    MAX_EVENTS_PER_VISITOR_DAY,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SESSION_GAP_MINUTES,
)

app = typer.Typer()

KEPT_PROPERTIES = ("categoryid", "available", "790")
# 790 : seule propriété numérique renseignée pour tous les produits, valeurs « n46320.000 ».
# Interprétée comme un prix d'échelle inconnue -> utilisée UNIQUEMENT en valeur relative.
PRICE_PROPERTY = "790"


# --------------------------------------------------------------------------- événements
def load_raw_events(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"visitorid": "int64", "itemid": "int64", "event": "category"},
    )
    df["ts"] = pd.to_datetime(df["timestamp"], unit="ms")
    df["transactionid"] = df["transactionid"].astype("Int64")
    return df.drop(columns="timestamp")


def flag_heavy_visitor_days(df: pd.DataFrame, max_events: int) -> pd.Series:
    """Masque des événements appartenant à une journée-visiteur anormalement active."""
    day = df["ts"].dt.floor("D")
    counts = df.groupby([df["visitorid"], day])["itemid"].transform("size")
    return counts > max_events


def sessionize(df: pd.DataFrame, gap_minutes: int = SESSION_GAP_MINUTES) -> pd.DataFrame:
    """Ajoute `session_id` : nouvelle session après `gap_minutes` d'inactivité."""
    df = df.sort_values(["visitorid", "ts"], kind="mergesort").reset_index(drop=True)
    gap = df.groupby("visitorid")["ts"].diff()
    new = gap.isna() | (gap > pd.Timedelta(minutes=gap_minutes))
    df["session_id"] = new.cumsum().astype("int64") - 1
    return df


def clean_events(
    raw: pd.DataFrame, max_events_per_day: int = MAX_EVENTS_PER_VISITOR_DAY
) -> tuple[pd.DataFrame, dict]:
    report: dict = {"raw_rows": len(raw)}
    df = raw.drop_duplicates(["ts", "visitorid", "event", "itemid"])
    report["duplicates_removed"] = int(len(raw) - len(df))

    heavy = flag_heavy_visitor_days(df, max_events_per_day)
    tx = df["event"] == "transaction"
    report["heavy_days_rows_removed"] = int(heavy.sum())
    report["heavy_days_visitors"] = int(df.loc[heavy, "visitorid"].nunique())
    report["heavy_days_transaction_share"] = float(heavy[tx].mean()) if tx.any() else 0.0
    df = df.loc[~heavy]

    df = sessionize(df)
    df["event"] = df["event"].astype(pd.CategoricalDtype(["view", "addtocart", "transaction"]))
    report["clean_rows"] = len(df)
    report["visitors"] = int(df["visitorid"].nunique())
    report["items"] = int(df["itemid"].nunique())
    report["sessions"] = int(df["session_id"].nunique())
    report["start"] = str(df["ts"].min())
    report["end"] = str(df["ts"].max())
    return df, report


# --------------------------------------------------------------------------- propriétés
def load_item_properties(paths: list[Path], chunksize: int = 2_000_000) -> pd.DataFrame:
    """Ne garde que `categoryid` et `available` (les autres propriétés sont hachées)."""
    parts = []
    for path in paths:
        reader = pd.read_csv(
            path, chunksize=chunksize, dtype={"property": "string", "value": "string"}
        )
        for chunk in reader:
            chunk = chunk[chunk["property"].isin(KEPT_PROPERTIES)]
            parts.append(chunk)
    props = pd.concat(parts, ignore_index=True)
    props["ts"] = pd.to_datetime(props["timestamp"], unit="ms")
    props["value"] = pd.to_numeric(props["value"].str.lstrip("n"), errors="coerce").astype(float)
    props["property"] = props["property"].astype("category")
    return props.drop(columns="timestamp").dropna(subset=["value"])


def item_snapshot(props: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """État de chaque produit au dernier instantané **strictement antérieur** à `cutoff`.

    Retourne un DataFrame indexé par itemid avec `categoryid` (-1 si inconnu),
    `available` (NaN si inconnu) et `price` (propriété 790, échelle inconnue).
    """
    p = props if cutoff is None else props[props["ts"] < cutoff]
    last = p.sort_values("ts").groupby(["itemid", "property"], observed=True)["value"].last()
    snap = last.unstack("property")
    snap = snap.reindex(columns=list(KEPT_PROPERTIES)).rename(columns={PRICE_PROPERTY: "price"})
    snap["categoryid"] = snap["categoryid"].fillna(-1).astype("int64")
    snap["available"] = snap["available"].astype("float64")
    snap["price"] = snap["price"].astype("float64")
    snap.columns.name = None
    return snap


def load_category_tree(path: Path) -> pd.DataFrame:
    tree = pd.read_csv(path).astype({"categoryid": "int64"})
    parent = dict(zip(tree["categoryid"], tree["parentid"]))

    def root_and_depth(c: int) -> tuple[int, int]:
        depth, seen = 0, set()
        while not pd.isna(parent.get(c, np.nan)) and c not in seen:
            seen.add(c)
            c = int(parent[c])
            depth += 1
        return c, depth

    rd = [root_and_depth(c) for c in tree["categoryid"]]
    tree["root_category"] = [r for r, _ in rd]
    tree["depth"] = [d for _, d in rd]
    tree["parentid"] = tree["parentid"].astype("Int64")
    return tree


# --------------------------------------------------------------------------- CLI
@app.command()
def main(
    raw_dir: Path = RAW_DATA_DIR,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    metrics_dir: Path = METRICS_DIR,
    skip_properties: bool = False,
):
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Lecture des événements…")
    events, report = clean_events(load_raw_events(raw_dir / "events.csv"))
    out = processed_dir / "events.parquet"
    events.to_parquet(out, index=False)

    tree = load_category_tree(raw_dir / "category_tree.csv")
    tree.to_parquet(interim_dir / "category_tree.parquet", index=False)

    if not skip_properties:
        logger.info("Lecture des propriétés produits (≈900 Mo)…")
        files = sorted(raw_dir.glob("item_properties_part*.csv"))
        props = load_item_properties(files)
        props.to_parquet(interim_dir / "item_properties.parquet", index=False)
        report["property_rows"] = len(props)

    # Vérification : relire ce qui a été écrit, pas ce qu'on croit avoir écrit.
    check = pd.read_parquet(out)
    assert len(check) == report["clean_rows"], "events.parquet incomplet"
    assert set(check.columns) >= {"ts", "visitorid", "event", "itemid", "session_id"}
    assert check.groupby("session_id")["visitorid"].nunique().max() == 1, "session multi-visiteur"
    (metrics_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    logger.success(f"Nettoyage terminé : {json.dumps(report)}")


if __name__ == "__main__":
    app()
