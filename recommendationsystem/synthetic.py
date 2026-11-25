"""Jeu de données synthétique au format RetailRocket brut.

Sert aux tests, à la CI et à l'image Docker de démonstration quand les 900 Mo de
données réelles ne sont pas disponibles. Il reproduit les mécanismes qui comptent pour
les modèles — continuité de catégorie, enchaînements de produits, popularité très
concentrée, sessions courtes — mais **aucun chiffre obtenu dessus n'a de valeur métier**.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2015-06-01")


def generate(
    n_items: int = 3000,
    n_leaf: int = 40,
    n_root: int = 5,
    n_visitors: int = 8000,
    days: int = 60,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    # --- catalogue et arbre
    leaves = np.arange(100, 100 + n_leaf)
    roots = np.arange(1, 1 + n_root)
    tree = pd.DataFrame(
        {
            "categoryid": np.r_[roots, leaves],
            "parentid": np.r_[[np.nan] * n_root, rng.choice(roots, n_leaf)],
        }
    )
    item_ids = rng.choice(np.arange(1, 50 * n_items), n_items, replace=False)
    item_cat = rng.choice(leaves, n_items)
    by_cat = {c: item_ids[item_cat == c] for c in leaves}
    # popularité Zipf dans chaque catégorie
    weights = {c: 1.0 / np.arange(1, len(v) + 1) ** 1.1 for c, v in by_cat.items()}
    cat_weight = rng.dirichlet(np.ones(n_leaf) * 0.7)
    item_to_cat = dict(zip(item_ids, item_cat))

    rows = []
    tx_id = 0
    for vid in range(1, n_visitors + 1):
        for _ in range(rng.choice([1, 1, 1, 2, 3])):
            t = START + pd.Timedelta(seconds=float(rng.uniform(0, days * 86400)))
            cat = rng.choice(leaves, p=cat_weight)
            items = by_cat[cat]
            p = weights[cat] / weights[cat].sum()
            pos = rng.choice(len(items), p=p)
            for _ in range(1 + rng.geometric(0.45) if rng.random() < 0.4 else 1):
                item = items[pos]
                rows.append((t, vid, "view", item, None))
                if rng.random() < 0.06:
                    t += pd.Timedelta(seconds=float(rng.uniform(5, 120)))
                    rows.append((t, vid, "addtocart", item, None))
                    if rng.random() < 0.4:
                        tx_id += 1
                        t += pd.Timedelta(seconds=float(rng.uniform(30, 600)))
                        rows.append((t, vid, "transaction", item, tx_id))
                t += pd.Timedelta(seconds=float(rng.exponential(90)))
                # enchaînement : produit « voisin » 70 %, autre produit de la catégorie 25 %, ailleurs 5 %
                u = rng.random()
                if u < 0.70:
                    pos = (pos + rng.choice([1, 1, 2, -1])) % len(items)
                elif u < 0.95:
                    pos = rng.choice(len(items), p=p)
                else:
                    cat = rng.choice(leaves, p=cat_weight)
                    items = by_cat[cat]
                    p = weights[cat] / weights[cat].sum()
                    pos = rng.choice(len(items), p=p)
    ev = pd.DataFrame(rows, columns=["ts", "visitorid", "event", "itemid", "transactionid"])
    ev["timestamp"] = (ev["ts"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    ev["transactionid"] = ev["transactionid"].astype("Int64")
    ev = ev[["timestamp", "visitorid", "event", "itemid", "transactionid"]]

    # --- propriétés : 2 instantanés par produit
    snap_ts = [START - pd.Timedelta(days=1), START + pd.Timedelta(days=days // 2)]
    props = []
    for ts in snap_ts:
        ms = int((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1))
        for it in item_ids:
            props.append((ms, it, "categoryid", str(item_to_cat[it])))
            props.append((ms, it, "available", str(int(rng.random() < 0.8))))
            props.append((ms, it, "790", f"n{rng.integers(5, 500) * 120}.000"))
            props.append((ms, it, "888", f"{rng.integers(1, 10**6)} n{rng.uniform(1, 9):.3f}"))
    props = pd.DataFrame(props, columns=["timestamp", "itemid", "property", "value"])
    return ev, props, tree


def write_raw(raw_dir: Path, **kw) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ev, props, tree = generate(**kw)
    ev.to_csv(raw_dir / "events.csv", index=False)
    props.to_csv(raw_dir / "item_properties_part1.csv", index=False)
    tree.to_csv(raw_dir / "category_tree.csv", index=False)
    return raw_dir
