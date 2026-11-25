"""Pipeline d'entraînement complet, de events.parquet à l'artefact servi par l'API.

Reproduit le protocole des notebooks 03 → 06 sans intervention manuelle :

1. validation : générateurs ajustés < val_start, ranker entraîné sur A, arrêt sur B ;
2. test (touché une fois) : générateurs ajustés < test_start, ranker de validation appliqué ;
3. final : générateurs ajustés sur toutes les données, ranker réentraîné sur validation + test
   avec le même nombre d'itérations, export + relecture de l'artefact.

    python -m recommendationsystem.modeling.train            # données réelles
    python -m recommendationsystem.modeling.train --synthetic  # démo / CI sans données
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

from loguru import logger
import numpy as np
import pandas as pd
import typer

from recommendationsystem.config import (
    ARTIFACT_DIR,
    INTERIM_DATA_DIR,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    TEST_DAYS,
    VAL_DAYS,
    K,
)
from recommendationsystem.evaluation import bootstrap_diff, per_position_metrics, summarize
from recommendationsystem.modeling import artifacts
from recommendationsystem.modeling.predict import RecommenderService
from recommendationsystem.modeling.ranker import LGBMRanker
from recommendationsystem.pipeline import fit_generators, load_data
from recommendationsystem.sessions import build_positions, temporal_windows, validation_halves
from recommendationsystem.tracking import log_run

app = typer.Typer()


def subset(f: pd.DataFrame, pos: pd.DataFrame, mask: np.ndarray):
    """Sous-ensemble de positions, renuméroté 0..n-1."""
    keep = np.flatnonzero(mask)
    remap = -np.ones(len(mask), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    out = f[f["pos"].isin(keep)].copy()
    out["pos"] = remap[out["pos"].to_numpy()]
    return out, pos.iloc[keep].reset_index(drop=True)


def _fmt(m: dict) -> dict:
    return {
        k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()
    }


def run(
    processed_dir: Path = PROCESSED_DATA_DIR,
    interim_dir: Path = INTERIM_DATA_DIR,
    artifact_dir: Path = ARTIFACT_DIR,
    metrics_dir: Path = METRICS_DIR,
    val_days: int = VAL_DAYS,
    test_days: int = TEST_DAYS,
) -> dict:
    t0 = time.time()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(processed_dir, interim_dir)
    w = temporal_windows(data.events, val_days, test_days)
    logger.info(f"Fenêtres : {w.as_dict()}")

    pos_val = build_positions(data.events, w.val_start, w.test_start)
    pos_test = build_positions(data.events, w.test_start, w.end)
    half_a = validation_halves(pos_val)
    logger.info(f"Positions : validation {len(pos_val):,}, test {len(pos_test):,}")

    # ---------------------------------------------------------------- 1. validation
    g_val = fit_generators(data, w.val_start)
    f_val, _ = g_val.builder.build(pos_val)
    fA, _ = subset(f_val, pos_val, half_a)
    fB, pB = subset(f_val, pos_val, ~half_a)
    early = LGBMRanker().fit(fA, fB)
    n_iter = int(early.best_iteration)
    val_b = {
        "popularite_categorie": summarize(pB, g_val.category.recommend(list(pB.prefix), K)),
        "covisitation": summarize(pB, g_val.covis.recommend(list(pB.prefix), K)),
        "ranker_lgbm": summarize(pB, early.rank(fB, len(pB), K)),
    }
    ranker_val = LGBMRanker().fit(f_val, n_estimators=n_iter)
    logger.info(
        f"Validation B : ranker hit@10={val_b['ranker_lgbm']['hit@10']:.4f} ({n_iter} it.)"
    )

    # ---------------------------------------------------------------- 2. test (une fois)
    g_test = fit_generators(data, w.test_start)
    f_test, _ = g_test.builder.build(pos_test)
    pref = list(pos_test.prefix)
    recs = {
        "popularite": g_test.popularity.recommend(pref, K),
        "popularite_categorie": g_test.category.recommend(pref, K),
        "covisitation": g_test.covis.recommend(pref, K),
        "ranker_lgbm": ranker_val.rank(f_test, len(pos_test), K),
    }
    test = {name: summarize(pos_test, r) for name, r in recs.items()}
    tgt = pos_test["target"].to_numpy()
    h_r = per_position_metrics(recs["ranker_lgbm"], tgt)["hit"].to_numpy()
    h_c = per_position_metrics(recs["covisitation"], tgt)["hit"].to_numpy()
    ci = bootstrap_diff(pos_test, h_r, h_c)
    logger.info(f"Test : ranker hit@10={test['ranker_lgbm']['hit@10']:.4f}, Δ vs covis {ci}")

    # ---------------------------------------------------------------- 3. modèle final
    f_test_off = f_test.copy()
    f_test_off["pos"] += len(pos_val)
    final_ranker = LGBMRanker().fit(pd.concat([f_val, f_test_off]), n_estimators=n_iter)
    g_full = fit_generators(data, w.end)
    visitors = artifacts.recent_visitor_history(data.events, w.end)
    manifest = {
        "version": pd.Timestamp.now().strftime("%Y%m%d-%H%M%S"),
        "trained_until": str(w.end),
        "windows": w.as_dict(),
        "n_iterations": n_iter,
        "k": K,
        "metrics_test": {k: _fmt(v) for k, v in test.items()},
        "ci_ranker_vs_covis_hit10": ci,
    }
    artifacts.export(g_full, final_ranker, artifact_dir, manifest, visitors)

    # ---------------------------------------------------------------- 4. relecture
    svc = RecommenderService(artifact_dir)
    # requêtes équivalentes à ce que reçoit l'API : visiteur anonyme, préfixe complet
    probe = pos_test[pos_test["step"] <= 5].head(25).assign(returning=0).reset_index(drop=True)
    f_mem, _ = g_full.builder.build(probe)
    mem = final_ranker.rank(f_mem, len(probe), K)
    for i, row in enumerate(probe.itertuples()):
        served = [r["itemid"] for r in svc.recommend(list(row.prefix), k=K)["recommendations"]]
        expected = [int(x) for x in mem[i] if x >= 0]
        assert served == expected, f"artefact rechargé ≠ modèle en mémoire (position {i})"
    logger.success(f"Artefact exporté et vérifié dans {artifact_dir}")

    report = {
        "windows": w.as_dict(),
        "n_positions": {"validation": len(pos_val), "test": len(pos_test)},
        "n_iterations": n_iter,
        "validation_B": {k: _fmt(v) for k, v in val_b.items()},
        "test": {k: _fmt(v) for k, v in test.items()},
        "ci_ranker_vs_covis_hit10": ci,
        "duration_s": round(time.time() - t0, 1),
    }
    (metrics_dir / "train_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    (metrics_dir / "train_report.md").write_text(markdown_report(report), encoding="utf-8")
    plot_report(report, metrics_dir / "train_test_metrics.png")
    for name, m in test.items():
        log_run("training_pipeline", name, {"k": K, "n_iterations": n_iter}, m)
    return report


def plot_report(r: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from recommendationsystem.plots import bar_models

    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6))
    bar_models(axes[0], {k: v["hit@10"] for k, v in r["test"].items()}, title="hit@10 — test")
    bar_models(
        axes[1],
        {k: v["hit@10_conv"] for k, v in r["test"].items()},
        title="… produits mis au panier",
    )
    axes[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def markdown_report(r: dict) -> str:
    lines = [
        "## Résultats sur le test (14 derniers jours, touché une fois)",
        "",
        "| Modèle | hit@10 | hit@10 panier | hit@10 achat | NDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for name, m in r["test"].items():
        lines.append(
            f"| {name} | {m['hit@10']:.1%} | {m['hit@10_conv']:.1%} | "
            f"{m['hit@10_achat']:.1%} | {m['ndcg@10']:.3f} |"
        )
    ci = r["ci_ranker_vs_covis_hit10"]
    lines += [
        "",
        (
            f"Écart ranker − co-visitation (hit@10) : **{ci['diff'] * 100:+.2f} pts** "
            f"(IC 95 % [{ci['ci_low'] * 100:.2f} ; {ci['ci_high'] * 100:.2f}])"
        ),
        "",
        (
            f"Positions : validation {r['n_positions']['validation']:,}, "
            f"test {r['n_positions']['test']:,} — {r['n_iterations']} itérations — "
            f"durée {r['duration_s']} s"
        ),
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    synthetic: bool = typer.Option(False, help="Génère un jeu synthétique (CI, démo Docker)."),
    artifact_dir: Path = ARTIFACT_DIR,
    metrics_dir: Path = METRICS_DIR,
):
    if not synthetic:
        run(artifact_dir=artifact_dir, metrics_dir=metrics_dir)
        return
    from recommendationsystem import dataset
    from recommendationsystem.synthetic import write_raw

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_raw(tmp / "raw")
        dataset.main(
            raw_dir=tmp / "raw",
            interim_dir=tmp / "interim",
            processed_dir=tmp / "processed",
            metrics_dir=metrics_dir,
        )
        run(tmp / "processed", tmp / "interim", artifact_dir, metrics_dir)


if __name__ == "__main__":
    app()
