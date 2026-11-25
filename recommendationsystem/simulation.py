"""Simulation de l'impact business d'un bloc de recommandation.

Chaîne de raisonnement (chaque maillon est soit MESURÉ, soit SUPPOSÉ — jamais mélangés) :

    achats « captés » en plus   = Δ hit@K sur les positions d'achat          [MESURÉ, test]
    achats réellement en plus   = captés × visibilité × incrémentalité       [SUPPOSÉ]
    uplift                       = achats en plus / achats du périmètre      [MESURÉ au dénominateur]

L'incrémentalité (part des achats captés qui n'auraient pas eu lieu sans le bloc) n'est
pas mesurable hors ligne : seul un test A/B la mesure. On la simule donc sur une plage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class Assumptions:
    incrementality_low: float = 0.05
    incrementality_high: float = 0.30
    visibility_low: float = 0.5  # part des positions où le bloc est réellement vu
    visibility_mode: float = 0.8
    visibility_high: float = 1.0


def captured_delta_by_session(
    results: pd.DataFrame,
    model: str,
    baseline: str | None,
    k: int,
    weight: np.ndarray | None = None,
) -> pd.Series:
    """Achats captés en plus par `model` vs `baseline` (None = pas de bloc), sommés par session."""
    bought = results["target_bought"].to_numpy() == 1
    hit_m = results[f"rank_{model}"].between(1, k).to_numpy()
    hit_b = (
        results[f"rank_{baseline}"].between(1, k).to_numpy()
        if baseline
        else np.zeros(len(results), dtype=bool)
    )
    w = np.ones(len(results)) if weight is None else weight
    delta = (hit_m.astype(float) - hit_b.astype(float)) * bought * w
    return pd.Series(delta, index=results["session_id"].to_numpy()).groupby(level=0).sum()


def monte_carlo(
    delta_by_session: pd.Series,
    total_purchases: float,
    scale_to_month: float,
    assumptions: Assumptions | None = None,
    n_sim: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Distribution des achats incrémentaux mensuels et de l'uplift relatif.

    Incertitude statistique (bootstrap des sessions) × incertitude d'hypothèse
    (incrémentalité uniforme, visibilité triangulaire).
    """
    rng = np.random.default_rng(seed)
    vals = delta_by_session.to_numpy()
    n = len(vals)
    a = assumptions or Assumptions()
    captured = np.array([vals[rng.integers(0, n, n)].sum() for _ in range(n_sim)])
    incr = rng.uniform(a.incrementality_low, a.incrementality_high, n_sim)
    vis = rng.triangular(a.visibility_low, a.visibility_mode, a.visibility_high, n_sim)
    extra = captured * incr * vis
    return pd.DataFrame(
        {
            "captes_periode": captured,
            "incrementalite": incr,
            "visibilite": vis,
            "achats_en_plus_mois": extra * scale_to_month,
            "uplift_achats": extra / total_purchases,
        }
    )


def ab_test_sample_size(p0: float, relative_uplift: float, alpha=0.05, power=0.8) -> int:
    """Sessions par bras pour détecter p0 -> p0 (1 + uplift), test bilatéral sur proportions."""
    p1 = p0 * (1 + relative_uplift)
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pbar = (p0 + p1) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))
