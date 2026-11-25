"""Ranker LightGBM (LambdaRank) : réordonne les candidats de la co-visitation."""

from __future__ import annotations

from dataclasses import dataclass, field
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from recommendationsystem.config import RANDOM_STATE
from recommendationsystem.features import FEATURES

DEFAULT_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_estimators": 1000,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}


def _groups_with_positive(f: pd.DataFrame) -> pd.DataFrame:
    """Une liste sans aucun bon candidat n'apprend rien au ranker : on l'écarte de l'entraînement."""
    has_pos = f.groupby("pos")["label"].transform("max") > 0
    return f[has_pos]


def _group_sizes(f: pd.DataFrame) -> np.ndarray:
    return f.groupby("pos", sort=False).size().to_numpy()


@dataclass
class LGBMRanker:
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    features: list = field(default_factory=lambda: list(FEATURES))
    model: lgb.LGBMRanker | None = None
    best_iteration: int | None = None
    booster: lgb.Booster | None = None  # modèle relu depuis un fichier (API, notebook 06)

    @classmethod
    def load(cls, model_path, features: list) -> LGBMRanker:
        return cls(features=list(features), booster=lgb.Booster(model_file=str(model_path)))

    def save(self, model_path) -> None:
        self.model.booster_.save_model(str(model_path), num_iteration=self.best_iteration)

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None, n_estimators=None):
        tr = _groups_with_positive(train).sort_values("pos", kind="mergesort")
        params = dict(self.params)
        if n_estimators is not None:
            params["n_estimators"] = n_estimators
        self.model = lgb.LGBMRanker(**params)
        kw = {}
        if valid is not None:
            va = _groups_with_positive(valid).sort_values("pos", kind="mergesort")
            kw = {
                "eval_set": [(va[self.features], va["label"])],
                "eval_group": [_group_sizes(va)],
                "eval_at": [10],
                "callbacks": [lgb.early_stopping(50, verbose=False)],
            }
        with warnings.catch_warnings():  # API eval_set dépréciée mais seule à gérer eval_group
            warnings.simplefilter("ignore")
            self.model.fit(tr[self.features], tr["label"], group=_group_sizes(tr), **kw)
        self.best_iteration = self.model.best_iteration_ or params["n_estimators"]
        return self

    def score(self, f: pd.DataFrame) -> np.ndarray:
        if self.booster is not None:
            return self.booster.predict(f[self.features])
        return self.model.predict(f[self.features], num_iteration=self.best_iteration)

    def rank(self, f: pd.DataFrame, n_positions: int, k: int) -> np.ndarray:
        """Top-k itemid par position (les positions sans candidat restent à -1)."""
        s = f[["pos", "itemid"]].copy()
        s["score"] = self.score(f)
        s = s.sort_values(["pos", "score"], ascending=[True, False], kind="mergesort")
        s["r"] = s.groupby("pos").cumcount()
        s = s[s["r"] < k]
        out = np.full((n_positions, k), -1, dtype=np.int64)
        out[s["pos"].to_numpy(), s["r"].to_numpy()] = s["itemid"].to_numpy()
        return out

    def importance(self) -> pd.Series:
        booster = self.booster if self.booster is not None else self.model.booster_
        imp = booster.feature_importance("gain")
        return pd.Series(imp, index=self.features).sort_values(ascending=False)
