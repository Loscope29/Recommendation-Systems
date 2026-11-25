"""Style graphique commun (palette catégorielle validée, ordre fixe, axes discrets)."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from recommendationsystem.config import FIGURES_DIR

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
MUTED = "#b8b7b1"  # séries de contexte (baselines) quand une seule série est mise en avant
GRID = "#e6e5e0"

# Couleur fixe par modèle : la couleur suit l'entité, jamais son rang.
MODEL_COLORS = {
    "aleatoire": MUTED,
    "popularite": "#8f8e88",
    "popularite_categorie": SERIES[1],
    "als": SERIES[6],
    "covisitation": SERIES[2],
    "ranker_lgbm": SERIES[0],
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "legend.frameon": False,
            "figure.dpi": 110,
            "font.size": 10,
        }
    )


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight", dpi=130)


def bar_models(ax, values: dict, fmt="{:.1%}", title: str = "", xlabel: str = ""):
    """Barres horizontales, une couleur fixe par modèle, valeur en bout de barre."""
    names = list(values)
    vals = [values[n] for n in names]
    colors = [MODEL_COLORS.get(n, SERIES[0]) for n in names]
    ax.barh(names, vals, color=colors, height=0.6, edgecolor=SURFACE, linewidth=2)
    for y, v in enumerate(vals):
        ax.text(v, y, " " + fmt.format(v), va="center", color=TEXT_2, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    return ax


set_style()
_ = plt  # réexport pratique
