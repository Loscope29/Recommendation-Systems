"""Tableau de bord : démo du bloc « Vous aimerez aussi », performance et simulateur d'impact.

    streamlit run streamlit_app/app.py
Si API_URL est défini, l'app interroge l'API ; sinon elle charge le modèle en local.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendationsystem.plots import MODEL_COLORS, SURFACE, TEXT_2
from recommendationsystem.simulation import ab_test_sample_size

API_URL = os.getenv("API_URL", "").rstrip("/")
METRICS = ROOT / "reports" / "metrics"
LABELS = {
    "popularite": "Popularité globale",
    "popularite_categorie": "Popularité de catégorie",
    "als": "ALS (factorisation)",
    "covisitation": "Co-visitation",
    "ranker_lgbm": "Ranker LightGBM",
}

st.set_page_config(page_title="Recommandation RetailRocket", page_icon="🛒", layout="wide")


# --------------------------------------------------------------------------- accès au modèle
@st.cache_resource(show_spinner="Chargement du modèle…")
def local_service():
    from recommendationsystem.modeling.predict import RecommenderService

    return RecommenderService()


def api_ok() -> bool:
    if not API_URL:
        return False
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json().get("model_loaded", False)
    except requests.RequestException:
        return False


USE_API = api_ok()


def recommend(items, visitorid=None, k=10) -> dict:
    if USE_API:
        r = requests.post(
            f"{API_URL}/recommend",
            json={"items": items, "visitorid": visitorid, "k": k},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    return local_service().recommend(items, visitorid=visitorid, k=k)


def popular(k=30) -> list[dict]:
    if USE_API:
        return requests.get(f"{API_URL}/popular", params={"k": k}, timeout=10).json()[
            "recommendations"
        ]
    return local_service().popular(k)


def manifest() -> dict:
    if USE_API:
        return requests.get(f"{API_URL}/model/info", timeout=10).json()
    return local_service().manifest


def load_json(name: str) -> dict | None:
    p = METRICS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def bar(values: dict, title: str, fmt=".1%"):
    names = list(values)
    fig = go.Figure(
        go.Bar(
            x=[values[n] for n in names],
            y=[LABELS.get(n, n) for n in names],
            orientation="h",
            marker_color=[MODEL_COLORS.get(n, "#2a78d6") for n in names],
            text=[f"{values[n]:{fmt}}" for n in names],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:" + fmt + "}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=60 + 46 * len(names),
        margin={"l": 10, "r": 40, "t": 40, "b": 10},
        plot_bgcolor=SURFACE,
        xaxis={
            "tickformat": fmt,
            "gridcolor": "#e6e5e0",
            "range": [0, max(values.values()) * 1.25],
        },
        yaxis={"autorange": "reversed"},
        font={"color": TEXT_2},
    )
    return fig


# --------------------------------------------------------------------------- en-tête
st.title("🛒 Bloc « Vous aimerez aussi » — RetailRocket")
st.caption(
    f"Source du modèle : {'API ' + API_URL if USE_API else 'chargement local'} · "
    "deux étages : co-visitation de session + LightGBM LambdaRank"
)
tab_demo, tab_perf, tab_sim, tab_about = st.tabs(
    ["Démo", "Performance", "Simulateur d'impact", "Méthode"]
)

# --------------------------------------------------------------------------- démo
with tab_demo:
    st.subheader("Simulez une session de navigation")
    try:
        pop = popular(40)
    except (requests.RequestException, FileNotFoundError) as e:
        st.error(f"Modèle indisponible : {e}")
        st.stop()
    options = {f"{p['itemid']} (cat. {p['categoryid']})": p["itemid"] for p in pop}
    c1, c2 = st.columns([2, 1])
    with c1:
        chosen = st.multiselect(
            "Produits consultés (dans l'ordre)", list(options), default=list(options)[:1]
        )
        extra = st.text_input("…ou saisissez des itemid séparés par des virgules", "")
    with c2:
        k = st.slider("Emplacements dans le bloc", 1, 20, 10)
        vid = st.text_input("visitorid (facultatif)", "")
    items = [options[c] for c in chosen] + [int(x) for x in extra.replace(" ", "").split(",") if x]
    out = recommend(items, int(vid) if vid.strip().isdigit() else None, k)
    st.markdown(
        f"**Stratégie :** `{out['strategy']}` · **contexte :** {out.get('context') or '—'} · "
        f"**latence :** {out['latency_ms']} ms"
    )
    if out.get("unknown_context_items"):
        st.warning(f"Produits inconnus du modèle : {out['unknown_context_items']}")
    st.dataframe(pd.DataFrame(out["recommendations"]), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- performance
with tab_perf:
    test = load_json("test_metrics.json")
    m = test["test"] if test else manifest()["metrics_test"]
    st.subheader("Test : 14 derniers jours, évalués une seule fois")
    st.caption(
        "hit@10 = le produit que le visiteur ouvre ensuite figurait dans le bloc de 10. "
        "« Panier » / « achat » : restreint aux produits ensuite mis au panier / achetés."
    )
    order = [n for n in LABELS if n in m]
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(bar({n: m[n]["hit@10"] for n in order}, "hit@10"), width="stretch")
    c2.plotly_chart(
        bar({n: m[n]["hit@10_conv"] for n in order}, "… produits mis au panier"),
        width="stretch",
    )
    c3.plotly_chart(
        bar({n: m[n]["hit@10_achat"] for n in order}, "… produits achetés"),
        width="stretch",
    )
    if test:
        ci = pd.DataFrame(test["ci"])
        st.markdown("**Intervalles de confiance à 95 % (bootstrap par session), en points**")
        st.dataframe(ci.round(2), hide_index=True, width="stretch")
        curve = pd.DataFrame(test["k_curve_conv"], index=[1, 2, 4, 6, 8, 10, 15, 20])
        fig = go.Figure()
        for n in curve.columns:
            fig.add_scatter(
                x=curve.index,
                y=curve[n],
                name=LABELS.get(n, n),
                mode="lines+markers",
                line={"color": MODEL_COLORS.get(n), "width": 2},
            )
        fig.update_layout(
            title="Produits mis au panier présents dans le bloc, selon sa taille",
            xaxis_title="emplacements K",
            yaxis={"tickformat": ".0%", "gridcolor": "#e6e5e0"},
            plot_bgcolor=SURFACE,
            hovermode="x unified",
            height=380,
        )
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------- simulateur
with tab_sim:
    sim = load_json("business_simulation.json")
    if not sim:
        st.info("Exécutez le notebook 07 pour générer reports/metrics/business_simulation.json.")
    else:
        per = sim["perimetre"]
        st.subheader("Du score hors ligne à l'impact réel")
        st.markdown(
            "Un achat « capté » hors ligne n'est **pas** une vente en plus : le visiteur a trouvé "
            "le produit sans le bloc. Réglez les deux hypothèses que seul un A/B test peut mesurer."
        )
        c1, c2, c3, c4 = st.columns(4)
        ref = c1.selectbox(
            "Situation actuelle", ["règle « populaires de la catégorie »", "aucun bloc"]
        )
        kk = c2.radio("Emplacements", ["K=10", "K=4"], horizontal=True)
        incr = c3.slider("Incrémentalité", 0.0, 0.5, 0.15, 0.01, format="%.2f")
        vis = c4.slider("Visibilité du bloc", 0.2, 1.0, 0.8, 0.05, format="%.2f")
        capt = sim["captes"]
        base = capt["popularite_categorie"][kk] if ref.startswith("règle") else 0
        delta = capt["ranker_lgbm"][kk] - base
        extra = delta * incr * vis
        purchases = per["achats (lignes de transaction)"]
        month = 30 / per["jours de test"]
        a, b, c = st.columns(3)
        a.metric("Achats captés en plus (test)", f"{delta:,.0f}", help="mesuré")
        b.metric("Achats réellement en plus / mois", f"{extra * month:,.0f}", help="simulé")
        c.metric("Uplift des achats", f"{extra / purchases:.2%}", help="simulé")
        st.caption(
            f"Le bloc ne peut agir que sur {per['part des achats atteignables par le bloc']:.0%} des "
            "achats (produits découverts en cours de session)."
        )
        st.divider()
        st.subheader("Durée d'un A/B test")
        u = st.slider("Uplift relatif à détecter", 0.01, 1.5, 0.25, 0.01, format="%.2f")
        crit = st.radio(
            "Critère",
            ["paniers issus du bloc, par affichage", "sessions avec achat"],
            horizontal=True,
        )
        if crit.startswith("paniers"):
            row = sim["ab_test_bloc"][0]
            p0, per_day = row["p règle"], row["affichages par bras"] * 2 / row["jours (50/50)"]
        else:
            p0 = per["taux de session avec achat"]
            per_day = per["sessions"] / per["jours de test"]
        n = ab_test_sample_size(p0, u)
        st.metric(
            "Durée (trafic 50/50)", f"{2 * n / per_day:,.0f} jours", f"{n:,} unités par bras"
        )

# --------------------------------------------------------------------------- méthode
with tab_about:
    st.markdown(
        """
**Problème.** 71 % des visiteurs n'ont qu'un événement ; seuls 11 % des acheteurs d'une période ont un
historique. La recommandation se fait donc **à partir de la session en cours**, pas d'un profil.

**Cible.** Le prochain produit *nouveau* de la session ; les produits déjà vus ne comptent jamais comme succès.

**Protocole.** Découpage temporel : historique → validation (14 j, coupée A/B par visiteur) → test (14 j,
touché une fois). Tous les choix (réglages, features, itérations) sont figés sur la validation.

**Modèle.** 50 candidats (co-visitation + populaires de la catégorie), re-classés par LightGBM LambdaRank
(pertinence 2 si le produit est ensuite mis au panier, 1 s'il est consulté). L'ALS a été testée et écartée.

Détails : notebooks 01 → 07 et `docs/rapport_decisionnel_recommandation.md`.
"""
    )
    try:
        info = manifest()
        st.json(
            {
                k: info.get(k)
                for k in ("model_version", "version", "trained_until", "n_items", "n_iterations")
            }
        )
    except (requests.RequestException, FileNotFoundError, KeyError) as e:
        st.caption(f"Informations du modèle indisponibles : {e}")
