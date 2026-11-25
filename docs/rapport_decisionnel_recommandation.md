# Rapport décisionnel — Bloc de recommandation « Vous aimerez aussi »

**À l'attention de :** Direction e-commerce, Direction marketing, Responsable produit du site
**Objet :** faut-il déployer un moteur de recommandation sur les fiches produits, et qu'en attendre ?
**Données :** RetailRocket, 2,76 millions d'événements de navigation sur 137 jours (mai → septembre 2015)
**Sources des chiffres :** notebooks `01` à `07` et `reports/metrics/*.json` du projet — aucun chiffre de ce
rapport n'est estimé « à la main ».

---

## 1. Synthèse — la décision demandée

> **Nous recommandons de lancer un test A/B du nouveau bloc « Vous aimerez aussi » contre la règle actuelle
> « produits populaires de la catégorie », jugé sur les paniers issus du bloc, pendant 3 semaines.**

| | |
|---|---|
| **Ce que fait le modèle** | Pendant la visite, il choisit les 10 produits à montrer à partir des produits que le visiteur est en train de regarder — même s'il est anonyme et à sa première page. |
| **Gain mesuré** | Le produit que le visiteur choisit ensuite figure dans le bloc **30,6 %** du temps, contre **13,6 %** avec la règle de catégorie (×2,3). Sur les produits ensuite **achetés** : 25,0 % contre 8,6 % (×2,9). |
| **Impact réaliste sur les ventes** | **+0,8 % d'achats** (fourchette 0,4 % – 1,4 %), soit ≈ **30 achats de plus par mois** au trafic observé. |
| **Coût** | Faible : un modèle de 1 Mo, 36 Mo de données, aucune infrastructure GPU, ~50 ms par affichage. |
| **Ce qu'il ne faut pas dire** | « Le modèle capte un quart des achats. » C'est vrai sur le papier, mais ces visiteurs avaient trouvé le produit sans aide. |

---

## 2. Ce que les données révèlent sur nos visiteurs

| Constat | Chiffre | Conséquence |
|---|---|---|
| Visiteurs venus une seule fois, pour un seul produit | **71 %** | Impossible de « connaître » le client : on recommande à partir de **la visite en cours**. |
| Acheteurs d'une période déjà connus auparavant | **11 %** | Une recommandation basée sur l'historique client ne toucherait presque personne. |
| Sessions à plusieurs produits | 15 % des sessions… | …mais **62 % des produits mis au panier** : c'est là que le bloc peut agir. |
| Paniers portant sur un produit **déjà consulté** dans la visite | **68 %** | Ces produits relèvent d'un bloc « Récemment consultés », pas d'une recommandation. |
| Produit suivant dans la **même catégorie** | **74 %** | La catégorie est un signal très fort — d'où la solidité de la règle actuelle. |
| Comptes à très fort volume (robots, revendeurs) | 129 comptes, **14 % des achats** | Exclus de l'analyse ; ils ont besoin d'un autre outil (§5). |

---

## 3. Ce qui a été testé

Évaluation sur les **14 derniers jours**, jamais utilisés pour construire ou régler les modèles (test réalisé une
seule fois). Question posée à chaque instant d'une visite : *le prochain produit que le visiteur va découvrir
figurait-il dans les 10 produits affichés ?*

| Approche | Trouvé dans le bloc | …si le produit est ensuite mis au panier | …si acheté |
|---|---|---|---|
| Best-sellers du site pour tous | 0,6 % | 0,9 % | 1,3 % |
| Modèle « de référence » des cours (factorisation ALS) | 3,7 % | 2,5 % | 2,4 % |
| **Règle actuelle** : populaires de la catégorie | 13,6 % | 12,1 % | 8,6 % |
| « Vus ensemble » (co-visitation de session) | 26,3 % | 22,1 % | 22,1 % |
| **Modèle proposé** (co-visitation + classement LightGBM) | **30,6 %** | **25,6 %** | **25,0 %** |

- L'avantage du modèle proposé sur « vus ensemble » est **statistiquement certain** : +4,3 points
  (intervalle de confiance à 95 % : +4,0 à +4,6), et reste significatif sur les seuls achats (+2,9 points,
  IC [1,2 ; 4,8]).
- Les performances sont **stables** entre la période de mise au point et la période de test (écart < 1 point) :
  le résultat n'est pas un artefact de réglage.
- Le modèle « de référence » des formations fait **quatre fois moins bien** que la règle actuelle : sur un trafic
  majoritairement anonyme, la sophistication mal ciblée coûte.

---

## 4. Impact business : ce qui est mesuré, ce qui est supposé

| Étape | Valeur | Statut |
|---|---|---|
| Achats que le bloc peut influencer (produit découvert pendant la visite) | **40 %** des achats | mesuré |
| Achats « captés » sur 2 semaines : modèle proposé / règle actuelle | **156 / 54** | mesuré |
| Part des achats captés qui n'auraient **pas** eu lieu sans le bloc | 5 % – 30 % | **supposé** |
| Part des affichages réellement vus par le visiteur | 50 % – 100 % | **supposé** |
| **Uplift des achats vs règle actuelle** | **+0,4 % / +0,8 % / +1,4 %** (P10 / médiane / P90) | simulé |
| En volume mensuel | **≈ 13 / 30 / 51 achats** | simulé |

Les produits captés en plus sont **un peu moins chers** que la moyenne (prix médian × 0,7) : en valeur, l'impact
est légèrement inférieur à l'impact en volume (5,7 % de la valeur contre 6,5 % du volume pour le différentiel
capté).

**Lecture pour la direction.** Le gain attendu est **réel mais modeste**. Il justifie un projet à faible coût,
pas une promesse de croissance. L'incertitude vient presque entièrement d'une inconnue — la part d'achats
réellement *provoqués* par le bloc — que seul un test A/B peut mesurer.

---

## 5. Plan d'action

### 5.1 Test A/B (décision demandée)

| Paramètre | Recommandation | Pourquoi |
|---|---|---|
| Groupes | 50 % règle actuelle / 50 % modèle proposé, tirage **par visiteur** | évite qu'un visiteur voie les deux versions |
| Critère principal | **paniers issus d'un clic dans le bloc, par affichage** | mesurable en **2 à 19 jours** selon l'ampleur réelle de l'effet |
| Garde-fou | taux de sessions avec achat (ne doit pas baisser) | — |
| Ce qu'il ne faut **pas** faire | juger le test sur le chiffre d'affaires global | il faudrait **plus de 5 000 jours** de trafic pour détecter +0,8 % d'achats |
| Durée | **3 semaines** (couvre les cycles hebdomadaires) | — |

### 5.2 Décisions produit associées

1. **Afficher 10 produits plutôt que 4** : 156 achats captés contre 106 (+47 %). Sur mobile, un carrousel
   défilant plutôt que 4 cases fixes.
2. **Créer ou conserver un bloc « Récemment consultés »** séparé : il porte 68 % des paniers et ne demande aucun
   modèle.
3. **Ne jamais remontrer dans « Vous aimerez aussi » un produit déjà vu dans la visite.**
4. **Acheteurs en volume (14 % des achats)** : leur proposer une liste de réachat / commande rapide, pas des
   recommandations de découverte.

### 5.3 Prérequis techniques

- **Fiabiliser la donnée de disponibilité** : 6 % des produits achetés étaient marqués « indisponibles » dans le
  catalogue au moment de l'achat. Sans signal de stock fiable, le bloc peut proposer des produits épuisés.
- **Recalcul quotidien** du modèle (≈ 6 minutes sur un poste standard) : le test a été fait avec des données
  figées pendant 14 jours, donc la performance en production quotidienne devrait être au moins égale.
- Le service est prêt : API (`/recommend`, `/similar/{itemid}`, `/popular`), tableau de bord, conteneurs Docker,
  tests automatisés et réentraînement contrôlé à chaque modification du code (CML).

---

## 6. Risques et limites

| Risque | Niveau | Atténuation |
|---|---|---|
| L'effet réel est plus faible que l'effet hors ligne (visiteurs qui auraient trouvé seuls) | élevé | c'est l'objet même du test A/B ; la simulation l'intègre déjà |
| Biais d'exposition : les données reflètent ce que l'ancien site montrait | moyen | le test A/B le neutralise ; suivre la couverture du catalogue (16,5 % des produits recommandés au moins une fois) |
| Produits nouveaux sans historique (3,7 % des achats du test) | faible | repli automatique sur la popularité de la catégorie |
| Prix : la seule information disponible est un indicateur d'échelle inconnue | faible | utilisé uniquement en valeur relative |
| Données de 2015, devise et prix réels inconnus | — | les montants ne sont jamais exprimés en euros |

---

## 7. Pour aller plus loin (après le test A/B)

1. **Élargir les candidats** : aujourd'hui, le bon produit n'est parmi les 50 candidats que dans 41 % des cas.
   C'est le plafond du modèle et le levier le plus direct, avant tout modèle plus complexe.
2. Ajouter la fraîcheur intra-journée (co-visitations mises à jour en continu).
3. Mesurer la diversité perçue (le modèle recommande moins de best-sellers que la co-visitation : 29 % contre
   37 % de ses recommandations dans le top 1 % des produits).

---

*Reproduction : `make data && make notebooks && make train` (voir README). Détail méthodologique : notebooks 03
(protocole), 05 (modèle), 06 (test), 07 (simulation).*
