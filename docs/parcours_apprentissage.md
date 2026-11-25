# Reproduire ce genre de travail — parcours pour un data scientist junior

> **Statut de ce document.** Écrit d'abord de façon **prospective** (avant le
> projet), il est désormais **confronté au projet réalisé** : la section 2.6
> rassemble les chiffres mesurés par les notebooks 01 → 07, recalculés sur les
> données et le code du projet. Les sections 2.1 à 2.5 décrivent les données
> brutes ; les écarts mineurs avec les notebooks (ex. 2,60 % de paniers ici,
> 2,39 % après nettoyage) viennent du retrait des doublons et des journées-visiteur
> anormales (notebook 01).
>
> Note de lecture : les titres de livres et de packages sont donnés pour être
> cherchés par leur nom. Les éditions, URL et versions changent — vérifiez
> toujours la version courante. Ce qui ne change pas, c'est **l'ordre** dans
> lequel apprendre ces choses.

---

## 1. Le diagnostic : quatre compétences, une seule enseignée

Un système de recommandation e-commerce mobilise quatre compétences distinctes :

| Compétence | Poids réel | Où on l'apprend |
|---|---|---|
| **Savoir métier** (ce qu'on cherche à maximiser, où s'affiche la reco) | ~25 % | presque nulle part |
| **Évaluation hors ligne / hors politique** (biais d'exposition, contrefactuel) | ~35 % | en recherche, rarement en formation |
| **Machine learning** (factorisation, modèles séquentiels, ranking) | ~25 % | partout |
| **Ingénierie** (latence, index vectoriel, API, temps réel) | ~15 % | facilement |

**Le constat qui compte :** presque tous les cours de systèmes de
recommandation enseignent la factorisation matricielle sur MovieLens, évaluée
par RMSE sur des notes de 1 à 5. Vos données ne contiennent **aucune note**,
**aucun utilisateur avec un historique exploitable dans 71 % des cas**, et la
métrique RMSE n'y a **strictement aucun sens**.

Ce n'est pas une critique de MovieLens. C'est que MovieLens et RetailRocket sont
deux problèmes différents, et que le second est celui qu'on rencontre en
entreprise.

### Prédiction vs décision : la distinction fondamentale

| | Prédiction | Décision |
|---|---|---|
| Question | « ce visiteur va-t-il cliquer ? » | « quels 10 produits dois-je afficher ? » |
| Sortie | un score par item | une **liste ordonnée**, sous contrainte de place |
| On valide par | l'erreur sur les clics observés | **l'effet de la liste que je n'ai pas encore montrée** |
| Outil central | classification / factorisation | ranking, évaluation hors politique, A/B test |
| Danger | surajustement | **biais d'exposition** |

Un modèle de prédiction apprend sur des clics. Mais un clic n'a pu se produire
que sur un item **qui a été affiché** — et il a été affiché par le système de
recommandation précédent. Le modèle apprend donc en partie à **imiter son
prédécesseur**, et les items jamais montrés n'ont aucune chance d'apparaître.

C'est le même piège que l'endogénéité en pricing, sous un autre nom : ce que
vous observez n'est pas un échantillon neutre du monde, c'est le résultat d'une
décision antérieure.

**Si vous ne retenez qu'une chose de ce document : vos données de clics ne
mesurent pas les préférences des utilisateurs, elles mesurent les préférences
des utilisateurs *filtrées par ce que l'ancien système a bien voulu leur
montrer*.**

---

## 2. Ce que vos données disent avant d'écrire une ligne de modèle

Mesures effectuées sur `data/raw/events.csv` et `data/raw/item_properties_*.csv`.
Il s'agit du jeu **RetailRocket** (e-commerce, feedback implicite).

### 2.1 Le volume et sa répartition

| | |
|---|---|
| Événements | **2 756 101** |
| Période | 2015-05-03 → 2015-09-18 (**137 jours**) |
| Visiteurs uniques | **1 407 580** |
| Items uniques | **235 061** |

| Type d'événement | Volume | Taux vs `view` |
|---|---|---|
| `view` | 2 664 312 | — |
| `addtocart` | 69 332 | **2,60 %** |
| `transaction` | 22 457 | **0,84 %** |

Ce sont des taux de conversion e-commerce parfaitement réalistes. Ils sont aussi
une mise en garde : **le signal d'achat est 120 fois plus rare que le signal de
vue**. Tout modèle entraîné sur les achats seuls travaillera sur 22 457 lignes,
pas sur 2,7 millions.

### 2.2 Le fait qui détermine toute l'architecture

| Distribution des événements par visiteur | |
|---|---|
| Médiane | **1** |
| Moyenne | 2,0 |
| **Part de visiteurs avec un SEUL événement** | **71,2 %** |
| Part de visiteurs avec ≥ 5 événements | 5,8 % |
| **Visiteurs ayant acheté au moins une fois** | **11 719, soit 0,83 %** |

**71,2 % de vos utilisateurs ont exactement une interaction.** Il n'y a rien à
factoriser pour eux : pas d'historique, pas de voisins, pas de profil.

Cela disqualifie d'emblée l'approche par défaut enseignée partout — la
factorisation matricielle utilisateur × item. Elle ne peut servir que les 5,8 %
d'utilisateurs à ≥ 5 événements. Pour les 94 % restants, la seule information
disponible est **la session en cours** : ce que la personne vient de regarder,
il y a trente secondes.

C'est ce qui fait de ce projet un problème de **recommandation séquentielle /
par session**, pas un problème de filtrage collaboratif classique. Choisir la
mauvaise famille de modèles ici, c'est l'équivalent de choisir la mauvaise
maille dans le projet Dynamic Pricing : tout le reste devient inutile.

### 2.3 La rareté et la concentration

| | |
|---|---|
| Densité de la matrice visiteur × item | **0,00065 %** |
| Part d'items avec moins de 5 événements | **61,3 %** |
| Part des événements captée par le **top 1 %** des items | **22,9 %** |

Deux conséquences opérationnelles :

- **la popularité sera une référence redoutable.** Recommander simplement les
  items les plus vus des 7 derniers jours capte déjà une part importante des
  clics. Beaucoup de modèles sophistiqués ne la battent pas. Si vous ne codez
  pas cette référence en premier, vous n'aurez aucun moyen de savoir si votre
  modèle sert à quelque chose ;
- **le démarrage à froid côté item est massif** : 61 % du catalogue est presque
  invisible. Aucun modèle collaboratif ne peut recommander ces items — il faudra
  du contenu, ou de l'exploration délibérée.

### 2.4 Les attributs produits sont en grande partie inutilisables

`item_properties_part1.csv` et `part2.csv` contiennent 1 074 propriétés
distinctes. Sur ces 1 074 :

| Propriété | Lisible ? |
|---|---|
| `categoryid` | Oui (à joindre avec `category_tree.csv`) |
| `available` | Oui (disponibilité, 0/1) |
| Les **1 072 autres** (`888`, `790`, `6`, `283`…) | Non : **identifiants et valeurs hachés** |

Vous pouvez donc construire des variables de contenu à partir de la **catégorie**
et de la **disponibilité**, plus éventuellement des variables numériques
extraites des valeurs hachées commençant par `n` (elles encodent des nombres,
par exemple `n277.200`). Tout le reste est opaque : pas de titre, pas de marque,
pas de description.

**Conséquence directe :** l'approche « embeddings de texte produit » que vous
verrez dans 90 % des tutoriels modernes est **impossible ici**. Sachez-le avant
de perdre une semaine à la chercher.

**Deuxième piège :** ces fichiers sont **datés**. Une propriété a une valeur
*à un instant t*. Joindre naïvement la dernière valeur connue d'un item à un
événement du passé est une **fuite temporelle**. Il faut une jointure
« as-of » (`pd.merge_asof`).

### 2.5 Ce que 137 jours imposent

L'historique est court. Cela interdit :

- toute analyse de saisonnalité annuelle ;
- une validation à horizon long.

Et cela impose un découpage **temporel** : par exemple 110 jours
d'entraînement, 27 jours de test. Un découpage aléatoire des interactions
(erreur la plus fréquente dans les tutoriels de recommandation) reviendrait à
prédire le passé à partir du futur, et gonflerait tous vos scores.

### 2.6 Ce que le projet a mesuré (réalisé)

Protocole retenu : historique → validation 14 jours (coupée A/B par visiteur) →
test 14 jours, **touché une seule fois** (notebook 06). Cible : le prochain
produit *nouveau* d'une session. Bloc de 10 produits.

| Test — 44 112 positions | hit@10 | produits ensuite mis au panier | achetés |
|---|---|---|---|
| Popularité globale | 0,6 % | 0,9 % | 1,3 % |
| **ALS (factorisation, le modèle des cours)** | **3,7 %** | 2,5 % | 2,4 % |
| Popularité de la catégorie (règle de merchandising) | 13,6 % | 12,1 % | 8,6 % |
| Co-visitation de session | 26,3 % | 22,1 % | 22,1 % |
| **Ranker LightGBM sur candidats de co-visitation** | **30,6 %** | **25,6 %** | **25,0 %** |

**Les trois contrastes à retenir :**

1. **3,7 % contre 13,6 %.** La factorisation matricielle fait **quatre fois
   moins bien qu'une règle de merchandising** sans aucun apprentissage. C'est la
   conséquence directe du « 71 % » de la section 2.2 : la matrice
   visiteur × produit est presque vide.
2. **67,7 % des paniers portent sur un produit déjà vu dans la session.** Un
   modèle qui « recommande ce qu'on a déjà regardé » battrait tout le monde hors
   ligne en n'apprenant rien au visiteur. Exclure ces produits de la cible est
   la décision qui rend l'évaluation honnête.
3. **Un hit hors ligne n'est pas une vente.** Le ranker « capte » 25 % des achats
   atteignables, mais l'uplift réel simulé (incrémentalité 5–30 %, visibilité
   50–100 %) n'est que de **+0,84 %** d'achats (P10–P90 : 0,37–1,42 %). Et un
   A/B test jugé sur les achats globaux demanderait **plus de 5 000 jours** de
   trafic : il faut le juger au niveau du bloc (2 à 19 jours).

---

## 3. Acquérir le savoir métier (la partie difficile)

### 3.1 Les cinq questions à poser avant de coder

Posez-les au responsable e-commerce, au chef de produit, au responsable
merchandising.

1. **« Où s'affiche la recommandation, et combien d'emplacements ai-je ? »**
   → Une bande de 5 produits sur une fiche article, un bloc « souvent achetés
   ensemble » au panier, et un e-mail de relance sont **trois problèmes
   différents**, avec trois jeux d'entraînement différents. Le contexte
   détermine tout.

2. **« Qu'est-ce que j'essaie de maximiser ? »**
   → Le clic ? L'ajout au panier ? Le chiffre d'affaires ? La marge ? La
   diversité du catalogue vendu ? Optimiser le clic pousse vers les produits
   racoleurs ; optimiser la marge change complètement le classement. **Ce n'est
   pas au data scientist de choisir.**

3. **« Que se passe-t-il aujourd'hui sans modèle ? »**
   → Tri par popularité ? Par nouveauté ? Sélection manuelle du merchandiser ?
   C'est votre **contrefactuel**, et c'est ce que votre modèle devra battre.

4. **« Ai-je le droit de faire de l'exploration ? »**
   → Pouvez-vous montrer délibérément des items mal classés à une petite
   fraction du trafic ? Sans cela, vous ne sortirez jamais du biais d'exposition
   et le catalogue se refermera sur lui-même. C'est une décision **métier**, pas
   technique.

5. **« Quelles sont les règles que je n'ai pas le droit de violer ? »**
   → Ne pas recommander un produit en rupture, ne pas recommander l'article que
   la personne vient d'acheter, exclusions contractuelles, mise en avant
   sponsorisée, quotas par marque. Ce sont des contraintes **dures** : un
   classement parfait qui les viole est inutilisable.

### 3.2 Le vocabulaire à maîtriser avant la première réunion

| Terme | Définition courte |
|---|---|
| **Feedback implicite** | on observe des clics/achats, jamais une note ; l'absence n'est pas un rejet |
| **Feedback explicite** | des notes ; c'est MovieLens, ce n'est pas votre cas |
| **Démarrage à froid** (*cold start*) | nouvel utilisateur ou nouvel item, sans historique |
| **Rappel des candidats** (*candidate retrieval*) | ramener 500 items plausibles parmi 235 000 |
| **Classement** (*ranking*) | ordonner finement ces 500 candidats |
| **Co-visitation** | « les gens qui ont vu A ont vu B » — la référence item-item de base |
| **Biais de position** | on clique sur le 1ᵉʳ résultat parce qu'il est 1ᵉʳ, pas parce qu'il est bon |
| **Biais d'exposition** | on ne peut cliquer que sur ce qui a été montré |
| **Boucle de rétroaction** | le modèle façonne les données qui l'entraîneront demain |
| **Évaluation hors politique** (*off-policy*) | estimer la performance d'un système qu'on n'a pas déployé |
| **IPS** (*inverse propensity scoring*) | la correction de base du biais d'exposition |
| **Diversité / sérendipité / couverture** | des objectifs légitimes que la précision ignore |
| **Chambre d'écho** (*filter bubble*) | le système enferme l'utilisateur dans ce qu'il connaît déjà |
| **Recall@k, NDCG@k, MAP@k, MRR** | les métriques de classement |
| **Effet de nouveauté** | tout nouveau système est cliqué au début, simplement parce qu'il change |

**Le piège de la popularité déguisée.** Beaucoup de modèles obtiennent de
bons scores hors ligne en apprenant, sans le dire, à reproduire le classement
par popularité. Ils sont alors **inutiles** : ils coûtent cher en calcul pour le
résultat d'un `value_counts()`. Le seul moyen de le détecter est de comparer
systématiquement à une référence de popularité et de mesurer la **couverture du
catalogue** de vos recommandations.

### 3.3 Trois habitudes qui remplacent des années d'expérience

1. **Regarder les recommandations à l'œil nu.** Prenez 20 sessions au hasard,
   affichez les 10 items recommandés, et demandez-vous si vous cliqueriez. Cinq
   minutes de cet exercice détectent plus de bugs qu'un tableau de NDCG.

2. **Demander à voir le bloc de recommandation actuel du site.** Sa position, sa
   taille, ce qu'il affiche déjà. Votre modèle devra s'y insérer, et son format
   contraint votre sortie.

3. **Terminer chaque analyse par : « quelle liste affichée change à cause de ce
   chiffre ? »** Si la réponse est « aucune », l'analyse est à refaire.

---

## 4. Le parcours technique, en quatre phases

Durées indicatives pour quelqu'un qui travaille à côté (5–8 h/semaine).

### Phase 1 — Les fondations : sessions, protocole et références (4 à 6 semaines)

**Objectif :** savoir construire un jeu d'évaluation honnête. C'est la phase où
se gagne ou se perd la crédibilité du projet.

À maîtriser :

- **la sessionnisation** : découper le flux d'événements par visiteur avec un
  délai d'inactivité (30 minutes est la convention) ; c'est l'unité d'analyse
  réelle quand 71 % des visiteurs n'ont qu'un événement ;
- **le découpage temporel** : entraîner sur les N premiers jours, tester sur les
  derniers. Jamais de découpage aléatoire ;
- **les protocoles d'évaluation** : *leave-one-out* temporel (masquer le dernier
  item de chaque session) vs découpage global par date. Savoir lequel vous
  utilisez et pourquoi ;
- **les métriques de classement** : Recall@k, NDCG@k, MAP@k, MRR — et surtout
  **couverture du catalogue** et **diversité**, qui révèlent les modèles qui ne
  font que réciter la popularité ;
- **les références obligatoires** : items les plus populaires (global, et
  glissant sur 7 jours), items les plus récemment vus, co-visitation simple.

Ressources :

- **« Recommender Systems: The Textbook »**, Charu Aggarwal — la référence
  complète et lisible. Les chapitres sur le feedback implicite et l'évaluation
  sont ceux qui comptent ici.
- **« Practical Recommender Systems »**, Kim Falk — orienté praticien, très bon
  sur la mise en production et les pièges d'évaluation. *C'est le meilleur point
  de départ, à lire en premier.*
- **« Recommender Systems Handbook »**, Ricci et al. — encyclopédique, à
  consulter par chapitre.

**Exercice de validation :** construisez le jeu de test temporel et calculez le
Recall@20 de la référence « top items des 7 derniers jours ». Si vous savez
expliquer pourquoi un découpage aléatoire donnerait un score bien meilleur et
totalement faux, la phase 1 est acquise.

---

### Phase 2 — Le feedback implicite et le biais d'exposition (2 à 4 mois) — **la phase décisive**

**Objectif :** savoir répondre à « qu'est-ce qui me permet d'affirmer que mon
système est meilleur que celui en place ? »

À maîtriser :

- **pourquoi le RMSE n'a aucun sens** en feedback implicite : il n'y a pas de
  note à prédire, et les zéros ne sont pas des rejets mais des non-expositions ;
- **l'échantillonnage négatif** : comment choisir les exemples négatifs, et
  pourquoi ce choix change davantage vos résultats que le modèle lui-même ;
- **BPR** (*Bayesian Personalized Ranking*) et **ALS pondéré par la confiance**
  (Hu, Koren & Volinsky, 2008) — les deux formulations historiques du feedback
  implicite ;
- **biais de position et biais d'exposition** : leur mécanisme, et pourquoi ils
  ne se corrigent pas en ajoutant des variables ;
- **IPS et évaluation hors politique** : estimer la performance d'un classement
  qu'on n'a jamais affiché, à partir des logs d'un autre système. C'est
  l'équivalent exact, en recommandation, de l'inférence causale en pricing ;
- **l'écart hors ligne / en ligne** : pourquoi un gain de NDCG hors ligne ne
  garantit **rien** en A/B test, et comment concevoir le test en ligne.

Ressources gratuites (excellentes) :

- **« Recommender Systems: Foundations and Trends »** et les tutoriels RecSys
  sur le *counterfactual learning to rank* (Joachims, Oosterhuis) — la meilleure
  entrée sur le biais de position.
- **« Causal Inference for The Brave and True »**, Matheus Facure — les
  chapitres sur les politiques et l'évaluation hors politique se transposent
  directement. 100 % Python.
- **La documentation d'`implicit`** (Ben Frederickson) — courte, claire, et elle
  explique le *pourquoi* de la pondération par confiance.

Articles fondateurs à lire (l'introduction suffit) :

- Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback
  Datasets* — l'origine d'ALS pondéré ;
- Rendle et al. (2009), *BPR* ;
- Hidasi et al. (2016), *GRU4Rec* — la recommandation par session ;
- Dacrema, Cremonesi & Jannach (2019), **« Are We Really Making Much
  Progress? »** — la douche froide salutaire : la plupart des modèles
  neuronaux publiés ne battent pas des références bien réglées. **À lire avant
  de coder un réseau de neurones.**

**Exercice de validation :** entraînez un ALS implicite, puis comparez-le à la
popularité glissante sur votre jeu de test temporel. Si l'écart est faible ou
négatif, expliquez pourquoi — et vous aurez compris la phase 2.

---

### Phase 3 — L'outillage (1 à 2 mois)

**Objectif :** savoir exécuter ce que la phase 2 vous a appris à concevoir.

Modèles :

- **`implicit`** (ALS, BPR, item-kNN) — rapide, éprouvé, c'est par là qu'on
  commence ;
- **`LightFM`** — hybride collaboratif + contenu, précieux ici pour le
  démarrage à froid item via `categoryid` ;
- **`RecBole`** — plus de 100 modèles avec un protocole d'évaluation unifié ;
  idéal pour comparer sans réimplémenter ;
- **`Merlin` / `Transformers4Rec`** (NVIDIA) — modèles séquentiels
  (GRU4Rec, SASRec, BERT4Rec) pour la recommandation par session ;
- **`LightGBM` en mode `lambdarank`** — pour l'étage de *ranking* après le
  rappel des candidats. Souvent la meilleure rentabilité effort/gain.

Recherche de voisins :

- **`faiss`** (Meta), **`hnswlib`**, ou **`Qdrant`** — indexation vectorielle
  pour retrouver les k plus proches items en millisecondes sur 235 000 items.

Traitement des données :

- **`polars`** ou **`DuckDB`** — 2,7 millions d'événements et 850 Mo de
  propriétés produits passent mal en pandas naïf ; ces deux outils changent la
  vie sur ce volume ;
- `pd.merge_asof` — la jointure temporelle correcte pour les propriétés datées.

MLOps :

- **MLflow**, **FastAPI**, **Docker**, **GitHub Actions** — comme dans vos
  autres projets ; la documentation officielle suffit ;
- **Attention :** spécificité de la recommandation : la **latence** est une contrainte de
  premier ordre. Une reco à 300 ms n'est pas déployable. D'où l'architecture en
  deux étages (rappel rapide, puis classement fin sur peu de candidats).
- **« Designing Machine Learning Systems »**, Chip Huyen — le chapitre sur les
  systèmes de recommandation en production est excellent.

---

### Phase 4 — La recommandation avancée (en continu)

À ce stade vous êtes opérationnel. Ceci vous rend spécialiste.

- **Modèles séquentiels** — SASRec, BERT4Rec, et les approches par
  transformeur. C'est la famille naturelle pour vos données, vu la structure en
  sessions.
- **Bandits contextuels et exploration** — la vraie réponse au biais
  d'exposition : Thompson sampling, LinUCB. Ils permettent d'apprendre en
  affichant, plutôt que d'apprendre sur les décisions d'un autre.
- **Apprentissage à classer contrefactuel** — corriger le biais de position par
  IPS, ou l'estimer conjointement (*dual learning algorithm*).
- **Objectifs multiples** — concilier clic, marge, diversité et couverture.
  Scalarisation pondérée, ou optimisation sous contrainte (`OR-Tools`).
- **Recommandation consciente du prix** — c'est le pont vers vos projets de
  tarification : recommander un produit change sa demande, donc son élasticité
  observée. *La recommandation et le pricing sont deux leviers sur la même
  courbe de demande.*
- **Blogs d'ingénierie** — Spotify, Netflix, Pinterest, Etsy, Alibaba et
  Amazon Science publient régulièrement sur leurs systèmes réels. La conférence
  **RecSys** (actes en accès libre) est la référence du domaine.

---

## 5. La checklist réutilisable

Imprimez-la. Elle s'applique à **tout** projet de recommandation.

### Avant de coder

- [ ] Où s'affiche la reco, et **combien d'emplacements** ?
- [ ] Quelle **métrique métier** maximise-t-on (clic, panier, CA, marge) ?
- [ ] Quel est le **système actuel** ? *(mon contrefactuel)*
- [ ] Ai-je le droit de faire de l'**exploration** ?
- [ ] Quelles **règles dures** (rupture, déjà acheté, exclusions) ?
- [ ] Mon feedback est-il **implicite** ou explicite ? *(ici : implicite)*
- [ ] Quelle est la **part d'utilisateurs à interaction unique** ?
      *(71 % ici — cela change la famille de modèles)*

### Pendant l'analyse

- [ ] Mon découpage est-il **temporel** ?
- [ ] Ai-je **sessionnisé** correctement ?
- [ ] Mes jointures avec les propriétés produits sont-elles **as-of** ?
- [ ] Ai-je codé les **références** (popularité, co-visitation) **en premier** ?
- [ ] Mes négatifs sont-ils échantillonnés de façon **documentée** ?
- [ ] Mon modèle bat-il la **popularité glissante** ? De combien ?
- [ ] Quelle est la **couverture du catalogue** de mes recommandations ?
      *(si elle est faible, je réinvente la popularité)*
- [ ] Ai-je regardé **20 sessions à l'œil nu** ?

### Avant de livrer

- [ ] Ai-je exprimé le gain en **métrique métier**, pas seulement en NDCG ?
- [ ] Ai-je mesuré la **latence** de bout en bout ?
- [ ] Ai-je traité le **démarrage à froid** (nouvel item, nouveau visiteur) ?
- [ ] Ai-je prévu un **A/B test** plutôt qu'un basculement complet ?
- [ ] Ai-je documenté le **biais d'exposition** et ses conséquences ?
- [ ] Ai-je prévu la **surveillance** (dérive, effondrement de la diversité) ?
- [ ] Ai-je écrit ce que je **ne sais pas** ?

---

## 6. Réaliser ce projet : six étapes progressives

Ces six étapes sont à la fois des exercices d'apprentissage **et le plan de
travail du projet**. Elles correspondent aux notebooks à écrire dans
`notebooks/`.

**Étape 1 — `01_exploration_evenements.ipynb` : le profilage.**
Reproduisez les mesures de la section 2 : volumes, taux de conversion,
distribution des événements par visiteur et par item, densité, concentration.
*Faites-le avant tout le reste : c'est ce profil qui décide de l'architecture,
et il tient en une heure.*

**Étape 2 — `02_sessions_et_protocole.ipynb` : le jeu d'évaluation.**
Sessionnisez avec un délai de 30 minutes. Construisez le découpage temporel.
Codez les métriques Recall@k, NDCG@k, couverture. *Rien de tout cela n'est de
la modélisation, et c'est pourtant la moitié de la valeur du projet.*

**Étape 3 — `03_references.ipynb` : les modèles à battre.**
Popularité globale, popularité glissante 7 jours, co-visitation item-item,
« derniers items vus ». Mesurez-les. Vous obtiendrez le seuil que tout le reste
devra dépasser. *Beaucoup de projets s'arrêtent ici sans le savoir, parce que
rien ne bat la popularité glissante.*

**Étape 4 — `04_filtrage_collaboratif.ipynb` : ALS et BPR.**
Entraînez ALS pondéré (`implicit`) et BPR. Comparez aux références **sur les
5,8 % d'utilisateurs à ≥ 5 événements**, puis sur l'ensemble. Constatez l'écart.
*C'est l'exercice qui rend concret le « 71 % » de la section 2.2.*

**Étape 5 — `05_recommandation_par_session.ipynb` : le modèle adapté.**
Modèle séquentiel (GRU4Rec ou SASRec) sur les sessions. Comparez à la
co-visitation. Puis mesurez la couverture du catalogue de chaque approche.
*C'est l'exercice qui vous fera passer junior → confirmé : découvrir qu'un
modèle qui gagne en NDCG peut perdre en couverture, et qu'il faut arbitrer.*

**Étape 6 — `06_service_et_api.ipynb` + déploiement.**
Index `faiss`, API FastAPI `/recommend`, contraintes dures (exclure les items
indisponibles via la propriété `available`, exclure les items déjà achetés),
mesure de latence, Docker, tests. Techniquement le plus facile des six, mais
c'est ce qui transforme une analyse en produit.

---

## 7. Les sept pièges classiques de la recommandation

1. **Le découpage aléatoire.** Le piège n°1, et il est silencieux : il gonfle
   tous les scores en laissant le modèle prédire le passé à partir du futur.
2. **Réinventer la popularité sans s'en apercevoir.** Un modèle complexe qui
   n'est pas comparé à un `value_counts()` glissant n'a aucune valeur démontrée.
3. **Utiliser le RMSE ou la MAE en feedback implicite.** Il n'y a pas de note à
   prédire, et un zéro n'est pas un rejet.
4. **Traiter les non-clics comme des rejets.** Un item non cliqué n'a peut-être
   jamais été affiché. C'est le biais d'exposition.
5. **Ignorer le démarrage à froid.** 61 % de votre catalogue a moins de 5
   interactions ; aucun modèle collaboratif ne peut le recommander.
6. **Croire qu'un gain hors ligne se transfère en ligne.** Il ne se transfère
   pas systématiquement. Seul l'A/B test tranche.
7. **Optimiser le clic et croire qu'on optimise le business.** Le clic n'est pas
   la marge, et un système qui maximise le clic peut réduire le panier moyen et
   appauvrir le catalogue vendu.

---

## 8. Ce qu'il faut retenir

Sur ces données, **71,2 % des visiteurs ont une seule interaction** et **0,83 %
ont acheté**. Aucune amélioration d'algorithme de factorisation ne changera ces
deux nombres. Ils imposent l'architecture : session plutôt que profil,
co-visitation plutôt que factorisation, exploration plutôt que exploitation pure.

Ce que le savoir métier apporte, ce n'est pas un algorithme de plus. C'est la
capacité de **lire le profil des données avant de choisir la famille de
modèles** — et de reconnaître que la question posée par un cours sur MovieLens
n'est pas celle que posent vos données.

Un data scientist junior qui maîtrise la factorisation matricielle mais pas
l'évaluation produira des NDCG flatteurs et des recommandations sans effet.
L'inverse — une co-visitation simple, honnêtement évaluée en temps, comparée à
la popularité, testée en A/B — produit un système qui gagne réellement des
euros.

**Si vous devez choisir un seul livre pour commencer : « Practical Recommender
Systems » de Kim Falk. Un seul article : « Are We Really Making Much Progress? »
de Dacrema et al. Et un seul exercice : l'étape 1.**
