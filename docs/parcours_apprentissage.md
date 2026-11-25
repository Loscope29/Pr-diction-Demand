# Reproduire ce genre de travail — parcours pour un data scientist junior

> Note de lecture : les titres de livres et de packages ci-dessous sont donnés
> pour être cherchés par leur nom. Les éditions, URL et versions changent —
> vérifiez toujours la version courante. Ce qui ne change pas, c'est **l'ordre**
> dans lequel apprendre ces choses.

---

## 1. Le diagnostic : quatre compétences, une seule enseignée

Ce projet a mobilisé quatre compétences distinctes :

| Compétence | Poids réel | Où on l'apprend |
|---|---|---|
| **Savoir métier supply chain** (délai, stock de sécurité, coût de rupture) | ~30 % | presque nulle part |
| **Théorie de la décision sous incertitude** (quantiles, newsvendor) | ~35 % | en recherche opérationnelle, pas en data science |
| **Machine learning / séries temporelles** | ~20 % | partout |
| **Ingénierie logicielle** (API, Docker, CI/CD, tests) | ~15 % | facilement |

**Le constat qui compte :** la validation de ce projet est sérieuse. Le
backtesting walk-forward sur 4 folds expansifs, avec early stopping sur un jeu
de validation distinct et réentraînement à chaque fold, est exactement ce qu'il
faut faire — et c'est plus rigoureux que la majorité des projets de prévision
qu'on croise.

Et pourtant, deux choses ont manqué, et ce sont les deux qui déterminent la
valeur du livrable :

1. **la prévision n'a jamais été comparée à une référence au bon grain** ;
2. **la décision de commande a été traitée comme un post-traitement**
   (`prévision × 1,20`) alors que c'est le cœur du problème.

C'est là que se joue toute la valeur. Une prévision médiocre exploitée avec la
bonne règle de commande bat une excellente prévision exploitée avec une règle
approximative.

### Prévision vs décision : la distinction fondamentale

| | Prévision | Décision |
|---|---|---|
| Question | « combien vais-je vendre ? » | « combien dois-je commander ? » |
| Sortie | un nombre (l'espérance) | une quantité, sous contrainte de coût |
| On valide par | MAE, RMSE, MAPE | **euros de rupture + euros de stockage** |
| Outil central | régression, séries temporelles | quantiles, modèle du vendeur de journaux |
| Danger | surajustement | **commander la moyenne** |

Un modèle de prévision répond à « quelle est la demande la plus probable ? ».
Un modèle de décision doit répondre à « quelle quantité minimise mon coût total
sachant que me tromper vers le bas coûte 7,5 fois plus cher que me tromper vers
le haut ? ». La réponse à la seconde question **n'est jamais la moyenne**.

**Si vous ne retenez qu'une chose de ce document : la bonne commande n'est pas
la prévision. C'est un quantile de la prévision.**

---

## 2. Ce que les chiffres de ce projet disent vraiment

Les constats ci-dessous ont été obtenus en **recalculant** sur les données du
projet (`data/processed/demand_forecasting_features.csv`), avec le protocole de
backtesting du projet (`7-Backtesting.ipynb` : 4 folds, 90 jours de test,
60 jours de validation, XGBoost identique, `random_state=42`).

### 2.1 Le grain d'analyse ne correspond pas au grain des variables

Le `segment_id` est construit à partir de `Category × Region`, soit **19
segments**. Or les données comptent **100 lignes par jour** (5 magasins ×
20 produits), et `Store ID` / `Product ID` ont été supprimés au notebook 1. Il
reste donc **en moyenne 5,3 lignes par (segment, jour)**.

Conséquence sur `df.groupby("segment_id")["Demand"].shift(1)` :

| Variable | Ce qu'elle prétend être | Ce qu'elle est réellement |
|---|---|---|
| `Demand_lag1` | la demande d'hier | **81,1 % du temps : une autre ligne du *même jour*** |
| `Demand_lag7` | la demande d'il y a 7 jours | médiane : **1 jour** en arrière |
| `Demand_lag14` | la demande d'il y a 14 jours | médiane : **2 jours** en arrière |
| `Demand_roll30_mean` | moyenne sur 30 jours | moyenne sur ≈ **6 jours** |

`shift(1)` décale d'**une ligne**, pas d'**un jour**. Quand un groupe contient
plusieurs lignes par date, le décalage ne franchit pas la frontière de journée.
Le « lag 1 » est donc, dans 4 cas sur 5, la demande d'un magasin voisin **le
jour même** — une information qui n'existe pas au moment de décider.

C'est exactement la même erreur que confondre la maille de décision et la maille
d'analyse : **avant tout `shift()`, il faut vérifier que le groupe possède une
seule ligne par période.**

### 2.2 Et pourtant : ces variables n'apportent rien

Le réflexe serait de crier à la fuite de données et de tout refaire. Vérifions
plutôt. Trois backtests, même protocole, seules les variables de lag changent :

| Variante | MAE | RMSE |
|---|---|---|
| A. lags du projet (81 % du même jour) | **26,33** | 34,37 |
| B. **aucune** variable de lag ni de moyenne mobile | **26,24** | 34,23 |
| C. lags corrects, calculés sur un panel `segment × jour` | **26,37** | 34,42 |

Les trois sont **indiscernables**. Deux conclusions, et la seconde est plus
importante que la première :

1. **la fuite est bénigne** — les métriques publiées (MAE 26,27) sont honnêtes,
   il n'y a pas de score gonflé à corriger ;
2. **tout le travail de feature engineering du notebook 4 n'a servi à rien.**
   Les lags, les moyennes mobiles, les interactions `Category × Epidemic` :
   zéro apport mesurable. Sur ce jeu, la demande est essentiellement sans
   mémoire au niveau du segment.

C'est un résultat précieux, et il ne s'obtient qu'en **testant la variante
sans**. La règle : *toute famille de variables doit être justifiée par une
ablation, pas par l'intuition.*

**Attention :** Attention à ne pas généraliser : sur des données de vente réelles, les lags
sont presque toujours le signal dominant. Ici, ils ne le sont pas parce que le
jeu est synthétique et que le grain retenu écrase la dynamique temporelle.

### 2.3 Le tableau de comparaison du README compare deux choses différentes

Le README affiche côte à côte :

| Modèle | MAE | Grain réel |
|---|---|---|
| Naïve saisonnière lag365 | 13,66 | **moyenne journalière (1 point/jour)** |
| Régression linéaire | 5,37 | **moyenne journalière** |
| XGBoost baseline | 5,86 | **moyenne journalière** |
| XGBoost walk-forward (métrique publiée) | **26,27** | **ligne segment (≈100 points/jour)** |

Ces chiffres ne sont pas comparables. Le notebook 5 agrège la demande par
`groupby("Date").mean()` — soit une moyenne sur 100 lignes, ce qui divise
l'écart-type du bruit par environ √100 = 10. Une MAE de 5 sur une moyenne de
100 observations et une MAE de 26 sur une observation individuelle peuvent
décrire **exactement le même modèle**.

Le notebook 6 s'en aperçoit (`9bis. COMPARAISON EQUITABLE`) et ré-agrège — c'est
le bon réflexe. Mais le README a conservé le tableau non corrigé, et c'est lui
que lira un recruteur ou un manager.

**Voici les vraies références, au bon grain (ligne segment, mêmes 4 folds) :**

| Référence | MAE |
|---|---|
| Prédire la moyenne globale du train | 37,74 |
| Prédire la moyenne du segment | 34,91 |
| Naïf : la demande du segment la veille | **32,28** |
| **XGBoost du projet** | **26,27** |

Le modèle bat le naïf de **19 %** (MASE ≈ 0,81). C'est un résultat réel, modeste
et défendable. C'est ce qu'il faut annoncer.

### 2.4 Le MAPE à 37 % n'a pas la cause que le notebook lui attribue

Le notebook 6 diagnostique l'explosion du MAPE par les valeurs proches de zéro.
Vérification : **0,27 % des lignes seulement ont `Demand < 10`**, pour une
moyenne de 104 et un minimum de 4. Ce n'est pas l'explication.

La vraie cause est la même qu'en 2.3 : **le MAPE de 5,7 % était calculé sur des
moyennes journalières et celui de 36,9 % sur des lignes individuelles.** Une MAE
de 26 sur une demande moyenne de 104 donne mécaniquement un MAPE d'environ 30 à
37 %. Il n'y a rien d'anormal à expliquer.

Le bon réflexe n'est pas de justifier le MAPE, c'est de **changer de métrique** :

- **WAPE** (`Σ|erreur| / Σréel`) — insensible aux petites valeurs, additive,
  c'est la métrique standard en supply chain ;
- **MASE** — l'erreur rapportée à celle du modèle naïf. Une MASE < 1 signifie
  « mieux que ne rien faire ». Ici : **0,81** ;
- **RMSSE** — la métrique officielle de la compétition M5, la référence du
  domaine.

### 2.5 Le point le plus coûteux : la règle de commande

Le notebook 8 pose les paramètres métier :

```python
MARGE_PERDUE_PAR_UNITE  = 15.0   # coût d'une unité manquante (rupture)
COUT_STOCKAGE_PAR_UNITE =  2.0   # coût d'une unité en trop
SAFETY_STOCK_PCT        =  0.20  # commande = prévision × 1.20
```

Ces deux coûts sont **asymétriques dans un rapport de 7,5**. La théorie du
*vendeur de journaux* (newsvendor) donne alors directement la quantité optimale :
il faut commander le **quantile** de la distribution de la demande au niveau

```
fractile critique = Cu / (Cu + Co) = 15 / (15 + 2) = 0.882
```

Autrement dit : viser un **niveau de service de 88,2 %**, pas la moyenne.

Mesuré sur les résidus du fold 4 (écart-type ≈ 34) :

| | Marge ajoutée à la prévision |
|---|---|
| Quantile 0,882 des résidus (optimum théorique) | **+39,0 unités** |
| Règle du projet (`× 1,20`) | **+20,8 unités** |
| Niveau de service effectivement atteint | **74,4 %** au lieu de 88,2 % |

Et le coût total, sur les mêmes prévisions, sans toucher au modèle :

| Règle de réapprovisionnement | Coût total | Taux de rupture |
|---|---|---|
| Commander la prévision brute | 2 001 406 € | 47,7 % |
| **Commander prévision × 1,20 (règle du projet)** | **1 220 667 €** | **25,6 %** |
| **Commander prévision + quantile 0,88 des résidus** | **1 080 055 €** | **11,8 %** |

**−11,5 % de coût, et le taux de rupture divisé par deux, sans réentraîner quoi
que ce soit.** Juste en remplaçant une marge forfaitaire par le quantile que les
coûts métier imposent.

C'est le résultat central de ce document. Toute l'énergie dépensée à gagner
0,5 point de MAE est dominée, d'un ordre de grandeur, par le choix de la règle
de commande — qui tenait en une ligne de code.

### 2.6 Un dernier point : l'horizon de validation n'est pas l'horizon de décision

`LEAD_TIME_JOURS = 3`. La décision de commande porte donc sur la demande à
**J+3**. Mais le modèle est validé à **J+0** : il reçoit `Demand_lag1`, c'est-à-
dire (dans l'intention) la demande de la veille.

Au moment réel de commander, cette information n'existe pas pour J+1, J+2, J+3.
Il faudrait :

- soit une **prévision récursive** (réinjecter ses propres prédictions, avec
  l'accumulation d'erreur que cela implique) ;
- soit des **modèles directs par horizon** (un modèle pour h=1, un pour h=2,
  un pour h=3) — approche plus robuste et généralement préférée ;
- soit, si l'on garde les lags, mesurer explicitement la dégradation entre h=1
  et h=3.

L'API expose ce problème en le déléguant : `demand_lag1` est un champ que
l'appelant doit fournir. En production, personne ne saura quoi y mettre pour une
commande à 3 jours. **Une API dont les entrées ne sont pas disponibles au moment
de la décision n'est pas déployable**, quelle que soit la qualité de ses tests.

---

## 3. Acquérir le savoir métier (la partie difficile)

Le savoir métier ne s'apprend pas en lisant. Il s'attrape en posant des
questions bêtes à des gens qui font le travail.

### 3.1 Les cinq questions à poser avant de coder

Posez-les au responsable supply chain, au planificateur, au directeur des
opérations. Elles paraissent naïves ; ce sont elles qui structurent tout le
projet.

1. **« Qui décide de la commande, à quelle maille, à quelle fréquence ? »**
   → Ça donne la maille d'analyse et l'horizon. Si l'on commande par
   magasin × référence × semaine, prévoir par catégorie × région × jour ne sert
   à personne. **Ce projet s'est joué là.**

2. **« Quel est le délai entre la commande et la réception ? »**
   → C'est l'**horizon de prédiction**, non négociable. Un délai de 3 jours
   impose de prévoir à 3 jours, pas à 1.

3. **« Que coûte une unité manquante, et que coûte une unité en trop ? »**
   → Ces deux nombres **définissent** la règle de commande via le fractile
   critique. Sans eux, on ne peut pas décider — seulement prévoir. Et l'unité
   manquante coûte souvent bien plus que la marge perdue : rupture de linéaire,
   client parti chez le concurrent, pénalité contractuelle.

4. **« Vos ventes historiques sont-elles des ventes ou de la demande ? »**
   → **La question piège.** On n'observe jamais la demande : on observe les
   ventes, plafonnées par le stock. Ici la colonne `Demand` est fournie toute
   faite (jeu synthétique) — vous ne l'aurez jamais en entreprise.

5. **« Qu'est-ce qui vous empêche de commander la quantité que je recommande ? »**
   → Quantité minimale de commande, colisage, capacité d'entrepôt, budget,
   péremption. Ce sont des contraintes **dures** ; une recommandation qui les
   ignore est inapplicable même si elle est mathématiquement optimale.

### 3.2 Le vocabulaire à maîtriser avant la première réunion

| Terme | Définition courte |
|---|---|
| **Demande vs ventes** | la demande est ce que le client voulait ; la vente est ce qu'il a pu obtenir |
| **Demande censurée** | demande non observée parce que le produit était en rupture |
| **Rupture** (*stockout*) | vente perdue, invisible dans les données |
| **Surstock** | capital immobilisé, coût de possession, risque de démarque |
| **Délai de réapprovisionnement** (*lead time*) | temps entre la commande et la mise en rayon |
| **Période de revue** | fréquence à laquelle on regarde le stock et on commande |
| **Stock de sécurité** | tampon contre l'incertitude de la demande **et** du délai |
| **Point de commande** (*reorder point*) | niveau de stock déclenchant une commande |
| **Niveau de service** (*service level*) | probabilité de ne pas être en rupture sur un cycle |
| **Taux de service** (*fill rate*) | part de la demande effectivement servie — ce n'est pas la même chose |
| **Fractile critique** | `Cu / (Cu + Co)` — le quantile à viser |
| **Newsvendor** | le modèle de décision de base, une seule formule, tout en découle |
| **Demande intermittente** | beaucoup de jours à zéro — les modèles classiques échouent |
| **Effet coup de fouet** (*bullwhip*) | l'amplification de la variabilité en remontant la chaîne |
| **Cannibalisation / halo** | l'effet d'une référence sur les ventes d'une autre |
| **Réconciliation hiérarchique** | faire en sorte que les prévisions par segment somment au total |

**Le piège de la demande censurée.** Si un produit est en rupture, les ventes
observées tombent à zéro — mais la demande réelle ne l'était pas. Un modèle
naïf apprend « la demande était faible », commande moins, provoque une nouvelle
rupture, et **la boucle se referme sur elle-même**. C'est le mécanisme d'échec
n°1 des systèmes de prévision en retail.

Le notebook 3 de ce projet aborde le sujet (ratio `Units Sold / Inventory
Level`) — c'est un très bon réflexe, rare chez un junior. Le jeu de données
n'a pas le problème (`Demand` est donné directement), mais ce sera votre premier
obstacle en entreprise.

### 3.3 Trois habitudes qui remplacent des années d'expérience

1. **Passer une journée en entrepôt ou en réserve de magasin.** Voir ce que
   « colisage par 12 » et « la palette ne rentre pas » signifient concrètement
   fait plus pour la qualité d'un modèle que trois notebooks.

2. **Demander à voir la commande que le planificateur passe aujourd'hui.**
   Comparer votre recommandation à la sienne, ligne à ligne, sur 20 références.
   Les écarts vous apprendront les contraintes que personne n'a pensé à
   mentionner.

3. **Terminer chaque analyse par : « quelle commande change à cause de ce
   chiffre ? »** Si la réponse est « aucune », l'analyse est à refaire quelle
   que soit sa qualité technique.

---

## 4. Le parcours technique, en quatre phases

Durées indicatives pour quelqu'un qui travaille à côté (5–8 h/semaine).

### Phase 1 — Les fondations : séries temporelles et grain (4 à 6 semaines)

**Objectif :** savoir construire un panel propre et évaluer une prévision
honnêtement.

À maîtriser :

- **le grain** : une ligne = une entité × une période, et rien d'autre.
  Vérifier `df.groupby([entité, période]).size().max() == 1` **avant** tout
  `shift()` ou `rolling()`. *C'est le contrôle qui aurait évité la section 2.1.*
- **décomposition** tendance / saisonnalité / résidu, stationnarité (ADF, KPSS),
  ACF et PACF — tout cela est déjà bien fait dans le notebook 2 ;
- **validation temporelle** : jamais de `train_test_split` aléatoire, toujours
  un découpage chronologique, puis un **walk-forward** — également bien fait ici ;
- **modèles de référence obligatoires** : naïf, naïf saisonnier, moyenne mobile.
  Ils doivent être calculés **au même grain** que le modèle ;
- **métriques** : MAE, RMSE, et surtout **WAPE**, **MASE**, **RMSSE**. Savoir
  pourquoi le MAPE est trompeur.

Ressources :

- **« Forecasting: Principles and Practice »**, Hyndman & Athanasopoulos —
  gratuit en ligne, la référence absolue du domaine. Les chapitres sur
  l'évaluation et sur les modèles de référence sont exactement ce qu'il faut.
  *C'est le meilleur point de départ, à lire en premier.*
- **Les rapports de la compétition M5** (Makridakis et al.) — ce que les
  méthodes gagnantes ont réellement fait sur des données de vente Walmart.
- **« Forecasting and Predictive Analytics »**, Nikolaos Kourentzes — pour
  approfondir l'évaluation.

**Exercice de validation :** sur ce jeu, recalculez les trois références de la
section 2.3 au grain segment. Si votre modèle ne bat pas le naïf, vous savez
pourquoi il ne faut pas le déployer. La phase 1 est acquise.

---

### Phase 2 — Décider sous incertitude (2 à 4 mois) — **la phase décisive**

**Objectif :** savoir répondre à « combien je commande », pas seulement
« combien je vends ».

À maîtriser :

- **le modèle du vendeur de journaux** — sa démonstration tient en dix lignes et
  c'est la formule la plus rentable de tout le domaine :
  `Q* = F⁻¹(Cu / (Cu + Co))` ;
- **prévision probabiliste** : prédire une *distribution*, pas un point. Niveaux
  de service, intervalles de prédiction, quantiles ;
- **régression quantile** et **pinball loss** — comment entraîner directement un
  modèle qui prédit le quantile 0,88 au lieu de la moyenne
  (`XGBoost` : `objective="reg:quantileerror"` ; `LightGBM` :
  `objective="quantile"`) ;
- pourquoi entraîner sur MAE optimise la **médiane** et sur RMSE la **moyenne** —
  et pourquoi aucune des deux n'est ce dont la décision a besoin ;
- **stock de sécurité** : la formule classique `z × σ × √(lead time)`, ses
  hypothèses (normalité, indépendance) et quand elles cassent ;
- **politiques d'inventaire** : (s, S), (R, Q), *base stock*, et le rôle de la
  période de revue ;
- **backtest de la décision, pas seulement de la prévision** : simuler la
  politique de commande et compter les euros — c'est ce que fait le notebook 8,
  et c'est la bonne idée ; il ne lui manque que le quantile.

Ressources :

- **« Inventory and Production Management in Supply Chains »**, Silver, Pyke &
  Thomas — la référence classique ; le chapitre newsvendor suffit pour
  commencer.
- **« Fundamentals of Supply Chain Theory »**, Snyder & Shen — plus moderne,
  très clair sur la partie stochastique.
- **« Forecasting: Principles and Practice »**, chapitres sur la prévision
  probabiliste et les intervalles.
- **« Inventory Optimization »**, Nicolas Vandeput — orienté praticien, en
  Python, exactement le pont entre prévision et décision qui manque ici.

**Exercice de validation :** reprenez ce projet. Remplacez `× 1,20` par le
quantile 0,882 des résidus et retrouvez la table de la section 2.5. Puis
expliquez à voix haute, sans lire, **pourquoi** le fractile critique vaut
`Cu/(Cu+Co)`. Si vous savez le démontrer, la phase 2 est acquise.

---

### Phase 3 — L'outillage (1 à 2 mois)

**Objectif :** savoir exécuter ce que la phase 2 vous a appris à concevoir.

Prévision :

- `statsmodels` — décomposition, ARIMA, tests de stationnarité (déjà utilisé) ;
- `XGBoost` / `LightGBM` — les gagnants de M5 ; `reg:quantileerror` et
  `objective="quantile"` pour la prévision probabiliste ;
- **`statsforecast`, `mlforecast`, `neuralforecast` (Nixtla)** — les bibliothèques
  de référence actuelles. `mlforecast` gère les lags et les fenêtres glissantes
  **au bon grain, automatiquement** : elle rend impossible l'erreur de la
  section 2.1 ;
- `sktime` — API unifiée, bonne gestion de la validation temporelle ;
- `Prophet` — utile pour un premier repère lisible ; rarement le meilleur.
  Utilisé ici, mais uniquement sur la série agrégée — attention à la
  comparabilité ;
- `skforecast` — très bon pour la prévision récursive et multi-horizon.

Décision et optimisation :

- `scipy.stats` — quantiles des distributions, tout le newsvendor tient dedans ;
- `PuLP` ou `OR-Tools` — dès qu'il y a des contraintes de portefeuille (budget
  global, capacité d'entrepôt, colisage, quantité minimale de commande) ;
- `simpy` — simulation à événements discrets, pour tester une politique
  d'inventaire complète avant de la déployer.

MLOps :

- **MLflow**, **FastAPI**, **Pydantic v2**, **Docker**, **GitHub Actions** —
  tous déjà en place dans ce projet ; la documentation officielle de chacun
  suffit, elles sont bonnes ;
- **Evidently** ou **NannyML** — surveillance de la dérive. Une prévision de
  demande se dégrade vite et silencieusement ;
- **« Designing Machine Learning Systems »**, Chip Huyen — pour comprendre
  *pourquoi* on met tout ça en place ;
- **Made With ML** (Goku Mohandas) — gratuit, du notebook à la production.

---

### Phase 4 — La prévision avancée (en continu)

À ce stade vous êtes opérationnel. Ceci vous rend spécialiste.

- **Modèles globaux** — un seul modèle entraîné sur toutes les séries, avec
  l'identifiant de série en variable. C'est ce qui a gagné M5 et c'est déjà, de
  fait, ce que fait ce projet. Comprendre *pourquoi* ça marche mieux que N
  modèles locaux est un vrai palier.
- **Prévision hiérarchique et réconciliation** — les prévisions par
  segment doivent sommer au total région, puis au total national.
  Réconciliation MinT. Package : `hierarchicalforecast` (Nixtla).
- **Demande intermittente** — méthodes de Croston, TSB, agrégation temporelle
  (ADIDA, MAPA) pour les références à rotation lente. Package : `intermittent`
  ou les implémentations de `statsforecast`.
- **Demande censurée** — récupérer la demande vraie à partir des ventes
  plafonnées : exclusion des jours de rupture, régression censurée (Tobit),
  approches par survie.
- **Effets prix, promotions et cannibalisation** — élasticités croisées,
  estimation de demande structurelle. C'est le pont vers le projet de
  tarification dynamique : *la prévision de demande et l'optimisation de prix
  sont le même problème vu de deux côtés.*
- **Blogs d'ingénierie** — Amazon Science, Walmart Global Tech, Zalando,
  Instacart, DoorDash publient régulièrement sur leurs systèmes de prévision et
  de réapprovisionnement réels. C'est là qu'on voit les contraintes de
  production que les livres ignorent.

---

## 5. La checklist réutilisable

Imprimez-la. Elle s'applique à **tout** projet de prévision de demande.

### Avant de coder

- [ ] Qui commande, à quelle **maille**, à quelle **fréquence** ?
- [ ] Quel est le **délai de réapprovisionnement** ? *(= mon horizon)*
- [ ] Quel est le **coût d'une rupture** et le **coût d'une unité en trop** ?
- [ ] Mes données sont-elles de la **demande** ou des **ventes censurées** ?
- [ ] Y a-t-il des **ruptures de stock** dans l'historique ?
- [ ] Quelles contraintes dures (colisage, minimum de commande, capacité) ?
- [ ] Quelle est la **méthode actuelle** de commande ? *(mon contrefactuel)*

### Pendant l'analyse

- [ ] Mon groupe a-t-il **une seule ligne par période** avant tout `shift()` ?
      *(le test qui aurait tout changé ici)*
- [ ] Mes lags reculent-ils du bon nombre de **jours**, pas de **lignes** ?
- [ ] Ai-je fait l'**ablation** de chaque famille de variables ?
- [ ] Mes références naïves sont-elles calculées **au même grain** que le modèle ?
- [ ] Ma validation est-elle **temporelle** et **walk-forward** ?
- [ ] L'early stopping se fait-il sur un jeu **distinct** du test ?
- [ ] Mon **horizon de validation** est-il celui de la **décision** ?
- [ ] Ma métrique est-elle robuste aux petites valeurs ? *(WAPE, MASE, RMSSE)*

### Avant de livrer

- [ ] Ai-je exprimé le résultat en **euros**, pas seulement en MAE ?
- [ ] Ma MASE est-elle **< 1** ? *(sinon le modèle naïf est meilleur)*
- [ ] Ma règle de commande utilise-t-elle le **fractile critique** ?
- [ ] Ai-je simulé la **politique complète**, pas seulement la prévision ?
- [ ] Quelle est la **sensibilité** à mes hypothèses de coût ?
- [ ] Les entrées de mon API sont-elles **disponibles au moment de décider** ?
- [ ] Ai-je écrit ce que je **ne sais pas** ?
- [ ] Ai-je proposé un **déploiement progressif** sur quelques références plutôt
      qu'un basculement complet ?

---

## 6. Reproduire ce projet : six exercices progressifs

Faites-les dans l'ordre, sur ce jeu ou sur n'importe quelles données de vente.

**Exercice 1 — Le contrôle de grain.**
Avant tout, écrivez la vérification `groupby([entité, période]).size().max()`.
Appliquez-la à `segment_id × Date` sur ce projet. Constatez le 5,3. Puis
mesurez, comme en section 2.1, quel pourcentage des `lag1` provient du même
jour. *C'est trois lignes de code et c'est l'exercice le plus rentable des six.*

**Exercice 2 — L'ablation.**
Reproduisez la table de la section 2.2 : avec les lags, sans les lags, avec des
lags corrects. Le but n'est pas d'obtenir trois chiffres, c'est d'installer
définitivement le réflexe : **une variable qu'on n'a pas testée en ablation est
une variable dont on ignore la valeur.**

**Exercice 3 — Les vraies références.**
Codez les trois modèles naïfs de la section 2.3 au grain segment. Calculez la
MASE. Répondez à la question : « de combien mon modèle bat-il le fait de ne
rien faire ? »

**Exercice 4 — De la prévision à la commande.**
Codez le fractile critique, puis la commande `prévision + quantile(résidus)`.
Retrouvez la table de la section 2.5. Faites ensuite varier `Cu` et `Co` et
observez comment la quantité optimale se déplace. Trouvez le cas où `Cu < Co` et
vérifiez qu'il faut alors commander **moins** que la prévision.

**Exercice 5 — Le modèle entraîné pour la bonne cible.**
Réentraînez XGBoost avec `objective="reg:quantileerror"` et
`quantile_alpha=0.882`. Comparez au post-traitement de l'exercice 4. Discutez :
lequel préférer, et pourquoi la réponse dépend de l'hétéroscédasticité des
résidus. *C'est l'exercice qui vous fera passer junior → confirmé.*

**Exercice 6 — L'horizon honnête.**
Réévaluez le modèle à h=1, h=3 et h=7 en prévision récursive. Mesurez la
dégradation. Puis entraînez trois modèles directs, un par horizon, et comparez.
Décidez lequel vous exposeriez dans l'API — et ce que l'appelant doit fournir.

---

## 7. Les sept pièges classiques de la prévision de demande

1. **Décaler des lignes au lieu de décaler des périodes.** `shift()` ne connaît
   pas les dates. Silencieux, invisible dans les métriques, et il suffit d'une
   ligne pour le détecter.
2. **Comparer des métriques calculées à des grains différents.** Une MAE de 5
   sur des moyennes journalières et une MAE de 26 sur des lignes individuelles
   peuvent décrire le même modèle.
3. **Ne pas calculer de référence naïve.** Sans MASE, on ne sait pas si le
   modèle sert à quelque chose. Beaucoup de projets de prévision déployés font
   moins bien que « la même chose que la semaine dernière ».
4. **Commander la moyenne.** Le péché originel. Quand rupture et surstock ne
   coûtent pas la même chose, la moyenne n'est jamais la bonne quantité.
5. **Confondre ventes et demande.** Les ruptures censurent l'historique, le
   modèle apprend à sous-commander, et la boucle se referme.
6. **Valider à un horizon différent de celui de la décision.** Un modèle
   excellent à J+1 peut être inutile pour une commande à J+3.
7. **Utiliser le MAPE.** Instable sur les petites valeurs, asymétrique (il
   pénalise davantage la sur-prévision), et non additif. WAPE ou MASE, toujours.

---

## 8. Ce qu'il faut retenir

Dans ce projet, **le même modèle et les mêmes prévisions** donnaient un coût de
1 220 667 € ou de 1 080 055 € selon la règle de commande — et le taux de rupture
passait de 25,6 % à 11,8 %. Une ligne de code. Pendant ce temps, tout le travail
de feature engineering du notebook 4 changeait la MAE de 26,24 à 26,33 : rien.

Et rien, dans la MAE, le RMSE ou le MAPE, ne signalait ni l'un ni l'autre.

Ce que le savoir métier apporte, ce n'est pas un algorithme de plus. C'est la
capacité de **savoir où se trouve réellement la valeur** — et de reconnaître
qu'elle est presque toujours dans la décision, pas dans la troisième décimale de
la prévision.

Un data scientist junior qui maîtrise le ML mais pas la décision produira des
prévisions précises et des commandes coûteuses. L'inverse — une prévision
moyenne exploitée avec le bon quantile — produit des décisions justes.

Ce projet fait déjà correctement les choses difficiles à faire : validation
walk-forward, séparation validation/test, exclusion des variables
contemporaines, simulation d'impact métier. Il ne lui manque que les choses
faciles à faire — et c'est de très loin la meilleure situation possible.

**Si vous devez choisir un seul livre pour commencer : « Forecasting: Principles
and Practice » de Hyndman & Athanasopoulos, gratuit en ligne. Et un seul
exercice : l'exercice 1.**
