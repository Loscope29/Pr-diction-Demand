# Rapport décisionnel — Prévision de la demande et règle de réapprovisionnement

*Destinataires : direction supply chain, responsables approvisionnement et contrôle de gestion.*
*Données : historique de ventes retail de 2 ans (janvier 2022 à janvier 2024), 5 magasins × 20 produits,
75 430 lignes regroupées en 19 segments catégorie × région. Jeu de données synthétique. Novembre 2026.*

---

## 1. Synthèse

**La prévision est fiable, mais ce n'est pas elle qui fait l'essentiel du gain : c'est la quantité
que l'on décide de commander à partir d'elle.**

Aujourd'hui, la règle prévue consiste à commander la prévision majorée de 20 % (`prévision × 1,20`).
Cette marge forfaitaire ne tient pas compte de ce que coûte une erreur dans chaque sens. Or, avec les
hypothèses de coûts retenues pour l'étude, **une unité manquante coûte 7,5 fois plus cher qu'une unité
en trop** (15 € de marge perdue contre 2 € de stockage). Dans ce cas, la bonne majoration n'est pas
de 20 % mais de **38 %**.

| Règle de commande | Coût total simulé | Taux de rupture |
|---|---:|---:|
| Commander la prévision seule | 8,06 M€ | 48,1 % |
| Commander la prévision × 1,20 (règle actuelle) | 4,92 M€ | 25,7 % |
| **Commander la prévision × 1,38 (règle recommandée)** | **4,19 M€** | **12,2 %** |

*Simulation sur 360 jours jamais vus par le modèle (4 périodes de 90 jours), 100 références par jour.
Le coefficient 1,38 a été fixé sur une période antérieure, puis appliqué tel quel à la période testée.*

**Résultat : −15 % de coût total et un taux de rupture divisé par deux, sans changer le modèle de
prévision.** On accepte un peu plus de stock pour éviter des ruptures beaucoup plus coûteuses.

**Ce chiffre dépend entièrement de deux coûts que les données ne contiennent pas.** Le bon
coefficient découle directement de leur rapport :

| Une unité manquante coûte… (par rapport à une unité en trop) | Coefficient à appliquer à la prévision | Taux de rupture attendu | Coût total par rapport à la règle ×1,20 |
|---|---:|---:|---:|
| 2 fois plus | × 1,12 | 34 % | −2 % |
| **3 fois plus** | **× 1,20** | 25 % | **identique** : la règle actuelle est optimale |
| 5 fois plus | × 1,31 | 17 % | −5 % |
| 7,5 fois plus (hypothèse de l'étude) | × 1,38 | 12 % | −15 % |
| 10 fois plus | × 1,44 | 9 % | −24 % |
| 15 fois plus | × 1,51 | 6 % | −37 % |

*Autrement dit, la règle actuelle n'est la bonne que si une rupture coûte environ trois fois plus
cher qu'une unité en trop. En distribution, une rupture coûte souvent bien davantage, car il faut
compter le client perdu en plus de la marge.*

**Action demandée :** que le contrôle de gestion et la supply chain chiffrent le coût réel d'une
unité manquante et celui d'une unité en trop. Le tableau ci-dessus donne alors directement le
coefficient à appliquer.

---

## 2. Ce que vaut la prévision

| Méthode | Erreur moyenne par ligne (unités) |
|---|---:|
| Prédire la demande moyenne de toute la période | 37,7 |
| Prédire la demande moyenne du segment | 34,9 |
| Reprendre la demande du segment la veille | 32,3 |
| **Modèle de prévision (XGBoost)** | **26,3** |

- Le modèle **réduit l'erreur de 19 %** par rapport à la méthode naïve « même chose que la veille ».
  C'est un gain réel et mesuré sur des périodes que le modèle n'avait jamais vues.
- Rapportée à une demande moyenne de 103 unités par ligne, l'erreur représente **environ 25 % du
  volume** (WAPE). Une prévision exacte au jour près n'est pas atteignable : c'est précisément pour
  cela que la règle de commande compte autant.
- La performance est **stable dans le temps** : l'erreur varie entre 23,6 et 29,0 unités selon la
  période de 90 jours testée.

*Note de lecture : un taux d'erreur de 3 à 6 % apparaît dans certains notebooks. Il est calculé sur
la moyenne journalière de toutes les références, et non référence par référence. Ce n'est pas une
mesure de la précision utile pour commander.*

---

## 3. Quel crédit accorder à ces résultats

**Ce qui est solide**

- La comparaison des règles de commande porte sur des périodes jamais utilisées pour entraîner le
  modèle ni pour fixer le coefficient.
- Le coefficient recommandé est **stable** : 1,36 à 1,39 selon la période sur laquelle on le calcule.
  Ce n'est pas un réglage opportuniste.
- La conclusion « la règle ×1,20 est trop prudente » tient dès qu'une rupture coûte plus de trois fois
  une unité en trop.

**Ce qui l'est moins**

- **Les coûts sont des hypothèses.** 15 € et 2 € par unité sont des valeurs de travail, non validées.
  Les montants en euros du tableau de la section 1 ne doivent pas être communiqués comme un gain
  attendu. Seuls les écarts relatifs entre règles sont exploitables.
- **Les données sont synthétiques.** La colonne de demande y est fournie directement. En situation
  réelle, on n'observe que les ventes, plafonnées par le stock disponible : les jours de rupture, la
  demande réelle est inconnue et sous-estimée. Ce biais devra être traité avant tout déploiement.
- **Horizon de prévision.** Avec un délai de réapprovisionnement de 3 jours, la commande doit
  s'appuyer sur la demande prévue à 3 jours. Le modèle actuel est évalué sur la demande du jour même
  et utilise la demande de la veille comme entrée, ce qui ne sera pas disponible au moment de
  commander. Sa précision à 3 jours reste à mesurer.
- **Maille de décision.** Le modèle prévoit par catégorie × région. Si les commandes se passent par
  magasin × référence, la prévision devra être reconstruite à cette maille.

---

## 4. Recommandations et plan d'action

1. **Chiffrer les deux coûts** (contrôle de gestion, supply chain) : marge et coûts réels perdus pour
   une unité manquante, coût de possession d'une unité en trop. C'est le seul paramètre manquant pour
   fixer la règle.
2. **Remplacer la majoration forfaitaire de 20 % par le coefficient issu de ces coûts**, lu dans le
   tableau de la section 1. Le changement tient en un paramètre et ne nécessite pas de nouveau modèle.
3. **Valider sur un pilote avant de généraliser** : appliquer la nouvelle règle à une partie des
   magasins ou des régions pendant 2 à 3 mois, en gardant la règle actuelle ailleurs, et comparer
   ruptures, niveau de stock et coût total.
4. **Adapter le modèle aux conditions réelles de commande** avant de brancher l'API sur un processus
   d'approvisionnement : prévision à 3 jours, maille de commande, et prise en compte des jours de
   rupture dans l'historique.
5. **Recalculer le coefficient chaque trimestre** à partir des erreurs récentes du modèle. Il est
   stable sur l'historique, mais il doit suivre toute dégradation de la prévision.

### Outils livrés

| Outil | Usage | État |
|---|---|---|
| **API de prévision** (FastAPI) | prévision unitaire et par lot, quantité à commander calculée à partir des deux coûts unitaires transmis | Utilisable : applique le coefficient de la section 1 correspondant aux coûts saisis |
| **Application web** (Streamlit) | tableau de bord, prévision unitaire et import CSV, avec saisie des coûts | Utilisable |
| **Simulateur de règle de commande** (API `/simulate` et onglet Streamlit) | saisir les deux coûts unitaires et la majoration actuelle, obtenir le coefficient recommandé et la comparaison des coûts | Utilisable : recalcule la comparaison de la section 1 sur le backtest du modèle déployé |
| **Notebooks 1 à 8** | démarche complète et reproductible, pour l'équipe data | — |

---

*Annexe méthodologique : backtesting sur 4 périodes consécutives de 90 jours (février 2023 à janvier
2024). Pour chaque période, le modèle est entraîné sur l'historique antérieur, avec 60 jours de
validation qui servent aussi à fixer le coefficient de commande, au niveau `Cu / (Cu + Co)` des
écarts entre demande et prévision. Le coût est calculé sur une seule période de commande : coût
unitaire de rupture × unités manquantes + coût unitaire de stockage × unités en trop. Les chiffres de
ce rapport ont été recalculés à partir de `data/processed/demand_forecasting_features.csv` avec le
protocole et les hyperparamètres de `notebooks/7-Backtesting.ipynb`. Le notebook 8 répond à une autre
question : il compare le modèle à une moyenne mobile, avec la même majoration de 20 %, dans une
simulation de stock cumulée. Ses taux de rupture (2,5 % puis 1,6 %) ne sont pas comparables à ceux
de ce rapport. Le simulateur de l'API s'appuie sur le modèle déployé, entraîné
sans arrêt anticipé : il donne des résultats très proches (−14,6 % de coût, taux de rupture de 25,9 % à
11,9 %, coefficient de 1,39).*
