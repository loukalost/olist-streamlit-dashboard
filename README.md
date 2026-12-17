# 🛒 Tableau de bord e-commerce — Olist

Tableau de bord analytique interactif construit avec **Streamlit** sur le jeu de données
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(~100 000 commandes passées sur la marketplace brésilienne Olist entre 2016 et 2018).

**Application en ligne : https://olist-dashboard-loukalost.streamlit.app**

---

## 1. Questions business et réponses

| # | Question | Où la trouver | Ce que montrent les données (janv. 2017 → août 2018) |
|---|---|---|---|
| 1 | Comment évolue le chiffre d'affaires ? | Pages **Vue d'ensemble** et **Chiffre d'affaires** | 15,7 M R$ de CA sur ~98 000 commandes. Le CA de janvier-août passe de 3,6 M R$ (2017) à 8,6 M R$ (2018), soit **+140 %**. Mois record : **novembre 2017** (Black Friday, le 24/11 étant la journée record). Le CA plafonne autour de 1–1,15 M R$/mois en 2018. |
| 2 | Quelles sont les 10 premières catégories ? | Page **Catégories** | Beauté & santé (9 % du CA), Montres & cadeaux, Linge de maison, Sport & loisirs, Informatique & accessoires… Le top 10 pèse **62 % du CA** ; 18 catégories sur 74 font 80 % du CA. |
| 3 | Les clients sont-ils satisfaits (NPS) ? | Page **Satisfaction (NPS)** | Note moyenne **4,07/5**, **NPS = 34** (57 % de promoteurs, 23 % de détracteurs). Distribution polarisée : 12 % de notes à 1 étoile. |
| 4 | Qu'est-ce qui dégrade la satisfaction ? | Pages **Satisfaction** et **Livraison** | **Le retard de livraison.** À l'heure : 4,28/5 (NPS +45). En retard : 2,55/5 (NPS −44). Au-delà de 7 jours de retard : 1,72/5. Mois par mois, taux de retard et NPS sont corrélés à **−0,74** (pics de retard et creux de NPS en février-mars 2018). |
| 5 | La livraison est-elle performante ? | Page **Livraison** | Délai moyen 12,5 j (médiane 10 j), 8 % de colis en retard. Fortes disparités : 9 j pour São Paulo contre 26 j pour l'Amazonas ; le Nord-Est (Alagoas, Maranhão…) cumule le plus de retards. |
| 6 | Où sont les clients, comment paient-ils ? | Page **Clients & paiements** | São Paulo = 37 % du CA, le Sud-Est = 65 %. 75 % des commandes payées par carte de crédit (souvent en plusieurs fois), 20 % par *boleto*. Pic d'activité en semaine de 10 h à 22 h. |
| 7 | Les clients reviennent-ils ? | Page **Clients & paiements** | Non : seuls **3 %** des clients ont commandé plus d'une fois. La rétention est le principal levier de croissance. |

Tous les chiffres, encadrés d'analyse et listes « Points clés / À surveiller » sont **recalculés en direct**
selon les filtres (période, États, catégories) de la barre latérale.

### Interface
- **7 pages** accessibles depuis la barre latérale : Vue d'ensemble · Chiffre d'affaires · Catégories ·
  Satisfaction (NPS) · Clients & paiements · Livraison · Méthodologie.
- **Vue d'ensemble** : 6 cartes KPI avec pastille de tendance (↗ vert / ↘ rouge), évolution du CA,
  répartition du CA par univers de produits (donut), points clés et signaux à surveiller.
- Bouton **Exporter (CSV)** (CSV filtré) et **Réinitialiser** les filtres sur chaque page.

### Recommandations
1. **Logistique avant tout** : anticiper les pics (Black Friday, début d'année) et fiabiliser les dates promises dans le Nord/Nord-Est — c'est le premier levier du NPS.
2. **Fidéliser** : avec 3 % de clients récurrents, un programme de fidélité ou des relances post-achat ont un fort potentiel.
3. **Surveiller les catégories à faible NPS** (mobilier de bureau, confort maison, audio) : délais, qualité produit, vendeurs.

---

## 2. Contenu du dépôt

```
├── app.py                 # Application Streamlit (tableau de bord)
├── prepare_data.py        # Préparation : 8 CSV Kaggle -> 2 fichiers Parquet compacts
├── data/
│   ├── orders.parquet     # 1 ligne par commande (99 441)
│   ├── items.parquet      # 1 ligne par article commandé (112 650)
│   └── brazil_states.geojson  # contours simplifiés des 27 États
├── requirements.txt       # dépendances (versions figées)
└── .streamlit/config.toml # thème de l'application
```

### Préparation des données (`prepare_data.py`)
- Jointure des tables commandes, clients, articles, paiements, avis, produits et vendeurs.
- Traduction des 73 catégories du portugais vers le **français**.
- Une commande avec plusieurs avis → on garde l'avis le plus récent.
- Calcul des indicateurs de livraison : délai (achat → livraison) et retard (livraison − date estimée).
- Identifiants (commande, client, produit, vendeur) convertis en entiers, contours des États simplifiés.
- Export en Parquet (≈ 8 Mo au lieu de ≈ 65 Mo de CSV) pour un démarrage rapide sur Streamlit Cloud.

### Performance
Les données filtrées sont mises en cache et **partagées entre les visiteurs** (`st.cache_resource`), et la mémoire
libérée est rendue au système après chaque exécution : le serveur reste autour de 450–500 Mo, sous la limite
de Streamlit Community Cloud.

### Définitions des indicateurs
| Indicateur | Définition |
|---|---|
| Chiffre d'affaires | Prix des articles + frais de port (R$), hors commandes annulées / indisponibles |
| Panier moyen | CA / nombre de commandes |
| Clients uniques | `customer_unique_id` (Olist crée un `customer_id` différent à chaque commande) |
| **NPS** | Adaptation à une note sur 5 : % de notes 5 (promoteurs) − % de notes 1 à 3 (détracteurs) ; les 4 sont « passifs » |
| Retard | Livraison postérieure à la date estimée communiquée au client |

La période par défaut (janv. 2017 → août 2018) écarte 2016 et sept.-oct. 2018, qui ne contiennent que quelques
dizaines de commandes et fausseraient les tendances. Elle reste modifiable dans le filtre.

### Visualisation
- **Plotly** : graphiques interactifs (survol, zoom), y compris les cartes du Brésil, dessinées à partir du GeoJSON
  embarqué (aucune dépendance à un fond de carte en ligne).
- **Seaborn / Matplotlib** : heatmap jour × heure des commandes.
- Style « SaaS » épuré : cartes blanches bordées, police Inter, accent vert, icônes Lucide.
- Palette catégorielle vérifiée pour les daltoniens ; vert / gris / rouge réservés aux promoteurs / passifs / détracteurs
  et aux tendances favorables / défavorables.

---

## 3. Lancer l'application en local

```bash
git clone https://github.com/<votre-compte>/<ce-depot>.git
cd <ce-depot>
pip install -r requirements.txt
streamlit run app.py
```

Les données préparées sont déjà dans `data/`. Pour les régénérer depuis les CSV Kaggle :
```bash
# placer les CSV du dataset Kaggle dans raw/
python prepare_data.py --raw raw --geojson brazil-states.geojson
```
(GeoJSON source : [codeforamerica/click_that_hood](https://github.com/codeforamerica/click_that_hood/blob/master/public/data/brazil-states.geojson))

## 4. Déploiement sur Streamlit Community Cloud
1. Pousser ce dépôt sur GitHub.
2. Sur [share.streamlit.io](https://share.streamlit.io) : **Create app** → *Deploy a public app from GitHub*.
3. Choisir le dépôt, la branche `main` et le fichier principal **`app.py`**.
4. Dans *Advanced settings*, choisir **Python 3.13**, puis **Deploy**.

---
*Données : Olist, publiées sur Kaggle sous licence CC BY-NC-SA 4.0.*
