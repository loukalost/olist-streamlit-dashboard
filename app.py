"""
Tableau de bord analytique — Olist (e-commerce brésilien, 2016-2018)
=====================================================================
Application Streamlit qui répond aux questions business clés :
  1. Comment évolue le chiffre d'affaires (CA) dans le temps ?
  2. Quelles sont les 10 catégories qui pèsent le plus ?
  3. Les clients sont-ils satisfaits ? (NPS, notes, facteurs d'insatisfaction)
  4. La livraison est-elle performante, et quel est son impact sur la satisfaction ?
  5. Où sont les clients, comment paient-ils, quand achètent-ils, reviennent-ils ?

Données : data/orders.parquet et data/items.parquet, produits par prepare_data.py
à partir du dataset Kaggle « Brazilian E-Commerce Public Dataset by Olist ».

Lancement local :  streamlit run app.py
"""

import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

# ======================================================================================
# Configuration générale
# ======================================================================================
st.set_page_config(
    page_title="Olist — Tableau de bord e-commerce",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA = Path(__file__).parent / "data"

# Palette (validée daltonisme) — une couleur = un rôle, jamais réutilisée pour autre chose
BLUE = "#257de0"        # série principale (CA, volumes)
ORANGE = "#f47230"      # série secondaire (comparaison)
GOOD = "#0aac23"        # promoteurs / à l'heure
NEUTRAL = "#b0b0b0"     # passifs
BAD = "#dc3c3d"         # détracteurs / retard
TEXT2 = "#666666"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]

ETATS = {
    "AC": "Acre", "AL": "Alagoas", "AM": "Amazonas", "AP": "Amapá", "BA": "Bahia", "CE": "Ceará",
    "DF": "District fédéral", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão",
    "MG": "Minas Gerais", "MS": "Mato Grosso do Sul", "MT": "Mato Grosso", "PA": "Pará",
    "PB": "Paraíba", "PE": "Pernambuco", "PI": "Piauí", "PR": "Paraná", "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte", "RO": "Rondônia", "RR": "Roraima", "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina", "SE": "Sergipe", "SP": "São Paulo", "TO": "Tocantins",
}

# Petite touche CSS : cartes KPI et encadrés d'insight
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: #f6f8fb; border: 1px solid #e6eaf0; border-radius: 10px; padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] p { color: #555; font-size: 0.85rem; }
    div[data-testid="stMetricValue"] { font-size: clamp(1.15rem, 1.7vw, 1.9rem); }
    div[data-testid="stMetricValue"] > div { white-space: nowrap; overflow: visible; }
    .insight {
        background: #eef5fd; border-left: 4px solid #257de0; border-radius: 6px;
        padding: 10px 14px; margin: 4px 0 12px 0; font-size: 0.95rem;
    }
    .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ======================================================================================
# Utilitaires de formatage (format français : espace pour les milliers, virgule décimale)
# ======================================================================================
def fr(x: float, dec: int = 0) -> str:
    """12345.6 -> '12 345,6'"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:,.{dec}f}"
    return s.replace(",", " ").replace(".", ",")


def brl(x: float, compact: bool = True) -> str:
    """Montant en réais brésiliens, compact (k / M) par défaut."""
    if x is None or np.isnan(x):
        return "—"
    if compact and abs(x) >= 1e6:
        return f"R$ {fr(x / 1e6, 1 if abs(x) >= 1e7 else 2)} M"
    if compact and abs(x) >= 1e4:
        return f"R$ {fr(x / 1e3, 0)} k"
    return f"R$ {fr(x, 0 if abs(x) >= 1000 else 2)}"


def pct(x: float, dec: int = 1) -> str:
    return "—" if x is None or np.isnan(x) else f"{fr(100 * x, dec)} %"


def mois_fr(ts: pd.Timestamp) -> str:
    return f"{MOIS[ts.month - 1]} {ts.year}"


def nps(scores: pd.Series) -> float:
    """NPS adapté à une note sur 5 : promoteurs = 5, passifs = 4, détracteurs = 1 à 3."""
    s = scores.dropna()
    if s.empty:
        return np.nan
    return 100 * ((s == 5).mean() - (s <= 3).mean())


def delta_pct(cur: float, prev: float):
    """Variation relative pour st.metric (None si pas de période de comparaison)."""
    if prev is None or prev == 0 or np.isnan(prev):
        return None
    return f"{fr(100 * (cur / prev - 1), 1)} %"


def style(fig: go.Figure, height: int = 380, legend: bool = False) -> go.Figure:
    """Mise en forme commune à tous les graphiques Plotly."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color="#191919"),
        title_font=dict(size=15),
        hoverlabel=dict(bgcolor="white", font_size=13),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
        separators=", ",  # virgule décimale, espace des milliers
    )
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0", title_font=dict(color=TEXT2))
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False, title_font=dict(color=TEXT2))
    return fig


def axe_mois(fig: go.Figure, dates: pd.Series, step: int = 3) -> go.Figure:
    """Graduations de l'axe des dates en français (Plotly affiche les mois en anglais par défaut)."""
    d = pd.to_datetime(pd.Series(dates)).dropna()
    if d.empty:
        return fig
    months = pd.date_range(d.min().to_period("M").to_timestamp(), d.max(), freq="MS")
    if len(months) > 30:
        step = max(step, 6)
    elif len(months) <= 6:
        step = 1
    ticks = [m for i, m in enumerate(months) if i % step == 0]
    fig.update_xaxes(tickvals=ticks, ticktext=[mois_fr(m) for m in ticks])
    return fig


def marge_x(fig: go.Figure, xmax: float, ratio: float = 1.22) -> go.Figure:
    """Laisse la place aux étiquettes de valeur à droite des barres horizontales."""
    if xmax and xmax > 0:
        fig.update_xaxes(range=[0, xmax * ratio])
    return fig


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def couleur_seq(v: float, vmin: float, vmax: float) -> str:
    """Interpole une couleur dans la rampe bleue séquentielle (clair = faible, foncé = élevé)."""
    t = 0.0 if vmax <= vmin else min(max((v - vmin) / (vmax - vmin), 0), 1)
    pos = t * (len(SEQ_BLUE) - 1)
    i = min(int(pos), len(SEQ_BLUE) - 2)
    a, b = _hex_to_rgb(SEQ_BLUE[i]), _hex_to_rgb(SEQ_BLUE[i + 1])
    f = pos - i
    return "rgb(%d,%d,%d)" % tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


def carte_bresil(df: pd.DataFrame, value: str, hover: callable, titre: str, unite: str, tickformat: str = "") -> go.Figure:
    """Carte choroplèthe des États du Brésil dessinée à partir du GeoJSON embarqué.

    Tracée en coordonnées cartésiennes (polygones remplis) : aucune dépendance à un fond de
    carte en ligne, l'affichage est donc garanti partout (local, Streamlit Cloud, hors ligne).
    """
    vals = df.set_index("customer_state")[value]
    vmin, vmax = float(vals.min()), float(vals.max())
    fig = go.Figure()
    for feat in GEO["features"]:
        uf = feat["properties"]["sigla"]
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        xs, ys = [], []
        for poly in polys:
            ring = poly[0]  # contour extérieur
            xs += [pt[0] for pt in ring] + [None]
            ys += [pt[1] for pt in ring] + [None]
        has = uf in vals.index and pd.notna(vals.get(uf))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", fill="toself", line=dict(color="white", width=1),
            fillcolor=couleur_seq(vals[uf], vmin, vmax) if has else "#eeeeee",
            hoveron="fills", hoverinfo="text",
            text=hover(df[df["customer_state"] == uf].iloc[0]) if has else f"<b>{ETATS.get(uf, uf)}</b><br>Aucune donnée",
            showlegend=False,
        ))
        # sigle de l'État au centre de son plus grand polygone
        main = max(polys, key=lambda p: len(p[0]))[0]
        mx, my = [pt[0] for pt in main], [pt[1] for pt in main]
        if (max(mx) - min(mx)) * (max(my) - min(my)) < 3:  # trop petit pour une étiquette lisible
            continue
        cx, cy = np.mean(mx), np.mean(my)
        dark = has and (vals[uf] - vmin) / ((vmax - vmin) or 1) > 0.55
        fig.add_annotation(x=cx, y=cy, text=uf, showarrow=False,
                           font=dict(size=9, color="white" if dark else "#333"))
    # barre de couleur (trace invisible portant l'échelle)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(colorscale=[[i / (len(SEQ_BLUE) - 1), c] for i, c in enumerate(SEQ_BLUE)], cmin=vmin, cmax=vmax,
                    color=[vmin], showscale=True,
                    colorbar=dict(title=unite, thickness=12, len=0.75, tickformat=tickformat)),
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(title=titre, plot_bgcolor="white", hoverlabel=dict(bgcolor="white"))
    return fig


def insight(text: str):
    st.markdown(f'<div class="insight">💡 {text}</div>', unsafe_allow_html=True)


# ======================================================================================
# Chargement des données (mis en cache : lu une seule fois par session serveur)
# ======================================================================================
@st.cache_data(show_spinner="Chargement des données Olist…")
def load_data():
    orders = pd.read_parquet(DATA / "orders.parquet")
    items = pd.read_parquet(DATA / "items.parquet")
    geo = json.loads((DATA / "brazil_states.geojson").read_text(encoding="utf-8"))
    # Montants en float64 pour des sommes exactes
    for c in ["products_value", "freight_value", "order_value", "payment_value", "delivery_days", "delay_days"]:
        orders[c] = orders[c].astype("float64")
    for c in ["price", "freight_value", "item_value"]:
        items[c] = items[c].astype("float64")
    orders["purchase_date"] = orders["purchase_ts"].dt.normalize()
    items["purchase_date"] = items["purchase_ts"].dt.normalize()
    return orders, items, geo


orders, items, GEO = load_data()

# ======================================================================================
# Barre latérale : filtres
# ======================================================================================
with st.sidebar:
    st.markdown("## 🛒 Olist")
    st.caption("E-commerce brésilien · 2016-2018")
    st.markdown("### Filtres")

    dmin, dmax = orders["purchase_date"].min().date(), orders["purchase_date"].max().date()
    # Par défaut : les 20 mois complets et représentatifs (les mois de 2016 et sept.-oct. 2018
    # contiennent très peu de commandes et fausseraient les tendances).
    periode = st.date_input(
        "Période d'achat",
        value=(date(2017, 1, 1), date(2018, 8, 31)),
        min_value=dmin,
        max_value=dmax,
        format="DD/MM/YYYY",
        help="Par défaut : janv. 2017 → août 2018, les mois complets du jeu de données.",
    )
    if isinstance(periode, (tuple, list)) and len(periode) == 2:
        d_start, d_end = periode
    else:  # l'utilisateur n'a choisi que la date de début
        d_start, d_end = (periode[0] if isinstance(periode, (tuple, list)) else periode), dmax

    etats_dispo = sorted(orders["customer_state"].dropna().unique().tolist())
    etats = st.multiselect(
        "États (clients)",
        etats_dispo,
        format_func=lambda s: f"{s} — {ETATS.get(s, s)}",
        placeholder="Tous les États",
    )

    cats_dispo = items["category"].value_counts().index.tolist()  # triées par volume
    cats = st.multiselect("Catégories de produits", cats_dispo, placeholder="Toutes les catégories")

    st.divider()
    st.caption(
        "Source : [Brazilian E-Commerce Public Dataset by Olist]"
        "(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — Kaggle, licence CC BY-NC-SA 4.0."
    )


def apply_filters(o: pd.DataFrame, it: pd.DataFrame, start: date, end: date):
    """Applique période / États / catégories aux deux tables."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    mo = (o["purchase_date"] >= s) & (o["purchase_date"] <= e)
    mi = (it["purchase_date"] >= s) & (it["purchase_date"] <= e)
    if etats:
        mo &= o["customer_state"].isin(etats)
        mi &= it["customer_state"].isin(etats)
    if cats:
        mi &= it["category"].isin(cats)
        # une commande est retenue si elle contient au moins un article des catégories choisies
        mo &= o["order_id"].isin(it.loc[mi, "order_id"].unique())
    return o[mo], it[mi]


of, itf = apply_filters(orders, items, d_start, d_end)

# Période précédente de même durée (pour les variations des KPI)
span = (pd.Timestamp(d_end) - pd.Timestamp(d_start)).days + 1
p_end = pd.Timestamp(d_start) - timedelta(days=1)
p_start = p_end - timedelta(days=span - 1)
has_prev = p_start >= pd.Timestamp(date(2017, 1, 1))  # avant 2017, les données sont trop rares
of_prev, itf_prev = apply_filters(orders, items, p_start.date(), p_end.date()) if has_prev else (None, None)

if of.empty or itf.empty:
    st.warning("Aucune commande ne correspond à ces filtres. Élargissez la période ou retirez des filtres.")
    st.stop()

# Sous-ensembles « valides » : hors commandes annulées / indisponibles
ov = of[of["is_valid"]]
iv = itf[itf["is_valid"]]


def kpis(o_valid: pd.DataFrame, i_valid: pd.DataFrame, o_all: pd.DataFrame) -> dict:
    ca = i_valid["item_value"].sum()
    n = o_valid["order_id"].nunique()
    return {
        "ca": ca,
        "commandes": n,
        "panier": ca / n if n else np.nan,
        "clients": o_valid["customer_unique_id"].nunique(),
        "note": o_all["review_score"].mean(),
        "nps": nps(o_all["review_score"]),
    }


K = kpis(ov, iv, of)
KP = kpis(of_prev[of_prev["is_valid"]], itf_prev[itf_prev["is_valid"]], of_prev) if has_prev and not of_prev.empty else None

# ======================================================================================
# En-tête et KPI
# ======================================================================================
st.title("Tableau de bord e-commerce — Olist")
st.markdown(
    f"<span style='color:{TEXT2}'>Marketplace brésilienne · période du "
    f"<b>{d_start:%d/%m/%Y}</b> au <b>{d_end:%d/%m/%Y}</b>"
    + (f" · {len(etats)} État(s)" if etats else "")
    + (f" · {len(cats)} catégorie(s)" if cats else "")
    + "</span>",
    unsafe_allow_html=True,
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Chiffre d'affaires", brl(K["ca"]), delta_pct(K["ca"], KP["ca"]) if KP else None,
          help="Prix des articles + frais de port, hors commandes annulées ou indisponibles. "
               "Variation vs la période précédente de même durée.")
c2.metric("Commandes", fr(K["commandes"]), delta_pct(K["commandes"], KP["commandes"]) if KP else None)
c3.metric("Panier moyen", brl(K["panier"], compact=False), delta_pct(K["panier"], KP["panier"]) if KP else None)
c4.metric("Clients uniques", fr(K["clients"]), delta_pct(K["clients"], KP["clients"]) if KP else None)
c5.metric("Note moyenne", f"{fr(K['note'], 2)} / 5",
          f"{fr(K['note'] - KP['note'], 2)} pt" if KP else None)
c6.metric("NPS", fr(K["nps"], 1),
          f"{fr(K['nps'] - KP['nps'], 1)} pt" if KP else None,
          help="Net Promoter Score adapté à la note sur 5 : % de notes 5 (promoteurs) − % de notes 1 à 3 (détracteurs).")

st.write("")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📈 Ventes", "🏷️ Catégories", "😊 Satisfaction (NPS)", "🚚 Livraison", "🗺️ Clients & paiements", "ℹ️ Méthodologie"]
)

# ======================================================================================
# 1. VENTES — évolution du CA
# ======================================================================================
with tab1:
    st.subheader("Comment évolue le chiffre d'affaires ?")
    gran = st.radio("Granularité", ["Mois", "Semaine"], horizontal=True, label_visibility="collapsed")
    freq = "MS" if gran == "Mois" else "W-MON"

    ts = (
        iv.groupby(pd.Grouper(key="purchase_ts", freq=freq))
        .agg(ca=("item_value", "sum"), commandes=("order_id", "nunique"))
        .reset_index()
    )
    ts["panier"] = ts["ca"] / ts["commandes"]
    ts["label"] = [mois_fr(t) for t in ts["purchase_ts"]] if gran == "Mois" else ts["purchase_ts"].dt.strftime("sem. du %d/%m/%Y")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig = go.Figure(
            go.Scatter(
                x=ts["purchase_ts"], y=ts["ca"], mode="lines+markers",
                line=dict(color=BLUE, width=2.5), marker=dict(size=7, color=BLUE, line=dict(color="white", width=1.5)),
                fill="tozeroy", fillcolor="rgba(37,125,224,0.08)",
                customdata=np.column_stack([ts["label"], ts["commandes"], ts["panier"]]).astype(object),
                hovertemplate="<b>%{customdata[0]}</b><br>CA : R$ %{y:,.0f}<br>"
                              "Commandes : %{customdata[1]:,}<br>Panier moyen : R$ %{customdata[2]:,.2f}<extra></extra>",
            )
        )
        fig.update_layout(title=f"Chiffre d'affaires par {gran.lower()} (R$)", hovermode="closest")
        axe_mois(fig, ts["purchase_ts"])
        fig.update_yaxes(tickprefix="R$ ", tickformat="~s")
        st.plotly_chart(style(fig, 400), theme=None)

    with col_b:
        fig = go.Figure(
            go.Bar(
                x=ts["purchase_ts"], y=ts["commandes"], marker=dict(color=ORANGE, cornerradius=3),
                customdata=ts["label"], hovertemplate="<b>%{customdata}</b><br>%{y:,} commandes<extra></extra>",
            )
        )
        fig.update_layout(title=f"Nombre de commandes par {gran.lower()}", bargap=0.25)
        axe_mois(fig, ts["purchase_ts"], step=6)
        st.plotly_chart(style(fig, 400), theme=None)

    # Insights calculés dynamiquement sur la sélection
    if gran == "Mois" and len(ts) >= 2:
        top = ts.loc[ts["ca"].idxmax()]
        txt = f"Mois record : <b>{mois_fr(top['purchase_ts'])}</b> avec {brl(top['ca'])} de CA ({fr(top['commandes'])} commandes)"
        if top["purchase_ts"].month == 11:
            txt += " — effet <b>Black Friday</b> (24 nov. 2017 : journée record du jeu de données)"
        txt += "."
        # Comparaison janv.-août 2018 vs janv.-août 2017 si la sélection la couvre
        y17 = ts[(ts["purchase_ts"].dt.year == 2017) & (ts["purchase_ts"].dt.month <= 8)]["ca"].sum()
        y18 = ts[(ts["purchase_ts"].dt.year == 2018) & (ts["purchase_ts"].dt.month <= 8)]["ca"].sum()
        if y17 > 0 and y18 > 0:
            txt += f" Sur janvier-août, le CA passe de {brl(y17)} (2017) à {brl(y18)} (2018), soit <b>{fr(100 * (y18 / y17 - 1), 0)} %</b> de croissance ; la progression ralentit et se stabilise en 2018."
        insight(txt)

    col_c, col_d = st.columns(2)
    with col_c:
        # Panier moyen mensuel
        pm = iv.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(ca=("item_value", "sum"), n=("order_id", "nunique")).reset_index()
        pm["panier"] = pm["ca"] / pm["n"]
        pm["label"] = [mois_fr(t) for t in pm["purchase_ts"]]
        fig = go.Figure(go.Scatter(
            x=pm["purchase_ts"], y=pm["panier"], mode="lines+markers", line=dict(color=BLUE, width=2),
            marker=dict(size=7), customdata=pm["label"],
            hovertemplate="<b>%{customdata}</b><br>Panier moyen : R$ %{y:,.2f}<extra></extra>"))
        fig.update_layout(title="Panier moyen mensuel (R$)")
        axe_mois(fig, pm["purchase_ts"], step=6)
        fig.update_yaxes(tickprefix="R$ ", rangemode="tozero")
        st.plotly_chart(style(fig, 330), theme=None)
    with col_d:
        # Répartition des statuts de commande (toutes commandes, y compris annulées)
        stt = of["status_fr"].value_counts().reset_index()
        stt.columns = ["statut", "n"]
        stt = stt[stt["n"] > 0].sort_values("n")
        stt["part"] = stt["n"] / stt["n"].sum()
        fig = go.Figure(go.Bar(
            x=stt["n"], y=stt["statut"], orientation="h",
            marker=dict(color=[BAD if s in ("Annulée", "Indisponible") else BLUE for s in stt["statut"]], cornerradius=3),
            text=[pct(p) for p in stt["part"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y} : %{x:,} commandes<extra></extra>"))
        fig.update_layout(title="Statut des commandes")
        fig.update_xaxes(type="log", title="Nombre de commandes (échelle log)", range=[0, np.log10(max(stt["n"].max(), 10)) + 0.5])
        st.plotly_chart(style(fig, 330), theme=None)
        st.caption(f"{pct((~of['is_valid']).mean())} des commandes sont annulées ou indisponibles (en rouge) et exclues du CA.")

    with st.expander("Voir les données mensuelles"):
        tbl = pm[["label", "ca", "n", "panier"]].rename(columns={"label": "Mois", "ca": "CA (R$)", "n": "Commandes", "panier": "Panier moyen (R$)"})
        st.dataframe(tbl, hide_index=True,
                     column_config={"CA (R$)": st.column_config.NumberColumn(format="%.0f"),
                                    "Panier moyen (R$)": st.column_config.NumberColumn(format="%.2f")})

# ======================================================================================
# 2. CATÉGORIES — top 10
# ======================================================================================
cat = (
    iv.groupby("category", observed=True)
    .agg(ca=("item_value", "sum"), commandes=("order_id", "nunique"), articles=("order_id", "size"), prix=("price", "mean"))
    .reset_index()
)
cat_rev = (
    itf.drop_duplicates(["order_id", "category"])
    .groupby("category", observed=True)
    .agg(note=("review_score", "mean"), nps=("review_score", nps), avis=("review_score", "count"))
    .reset_index()
)
cat = cat.merge(cat_rev, on="category", how="left")
cat["part"] = cat["ca"] / cat["ca"].sum()

with tab2:
    st.subheader("Quelles sont les 10 catégories qui pèsent le plus ?")
    metric = st.radio(
        "Classer par", ["Chiffre d'affaires", "Nombre de commandes", "Articles vendus"], horizontal=True
    )
    col_key = {"Chiffre d'affaires": "ca", "Nombre de commandes": "commandes", "Articles vendus": "articles"}[metric]
    top10 = cat.nlargest(10, col_key).sort_values(col_key)

    col_a, col_b = st.columns([3, 2])
    with col_a:
        labels = [brl(v) if col_key == "ca" else fr(v) for v in top10[col_key]]
        fig = go.Figure(go.Bar(
            x=top10[col_key], y=top10["category"], orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            text=labels, textposition="outside", cliponaxis=False,
            customdata=np.column_stack([top10["part"] * 100, top10["commandes"], top10["note"]]).astype(object),
            hovertemplate="<b>%{y}</b><br>" + metric + " : %{x:,.0f}<br>Part du CA : %{customdata[0]:.1f} %"
                          "<br>Commandes : %{customdata[1]:,}<br>Note moyenne : %{customdata[2]:.2f}<extra></extra>",
        ))
        fig.update_layout(title=f"Top 10 des catégories — {metric.lower()}", bargap=0.3)
        marge_x(fig, top10[col_key].max())
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(style(fig, 450), theme=None)
    with col_b:
        # Concentration : part cumulée du CA des catégories classées
        pareto = cat.sort_values("ca", ascending=False).reset_index(drop=True)
        pareto["cum"] = pareto["ca"].cumsum() / pareto["ca"].sum()
        pareto["rang"] = np.arange(1, len(pareto) + 1)
        fig = go.Figure(go.Scatter(
            x=pareto["rang"], y=pareto["cum"] * 100, mode="lines+markers",
            line=dict(color=BLUE, width=2), marker=dict(size=6), customdata=pareto["category"],
            hovertemplate="Top %{x} catégories<br>(jusqu'à %{customdata})<br>%{y:.1f} % du CA<extra></extra>"))
        fig.add_hline(y=80, line_dash="dot", line_color=TEXT2, annotation_text="80 % du CA", annotation_position="bottom right")
        fig.update_layout(title="Concentration du CA (courbe de Pareto)")
        fig.update_xaxes(title="Nombre de catégories (classées par CA)")
        fig.update_yaxes(title="% cumulé du CA", range=[0, 102], ticksuffix=" %")
        st.plotly_chart(style(fig, 450), theme=None)

    if len(cat) >= 10:
        n80 = int((pareto["cum"] < 0.8).sum() + 1)
        t10 = pareto.head(10)["ca"].sum() / pareto["ca"].sum()
        leader = pareto.iloc[0]
        insight(
            f"<b>{leader['category']}</b> est la 1re catégorie en CA ({pct(leader['part'])}). "
            f"Les 10 premières catégories concentrent <b>{pct(t10, 0)}</b> du CA, et {n80} catégories sur {len(pareto)} suffisent pour atteindre 80 %."
        )

    st.markdown("##### Prix moyen et volume : quels profils de catégories ?")
    sc = cat[cat["commandes"] >= 30].copy()
    fig = px.scatter(
        sc, x="commandes", y="prix", size="ca", hover_name="category", log_x=True, log_y=True, size_max=45,
        color_discrete_sequence=[BLUE],
        custom_data=["ca", "note"],
        labels={"commandes": "Nombre de commandes (échelle log)", "prix": "Prix moyen d'un article (R$, échelle log)"},
    )
    fig.update_traces(marker=dict(opacity=0.65, line=dict(color="white", width=1.5)),
                      hovertemplate="<b>%{hovertext}</b><br>Commandes : %{x:,}<br>Prix moyen : R$ %{y:,.2f}"
                                    "<br>CA : R$ %{customdata[0]:,.0f}<br>Note : %{customdata[1]:.2f}<extra></extra>")
    # Étiquettes sur 3 bulles repères seulement (le reste au survol) pour éviter les chevauchements
    if len(sc) >= 3:
        reperes = [(sc.loc[sc["ca"].idxmax()], -60, -45), (sc.loc[sc["commandes"].idxmax()], 40, 40), (sc.loc[sc["prix"].idxmax()], 70, 0)]
        vus = set()
        for r, ax_, ay_ in reperes:
            if r["category"] in vus:
                continue
            vus.add(r["category"])
            fig.add_annotation(x=np.log10(r["commandes"]), y=np.log10(r["prix"]), text=r["category"], showarrow=True,
                               arrowhead=0, arrowcolor="#888", ax=ax_, ay=ay_, font=dict(size=12, color="#191919"),
                               bgcolor="rgba(255,255,255,0.85)")
    fig.update_xaxes(tickvals=[10, 30, 100, 300, 1000, 3000, 10000], ticktext=["10", "30", "100", "300", "1 000", "3 000", "10 000"])
    fig.update_yaxes(tickvals=[10, 30, 100, 300, 1000], ticktext=["10", "30", "100", "300", "1 000"])
    st.plotly_chart(style(fig, 430), theme=None)
    st.caption("Taille des bulles = CA. En bas à droite : catégories de volume à prix modéré (linge de maison, meubles & déco) ; "
               "en haut à gauche : peu de commandes mais un prix élevé (ordinateurs, électroménager, machines à café).")

    with st.expander("Tableau complet des catégories", expanded=False):
        show = cat.sort_values("ca", ascending=False)[["category", "ca", "part", "commandes", "prix", "note", "nps", "avis"]]
        st.dataframe(
            show, hide_index=True,
            column_config={
                "category": "Catégorie",
                "ca": st.column_config.NumberColumn("CA (R$)", format="%.0f"),
                "part": st.column_config.ProgressColumn("Part du CA", format="percent", min_value=0, max_value=float(show["part"].max())),
                "commandes": st.column_config.NumberColumn("Commandes", format="%d"),
                "prix": st.column_config.NumberColumn("Prix moyen (R$)", format="%.2f"),
                "note": st.column_config.NumberColumn("Note moy.", format="%.2f"),
                "nps": st.column_config.NumberColumn("NPS", format="%.1f"),
                "avis": st.column_config.NumberColumn("Nb d'avis", format="%d"),
            },
        )

# ======================================================================================
# 3. SATISFACTION — NPS
# ======================================================================================
rev = of.dropna(subset=["review_score"])

with tab3:
    st.subheader("Les clients sont-ils satisfaits ?")
    prom, pas, det = (rev["review_score"] == 5).mean(), (rev["review_score"] == 4).mean(), (rev["review_score"] <= 3).mean()

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.metric("Net Promoter Score", fr(K["nps"], 1), f"{fr(K['nps'] - KP['nps'], 1)} pt vs période préc." if KP else None)
        st.metric("Avis analysés", fr(len(rev)))
        # Barre 100 % promoteurs / passifs / détracteurs
        fig = go.Figure()
        for name, val, col in [("Détracteurs (1-3)", det, BAD), ("Passifs (4)", pas, NEUTRAL), ("Promoteurs (5)", prom, GOOD)]:
            fig.add_bar(x=[val * 100], y=[""], orientation="h", name=name, marker=dict(color=col, line=dict(color="white", width=2)),
                        text=f"{fr(val * 100, 0)} %", textposition="inside", insidetextanchor="middle",
                        textfont=dict(color="#191919" if col == NEUTRAL else "white"), hovertemplate=name + " : %{x:.1f} %<extra></extra>")
        fig.update_layout(barmode="stack", title="Répartition des clients")
        fig.update_xaxes(visible=False, range=[0, 100])
        fig.update_yaxes(visible=False)
        st.plotly_chart(style(fig, 190, legend=True).update_layout(legend=dict(y=-0.25, yanchor="top")), theme=None)
    with col_b:
        dist = rev["review_score"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
        dist.columns = ["note", "part"]
        colors = [BAD, BAD, BAD, NEUTRAL, GOOD]
        fig = go.Figure(go.Bar(
            x=[f"{n} ★" for n in dist["note"]], y=dist["part"] * 100, marker=dict(color=colors, cornerradius=4),
            text=[pct(p, 0) for p in dist["part"]], textposition="outside", cliponaxis=False,
            hovertemplate="Note %{x} : %{y:.1f} % des avis<extra></extra>"))
        fig.update_layout(title="Distribution des notes clients", bargap=0.35)
        fig.update_yaxes(ticksuffix=" %", title="Part des avis")
        st.plotly_chart(style(fig, 360), theme=None)

    insight(
        f"Le NPS est de <b>{fr(K['nps'], 0)}</b> : {pct(prom, 0)} de promoteurs pour {pct(det, 0)} de détracteurs. "
        f"La distribution est polarisée : beaucoup de 5 étoiles, mais un pic de notes à 1 étoile ({pct((rev['review_score'] == 1).mean(), 0)}), "
        "souvent lié à un problème de livraison (voir ci-dessous)."
    )

    col_c, col_d = st.columns(2)
    with col_c:
        nm = rev.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(nps=("review_score", nps), n=("review_score", "size")).reset_index()
        nm = nm[nm["n"] >= 50]
        nm["label"] = [mois_fr(t) for t in nm["purchase_ts"]]
        fig = go.Figure(go.Scatter(
            x=nm["purchase_ts"], y=nm["nps"], mode="lines+markers", line=dict(color=BLUE, width=2), marker=dict(size=7),
            customdata=np.column_stack([nm["label"], nm["n"]]).astype(object),
            hovertemplate="<b>%{customdata[0]}</b><br>NPS : %{y:.1f}<br>%{customdata[1]:,} avis<extra></extra>"))
        fig.update_layout(title="Évolution mensuelle du NPS (mois d'achat)")
        axe_mois(fig, nm["purchase_ts"], step=6)
        fig.update_yaxes(title="NPS")
        st.plotly_chart(style(fig, 360), theme=None)
    with col_d:
        # Impact du retard de livraison sur la satisfaction
        dl = rev.dropna(subset=["delay_days"]).copy()
        bins = [-np.inf, -7, 0, 3, 7, np.inf]
        names = ["Avance<br>> 7 j", "Avance<br>0 à 7 j", "Retard<br>1 à 3 j", "Retard<br>4 à 7 j", "Retard<br>> 7 j"]
        dl["tranche"] = pd.cut(dl["delay_days"], bins=bins, labels=names)
        imp = dl.groupby("tranche", observed=True).agg(note=("review_score", "mean"), nps=("review_score", nps), n=("review_score", "size")).reset_index()
        fig = go.Figure(go.Bar(
            x=imp["tranche"].astype(str), y=imp["note"],
            marker=dict(color=[GOOD, GOOD, BAD, BAD, BAD][: len(imp)], cornerradius=4),
            text=[fr(v, 2) for v in imp["note"]], textposition="outside", cliponaxis=False,
            customdata=np.column_stack([imp["nps"], imp["n"]]).astype(object),
            hovertemplate="<b>%{x}</b><br>Note moyenne : %{y:.2f}<br>NPS : %{customdata[0]:.1f}<br>%{customdata[1]:,} commandes<extra></extra>"))
        fig.update_layout(title="Note moyenne selon la ponctualité de livraison", bargap=0.35)
        fig.update_yaxes(range=[0, 5.4], title="Note moyenne / 5")
        fig.update_xaxes(tickangle=0)
        st.plotly_chart(style(fig, 360), theme=None)

    if len(imp) == 5:
        on_time = dl[dl["delay_days"] <= 0]["review_score"]
        late = dl[dl["delay_days"] > 0]["review_score"]
        insight(
            f"<b>La ponctualité est le premier levier de satisfaction.</b> Livrées à temps, les commandes obtiennent "
            f"{fr(on_time.mean(), 2)}/5 (NPS {fr(nps(on_time), 0)}) ; en retard, {fr(late.mean(), 2)}/5 (NPS {fr(nps(late), 0)}). "
            f"Au-delà de 7 jours de retard, la note moyenne tombe à {fr(imp.iloc[4]['note'], 2)}."
        )

    st.markdown("##### NPS par catégorie (catégories avec au moins 300 avis)")
    big = cat[(cat["avis"] >= 300) & (cat["category"] != "Non renseignée")].sort_values("nps")
    if len(big) >= 4:
        k = min(8, len(big) // 2)
        sel = pd.concat([big.head(k), big.tail(k)]).drop_duplicates("category")
        fig = go.Figure(go.Bar(
            x=sel["nps"], y=sel["category"], orientation="h",
            marker=dict(color=[BAD] * k + [GOOD] * (len(sel) - k), cornerradius=4),
            text=[fr(v, 0) for v in sel["nps"]], textposition="outside", cliponaxis=False,
            customdata=np.column_stack([sel["note"], sel["avis"]]).astype(object),
            hovertemplate="<b>%{y}</b><br>NPS : %{x:.1f}<br>Note : %{customdata[0]:.2f}<br>%{customdata[1]:,} avis<extra></extra>"))
        fig.add_vline(x=K["nps"], line_dash="dot", line_color=TEXT2, annotation_text=f"Moyenne {fr(K['nps'], 0)}", annotation_position="top")
        fig.update_layout(title=f"Les {k} catégories les moins bien notées (rouge) et les {k} mieux notées (vert)", bargap=0.3)
        marge_x(fig, sel["nps"].max(), 1.15)
        fig.update_xaxes(title="NPS")
        st.plotly_chart(style(fig, 520), theme=None)
    else:
        st.info("Pas assez d'avis par catégorie avec ces filtres pour comparer les NPS.")

# ======================================================================================
# 4. LIVRAISON
# ======================================================================================
deliv = ov.dropna(subset=["delivery_days"])

with tab4:
    st.subheader("La livraison est-elle performante ?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Délai moyen de livraison", f"{fr(deliv['delivery_days'].mean(), 1)} j")
    c2.metric("Délai médian", f"{fr(deliv['delivery_days'].median(), 1)} j")
    c3.metric("Livraisons en retard", pct(deliv["is_late"].mean()),
              help="Livrée après la date estimée communiquée au client lors de l'achat.")
    c4.metric("Avance moyenne sur la date promise", f"{fr(-deliv['delay_days'].mean(), 1)} j",
              help="Olist annonce des dates prudentes : en moyenne, le colis arrive avant la date estimée.")

    col_a, col_b = st.columns(2)
    with col_a:
        h = deliv[deliv["delivery_days"] <= 60]
        fig = go.Figure(go.Histogram(x=h["delivery_days"], xbins=dict(start=0, end=60, size=2),
                                     marker=dict(color=BLUE, line=dict(color="white", width=1)),
                                     hovertemplate="%{x} jours : %{y:,} commandes<extra></extra>"))
        fig.add_vline(x=deliv["delivery_days"].median(), line_dash="dot", line_color=TEXT2,
                      annotation_text=f"Médiane {fr(deliv['delivery_days'].median(), 0)} j")
        fig.update_layout(title="Distribution du délai de livraison (≤ 60 jours)")
        fig.update_xaxes(title="Jours entre l'achat et la livraison")
        fig.update_yaxes(title="Commandes")
        st.plotly_chart(style(fig, 380), theme=None)
    with col_b:
        lm = deliv.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(late=("is_late", "mean"), n=("is_late", "size")).reset_index()
        lm = lm[lm["n"] >= 50]
        lm["label"] = [mois_fr(t) for t in lm["purchase_ts"]]
        fig = go.Figure(go.Scatter(
            x=lm["purchase_ts"], y=lm["late"] * 100, mode="lines+markers", line=dict(color=BAD, width=2), marker=dict(size=7),
            customdata=lm["label"], hovertemplate="<b>%{customdata}</b><br>%{y:.1f} % en retard<extra></extra>"))
        fig.update_layout(title="Part des commandes livrées en retard, par mois d'achat")
        axe_mois(fig, lm["purchase_ts"], step=6)
        fig.update_yaxes(ticksuffix=" %", rangemode="tozero")
        st.plotly_chart(style(fig, 380), theme=None)

    # Lien retards <-> satisfaction, mois par mois
    nps_m = rev.groupby(pd.Grouper(key="purchase_ts", freq="MS"))["review_score"].agg(nps)
    lien = lm.set_index("purchase_ts")[["late"]].join(nps_m.rename("nps"), how="inner").dropna()
    if len(lien) >= 6:
        corr = lien["late"].corr(lien["nps"])
        pics = lien.nlargest(2, "late")
        txt = " et ".join(f"<b>{mois_fr(d)}</b> ({pct(r['late'], 0)} de retards, NPS {fr(r['nps'], 0)})" for d, r in pics.sort_index().iterrows())
        insight(
            f"Les pics de retard — {txt} — coïncident avec les creux de satisfaction : sur la période, la corrélation "
            f"entre le taux de retard mensuel et le NPS mensuel est de <b>{fr(corr, 2)}</b>. Anticiper les pics d'activité "
            "(Black Friday, début d'année) côté logistique protège directement la satisfaction."
        )

    st.markdown("##### Délai et retard par État de livraison")
    st_del = deliv.groupby("customer_state", observed=True).agg(
        delai=("delivery_days", "mean"), retard=("is_late", "mean"), n=("order_id", "size")).reset_index()
    st_del["nom"] = st_del["customer_state"].map(ETATS)
    col_c, col_d = st.columns([3, 2])
    with col_c:
        fig = carte_bresil(
            st_del, "delai",
            hover=lambda r: f"<b>{r['nom']}</b><br>Délai moyen : {fr(r['delai'], 1)} j<br>En retard : {pct(r['retard'])}"
                            f"<br>{fr(r['n'])} commandes",
            titre="Délai moyen de livraison par État (jours)", unite="jours",
        )
        st.plotly_chart(style(fig, 480), theme=None)
    with col_d:
        worst = st_del[st_del["n"] >= 100].nlargest(10, "retard").sort_values("retard")
        fig = go.Figure(go.Bar(
            x=worst["retard"] * 100, y=worst["customer_state"].astype(str) + " — " + worst["nom"].astype(str), orientation="h",
            marker=dict(color=BAD, cornerradius=4), text=[pct(v, 0) for v in worst["retard"]], textposition="outside",
            cliponaxis=False, hovertemplate="%{y} : %{x:.1f} % en retard<extra></extra>"))
        fig.update_layout(title="10 États avec le plus de retards (≥ 100 commandes)", bargap=0.3)
        marge_x(fig, worst["retard"].max() * 100)
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(style(fig, 480), theme=None)

    big_states = st_del[st_del["n"] >= 100]
    if len(big_states) >= 3:
        fast = big_states.nsmallest(1, "delai").iloc[0]
        slow = big_states.nlargest(1, "delai").iloc[0]
        insight(
            f"Les écarts régionaux sont forts : {fr(fast['delai'], 0)} jours en moyenne pour <b>{fast['nom']}</b>, "
            f"contre {fr(slow['delai'], 0)} jours pour <b>{slow['nom']}</b>. La majorité des vendeurs étant dans le Sud-Est, "
            "le Nord et le Nord-Est sont livrés plus lentement et plus souvent en retard."
        )

# ======================================================================================
# 5. CLIENTS & PAIEMENTS
# ======================================================================================
with tab5:
    st.subheader("Où sont les clients, comment et quand achètent-ils ?")
    geo_ca = iv.groupby("customer_state", observed=True).agg(ca=("item_value", "sum"), commandes=("order_id", "nunique")).reset_index()
    geo_ca["nom"] = geo_ca["customer_state"].map(ETATS)
    geo_ca["part"] = geo_ca["ca"] / geo_ca["ca"].sum()

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig = carte_bresil(
            geo_ca, "ca",
            hover=lambda r: f"<b>{r['nom']}</b><br>CA : {brl(r['ca'])}<br>Commandes : {fr(r['commandes'])}"
                            f"<br>Part du CA : {pct(r['part'])}",
            titre="Chiffre d'affaires par État du client", unite="R$", tickformat="~s",
        )
        st.plotly_chart(style(fig, 480), theme=None)
    with col_b:
        t10 = geo_ca.nlargest(10, "ca").sort_values("ca")
        fig = go.Figure(go.Bar(
            x=t10["ca"], y=t10["customer_state"].astype(str) + " — " + t10["nom"].astype(str), orientation="h", marker=dict(color=BLUE, cornerradius=4),
            text=[pct(p, 0) for p in t10["part"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}<br>CA : R$ %{x:,.0f}<extra></extra>"))
        fig.update_layout(title="Top 10 États — part du CA", bargap=0.3)
        marge_x(fig, t10["ca"].max())
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(style(fig, 480), theme=None)

    sp = geo_ca.set_index("customer_state")["part"]
    sud_est = sp.reindex(["SP", "RJ", "MG", "ES"]).fillna(0).sum()
    insight(f"<b>São Paulo</b> pèse à lui seul {pct(sp.get('SP', 0), 0)} du CA ; le Sud-Est (SP, RJ, MG, ES) en représente {pct(sud_est, 0)}.")

    col_c, col_d = st.columns(2)
    with col_c:
        # Heatmap jour x heure (Seaborn / Matplotlib)
        hm = ov.assign(jour=ov["purchase_ts"].dt.dayofweek, heure=ov["purchase_ts"].dt.hour)
        hm = hm.pivot_table(index="jour", columns="heure", values="order_id", aggfunc="count", fill_value=0)
        hm = hm.reindex(index=range(7), columns=range(24), fill_value=0)
        hm.index = JOURS
        fig_hm, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        sns.heatmap(hm, cmap=LinearSegmentedColormap.from_list("blues", ["#f4f8fe"] + SEQ_BLUE), linewidths=0.6,
                    linecolor="white", cbar_kws={"label": "Commandes", "shrink": 0.8}, ax=ax)
        ax.set_title("Quand les clients commandent-ils ? (jour × heure)", fontsize=12, loc="left", color="#191919", pad=10)
        ax.set_xlabel("Heure de la commande", fontsize=10, color=TEXT2)
        ax.set_ylabel("")
        ax.tick_params(labelsize=9, colors="#333", length=0)
        ax.figure.axes[-1].tick_params(labelsize=8)
        ax.figure.axes[-1].yaxis.label.set_size(9)
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)
        peak = hm.stack().idxmax()
        calme = hm.sum(axis=1).idxmin()
        st.caption(f"Pic d'activité : le {peak[0].lower()} vers {peak[1]} h. Les achats se concentrent en semaine, "
                   f"de 10 h à 22 h ; le jour le plus calme est le {calme.lower()}.")

    with col_d:
        pay = ov["payment_type"].value_counts(normalize=True).reset_index()
        pay.columns = ["mode", "part"]
        pay = pay[pay["part"] > 0].sort_values("part")
        val = ov.groupby("payment_type", observed=True)["order_value"].mean()
        fig = go.Figure(go.Bar(
            x=pay["part"] * 100, y=pay["mode"], orientation="h", marker=dict(color=BLUE, cornerradius=4),
            text=[pct(p, 0) for p in pay["part"]], textposition="outside", cliponaxis=False,
            customdata=[val.get(m, np.nan) for m in pay["mode"]],
            hovertemplate="%{y} : %{x:.1f} % des commandes<br>Panier moyen : R$ %{customdata:,.2f}<extra></extra>"))
        fig.update_layout(title="Mode de paiement principal", bargap=0.35)
        marge_x(fig, pay["part"].max() * 100)
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(style(fig, 260), theme=None)

        cc = ov[ov["payment_type"] == "Carte de crédit"]["installments"]
        cc = cc[cc >= 1].clip(upper=12)
        inst = cc.value_counts(normalize=True).sort_index()
        fig = go.Figure(go.Bar(
            x=[str(int(i)) if i < 12 else "12+" for i in inst.index], y=inst.values * 100,
            marker=dict(color=BLUE, cornerradius=3), hovertemplate="%{x} échéance(s) : %{y:.1f} %<extra></extra>"))
        fig.update_layout(title="Paiement par carte : nombre d'échéances", bargap=0.25)
        fig.update_xaxes(title="Échéances", type="category")
        fig.update_yaxes(ticksuffix=" %")
        st.plotly_chart(style(fig, 260), theme=None)

    # Fidélité
    st.markdown("##### Les clients reviennent-ils ?")
    per_client = ov.groupby("customer_unique_id").size()
    repeat = (per_client >= 2).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Clients ayant commandé 2 fois ou plus", pct(repeat))
    c2.metric("Commandes par client", fr(per_client.mean(), 2))
    c3.metric("CA moyen par client", brl(K["ca"] / K["clients"], compact=False) if K["clients"] else "—")
    insight(
        f"Seuls <b>{pct(repeat)}</b> des clients ont passé plus d'une commande sur la période : Olist est surtout une plateforme "
        "d'achat ponctuel. La rétention (programme de fidélité, relances, recommandations) est un axe de croissance majeur."
    )

# ======================================================================================
# 6. MÉTHODOLOGIE
# ======================================================================================
with tab6:
    st.subheader("Méthodologie et définitions")
    st.markdown(
        """
**Source.** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(Kaggle) : ~100 000 commandes passées entre septembre 2016 et octobre 2018 sur la marketplace Olist.
Les 8 tables (commandes, clients, articles, paiements, avis, produits, vendeurs, traduction des catégories) sont jointes
par le script `prepare_data.py` en deux tables : une ligne par **commande** et une ligne par **article**.

**Période par défaut.** Janvier 2017 → août 2018. Les mois de 2016 et de septembre-octobre 2018 comptent
quelques dizaines de commandes seulement (début et fin de l'extraction) et fausseraient les tendances.
Le filtre de la barre latérale permet de les réintégrer.

| Indicateur | Définition |
|---|---|
| **Chiffre d'affaires (CA)** | Somme du prix des articles + frais de port, en réais (R$), hors commandes *annulées* et *indisponibles*. |
| **Commandes** | Nombre de commandes distinctes valides (hors annulées / indisponibles). |
| **Panier moyen** | CA / nombre de commandes. |
| **Clients uniques** | Identifiant `customer_unique_id` (un même client a un `customer_id` différent à chaque commande). |
| **Note moyenne** | Moyenne des notes d'avis (1 à 5). Si une commande a plusieurs avis, seul le plus récent est gardé. |
| **NPS** | Adaptation du Net Promoter Score à une note sur 5 : % de notes **5** (promoteurs) − % de notes **1 à 3** (détracteurs). Les notes **4** sont « passives ». Va de −100 à +100. |
| **Délai de livraison** | Jours entre l'achat et la remise au client. |
| **Retard** | Livraison après la date estimée communiquée au client lors de l'achat. |
| **Variation (KPI)** | Comparaison avec la période précédente de même durée (affichée si elle commence après janv. 2017). |

**Filtres.** Le filtre *catégorie* s'applique aux articles : le CA ne compte alors que les articles des catégories choisies,
et les indicateurs par commande (notes, délais) portent sur les commandes contenant au moins un de ces articles.

**Outils.** Python · pandas · Plotly (graphiques interactifs) · Seaborn / Matplotlib (heatmap) · Streamlit (application et déploiement sur Streamlit Community Cloud).
        """
    )
    st.download_button(
        "⬇️ Télécharger les commandes filtrées (CSV)",
        of.drop(columns=["purchase_date"]).to_csv(index=False).encode("utf-8"),
        file_name="olist_commandes_filtrees.csv",
        mime="text/csv",
    )
