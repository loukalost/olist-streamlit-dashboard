"""
Tableau de bord analytique — Olist (e-commerce brésilien, 2016-2018)
=====================================================================
Application Streamlit qui répond aux questions business clés :
  1. Comment évolue le chiffre d'affaires (CA) dans le temps ?
  2. Quelles sont les 10 catégories qui pèsent le plus ?
  3. Les clients sont-ils satisfaits ? (NPS, notes, facteurs d'insatisfaction)
  4. La livraison est-elle performante, et quel est son impact sur la satisfaction ?
  5. Où sont les clients, comment paient-ils, quand achètent-ils, reviennent-ils ?

Organisation :
  - barre latérale : marque, navigation par pages (st.navigation), filtres globaux ;
  - une fonction par page (vue d'ensemble, chiffre d'affaires, catégories, satisfaction,
    clients & paiements, livraison, méthodologie) ;
  - composants HTML légers (cartes KPI, listes) + graphiques Plotly dans des cartes.

Données : data/orders.parquet et data/items.parquet, produits par prepare_data.py
à partir du dataset Kaggle « Brazilian E-Commerce Public Dataset by Olist ».

Lancement local :  streamlit run app.py
"""

import ctypes
import gc
import itertools
import json
import os

# Allocateur système pour Arrow : évite que la mémoire des filtrages successifs reste réservée
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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

# --- Palette (une couleur = un rôle) -------------------------------------------------
GREEN = "#0f8a5f"          # couleur d'accent : séries principales
GREEN_SOFT = "#e8f5ef"     # fonds d'icônes, pastilles positives
GREEN_FILL = "rgba(15,138,95,0.10)"
RED = "#dc2626"            # retards, détracteurs, baisse
RED_SOFT = "#fdecec"
GRAY = "#c4c8cf"           # passifs / neutre
INK = "#111827"
MUTED = "#6b7280"
GRID = "#f0f1f3"
# Palette catégorielle (validée daltonisme, ordre fixe)
CAT = ["#6366f1", "#84cc16", "#0ea5e9", "#f43f5e", "#14b8a6", "#f97316", "#ec4899", "#8b5cf6"]
# Rampe séquentielle verte (clair = faible, foncé = élevé)
SEQ = ["#e8f5ef", "#c3e6d5", "#8fd0b2", "#57b68b", "#2a9a6c", "#0f7a52", "#0a5a3d"]

# Regroupement des catégories en 8 univers (pour la répartition du CA en donut)
UNIVERS = {
    "Maison & déco": ["Linge de maison", "Meubles & déco", "Articles ménagers", "Meubles cuisine, salle à manger & jardin",
                      "Mobilier de bureau", "Meubles de salon", "Meubles de chambre", "Matelas & rembourrés", "Confort maison",
                      "Confort maison (2)", "Climatisation", "La cuisine", "Fleurs"],
    "Beauté & santé": ["Beauté & santé", "Parfumerie", "Couches & hygiène"],
    "High-tech": ["Informatique & accessoires", "Téléphonie", "Téléphonie fixe", "Électronique", "Ordinateurs", "PC gamer",
                  "Tablettes & impression", "Consoles & jeux vidéo", "Audio", "Ciné & photo"],
    "Sport & culture": ["Sport & loisirs", "Instruments de musique", "Musique", "CD & DVD musicaux", "DVD & Blu-ray",
                                 "Livres techniques", "Livres grand public", "Livres importés", "Papeterie", "Art", "Arts & artisanat"],
    "Mode & montres": ["Montres & cadeaux", "Mode – sacs & accessoires", "Mode – chaussures", "Mode – homme",
                                "Mode – femme", "Mode – enfant", "Mode – lingerie & plage", "Mode – sport", "Bagagerie"],
    "Bricolage & auto": ["Automobile", "Outils de jardin", "Bricolage – construction", "Bricolage – jardin",
                                 "Bricolage – outillage", "Bricolage – éclairage", "Bricolage – sécurité", "Maison & construction",
                                 "Signalisation & sécurité", "Agro-industrie & commerce", "Industrie & commerce"],
    "Enfants & fêtes": ["Jouets", "Bébé", "Objets tendance", "Articles de fête", "Articles de Noël"],
    "Électroménager": ["Électroménager", "Électroménager (2)", "Petit électroménager", "Fours & machines à café", "Robots de cuisine"],
}
CAT_TO_UNIVERS = {c: u for u, cs in UNIVERS.items() for c in cs}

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

# --- Icônes (tracés Lucide, licence ISC) -------------------------------------------------
_ICONS = {
    "wallet": '<rect width="20" height="12" x="2" y="6" rx="2"/><circle cx="12" cy="12" r="2"/><path d="M6 12h.01M18 12h.01"/>',
    "bag": '<path d="M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4Z"/><path d="M3 6h18"/><path d="M16 10a4 4 0 0 1-8 0"/>',
    "cart": '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/><path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "smile": '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><path d="M9 9h.01M15 9h.01"/>',
    "truck": '<path d="M14 18V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v11a1 1 0 0 0 1 1h2"/><path d="M15 18H9"/><path d="M19 18h2a1 1 0 0 0 1-1v-3.65a1 1 0 0 0-.22-.624l-3.48-4.35A1 1 0 0 0 17.52 8H14"/><circle cx="17" cy="18" r="2"/><circle cx="7" cy="18" r="2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
    "repeat": '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
    "pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "tag": '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r=".5"/>',
    "calendar": '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "trend_up": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "trend_down": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "x_circle": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
    "card": '<rect width="20" height="14" x="2" y="5" rx="2"/><path d="M2 10h20"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor", stroke: float = 1.8) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')


# --- Feuille de style ------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    /* La marge haute laisse la place au bandeau Streamlit (Share, GitHub…) d'environ 3,75rem */
    .block-container {{ padding-top: 4.6rem; padding-bottom: 3rem; max-width: 1500px; }}
    h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
    /* Cartes (conteneurs bordés portant une clé card_*) */
    [class*="st-key-card_"] {{
        background: #ffffff; border-radius: 12px !important;
        box-shadow: 0 1px 2px rgba(16,24,40,.04); padding: 6px 8px 4px 8px;
    }}
    .card-title {{ font-weight: 600; font-size: 1.02rem; color: {INK}; margin: 2px 0 0 0; }}
    .card-sub {{ color: {MUTED}; font-size: .84rem; margin-top: 1px; }}
    /* En-tête de page */
    .page-title {{ font-size: 1.75rem; font-weight: 700; color: {INK}; margin: 0; line-height: 1.2; }}
    .page-sub {{ color: #4b5563; font-size: 1rem; margin-top: 4px; }}
    /* Cartes KPI */
    .kpi {{
        background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 14px 14px 13px 14px;
        box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%;
    }}
    .kpi-top {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
    .kpi-icon {{
        width: 38px; height: 38px; border-radius: 9px; background: {GREEN_SOFT}; color: {GREEN};
        display: flex; align-items: center; justify-content: center;
    }}
    .kpi-icon.red {{ background: {RED_SOFT}; color: {RED}; }}
    .kpi-value {{ font-size: clamp(1.1rem, 1.55vw, 1.55rem); font-weight: 700; color: {INK}; line-height: 1.15; white-space: nowrap; }}
    .kpi-label {{ color: #4b5563; font-size: .88rem; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .pill {{
        display: inline-flex; align-items: center; gap: 4px; font-size: .74rem; font-weight: 600;
        padding: 2px 7px; border-radius: 999px; white-space: nowrap;
    }}
    .pill.up {{ background: {GREEN_SOFT}; color: {GREEN}; }}
    .pill.down {{ background: {RED_SOFT}; color: {RED}; }}
    .pill.flat {{ background: #f3f4f6; color: {MUTED}; }}
    .trend-note {{ color: {MUTED}; font-size: .78rem; margin-top: 6px; }}
    .tag {{ display: inline-block; font-size: .74rem; font-weight: 600; padding: 1px 9px; border-radius: 999px; margin-top: 6px; }}
    /* Listes (points clés / à surveiller) */
    .row {{ display: flex; gap: 12px; align-items: flex-start; padding: 10px 2px; border-bottom: 1px solid #f1f2f4; }}
    .row:last-child {{ border-bottom: none; }}
    .row-ic {{
        flex: 0 0 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
        background: {GREEN_SOFT}; color: {GREEN};
    }}
    .row-ic.red {{ background: {RED_SOFT}; color: {RED}; }}
    .row-body {{ flex: 1; min-width: 0; }}
    .row-title {{ font-weight: 600; color: {INK}; font-size: .93rem; }}
    .row-desc {{ color: #4b5563; font-size: .84rem; margin-top: 1px; }}
    .row-meta {{ color: {MUTED}; font-size: .82rem; white-space: nowrap; padding-top: 1px; }}
    .event {{ display: flex; gap: 12px; border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px; margin: 8px 0; }}
    .event-ic {{ flex: 0 0 36px; height: 36px; border-radius: 9px; display: flex; align-items: center; justify-content: center; }}
    /* Encadré d'analyse */
    .insight {{
        display: flex; gap: 10px; align-items: flex-start; background: #f2faf6; border: 1px solid #d3ecdf;
        border-radius: 10px; padding: 11px 14px; margin: 2px 0 14px 0; font-size: .92rem; color: #1f2937;
    }}
    .insight svg {{ flex: 0 0 18px; margin-top: 2px; }}
    /* Barre latérale */
    [data-testid="stSidebarContent"] {{ padding-top: .4rem; }}
    .brand {{ display: flex; gap: 10px; align-items: center; padding: 6px 4px 14px 4px; }}
    .brand-ic {{ width: 34px; height: 34px; border-radius: 8px; background: {GREEN}; color: #fff;
                display: flex; align-items: center; justify-content: center; }}
    .brand-name {{ font-weight: 600; color: {INK}; font-size: .98rem; line-height: 1.15; }}
    .brand-sub {{ color: {MUTED}; font-size: .8rem; }}
    .nav-sec {{ color: {MUTED}; font-size: .78rem; font-weight: 500; margin: 14px 0 2px 6px; }}
    [data-testid="stSidebar"] [data-testid="stPageLink"] a {{ padding: 3px 8px; border-radius: 8px; }}
    [data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{ background: #f0f1f3; }}
    [data-testid="stSidebar"] [data-testid="stPageLink"] p {{ font-size: .93rem; color: {INK}; }}
    [data-testid="stSidebar"] .stElementContainer:has([data-testid="stPageLink"]) {{ margin-bottom: -10px; }}
    [data-testid="stSidebar"] [data-testid="stDateInputField"],
    [data-testid="stSidebar"] [data-testid="stDateInputField"] *,
    [data-testid="stSidebar"] [data-testid="stMultiSelect"] div {{ background-color: #ffffff !important; }}
    .side-foot {{ display: flex; gap: 10px; align-items: center; border-top: 1px solid #e5e7eb; padding-top: 12px; margin-top: 6px; }}
    .side-av {{ width: 32px; height: 32px; border-radius: 50%; border: 1px solid #e5e7eb; display: flex; align-items: center;
                justify-content: center; font-size: .72rem; color: {MUTED}; background: #fff; }}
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
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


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


# ======================================================================================
# Composants d'interface
# ======================================================================================
_card_ids = itertools.count()


def card(title: str, subtitle: str | None = None):
    """Carte blanche bordée avec un titre ; s'utilise comme `with card("Titre"):`."""
    c = st.container(border=True, key=f"card_{next(_card_ids)}")
    c.markdown(
        f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{subtitle}</div>' if subtitle else ""),
        unsafe_allow_html=True,
    )
    return c


def trend_pill(delta: float | None, unit: str = "%", higher_is_better: bool = True) -> str:
    """Pastille de tendance ↗ / ↘ (vert = favorable, rouge = défavorable)."""
    if delta is None or np.isnan(delta):
        return ""
    suffix = " pt" if unit == "pt" else " %"
    if abs(delta) < 0.05:
        return f'<span class="pill flat">= 0{suffix}</span>'
    good = (delta > 0) == higher_is_better
    ic = icon("trend_up" if delta > 0 else "trend_down", 13, stroke=2.2)
    sign = "+" if delta > 0 else "−"
    return f'<span class="pill {"up" if good else "down"}">{ic} {sign}{fr(abs(delta), 1)}{suffix}</span>'


def kpi_card(icon_name: str, value: str, label: str, pill: str = "", tone: str = "green") -> str:
    ic_cls = "kpi-icon red" if tone == "red" else "kpi-icon"
    return (f'<div class="kpi"><div class="kpi-top"><div class="{ic_cls}">{icon(icon_name, 20)}</div>{pill}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-label">{label}</div></div>')


def kpi_row(cards: list[str]):
    cols = st.columns(len(cards))
    for col, html in zip(cols, cards):
        col.markdown(html, unsafe_allow_html=True)
    if any('class="pill' in c for c in cards) and TREND_NOTE:
        st.markdown(f'<div class="trend-note">{TREND_NOTE}</div>', unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="insight">{icon("bulb", 18, GREEN)}<div>{text}</div></div>', unsafe_allow_html=True)


def list_row(icon_name: str, title: str, desc: str, meta: str = "", tone: str = "green") -> str:
    cls = "row-ic red" if tone == "red" else "row-ic"
    return (f'<div class="row"><div class="{cls}">{icon(icon_name, 16)}</div>'
            f'<div class="row-body"><div class="row-title">{title}</div><div class="row-desc">{desc}</div></div>'
            f'<div class="row-meta">{meta}</div></div>')


TAG_STYLES = {
    "Satisfaction": ("#fde7f3", "#be185d"), "Livraison": ("#fdecec", "#b91c1c"), "Logistique": ("#fff1e6", "#c2410c"),
    "Fidélité": ("#eef0ff", "#4338ca"), "Commandes": ("#e8f6fd", "#0369a1"),
}


def event_row(icon_name: str, title: str, desc: str, tag: str, meta: str) -> str:
    bg, fg = TAG_STYLES.get(tag, ("#f3f4f6", MUTED))
    return (f'<div class="event"><div class="event-ic" style="background:{bg};color:{fg}">{icon(icon_name, 18)}</div>'
            f'<div class="row-body"><div class="row-title">{title}</div><div class="row-desc">{desc}</div>'
            f'<span class="tag" style="background:{bg};color:{fg}">{tag}</span></div>'
            f'<div class="row-meta">{meta}</div></div>')


def page_header(title: str, subtitle: str):
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)
    with right:
        b1, b2 = st.columns([1, 1])
        b1.download_button(
            "Exporter (CSV)", data=lambda: of.drop(columns=["purchase_date"]).to_csv(index=False).encode("utf-8"),
            file_name="olist_commandes_filtrees.csv", mime="text/csv", type="primary",
            icon=":material/download:", width="stretch", on_click="ignore", key="dl_export",
        )
        b2.button("Réinitialiser", icon=":material/restart_alt:", on_click=reset_filters, width="stretch", key="btn_reset")
    st.write("")


def style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    """Mise en forme commune à tous les graphiques Plotly (sans titre : le titre est porté par la carte)."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=12, t=12, b=4),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12.5, color="#374151"),
        hoverlabel=dict(bgcolor="white", bordercolor="#e5e7eb", font_size=13, font_color=INK),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="left", x=0, title=None, font=dict(size=12.5)),
        separators=", ",  # virgule décimale, espace des milliers
        title=None,
    )
    fig.update_xaxes(showgrid=False, linecolor="#e5e7eb", ticks="", tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    return fig


def show(fig: go.Figure, height: int = 340, legend: bool = False):
    st.plotly_chart(style(fig, height, legend), theme=None, config={"displayModeBar": False})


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


def hbar(labels, values, texts, color=GREEN, hover="%{y} : %{x:,.0f}<extra></extra>", customdata=None) -> go.Figure:
    """Barres horizontales avec étiquette de valeur à droite."""
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=color, cornerradius=5),
        text=texts, textposition="outside", cliponaxis=False, textfont=dict(color="#374151"),
        customdata=customdata, hovertemplate=hover,
    ))
    fig.update_layout(bargap=0.38)
    fig.update_xaxes(showticklabels=False, showline=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(color="#374151"))
    return marge_x(fig, float(np.nanmax(values)) if len(values) else 0)


# ======================================================================================
# Carte choroplèthe autonome (pas de fond de carte en ligne)
# ======================================================================================
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def couleur_seq(v: float, vmin: float, vmax: float) -> str:
    """Interpole une couleur dans la rampe verte séquentielle."""
    t = 0.0 if vmax <= vmin else min(max((v - vmin) / (vmax - vmin), 0), 1)
    pos = t * (len(SEQ) - 1)
    i = min(int(pos), len(SEQ) - 2)
    a, b = _hex_to_rgb(SEQ[i]), _hex_to_rgb(SEQ[i + 1])
    f = pos - i
    return "rgb(%d,%d,%d)" % tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


def carte_bresil(df: pd.DataFrame, value: str, hover, unite: str, tickformat: str = "") -> go.Figure:
    """Carte des 27 États dessinée à partir du GeoJSON embarqué (polygones remplis en coordonnées
    cartésiennes) : l'affichage est garanti partout, sans dépendre d'un fond de carte en ligne."""
    vals = df.set_index("customer_state")[value]
    vmin, vmax = float(vals.min()), float(vals.max())
    fig = go.Figure()
    for feat in GEO["features"]:
        uf = feat["properties"]["sigla"]
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        xs, ys = [], []
        for poly in polys:
            ring = poly[0]
            xs += [pt[0] for pt in ring] + [None]
            ys += [pt[1] for pt in ring] + [None]
        has = uf in vals.index and pd.notna(vals.get(uf))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", fill="toself", line=dict(color="white", width=1),
            fillcolor=couleur_seq(vals[uf], vmin, vmax) if has else "#f1f2f4",
            hoveron="fills", hoverinfo="text",
            text=hover(df[df["customer_state"] == uf].iloc[0]) if has else f"<b>{ETATS.get(uf, uf)}</b><br>Aucune donnée",
            showlegend=False,
        ))
        main = max(polys, key=lambda p: len(p[0]))[0]
        mx, my = [pt[0] for pt in main], [pt[1] for pt in main]
        if (max(mx) - min(mx)) * (max(my) - min(my)) < 3:  # trop petit pour une étiquette lisible
            continue
        dark = has and (vals[uf] - vmin) / ((vmax - vmin) or 1) > 0.55
        fig.add_annotation(x=np.mean(mx), y=np.mean(my), text=uf, showarrow=False,
                           font=dict(size=9, color="white" if dark else "#374151"))
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(colorscale=[[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)], cmin=vmin, cmax=vmax,
                    color=[vmin], showscale=True,
                    colorbar=dict(title=dict(text=unite, font=dict(size=11, color=MUTED)), thickness=10, len=0.7,
                                  outlinewidth=0, tickfont=dict(size=11, color=MUTED), tickformat=tickformat)),
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


# ======================================================================================
# Chargement des données (mis en cache : lu une seule fois par session serveur)
# ======================================================================================
@st.cache_resource(show_spinner="Chargement des données Olist…")
def load_data():
    """Chargé une seule fois et partagé (sans copie) entre toutes les sessions : ne jamais modifier en place."""
    orders = pd.read_parquet(DATA / "orders.parquet")
    items = pd.read_parquet(DATA / "items.parquet")
    geo = json.loads((DATA / "brazil_states.geojson").read_text(encoding="utf-8"))
    for c in ["products_value", "freight_value", "order_value", "payment_value", "delivery_days", "delay_days"]:
        orders[c] = orders[c].astype("float64")
    for c in ["price", "freight_value", "item_value"]:
        items[c] = items[c].astype("float64")
    orders["purchase_date"] = orders["purchase_ts"].dt.normalize()
    items["purchase_date"] = items["purchase_ts"].dt.normalize()
    return orders, items, geo


orders, items, GEO = load_data()
DMIN, DMAX = orders["purchase_date"].min().date(), orders["purchase_date"].max().date()
# Par défaut : les 20 mois complets et représentatifs (2016 et sept.-oct. 2018 contiennent très
# peu de commandes et fausseraient les tendances).
DEFAULT_PERIODE = (date(2017, 1, 1), date(2018, 8, 31))


def reset_filters():
    st.session_state["f_periode"] = DEFAULT_PERIODE
    st.session_state["f_etats"] = []
    st.session_state["f_cats"] = []


# ======================================================================================
# PAGE — Vue d'ensemble
# ======================================================================================
def page_overview():
    page_header("Vue d'ensemble", f"Activité de la marketplace du {d_start:%d/%m/%Y} au {d_end:%d/%m/%Y}" + FILTER_NOTE)

    kpi_row([
        kpi_card("wallet", brl(K["ca"]), "CA total", trend_pill(dlt("ca"))),
        kpi_card("bag", fr(K["commandes"]), "Commandes", trend_pill(dlt("commandes"))),
        kpi_card("cart", brl(K["panier"], compact=False), "Panier moyen", trend_pill(dlt("panier"))),
        kpi_card("users", fr(K["clients"]), "Clients uniques", trend_pill(dlt("clients"))),
        kpi_card("star", f"{fr(K['note'], 2)} / 5", "Note moyenne", trend_pill(dpt("note", 2), "pt")),
        kpi_card("smile", fr(K["nps"], 1), "NPS", trend_pill(dpt("nps"), "pt")),
    ])
    st.write("")

    left, right = st.columns(2)
    with left:
        with card("Évolution du chiffre d'affaires", "CA mensuel en réais (R$)"):
            ts = monthly_ca()
            fig = go.Figure(go.Scatter(
                x=ts["purchase_ts"], y=ts["ca"], mode="lines", line=dict(color=GREEN, width=2.2, shape="spline", smoothing=0.6),
                fill="tozeroy", fillcolor=GREEN_FILL, customdata=np.column_stack([ts["label"], ts["commandes"]]).astype(object),
                hovertemplate="<b>%{customdata[0]}</b><br>CA : R$ %{y:,.0f}<br>%{customdata[1]:,} commandes<extra></extra>",
            ))
            fig.update_yaxes(tickprefix="R$ ", tickformat="~s", rangemode="tozero")
            axe_mois(fig, ts["purchase_ts"], step=4)
            fig.update_xaxes(tickangle=0)
            show(fig, 300)
    with right:
        with card("Répartition du CA par univers", "Les 73 catégories regroupées en 8 univers de produits"):
            u = iv.assign(univers=iv["category"].astype(str).map(CAT_TO_UNIVERS).fillna("Autres"))
            d = u.groupby("univers")["item_value"].sum()
            order = [k for k in UNIVERS if k in d.index] + (["Autres"] if "Autres" in d.index else [])
            d = d.reindex(order)
            part = d / d.sum()
            colors = [CAT[list(UNIVERS).index(k)] if k in UNIVERS else "#d1d5db" for k in d.index]
            fig = go.Figure(go.Pie(
                labels=list(d.index), values=d.values, hole=0.6,
                sort=False, direction="clockwise", rotation=90, marker=dict(colors=colors, line=dict(color="white", width=3)),
                textinfo="none", customdata=np.column_stack([part.values * 100, d.values]),
                hovertemplate="<b>%{label}</b><br>%{customdata[0]:.1f} % du CA<br>R$ %{customdata[1]:,.0f}<extra></extra>",
            ))
            fig.update_layout(margin=dict(l=0, r=0, t=6, b=6))
            c1, c2 = st.columns([1, 1.05], vertical_alignment="center")
            with c1:
                show(fig, 290)
            legend = "".join(
                f'<div style="display:flex;align-items:center;gap:8px;padding:3px 0;font-size:.85rem;color:#374151;white-space:nowrap">'
                f'<span style="width:10px;height:10px;border-radius:3px;background:{c};flex:0 0 10px"></span>'
                f'<span style="flex:1">{k}</span><b style="color:{INK};font-weight:600">{fr(100 * p, 0)} %</b></div>'
                for k, p, c in zip(d.index, part.values, colors))
            c2.markdown(legend, unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        with card("Points clés", "Calculés en direct sur la sélection"):
            st.markdown("".join(key_points()), unsafe_allow_html=True)
    with right:
        with card("À surveiller", "Signaux faibles et axes d'amélioration"):
            st.markdown("".join(watch_list()), unsafe_allow_html=True)


# ======================================================================================
# PAGE — Chiffre d'affaires
# ======================================================================================
def page_ventes():
    page_header("Chiffre d'affaires", "Comment évoluent les ventes, les commandes et le panier moyen ?")
    kpi_row([
        kpi_card("wallet", brl(K["ca"]), "CA total", trend_pill(dlt("ca"))),
        kpi_card("bag", fr(K["commandes"]), "Commandes", trend_pill(dlt("commandes"))),
        kpi_card("cart", brl(K["panier"], compact=False), "Panier moyen", trend_pill(dlt("panier"))),
        kpi_card("x_circle", pct((~of["is_valid"]).mean()), "Commandes annulées ou indisponibles", tone="red"),
    ])
    st.write("")

    gran = st.segmented_control("Granularité", ["Mois", "Semaine"], default="Mois", label_visibility="collapsed", key="gran") or "Mois"
    freq = "MS" if gran == "Mois" else "W-MON"
    ts = (iv.groupby(pd.Grouper(key="purchase_ts", freq=freq))
          .agg(ca=("item_value", "sum"), commandes=("order_id", "nunique")).reset_index())
    ts["panier"] = ts["ca"] / ts["commandes"]
    ts["label"] = [mois_fr(t) for t in ts["purchase_ts"]] if gran == "Mois" else ts["purchase_ts"].dt.strftime("sem. du %d/%m/%Y")

    left, right = st.columns([3, 2])
    with left:
        with card(f"Chiffre d'affaires par {gran.lower()}", "En réais (R$), hors commandes annulées"):
            fig = go.Figure(go.Scatter(
                x=ts["purchase_ts"], y=ts["ca"], mode="lines+markers", line=dict(color=GREEN, width=2.2),
                marker=dict(size=6, color=GREEN, line=dict(color="white", width=1.5)), fill="tozeroy", fillcolor=GREEN_FILL,
                customdata=np.column_stack([ts["label"], ts["commandes"], ts["panier"]]).astype(object),
                hovertemplate="<b>%{customdata[0]}</b><br>CA : R$ %{y:,.0f}<br>Commandes : %{customdata[1]:,}"
                              "<br>Panier moyen : R$ %{customdata[2]:,.2f}<extra></extra>"))
            fig.update_yaxes(tickprefix="R$ ", tickformat="~s")
            axe_mois(fig, ts["purchase_ts"])
            show(fig, 360)
    with right:
        with card(f"Commandes par {gran.lower()}", "Commandes valides"):
            fig = go.Figure(go.Bar(
                x=ts["purchase_ts"], y=ts["commandes"], marker=dict(color=GREEN, cornerradius=3),
                customdata=ts["label"], hovertemplate="<b>%{customdata}</b><br>%{y:,} commandes<extra></extra>"))
            fig.update_layout(bargap=0.3)
            axe_mois(fig, ts["purchase_ts"], step=6)
            show(fig, 360)

    if gran == "Mois" and len(ts) >= 2:
        top = ts.loc[ts["ca"].idxmax()]
        txt = f"Mois record : <b>{mois_fr(top['purchase_ts'])}</b> avec {brl(top['ca'])} de CA ({fr(top['commandes'])} commandes)"
        if top["purchase_ts"].month == 11:
            txt += " — effet <b>Black Friday</b> (24 nov. 2017 : journée record du jeu de données)"
        txt += "."
        y17 = ts[(ts["purchase_ts"].dt.year == 2017) & (ts["purchase_ts"].dt.month <= 8)]["ca"].sum()
        y18 = ts[(ts["purchase_ts"].dt.year == 2018) & (ts["purchase_ts"].dt.month <= 8)]["ca"].sum()
        if y17 > 0 and y18 > 0:
            txt += (f" Sur janvier-août, le CA passe de {brl(y17)} (2017) à {brl(y18)} (2018), soit <b>+{fr(100 * (y18 / y17 - 1), 0)} %</b> ;"
                    " la progression ralentit et se stabilise en 2018.")
        insight(txt)

    left, right = st.columns(2)
    pm = monthly_ca()
    with left:
        with card("Panier moyen mensuel", "CA / nombre de commandes"):
            fig = go.Figure(go.Scatter(
                x=pm["purchase_ts"], y=pm["panier"], mode="lines+markers", line=dict(color=GREEN, width=2), marker=dict(size=6),
                customdata=pm["label"], hovertemplate="<b>%{customdata}</b><br>Panier moyen : R$ %{y:,.2f}<extra></extra>"))
            fig.update_yaxes(tickprefix="R$ ", rangemode="tozero")
            axe_mois(fig, pm["purchase_ts"], step=4)
            show(fig, 300)
    with right:
        with card("Statut des commandes", "Toutes commandes, échelle logarithmique"):
            stt = of["status_fr"].value_counts().reset_index()
            stt.columns = ["statut", "n"]
            stt = stt[stt["n"] > 0].sort_values("n")
            stt["part"] = stt["n"] / stt["n"].sum()
            fig = hbar(stt["statut"], stt["n"], [pct(p) for p in stt["part"]],
                       color=[RED if s in ("Annulée", "Indisponible") else GREEN for s in stt["statut"]],
                       hover="%{y} : %{x:,} commandes<extra></extra>")
            fig.update_xaxes(type="log", range=[0, np.log10(max(stt["n"].max(), 10)) + 0.55])
            show(fig, 300)
            st.caption(f"{pct((~of['is_valid']).mean())} des commandes sont annulées ou indisponibles (en rouge) et exclues du CA.")

    with st.expander("Voir les données mensuelles"):
        st.dataframe(
            pm[["label", "ca", "commandes", "panier"]].rename(columns={"label": "Mois", "ca": "CA (R$)", "commandes": "Commandes", "panier": "Panier moyen (R$)"}),
            hide_index=True,
            column_config={"CA (R$)": st.column_config.NumberColumn(format="%.0f"), "Panier moyen (R$)": st.column_config.NumberColumn(format="%.2f")},
        )


# ======================================================================================
# PAGE — Catégories
# ======================================================================================
def page_categories():
    page_header("Catégories", "Quelles sont les 10 catégories qui pèsent le plus ?")
    cat = cat_table()
    metric = st.segmented_control("Classer par", ["Chiffre d'affaires", "Nombre de commandes", "Articles vendus"],
                                  default="Chiffre d'affaires", key="cat_metric") or "Chiffre d'affaires"
    key = {"Chiffre d'affaires": "ca", "Nombre de commandes": "commandes", "Articles vendus": "articles"}[metric]
    top10 = cat.nlargest(10, key).sort_values(key)
    pareto = cat.sort_values("ca", ascending=False).reset_index(drop=True)
    pareto["cum"] = pareto["ca"].cumsum() / pareto["ca"].sum()
    pareto["rang"] = np.arange(1, len(pareto) + 1)

    left, right = st.columns([3, 2])
    with left:
        with card("Top 10 des catégories", f"Classées par {metric.lower()}"):
            fig = hbar(top10["category"], top10[key], [brl(v) if key == "ca" else fr(v) for v in top10[key]],
                       customdata=np.column_stack([top10["part"] * 100, top10["commandes"], top10["note"]]).astype(object),
                       hover="<b>%{y}</b><br>" + metric + " : %{x:,.0f}<br>Part du CA : %{customdata[0]:.1f} %"
                             "<br>Commandes : %{customdata[1]:,}<br>Note moyenne : %{customdata[2]:.2f}<extra></extra>")
            show(fig, 430)
    with right:
        with card("Concentration du CA", "Part cumulée du CA (courbe de Pareto)"):
            fig = go.Figure(go.Scatter(
                x=pareto["rang"], y=pareto["cum"] * 100, mode="lines", line=dict(color=GREEN, width=2.2),
                fill="tozeroy", fillcolor=GREEN_FILL, customdata=pareto["category"],
                hovertemplate="Top %{x} catégories<br>(jusqu'à %{customdata})<br>%{y:.1f} % du CA<extra></extra>"))
            fig.add_hline(y=80, line_dash="dot", line_color=MUTED, annotation_text="80 % du CA",
                          annotation_position="bottom right", annotation_font_color=MUTED)
            fig.update_xaxes(title="Nombre de catégories (classées par CA)")
            fig.update_yaxes(range=[0, 102], ticksuffix=" %")
            show(fig, 430)

    if len(cat) >= 10:
        n80 = int((pareto["cum"] < 0.8).sum() + 1)
        t10 = pareto.head(10)["ca"].sum() / pareto["ca"].sum()
        lead = pareto.iloc[0]
        insight(f"<b>{lead['category']}</b> est la 1re catégorie en CA ({pct(lead['part'])}). Les 10 premières catégories "
                f"concentrent <b>{pct(t10, 0)}</b> du CA, et {n80} catégories sur {len(pareto)} suffisent pour atteindre 80 %.")

    with card("Prix moyen et volume", "Chaque bulle est une catégorie ; taille = CA"):
        sc = cat[cat["commandes"] >= 30].copy()
        fig = px.scatter(sc, x="commandes", y="prix", size="ca", hover_name="category", log_x=True, log_y=True, size_max=42,
                         color_discrete_sequence=[GREEN], custom_data=["ca", "note"],
                         labels={"commandes": "Nombre de commandes (échelle log)", "prix": "Prix moyen d'un article (R$, log)"})
        fig.update_traces(marker=dict(opacity=0.55, line=dict(color="white", width=1.5)),
                          hovertemplate="<b>%{hovertext}</b><br>Commandes : %{x:,}<br>Prix moyen : R$ %{y:,.2f}"
                                        "<br>CA : R$ %{customdata[0]:,.0f}<br>Note : %{customdata[1]:.2f}<extra></extra>")
        if len(sc) >= 3:
            vus = set()
            for r, ax_, ay_ in [(sc.loc[sc["ca"].idxmax()], -60, -45), (sc.loc[sc["commandes"].idxmax()], 40, 40), (sc.loc[sc["prix"].idxmax()], 70, 0)]:
                if r["category"] in vus:
                    continue
                vus.add(r["category"])
                fig.add_annotation(x=np.log10(r["commandes"]), y=np.log10(r["prix"]), text=r["category"], showarrow=True,
                                   arrowhead=0, arrowcolor="#9ca3af", ax=ax_, ay=ay_, font=dict(size=12, color=INK),
                                   bgcolor="rgba(255,255,255,0.9)")
        fig.update_xaxes(tickvals=[10, 30, 100, 300, 1000, 3000, 10000], ticktext=["10", "30", "100", "300", "1 000", "3 000", "10 000"])
        fig.update_yaxes(tickvals=[10, 30, 100, 300, 1000], ticktext=["10", "30", "100", "300", "1 000"])
        show(fig, 420)
        st.caption("En bas à droite : catégories de volume à prix modéré (linge de maison, meubles & déco) ; en haut à gauche : "
                   "peu de commandes mais un prix élevé (ordinateurs, électroménager, machines à café).")

    with st.expander("Tableau complet des catégories"):
        show_t = cat.sort_values("ca", ascending=False)[["category", "ca", "part", "commandes", "prix", "note", "nps", "avis"]]
        st.dataframe(show_t, hide_index=True, column_config={
            "category": "Catégorie",
            "ca": st.column_config.NumberColumn("CA (R$)", format="%.0f"),
            "part": st.column_config.ProgressColumn("Part du CA", format="percent", min_value=0, max_value=float(show_t["part"].max())),
            "commandes": st.column_config.NumberColumn("Commandes", format="%d"),
            "prix": st.column_config.NumberColumn("Prix moyen (R$)", format="%.2f"),
            "note": st.column_config.NumberColumn("Note moy.", format="%.2f"),
            "nps": st.column_config.NumberColumn("NPS", format="%.1f"),
            "avis": st.column_config.NumberColumn("Nb d'avis", format="%d"),
        })


# ======================================================================================
# PAGE — Satisfaction
# ======================================================================================
def page_satisfaction():
    page_header("Satisfaction client", "Les clients sont-ils satisfaits, et qu'est-ce qui dégrade leur expérience ?")
    prom, pas, det = (rev["review_score"] == 5).mean(), (rev["review_score"] == 4).mean(), (rev["review_score"] <= 3).mean()
    kpi_row([
        kpi_card("smile", fr(K["nps"], 1), "Net Promoter Score", trend_pill(dpt("nps"), "pt")),
        kpi_card("star", f"{fr(K['note'], 2)} / 5", "Note moyenne", trend_pill(dpt("note", 2), "pt")),
        kpi_card("users", pct(prom, 0), "Promoteurs (note 5)"),
        kpi_card("alert", pct(det, 0), "Détracteurs (notes 1 à 3)", tone="red"),
    ])
    st.write("")

    left, right = st.columns([2, 3])
    with left:
        with card("Répartition des clients", f"{fr(len(rev))} avis analysés"):
            fig = go.Figure()
            for name, val, col in [("Détracteurs (1-3)", det, RED), ("Passifs (4)", pas, GRAY), ("Promoteurs (5)", prom, GREEN)]:
                fig.add_bar(x=[val * 100], y=[""], orientation="h", name=name, marker=dict(color=col, line=dict(color="white", width=2)),
                            text=f"{fr(val * 100, 0)} %", textposition="inside", insidetextanchor="middle",
                            textfont=dict(color=INK if col == GRAY else "white"), hovertemplate=name + " : %{x:.1f} %<extra></extra>")
            fig.update_layout(barmode="stack")
            fig.update_xaxes(visible=False, range=[0, 100])
            fig.update_yaxes(visible=False)
            show(fig, 150, legend=True)
            st.markdown(f"<div style='color:{MUTED};font-size:.85rem;margin-bottom:8px'>NPS = % promoteurs − % détracteurs = "
                        f"{fr(100 * prom, 0)} − {fr(100 * det, 0)} = <b style='color:{INK}'>{fr(K['nps'], 0)}</b></div>",
                        unsafe_allow_html=True)
    with right:
        with card("Distribution des notes", "Part des avis par nombre d'étoiles"):
            dist = rev["review_score"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
            dist.columns = ["note", "part"]
            fig = go.Figure(go.Bar(
                x=[f"{n} ★" for n in dist["note"]], y=dist["part"] * 100, marker=dict(color=[RED, RED, RED, GRAY, GREEN], cornerradius=5),
                text=[pct(p, 0) for p in dist["part"]], textposition="outside", cliponaxis=False,
                hovertemplate="Note %{x} : %{y:.1f} % des avis<extra></extra>"))
            fig.update_layout(bargap=0.4)
            fig.update_yaxes(ticksuffix=" %", range=[0, dist["part"].max() * 118])
            show(fig, 230)

    insight(f"Le NPS est de <b>{fr(K['nps'], 0)}</b> : {pct(prom, 0)} de promoteurs pour {pct(det, 0)} de détracteurs. "
            f"La distribution est polarisée : beaucoup de 5 étoiles, mais un pic de notes à 1 étoile ({pct((rev['review_score'] == 1).mean(), 0)}), "
            "souvent lié à un problème de livraison.")

    dl = rev.dropna(subset=["delay_days"]).copy()
    left, right = st.columns(2)
    with left:
        with card("Évolution mensuelle du NPS", "Par mois d'achat (mois avec au moins 50 avis)"):
            nm = rev.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(nps=("review_score", nps), n=("review_score", "size")).reset_index()
            nm = nm[nm["n"] >= 50]
            nm["label"] = [mois_fr(t) for t in nm["purchase_ts"]]
            fig = go.Figure(go.Scatter(
                x=nm["purchase_ts"], y=nm["nps"], mode="lines+markers", line=dict(color=GREEN, width=2.2), marker=dict(size=6),
                customdata=np.column_stack([nm["label"], nm["n"]]).astype(object),
                hovertemplate="<b>%{customdata[0]}</b><br>NPS : %{y:.1f}<br>%{customdata[1]:,} avis<extra></extra>"))
            axe_mois(fig, nm["purchase_ts"], step=4)
            show(fig, 320)
    with right:
        with card("Note selon la ponctualité de livraison", "Écart entre la livraison et la date promise"):
            names = ["Avance<br>> 7 j", "Avance<br>0 à 7 j", "Retard<br>1 à 3 j", "Retard<br>4 à 7 j", "Retard<br>> 7 j"]
            dl["tranche"] = pd.cut(dl["delay_days"], bins=[-np.inf, -7, 0, 3, 7, np.inf], labels=names)
            imp = dl.groupby("tranche", observed=True).agg(note=("review_score", "mean"), nps=("review_score", nps), n=("review_score", "size")).reset_index()
            fig = go.Figure(go.Bar(
                x=imp["tranche"].astype(str), y=imp["note"],
                marker=dict(color=[GREEN if str(t).startswith("Avance") else RED for t in imp["tranche"]], cornerradius=5),
                text=[fr(v, 2) for v in imp["note"]], textposition="outside", cliponaxis=False,
                customdata=np.column_stack([imp["nps"], imp["n"]]).astype(object),
                hovertemplate="<b>%{x}</b><br>Note moyenne : %{y:.2f}<br>NPS : %{customdata[0]:.1f}<br>%{customdata[1]:,} commandes<extra></extra>"))
            fig.update_layout(bargap=0.4)
            fig.update_yaxes(range=[0, 5.4], title="Note moyenne / 5")
            fig.update_xaxes(tickangle=0)
            show(fig, 320)

    if len(dl):
        on_time, late = dl[dl["delay_days"] <= 0]["review_score"], dl[dl["delay_days"] > 0]["review_score"]
        txt = (f"<b>La ponctualité est le premier levier de satisfaction.</b> Livrées à temps, les commandes obtiennent "
               f"{fr(on_time.mean(), 2)}/5 (NPS {fr(nps(on_time), 0)}) ; en retard, {fr(late.mean(), 2)}/5 (NPS {fr(nps(late), 0)}).")
        if len(imp) == 5:
            txt += f" Au-delà de 7 jours de retard, la note moyenne tombe à {fr(imp.iloc[4]['note'], 2)}."
        insight(txt)

    with card("NPS par catégorie", "Catégories avec au moins 300 avis : les moins bien notées (rouge) et les mieux notées (vert)"):
        cat = cat_table()
        big = cat[(cat["avis"] >= 300) & (cat["category"] != "Non renseignée")].sort_values("nps")
        if len(big) >= 4:
            k = min(8, len(big) // 2)
            sel = pd.concat([big.head(k), big.tail(k)]).drop_duplicates("category")
            fig = hbar(sel["category"], sel["nps"], [fr(v, 0) for v in sel["nps"]], color=[RED] * k + [GREEN] * (len(sel) - k),
                       customdata=np.column_stack([sel["note"], sel["avis"]]).astype(object),
                       hover="<b>%{y}</b><br>NPS : %{x:.1f}<br>Note : %{customdata[0]:.2f}<br>%{customdata[1]:,} avis<extra></extra>")
            marge_x(fig, sel["nps"].max(), 1.12)
            fig.add_vline(x=K["nps"], line_dash="dot", line_color=MUTED, annotation_text=f"Moyenne {fr(K['nps'], 0)}",
                          annotation_position="top", annotation_font_color=MUTED)
            show(fig, 500)
        else:
            st.info("Pas assez d'avis par catégorie avec ces filtres pour comparer les NPS.")


# ======================================================================================
# PAGE — Livraison
# ======================================================================================
def page_livraison():
    page_header("Livraison", "La livraison est-elle performante, et où se situent les retards ?")
    kpi_row([
        kpi_card("truck", f"{fr(deliv['delivery_days'].mean(), 1)} j", "Délai moyen de livraison"),
        kpi_card("clock", f"{fr(deliv['delivery_days'].median(), 1)} j", "Délai médian"),
        kpi_card("alert", pct(deliv["is_late"].mean()), "Livraisons en retard", tone="red"),
        kpi_card("calendar", f"{fr(-deliv['delay_days'].mean(), 1)} j", "Avance moyenne sur la date promise"),
    ])
    st.write("")

    left, right = st.columns(2)
    with left:
        with card("Distribution du délai de livraison", "Jours entre l'achat et la livraison (≤ 60 jours)"):
            h = deliv[deliv["delivery_days"] <= 60]
            fig = go.Figure(go.Histogram(x=h["delivery_days"], xbins=dict(start=0, end=60, size=2),
                                         marker=dict(color=GREEN, line=dict(color="white", width=1)),
                                         hovertemplate="%{x} jours : %{y:,} commandes<extra></extra>"))
            med = deliv["delivery_days"].median()
            fig.add_vline(x=med, line_dash="dot", line_color=MUTED, annotation_text=f"Médiane {fr(med, 0)} j", annotation_font_color=MUTED)
            fig.update_yaxes(title="Commandes")
            show(fig, 320)
    lm = deliv.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(late=("is_late", "mean"), n=("is_late", "size")).reset_index()
    lm = lm[lm["n"] >= 50]
    lm["label"] = [mois_fr(t) for t in lm["purchase_ts"]]
    with right:
        with card("Part des commandes livrées en retard", "Par mois d'achat"):
            fig = go.Figure(go.Scatter(
                x=lm["purchase_ts"], y=lm["late"] * 100, mode="lines+markers", line=dict(color=RED, width=2.2), marker=dict(size=6),
                fill="tozeroy", fillcolor="rgba(220,38,38,0.07)",
                customdata=lm["label"], hovertemplate="<b>%{customdata}</b><br>%{y:.1f} % en retard<extra></extra>"))
            fig.update_yaxes(ticksuffix=" %", rangemode="tozero")
            axe_mois(fig, lm["purchase_ts"], step=4)
            show(fig, 320)

    nps_m = rev.groupby(pd.Grouper(key="purchase_ts", freq="MS"))["review_score"].agg(nps)
    lien = lm.set_index("purchase_ts")[["late"]].join(nps_m.rename("nps"), how="inner").dropna()
    if len(lien) >= 6:
        corr = lien["late"].corr(lien["nps"])
        pics = lien.nlargest(2, "late")
        txt = " et ".join(f"<b>{mois_fr(d)}</b> ({pct(r['late'], 0)} de retards, NPS {fr(r['nps'], 0)})" for d, r in pics.sort_index().iterrows())
        insight(f"Les pics de retard — {txt} — coïncident avec les creux de satisfaction : la corrélation entre le taux de retard "
                f"mensuel et le NPS mensuel est de <b>{fr(corr, 2)}</b>. Anticiper les pics d'activité (Black Friday, début d'année) "
                "côté logistique protège directement la satisfaction.")

    st_del = deliv.groupby("customer_state", observed=True).agg(delai=("delivery_days", "mean"), retard=("is_late", "mean"), n=("order_id", "size")).reset_index()
    st_del["nom"] = st_del["customer_state"].map(ETATS)
    left, right = st.columns([3, 2])
    with left:
        with card("Délai moyen de livraison par État", "Survolez un État pour le détail"):
            fig = carte_bresil(st_del, "delai", unite="jours",
                               hover=lambda r: f"<b>{r['nom']}</b><br>Délai moyen : {fr(r['delai'], 1)} j<br>En retard : {pct(r['retard'])}<br>{fr(r['n'])} commandes")
            show(fig, 460)
    with right:
        with card("États avec le plus de retards", "États avec au moins 100 commandes"):
            worst = st_del[st_del["n"] >= 100].nlargest(10, "retard").sort_values("retard")
            fig = hbar(worst["customer_state"].astype(str) + " — " + worst["nom"].astype(str), worst["retard"] * 100,
                       [pct(v, 0) for v in worst["retard"]], color=RED, hover="%{y} : %{x:.1f} % en retard<extra></extra>")
            show(fig, 460)

    big_states = st_del[st_del["n"] >= 100]
    if len(big_states) >= 3:
        fast, slow = big_states.nsmallest(1, "delai").iloc[0], big_states.nlargest(1, "delai").iloc[0]
        insight(f"Les écarts régionaux sont forts : {fr(fast['delai'], 0)} jours en moyenne pour <b>{fast['nom']}</b>, contre "
                f"{fr(slow['delai'], 0)} jours pour <b>{slow['nom']}</b>. La majorité des vendeurs étant dans le Sud-Est, "
                "le Nord et le Nord-Est sont livrés plus lentement et plus souvent en retard.")


# ======================================================================================
# PAGE — Clients & paiements
# ======================================================================================
def page_clients():
    page_header("Clients & paiements", "Où sont les clients, comment et quand achètent-ils, reviennent-ils ?")
    per_client = ov.groupby("customer_unique_id").size()
    repeat = (per_client >= 2).mean() if len(per_client) else np.nan
    kpi_row([
        kpi_card("users", fr(K["clients"]), "Clients uniques", trend_pill(dlt("clients"))),
        kpi_card("repeat", pct(repeat), "Clients ayant commandé 2 fois ou plus"),
        kpi_card("wallet", brl(K["ca"] / K["clients"], compact=False) if K["clients"] else "—", "CA moyen par client"),
        kpi_card("card", pct((ov["payment_type"] == "Carte de crédit").mean(), 0), "Commandes payées par carte de crédit"),
    ])
    st.write("")

    geo_ca = iv.groupby("customer_state", observed=True).agg(ca=("item_value", "sum"), commandes=("order_id", "nunique")).reset_index()
    geo_ca["nom"] = geo_ca["customer_state"].map(ETATS)
    geo_ca["part"] = geo_ca["ca"] / geo_ca["ca"].sum()
    left, right = st.columns([3, 2])
    with left:
        with card("Chiffre d'affaires par État du client", "Survolez un État pour le détail"):
            fig = carte_bresil(geo_ca, "ca", unite="R$", tickformat="~s",
                               hover=lambda r: f"<b>{r['nom']}</b><br>CA : {brl(r['ca'])}<br>Commandes : {fr(r['commandes'])}<br>Part du CA : {pct(r['part'])}")
            show(fig, 460)
    with right:
        with card("Top 10 des États", "Part du chiffre d'affaires"):
            t10 = geo_ca.nlargest(10, "ca").sort_values("ca")
            fig = hbar(t10["customer_state"].astype(str) + " — " + t10["nom"].astype(str), t10["ca"], [pct(p, 0) for p in t10["part"]],
                       hover="%{y}<br>CA : R$ %{x:,.0f}<extra></extra>")
            show(fig, 460)

    sp = geo_ca.set_index("customer_state")["part"]
    sud_est = sp.reindex(["SP", "RJ", "MG", "ES"]).fillna(0).sum()
    insight(f"<b>São Paulo</b> pèse à lui seul {pct(sp.get('SP', 0), 0)} du CA ; le Sud-Est (SP, RJ, MG, ES) en représente {pct(sud_est, 0)}.")

    left, right = st.columns(2)
    with left:
        with card("Quand les clients commandent-ils ?", "Nombre de commandes par jour et par heure"):
            # Import local : Matplotlib/Seaborn ne sont chargés que sur cette page (économie de mémoire)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns
            from matplotlib.colors import LinearSegmentedColormap
            hm = ov.assign(jour=ov["purchase_ts"].dt.dayofweek, heure=ov["purchase_ts"].dt.hour)
            hm = hm.pivot_table(index="jour", columns="heure", values="order_id", aggfunc="count", fill_value=0)
            hm = hm.reindex(index=range(7), columns=range(24), fill_value=0)
            hm.index = JOURS
            fig_hm, ax = plt.subplots(figsize=(7, 3.9), dpi=150)
            sns.heatmap(hm, cmap=LinearSegmentedColormap.from_list("verts", ["#f7fbf9"] + SEQ), linewidths=0.8, linecolor="white",
                        cbar_kws={"label": "Commandes", "shrink": 0.8}, ax=ax)
            ax.set_xlabel("Heure de la commande", fontsize=10, color=MUTED)
            ax.set_ylabel("")
            ax.tick_params(labelsize=9, colors="#374151", length=0)
            cbar_ax = ax.figure.axes[-1]
            cbar_ax.tick_params(labelsize=8, colors=MUTED, length=0)
            cbar_ax.yaxis.label.set_size(9)
            cbar_ax.yaxis.label.set_color(MUTED)
            for s in cbar_ax.spines.values():
                s.set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)
            peak = hm.stack().idxmax()
            calme = hm.sum(axis=1).idxmin()
            st.caption(f"Pic d'activité : le {peak[0].lower()} vers {peak[1]} h. Les achats se concentrent en semaine, de 10 h à 22 h ; "
                       f"le jour le plus calme est le {calme.lower()}.")
    with right:
        with card("Mode de paiement principal", "Part des commandes"):
            pay = ov["payment_type"].value_counts(normalize=True).reset_index()
            pay.columns = ["mode", "part"]
            pay = pay[pay["part"] > 0].sort_values("part")
            val = ov.groupby("payment_type", observed=True)["order_value"].mean()
            fig = hbar(pay["mode"], pay["part"] * 100, [pct(p, 0) for p in pay["part"]],
                       customdata=[val.get(m, np.nan) for m in pay["mode"]],
                       hover="%{y} : %{x:.1f} % des commandes<br>Panier moyen : R$ %{customdata:,.2f}<extra></extra>")
            show(fig, 170)
        with card("Paiement par carte : nombre d'échéances", "Part des commandes payées par carte de crédit"):
            cc = ov[ov["payment_type"] == "Carte de crédit"]["installments"]
            inst = cc[cc >= 1].clip(upper=12).value_counts(normalize=True).sort_index()
            fig = go.Figure(go.Bar(
                x=[str(int(i)) if i < 12 else "12+" for i in inst.index], y=inst.values * 100,
                marker=dict(color=GREEN, cornerradius=3), hovertemplate="%{x} échéance(s) : %{y:.1f} %<extra></extra>"))
            fig.update_layout(bargap=0.3)
            fig.update_xaxes(type="category")
            fig.update_yaxes(ticksuffix=" %")
            show(fig, 170)

    insight(f"Seuls <b>{pct(repeat)}</b> des clients ont passé plus d'une commande sur la période : Olist est surtout une plateforme "
            "d'achat ponctuel. La rétention (programme de fidélité, relances, recommandations) est un axe de croissance majeur.")


# ======================================================================================
# PAGE — Méthodologie
# ======================================================================================
def page_methodo():
    page_header("Méthodologie", "Source des données, définitions des indicateurs et choix d'analyse")
    with card("Source et préparation"):
        st.markdown(
            """
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle) :
~100 000 commandes passées entre septembre 2016 et octobre 2018 sur la marketplace Olist. Les 8 tables
(commandes, clients, articles, paiements, avis, produits, vendeurs, traduction des catégories) sont jointes par le script
`prepare_data.py` en deux tables : une ligne par **commande** et une ligne par **article**. Les catégories sont traduites en français.

**Période par défaut.** Janvier 2017 → août 2018. Les mois de 2016 et de septembre-octobre 2018 ne comptent que
quelques dizaines de commandes (début et fin de l'extraction) et fausseraient les tendances ; le filtre permet de les réintégrer.
            """
        )
    with card("Définitions des indicateurs"):
        st.markdown(
            """
| Indicateur | Définition |
|---|---|
| **Chiffre d'affaires (CA)** | Prix des articles + frais de port, en réais (R$), hors commandes *annulées* et *indisponibles*. |
| **Commandes** | Nombre de commandes distinctes valides. |
| **Panier moyen** | CA / nombre de commandes. |
| **Clients uniques** | Identifiant `customer_unique_id` (Olist crée un `customer_id` différent à chaque commande). |
| **Note moyenne** | Moyenne des avis (1 à 5) ; si une commande a plusieurs avis, seul le plus récent est gardé. |
| **NPS** | Net Promoter Score adapté à une note sur 5 : % de notes **5** (promoteurs) − % de notes **1 à 3** (détracteurs). Les **4** sont passifs. De −100 à +100. |
| **Délai de livraison** | Jours entre l'achat et la remise au client. |
| **Retard** | Livraison après la date estimée communiquée au client lors de l'achat. |
| **Tendances (pastilles ↗ ↘)** | Comparaison avec la période précédente de même durée quand elle existe (après janvier 2017) ; sinon, 2e moitié de la période sélectionnée comparée à la 1re moitié. |
            """
        )
    with card("Filtres et outils"):
        st.markdown(
            """
**Filtres.** Le filtre *catégorie* s'applique aux articles : le CA ne compte que les articles des catégories choisies,
et les indicateurs par commande (notes, délais) portent sur les commandes contenant au moins un de ces articles.

**Outils.** Python · pandas · Plotly (graphiques interactifs, cartes dessinées à partir d'un GeoJSON embarqué) ·
Seaborn / Matplotlib (heatmap) · Streamlit (application, déployée sur Streamlit Community Cloud).
            """
        )


# ======================================================================================
# Barre latérale : marque, navigation, filtres
# ======================================================================================
PAGES = {
    "Principal": [st.Page(page_overview, title="Vue d'ensemble", icon=":material/space_dashboard:", default=True, url_path="vue-ensemble")],
    "Ventes": [
        st.Page(page_ventes, title="Chiffre d'affaires", icon=":material/trending_up:", url_path="ventes"),
        st.Page(page_categories, title="Catégories", icon=":material/category:", url_path="categories"),
    ],
    "Clients": [
        st.Page(page_satisfaction, title="Satisfaction (NPS)", icon=":material/sentiment_satisfied:", url_path="satisfaction"),
        st.Page(page_clients, title="Clients & paiements", icon=":material/groups:", url_path="clients"),
    ],
    "Opérations": [st.Page(page_livraison, title="Livraison", icon=":material/local_shipping:", url_path="livraison")],
    "Plus": [st.Page(page_methodo, title="Méthodologie", icon=":material/help:", url_path="methodologie")],
}
pg = st.navigation(PAGES, position="hidden")

with st.sidebar:
    st.markdown(
        f'<div class="brand"><div class="brand-ic">{icon("activity", 18, "white", 2.2)}</div>'
        f'<div><div class="brand-name">Olist Analytics</div><div class="brand-sub">Tableau de bord e-commerce</div></div></div>',
        unsafe_allow_html=True,
    )
    for section, plist in PAGES.items():
        st.markdown(f'<div class="nav-sec">{section}</div>', unsafe_allow_html=True)
        for p in plist:
            st.page_link(p, label=p.title, icon=p.icon)

    st.markdown('<div class="nav-sec" style="margin-top:22px">Filtres</div>', unsafe_allow_html=True)
    if "f_periode" not in st.session_state:
        reset_filters()
    periode = st.date_input("Période d'achat", min_value=DMIN, max_value=DMAX, format="DD/MM/YYYY", key="f_periode",
                            help="Par défaut : janv. 2017 → août 2018, les mois complets du jeu de données.")
    etats = st.multiselect("États (clients)", sorted(orders["customer_state"].dropna().unique().tolist()),
                           format_func=lambda s: f"{s} — {ETATS.get(s, s)}", placeholder="Tous les États", key="f_etats")
    cats = st.multiselect("Catégories de produits", items["category"].value_counts().index.tolist(),
                          placeholder="Toutes les catégories", key="f_cats")

    st.markdown(
        f'<div class="side-foot"><div class="side-av">{icon("tag", 15, MUTED)}</div><div>'
        f'<div style="font-weight:600;font-size:.88rem;color:{INK}">Données Olist (Kaggle)</div>'
        f'<div style="font-size:.78rem;color:{MUTED}"><a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce" '
        f'style="color:{MUTED}">CC BY-NC-SA 4.0</a> · 99 441 commandes</div></div></div>',
        unsafe_allow_html=True,
    )

if isinstance(periode, (tuple, list)) and len(periode) == 2:
    d_start, d_end = periode
else:  # l'utilisateur n'a encore choisi que la date de début
    d_start, d_end = (periode[0] if isinstance(periode, (tuple, list)) else periode), DMAX

FILTER_NOTE = (f" · {len(etats)} État(s)" if etats else "") + (f" · {len(cats)} catégorie(s)" if cats else "")


# ======================================================================================
# Filtrage et indicateurs partagés par toutes les pages
# ======================================================================================
def apply_filters(o: pd.DataFrame, it: pd.DataFrame, start: date, end: date, etats: tuple, cats: tuple):
    """Applique période / États / catégories aux deux tables."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    mo = (o["purchase_date"] >= s) & (o["purchase_date"] <= e)
    mi = (it["purchase_date"] >= s) & (it["purchase_date"] <= e)
    if etats:
        mo &= o["customer_state"].isin(etats)
        mi &= it["customer_state"].isin(etats)
    if cats:
        mi &= it["category"].isin(cats)
        mo &= o["order_id"].isin(it.loc[mi, "order_id"].unique())
    return o[mo], it[mi]


def kpis(o_valid, i_valid, o_all) -> dict:
    ca = i_valid["item_value"].sum()
    n = o_valid["order_id"].nunique()
    return {"ca": ca, "commandes": n, "panier": ca / n if n else np.nan, "clients": o_valid["customer_unique_id"].nunique(),
            "note": o_all["review_score"].mean(), "nps": nps(o_all["review_score"])}


@st.cache_resource(max_entries=8, show_spinner=False)
def compute(d_start: date, d_end: date, etats: tuple, cats: tuple) -> dict:
    """Données filtrées + KPI + tendances, mis en cache et PARTAGÉS entre les sessions qui utilisent les
    mêmes filtres (pas de copie par visiteur : la mémoire du serveur reste stable). Lecture seule."""
    of, itf = apply_filters(orders, items, d_start, d_end, etats, cats)
    if of.empty or itf.empty:
        return {"empty": True}
    ov, iv = of[of["is_valid"]], itf[itf["is_valid"]]   # hors commandes annulées / indisponibles
    K = kpis(ov, iv, of)

    # Pastilles de tendance : comparaison avec la période précédente de même durée si elle existe dans
    # les données ; sinon (cas de la période par défaut), 2e moitié de la sélection vs 1re moitié.
    span = (pd.Timestamp(d_end) - pd.Timestamp(d_start)).days + 1
    p_end = pd.Timestamp(d_start) - timedelta(days=1)
    p_start = p_end - timedelta(days=span - 1)
    t_cur, t_ref, note = K, None, ""
    if p_start >= pd.Timestamp(date(2017, 1, 1)):  # avant 2017, les données sont trop rares
        o0, i0 = apply_filters(orders, items, p_start.date(), p_end.date(), etats, cats)
        if not o0.empty:
            t_ref = kpis(o0[o0["is_valid"]], i0[i0["is_valid"]], o0)
            note = "Tendances : comparaison avec la période précédente de même durée"
    elif span >= 14:
        mid = pd.Timestamp(d_start) + timedelta(days=span // 2)
        o1, i1 = apply_filters(orders, items, d_start, (mid - timedelta(days=1)).date(), etats, cats)
        o2, i2 = apply_filters(orders, items, mid.date(), d_end, etats, cats)
        t_ref, t_cur = kpis(o1[o1["is_valid"]], i1[i1["is_valid"]], o1), kpis(o2[o2["is_valid"]], i2[i2["is_valid"]], o2)
        note = (f"Tendances : {mid:%d/%m/%Y} → {d_end:%d/%m/%Y} comparé à {d_start:%d/%m/%Y} → "
                f"{(mid - timedelta(days=1)):%d/%m/%Y} (2e moitié de la période vs 1re moitié)")
    return {
        "empty": False, "of": of, "itf": itf, "ov": ov, "iv": iv,
        "rev": of.dropna(subset=["review_score"]), "deliv": ov.dropna(subset=["delivery_days"]),
        "K": K, "T_CUR": t_cur, "T_REF": t_ref, "TREND_NOTE": note,
    }


R = compute(d_start, d_end, tuple(etats), tuple(cats))
if R["empty"]:
    st.warning("Aucune commande ne correspond à ces filtres. Élargissez la période ou retirez des filtres.")
    st.button("Réinitialiser les filtres", on_click=reset_filters, icon=":material/restart_alt:")
    st.stop()
of, itf, ov, iv, rev, deliv = R["of"], R["itf"], R["ov"], R["iv"], R["rev"], R["deliv"]
K, T_CUR, T_REF, TREND_NOTE = R["K"], R["T_CUR"], R["T_REF"], R["TREND_NOTE"]


def dlt(k: str):
    """Variation relative (%) pour les pastilles de tendance."""
    if not T_REF or not T_REF[k] or np.isnan(T_REF[k]):
        return None
    return 100 * (T_CUR[k] / T_REF[k] - 1)


def dpt(k: str, dec: int = 1):
    """Variation absolue (points) pour les pastilles de tendance."""
    if not T_REF or np.isnan(T_REF[k]) or np.isnan(T_CUR[k]):
        return None
    return round(T_CUR[k] - T_REF[k], dec)


def monthly_ca() -> pd.DataFrame:
    m = (iv.groupby(pd.Grouper(key="purchase_ts", freq="MS"))
         .agg(ca=("item_value", "sum"), commandes=("order_id", "nunique")).reset_index())
    m["panier"] = m["ca"] / m["commandes"]
    m["label"] = [mois_fr(t) for t in m["purchase_ts"]]
    return m


def cat_table() -> pd.DataFrame:
    cat = (iv.groupby("category", observed=True)
           .agg(ca=("item_value", "sum"), commandes=("order_id", "nunique"), articles=("order_id", "size"), prix=("price", "mean"))
           .reset_index())
    cat_rev = (itf.drop_duplicates(["order_id", "category"]).groupby("category", observed=True)
               .agg(note=("review_score", "mean"), nps=("review_score", nps), avis=("review_score", "count")).reset_index())
    cat = cat.merge(cat_rev, on="category", how="left")
    cat["part"] = cat["ca"] / cat["ca"].sum()
    return cat


def key_points() -> list[str]:
    """Faits saillants de la sélection (vue d'ensemble)."""
    rows = []
    m = monthly_ca()
    if len(m) >= 2:
        top = m.loc[m["ca"].idxmax()]
        rows.append(list_row("calendar", "Mois record", f"{brl(top['ca'])} de CA et {fr(top['commandes'])} commandes"
                             + (" — Black Friday" if top["purchase_ts"].month == 11 else ""), mois_fr(top["purchase_ts"])))
        y17 = m[(m["purchase_ts"].dt.year == 2017) & (m["purchase_ts"].dt.month <= 8)]["ca"].sum()
        y18 = m[(m["purchase_ts"].dt.year == 2018) & (m["purchase_ts"].dt.month <= 8)]["ca"].sum()
        if y17 > 0 and y18 > 0:
            rows.append(list_row("trend_up", "Croissance annuelle", f"CA janv.-août : {brl(y17)} en 2017 → {brl(y18)} en 2018",
                                 f"+{fr(100 * (y18 / y17 - 1), 0)} %"))
    cat = cat_table().sort_values("ca", ascending=False)
    if len(cat):
        lead = cat.iloc[0]
        t10 = cat.head(10)["ca"].sum() / cat["ca"].sum()
        rows.append(list_row("tag", f"1re catégorie : {lead['category']}", f"Le top 10 des catégories concentre {pct(t10, 0)} du CA",
                             pct(lead["part"])))
    dl = rev.dropna(subset=["delay_days"])
    if len(dl) > 50:
        on_time, late = dl[dl["delay_days"] <= 0]["review_score"], dl[dl["delay_days"] > 0]["review_score"]
        if len(late) > 10:
            rows.append(list_row("truck", "La ponctualité fait la satisfaction",
                                 f"Note de {fr(on_time.mean(), 2)}/5 à l'heure contre {fr(late.mean(), 2)}/5 en retard",
                                 f"NPS {fr(nps(late), 0)} en retard", tone="red"))
    geo = iv.groupby("customer_state", observed=True)["item_value"].sum()
    if len(geo) > 1 and not etats:
        rows.append(list_row("pin", "São Paulo, premier marché", "Le Sud-Est concentre l'essentiel des ventes",
                             f"{pct(geo.get('SP', 0) / geo.sum(), 0)} du CA"))
    return rows or [list_row("activity", "Pas assez de données", "Élargissez la période ou les filtres.")]


def watch_list() -> list[str]:
    """Signaux à surveiller (vue d'ensemble)."""
    rows = []
    cat = cat_table()
    big = cat[(cat["avis"] >= 300) & (cat["category"] != "Non renseignée")]
    if len(big):
        w = big.nsmallest(1, "nps").iloc[0]
        rows.append(event_row("smile", f"NPS le plus faible : {w['category']}",
                              f"Note moyenne {fr(w['note'], 2)}/5 sur {fr(w['avis'])} avis", "Satisfaction", f"NPS {fr(w['nps'], 0)}"))
    st_del = deliv.groupby("customer_state", observed=True).agg(retard=("is_late", "mean"), n=("order_id", "size")).reset_index()
    st_del = st_del[st_del["n"] >= 100]
    if len(st_del):
        w = st_del.nlargest(1, "retard").iloc[0]
        rows.append(event_row("pin", f"Retards élevés : {ETATS.get(w['customer_state'], w['customer_state'])}",
                              f"{pct(w['retard'], 0)} des colis livrés après la date promise", "Livraison", f"{fr(w['n'])} cmd"))
    lm = deliv.groupby(pd.Grouper(key="purchase_ts", freq="MS")).agg(late=("is_late", "mean"), n=("is_late", "size"))
    lm = lm[lm["n"] >= 50]
    if len(lm) >= 3:
        d = lm["late"].idxmax()
        rows.append(event_row("truck", "Pic de retards", f"{pct(lm.loc[d, 'late'], 0)} des commandes livrées en retard ce mois-là",
                              "Logistique", mois_fr(d)))
    per_client = ov.groupby("customer_unique_id").size()
    if len(per_client):
        rows.append(event_row("repeat", "Faible taux de réachat", f"Seuls {pct((per_client >= 2).mean())} des clients ont commandé plus d'une fois",
                              "Fidélité", f"{fr(per_client.mean(), 2)} cmd/client"))
    return rows[:4] or [event_row("activity", "Rien à signaler", "Pas assez de données sur la sélection.", "Commandes", "")]


pg.run()

# Libère la mémoire inutilisée à la fin de chaque exécution : sous Linux, glibc garde sinon les blocs
# libérés par les threads de Streamlit, et la mémoire du serveur grossit à chaque page vue
# (limite d'environ 1 Go sur Streamlit Community Cloud).
gc.collect()
try:
    ctypes.CDLL("libc.so.6").malloc_trim(0)
except OSError:  # autre système que Linux/glibc : rien à faire
    pass
