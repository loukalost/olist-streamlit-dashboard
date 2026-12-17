"""
prepare_data.py
================
Prépare les données Olist pour le tableau de bord Streamlit.

Entrée  : les CSV bruts du dataset Kaggle « Brazilian E-Commerce Public Dataset by Olist »
          placés dans le dossier `raw/` (non versionné, ~65 Mo).
Sortie  : deux fichiers Parquet compacts dans `data/` (versionnés, lus par app.py)
          - data/orders.parquet : 1 ligne par commande
          - data/items.parquet  : 1 ligne par article commandé
          + data/brazil_states.geojson simplifié (fond de carte des 27 États)

Pourquoi ce pré-traitement ?
- Streamlit Cloud doit démarrer vite : on évite de joindre 8 CSV à chaque lancement.
- Le dépôt GitHub reste léger (quelques Mo au lieu de ~65 Mo).

Usage :
    python prepare_data.py                 # lit raw/, écrit data/
    python prepare_data.py --raw chemin/   # autre dossier source
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Traduction des catégories produits (portugais -> français)
# Le fichier de traduction Kaggle ne donne que l'anglais, et il lui manque 2 catégories
# (pc_gamer, portateis_cozinha_e_preparadores_de_alimentos) : on traduit donc directement.
# --------------------------------------------------------------------------------------
CATEGORIES_FR = {
    "beleza_saude": "Beauté & santé",
    "informatica_acessorios": "Informatique & accessoires",
    "automotivo": "Automobile",
    "cama_mesa_banho": "Linge de maison",
    "moveis_decoracao": "Meubles & déco",
    "esporte_lazer": "Sport & loisirs",
    "perfumaria": "Parfumerie",
    "utilidades_domesticas": "Articles ménagers",
    "telefonia": "Téléphonie",
    "relogios_presentes": "Montres & cadeaux",
    "alimentos_bebidas": "Alimentation & boissons",
    "bebes": "Bébé",
    "papelaria": "Papeterie",
    "tablets_impressao_imagem": "Tablettes & impression",
    "brinquedos": "Jouets",
    "telefonia_fixa": "Téléphonie fixe",
    "ferramentas_jardim": "Outils de jardin",
    "fashion_bolsas_e_acessorios": "Mode – sacs & accessoires",
    "eletroportateis": "Petit électroménager",
    "consoles_games": "Consoles & jeux vidéo",
    "audio": "Audio",
    "fashion_calcados": "Mode – chaussures",
    "cool_stuff": "Objets tendance",
    "malas_acessorios": "Bagagerie",
    "climatizacao": "Climatisation",
    "construcao_ferramentas_construcao": "Bricolage – construction",
    "moveis_cozinha_area_de_servico_jantar_e_jardim": "Meubles cuisine, salle à manger & jardin",
    "construcao_ferramentas_jardim": "Bricolage – jardin",
    "fashion_roupa_masculina": "Mode – homme",
    "pet_shop": "Animalerie",
    "moveis_escritorio": "Mobilier de bureau",
    "market_place": "Marketplace",
    "eletronicos": "Électronique",
    "eletrodomesticos": "Électroménager",
    "artigos_de_festas": "Articles de fête",
    "casa_conforto": "Confort maison",
    "construcao_ferramentas_ferramentas": "Bricolage – outillage",
    "agro_industria_e_comercio": "Agro-industrie & commerce",
    "moveis_colchao_e_estofado": "Matelas & rembourrés",
    "livros_tecnicos": "Livres techniques",
    "casa_construcao": "Maison & construction",
    "instrumentos_musicais": "Instruments de musique",
    "moveis_sala": "Meubles de salon",
    "construcao_ferramentas_iluminacao": "Bricolage – éclairage",
    "industria_comercio_e_negocios": "Industrie & commerce",
    "alimentos": "Alimentation",
    "artes": "Art",
    "moveis_quarto": "Meubles de chambre",
    "livros_interesse_geral": "Livres grand public",
    "construcao_ferramentas_seguranca": "Bricolage – sécurité",
    "fashion_underwear_e_moda_praia": "Mode – lingerie & plage",
    "fashion_esporte": "Mode – sport",
    "sinalizacao_e_seguranca": "Signalisation & sécurité",
    "pcs": "Ordinateurs",
    "artigos_de_natal": "Articles de Noël",
    "fashion_roupa_feminina": "Mode – femme",
    "eletrodomesticos_2": "Électroménager (2)",
    "livros_importados": "Livres importés",
    "bebidas": "Boissons",
    "cine_foto": "Ciné & photo",
    "la_cuisine": "La cuisine",
    "musica": "Musique",
    "casa_conforto_2": "Confort maison (2)",
    "portateis_casa_forno_e_cafe": "Fours & machines à café",
    "cds_dvds_musicais": "CD & DVD musicaux",
    "dvds_blu_ray": "DVD & Blu-ray",
    "flores": "Fleurs",
    "artes_e_artesanato": "Arts & artisanat",
    "fraldas_higiene": "Couches & hygiène",
    "fashion_roupa_infanto_juvenil": "Mode – enfant",
    "seguros_e_servicos": "Assurances & services",
    "pc_gamer": "PC gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "Robots de cuisine",
}

PAIEMENTS_FR = {
    "credit_card": "Carte de crédit",
    "boleto": "Boleto",
    "voucher": "Bon d'achat",
    "debit_card": "Carte de débit",
    "not_defined": "Non défini",
}

STATUTS_FR = {
    "delivered": "Livrée",
    "shipped": "Expédiée",
    "canceled": "Annulée",
    "unavailable": "Indisponible",
    "invoiced": "Facturée",
    "processing": "En préparation",
    "created": "Créée",
    "approved": "Approuvée",
}


def load_raw(raw: Path) -> dict:
    """Charge les 8 CSV utiles (la géolocalisation n'est pas nécessaire)."""
    f = lambda name: raw / f"olist_{name}_dataset.csv"
    dates = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    return {
        "orders": pd.read_csv(f("orders"), parse_dates=dates),
        "customers": pd.read_csv(f("customers")),
        "items": pd.read_csv(f("order_items")),
        "payments": pd.read_csv(f("order_payments")),
        "reviews": pd.read_csv(f("order_reviews"), parse_dates=["review_creation_date"]),
        "products": pd.read_csv(f("products")),
        "sellers": pd.read_csv(f("sellers")),
    }


def build_orders(t: dict) -> pd.DataFrame:
    """Table commande enrichie : client, montants, paiement, livraison, avis."""
    o = t["orders"].merge(
        t["customers"][["customer_id", "customer_unique_id", "customer_city", "customer_state"]],
        on="customer_id",
        how="left",
    )

    # Montants par commande (prix produits + frais de port)
    amounts = (
        t["items"]
        .groupby("order_id")
        .agg(n_items=("order_item_id", "count"), products_value=("price", "sum"), freight_value=("freight_value", "sum"))
        .reset_index()
    )
    o = o.merge(amounts, on="order_id", how="left")
    o[["n_items", "products_value", "freight_value"]] = o[["n_items", "products_value", "freight_value"]].fillna(0)
    o["order_value"] = o["products_value"] + o["freight_value"]

    # Paiement : mode principal (celui du montant le plus élevé) + nb d'échéances max
    p = t["payments"].sort_values("payment_value", ascending=False)
    main_pay = p.drop_duplicates("order_id")[["order_id", "payment_type"]]
    pay = p.groupby("order_id").agg(payment_value=("payment_value", "sum"), installments=("payment_installments", "max")).reset_index()
    o = o.merge(main_pay, on="order_id", how="left").merge(pay, on="order_id", how="left")
    o["payment_type"] = o["payment_type"].map(PAIEMENTS_FR).fillna("Non défini")

    # Avis : quelques commandes ont plusieurs avis -> on garde le plus récent
    r = t["reviews"].sort_values("review_creation_date").drop_duplicates("order_id", keep="last")
    o = o.merge(r[["order_id", "review_score"]], on="order_id", how="left")

    # Indicateurs de livraison (en jours)
    o["delivery_days"] = (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    o["delay_days"] = (o["order_delivered_customer_date"] - o["order_estimated_delivery_date"]).dt.total_seconds() / 86400
    o["is_late"] = np.where(o["order_delivered_customer_date"].notna(), o["delay_days"] > 0, np.nan)

    o["status_fr"] = o["order_status"].map(STATUTS_FR).fillna(o["order_status"])
    # Le CA ne compte pas les commandes annulées ou indisponibles
    o["is_valid"] = ~o["order_status"].isin(["canceled", "unavailable"])

    cols = [
        "order_id", "customer_unique_id", "customer_city", "customer_state",
        "order_status", "status_fr", "is_valid",
        "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date",
        "n_items", "products_value", "freight_value", "order_value",
        "payment_type", "payment_value", "installments",
        "review_score", "delivery_days", "delay_days", "is_late",
    ]
    o = o[cols].rename(columns={"order_purchase_timestamp": "purchase_ts"})
    # Types compacts pour un Parquet léger
    for c in ["customer_state", "order_status", "status_fr", "payment_type", "customer_city"]:
        o[c] = o[c].astype("category")
    for c in ["products_value", "freight_value", "order_value", "payment_value", "delivery_days", "delay_days"]:
        o[c] = o[c].astype("float32")
    o["is_late"] = o["is_late"].astype("float32")  # 1 = en retard, 0 = à l'heure, NaN = non livrée
    return o


def build_items(t: dict, orders: pd.DataFrame) -> pd.DataFrame:
    """Table article : catégorie (FR), vendeur, prix + contexte commande."""
    it = t["items"].merge(t["products"][["product_id", "product_category_name"]], on="product_id", how="left")
    it["category"] = it["product_category_name"].map(CATEGORIES_FR).fillna("Non renseignée")
    it = it.merge(t["sellers"][["seller_id", "seller_state"]], on="seller_id", how="left")
    it = it.merge(
        orders[["order_id", "purchase_ts", "customer_state", "is_valid", "review_score", "is_late"]],
        on="order_id",
        how="left",
    )
    it["item_value"] = it["price"] + it["freight_value"]
    cols = ["order_id", "product_id", "seller_id", "seller_state", "category", "price", "freight_value",
            "item_value", "purchase_ts", "customer_state", "is_valid", "review_score", "is_late"]
    it = it[cols]
    for c in ["seller_state", "category", "customer_state", "product_id", "seller_id"]:
        it[c] = it[c].astype("category")
    for c in ["price", "freight_value", "item_value"]:
        it[c] = it[c].astype("float32")
    return it


def simplify_geojson(src: Path, dst: Path, decimals: int = 1) -> None:
    """Arrondit les coordonnées (0,1° ≈ 10 km, invisible à l'échelle du pays) et retire les points
    dupliqués et les îlots minuscules : ~3,3 Mo et 58 000 points -> ~100 Ko. Une carte légère se
    dessine plus vite et consomme beaucoup moins de mémoire côté serveur."""
    g = json.loads(src.read_text(encoding="utf-8"))

    def simplify_ring(ring):
        out = []
        for x, y in ring:
            pt = [round(x, decimals), round(y, decimals)]
            if not out or out[-1] != pt:
                out.append(pt)
        if out[0] != out[-1]:
            out.append(out[0])
        return out

    for feat in g["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        polys = [[simplify_ring(r) for r in poly[:1]] for poly in polys]  # contour extérieur seulement
        polys = [p for p in polys if len(p[0]) >= 5] or polys[:1]          # on retire les îlots minuscules
        geom["type"], geom["coordinates"] = "MultiPolygon", polys
        p = feat["properties"]
        feat["properties"] = {"sigla": p["sigla"], "name": p["name"]}
        feat["id"] = p["sigla"]
    dst.write_text(json.dumps(g, separators=(",", ":")), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw", help="dossier contenant les CSV Olist")
    ap.add_argument("--geojson", default=None, help="brazil-states.geojson brut (optionnel)")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(exist_ok=True)

    t = load_raw(raw)
    orders = build_orders(t)
    items = build_items(t, orders)

    # Identifiants -> entiers : les longues chaînes hexadécimales coûtent cher en mémoire et en temps
    # de filtrage ; l'application n'en a besoin que pour compter et joindre.
    order_codes = {k: i for i, k in enumerate(orders["order_id"])}
    orders["order_id"] = orders["order_id"].map(order_codes).astype("int32")
    items["order_id"] = items["order_id"].map(order_codes).astype("int32")
    orders["customer_unique_id"] = pd.factorize(orders["customer_unique_id"])[0].astype("int32")
    for c in ["product_id", "seller_id"]:
        items[c] = pd.factorize(items[c].astype(str))[0].astype("int32")
    orders["review_score"] = orders["review_score"].astype("float32")
    items["review_score"] = items["review_score"].astype("float32")

    orders.to_parquet(out / "orders.parquet", index=False, compression="zstd")
    items.to_parquet(out / "items.parquet", index=False, compression="zstd")
    print(f"orders.parquet : {len(orders):,} lignes")
    print(f"items.parquet  : {len(items):,} lignes")

    if args.geojson:
        simplify_geojson(Path(args.geojson), out / "brazil_states.geojson")
        print("brazil_states.geojson simplifié")


if __name__ == "__main__":
    main()
