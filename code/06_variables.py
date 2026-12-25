"""Étape 6 - Construire le tableau d'apprentissage.

Une ligne = une province, une campagne, un type de blé.
Colonnes = variables satellite + météo + bilan hydrique, puis le rendement HCP.
Les variables sont calculées à quatre dates : fin février, mars, avril et mai.
"""
import json

import numpy as np
import pandas as pd
import rasterio

import config as cfg
from outils import DATES_PREVISION, PLUIE_MAX, _date, et0_penman_monteith, lire_provinces, variables_meteo, variables_ndvi

# ---- 1. Rendements officiels ----
y = pd.read_csv(cfg.BRUT / "rendements" / "rendements_provinces_hcp.csv", dtype={"adm_id": str})
y = y[y.crop.isin(["soft_wheat", "durum_wheat"])].rename(
    columns={"name": "province", "campaign_end_year": "campagne", "target": "rendement", "area_ha": "surface_ha"})
y["ble_dur"] = (y.crop == "durum_wheat").astype(int)
avant = len(y)
y = y.dropna(subset=["rendement"])
y = y[(y.surface_ha >= 1000) & (y.rendement.between(0, 8))]
print(f"Rendements : {avant} lignes, {len(y)} gardées (surface d'au moins 1000 ha)")

# ---- 2. Météo : quels points de grille pour quelle province ? ----
with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif") as m:
    part, T = m.read(1).astype(float), m.transform
prov, zone = lire_provinces(T, part.shape)
lon = T.c + T.a * (np.arange(part.shape[1]) + 0.5)
lat = T.f + T.e * (np.arange(part.shape[0]) + 0.5)
LON, LAT = np.meshgrid(lon, lat)

meteo = pd.read_csv(cfg.BRUT / "meteo" / "power_maroc_journalier.csv.gz")
meteo["date"] = pd.to_datetime(meteo.date.astype(str))
meteo = meteo.replace(-999, np.nan)
la = meteo.noeud.str.split("_").str[0].astype(float)
meteo["et0"] = et0_penman_monteith(meteo.T2M, meteo.T2M_MAX, meteo.T2M_MIN, meteo.RH2M, meteo.WS2M,
                                   meteo.ALLSKY_SFC_SW_DWN, la, meteo.date.dt.dayofyear)
meteo = meteo.rename(columns={"T2M": "tmoy", "T2M_MAX": "tmax", "T2M_MIN": "tmin", "PRECTOTCORR": "pluie"})
print(f"Pluie : {(meteo.pluie > PLUIE_MAX).sum()} jours au-dessus de {PLUIE_MAX:.0f} mm ramenés à {PLUIE_MAX:.0f} mm "
      f"(maximum brut : {meteo.pluie.max():.0f} mm)")
meteo["pluie"] = meteo.pluie.clip(upper=PLUIE_MAX)
cube = {c: meteo.pivot(index="date", columns="noeud", values=c) for c in ["tmoy", "tmax", "tmin", "pluie", "et0"]}
print(f"Météo : {meteo.noeud.nunique()} points, du {meteo.date.min().date()} au {meteo.date.max().date()}, "
      f"{int(meteo[['tmoy', 'pluie', 'et0']].isna().sum().sum())} valeurs manquantes")

poids = {}
for i, (code, nom) in enumerate(prov):
    k = (zone == i + 1) & (part > 0)
    if not k.any():
        continue
    noeud = pd.Series([f"{a}_{b}" for a, b in zip(np.round(LAT[k] / 0.5) * 0.5, np.round(LON[k] / 0.625) * 0.625)])
    w = pd.Series(part[k]).groupby(noeud.values).sum() / part[k].sum()
    w = w[[n for n in w.index if n in cube["tmoy"].columns]]
    w = w[w >= 0.05]
    if len(w):
        poids[code] = w / w.sum()

# Centre des terres à céréales de chaque province (sert à trouver les provinces voisines)
centres = []
for i, (code, nom) in enumerate(prov):
    k = (zone == i + 1) & (part > 0)
    if k.any():
        centres.append((code, nom, np.average(LAT[k], weights=part[k]), np.average(LON[k], weights=part[k])))
pd.DataFrame(centres, columns=["adm_id", "province", "lat", "lon"]).to_csv(cfg.TRAITE / "provinces_centres.csv", index=False, float_format="%.4f")

# ---- 3. Variables par province, campagne et date de prévision ----
ndvi = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
lignes = []
for (code, camp), g in ndvi.groupby(["adm_id", "campagne"]):
    if code not in poids:
        continue
    w = poids[code]
    m = pd.DataFrame({c: (cube[c][w.index] * w).sum(axis=1) for c in cube}).reset_index()
    for nom, md in DATES_PREVISION.items():
        fin = _date(camp, md)
        g2 = g[g.date <= fin]
        a = variables_ndvi(g2.date.to_numpy(), g2.ndvi.to_numpy(), camp, fin)
        if a is None:
            continue
        lignes.append({"adm_id": code, "campagne": camp, "date_prevision": nom, **a, **variables_meteo(m, camp, fin)})
x = pd.DataFrame(lignes)
x.to_csv(cfg.TRAITE / "variables_provinces.csv", index=False, float_format="%.5f")

t = y[["adm_id", "province", "campagne", "ble_dur", "surface_ha", "rendement"]].merge(x, on=["adm_id", "campagne"])
t.to_csv(cfg.TRAITE / "table_apprentissage.csv", index=False, float_format="%.5f")
u = t[t.date_prevision == "fin_mai"]
print(f"Table finale : {len(u)} lignes par date, {u.adm_id.nunique()} provinces, campagnes {u.campagne.min()}-{u.campagne.max()}")
json.dump({k: v.round(5).to_dict() for k, v in poids.items()}, open(cfg.TRAITE / "poids_meteo.json", "w"))
