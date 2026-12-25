"""Étape 9 - Passer du NDVI Sentinel-2 au NDVI MODIS.

Le modèle a appris avec MODIS, le portail mesure avec Sentinel-2. Les deux capteurs ne
voient pas exactement le même NDVI (bandes, angles, taille du pixel). On compare donc
les deux au même endroit et à la même période, puis on ajuste une droite :

        NDVI_MODIS = a x NDVI_Sentinel2 + b

Chaque point = un pixel MODIS de 500 m et la moyenne des ~2500 pixels Sentinel-2 dedans.
"""
import json

import numpy as np
import pandas as pd
import rasterio

import config as cfg
from outils import lire_ndvi_modis, lire_sentinel2

S2, MODIS = cfg.BRUT / "sentinel2", cfg.BRUT / "modis"
cat = pd.read_csv(S2 / "catalogue_sentinel2.csv")
debuts = {}
for f in MODIS.glob("MOD13Q1_*.tif"):
    an, j = int(f.stem[8:12]), int(f.stem[12:15])
    debuts[pd.Timestamp(an, 1, 1) + pd.Timedelta(days=j - 1)] = f
jours = pd.DatetimeIndex(sorted(debuts))

lignes, bilan = [], []
for r in cat.itertuples():
    refl, ndvi, propre = lire_sentinel2(S2 / r.fichier, r.baseline)
    bilan.append((r.fichier, r.zone, r.date, float(propre.mean()), float(np.nanmedian(ndvi)) if propre.any() else np.nan))
    d = pd.Timestamp(r.date)
    avant = jours[(jours <= d) & (jours > d - pd.Timedelta(days=16))]
    if len(avant) == 0 or propre.mean() < 0.5:
        continue
    modis = lire_ndvi_modis(debuts[avant[-1]])
    with rasterio.open(S2 / r.fichier) as im, rasterio.open(debuts[avant[-1]]) as mo:
        h, l = ndvi.shape
        lon = im.transform.c + im.transform.a * (np.arange(l) + 0.5)
        lat = im.transform.f + im.transform.e * (np.arange(h) + 0.5)
        col = np.floor((lon - mo.transform.c) / mo.transform.a).astype(int)
        lig = np.floor((lat - mo.transform.f) / mo.transform.e).astype(int)
    for i in np.unique(lig):
        for j in np.unique(col):
            bloc = ndvi[np.ix_(lig == i, col == j)]
            if bloc.size >= 2000 and np.isfinite(bloc).mean() >= 0.95 and np.isfinite(modis[i, j]):
                lignes.append((r.zone, r.date, float(np.nanmean(bloc)), float(modis[i, j])))
t = pd.DataFrame(lignes, columns=["zone", "date", "ndvi_s2", "ndvi_modis"])
t.to_csv(cfg.TRAITE / "paires_s2_modis.csv", index=False, float_format="%.4f")
pd.DataFrame(bilan, columns=["fichier", "zone", "date", "part_claire", "ndvi_median"]).to_csv(
    cfg.TRAITE / "bilan_sentinel2.csv", index=False, float_format="%.4f")


def droite(d):
    """Droite d'axe majeur : les deux capteurs ont une erreur, aucun n'est « la vérité »."""
    c = np.cov(d.ndvi_s2, d.ndvi_modis)
    a = (c[1, 1] - c[0, 0] + np.sqrt((c[1, 1] - c[0, 0]) ** 2 + 4 * c[0, 1] ** 2)) / (2 * c[0, 1])
    return a, d.ndvi_modis.mean() - a * d.ndvi_s2.mean()


a, b = droite(t)
r2 = np.corrcoef(t.ndvi_s2, t.ndvi_modis)[0, 1] ** 2
# contrôle honnête : droite calculée sans la zone testée
ecarts = []
for z in t.zone.unique():
    aa, bb = droite(t[t.zone != z])
    k = t.zone == z
    ecarts.append((z, float(np.sqrt(np.mean((aa * t.ndvi_s2[k] + bb - t.ndvi_modis[k]) ** 2))),
                   float(np.sqrt(np.mean((t.ndvi_s2[k] - t.ndvi_modis[k]) ** 2)))))
e = pd.DataFrame(ecarts, columns=["zone_cachee", "erreur_avec_droite", "erreur_sans_droite"])
json.dump({"a": round(float(a), 4), "b": round(float(b), 4), "r2": round(float(r2), 4), "n": len(t),
           "images": int(t[["zone", "date"]].drop_duplicates().shape[0]),
           "erreur_avec": round(float(e.erreur_avec_droite.mean()), 4), "erreur_sans": round(float(e.erreur_sans_droite.mean()), 4)},
          open(cfg.TRAITE / "intercalibration.json", "w"), indent=1)
print(f"{len(t)} paires sur {t[['zone', 'date']].drop_duplicates().shape[0]} images")
print(f"NDVI_MODIS = {a:.3f} x NDVI_S2 {b:+.3f}   (R2 = {r2:.3f})")
print(e.round(3).to_string(index=False))
