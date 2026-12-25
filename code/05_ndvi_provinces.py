"""Étape 5 - Des images aux courbes : NDVI moyen des terres à blé de chaque province.

Pour chaque image MODIS :
  1. on enlève les pixels nuageux ou enneigés (bande de fiabilité) ;
  2. on garde les pixels où les céréales dominent (part WorldCereal) ;
  3. on calcule la moyenne par province, pondérée par la part de céréales.
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject

import config as cfg
from outils import lire_ndvi_modis, lire_provinces

images = sorted((cfg.BRUT / "modis").glob("MOD13Q1_*.tif"))
print(f"{len(images)} images MODIS trouvées")
with rasterio.open(images[0]) as ref:
    grille, crs, forme = ref.transform, ref.crs, ref.shape

# Part de céréales remise sur la grille MODIS
part = np.zeros(forme, "float32")
with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif") as m:
    reproject(m.read(1).astype("float32"), part, src_transform=m.transform, src_crs=m.crs,
              dst_transform=grille, dst_crs=crs, resampling=Resampling.average)

provinces, zone = lire_provinces(grille, forme)

# On veut des pixels où le blé domine : 50 % de céréales, sinon 30 %, sinon 15 %
utiles = {}
for i, (code, nom) in enumerate(provinces):
    for seuil in (50, 30, 15):
        k = (zone == i + 1) & (part >= seuil)
        if k.sum() >= 40:                     # au moins 40 pixels de 500 m, soit environ 10 km2
            utiles[code] = (nom, np.flatnonzero(k), part[k], seuil)
            break
print(f"{len(utiles)} provinces ont assez de céréales pour être suivies")

lignes = []
for f in images:
    an, jour = int(f.stem[8:12]), int(f.stem[12:15])
    milieu = pd.Timestamp(an, 1, 1) + pd.Timedelta(days=jour - 1 + 8)
    ndvi = lire_ndvi_modis(f).ravel()
    for code, (nom, idx, w, seuil) in utiles.items():
        v = ndvi[idx]
        ok = ~np.isnan(v)
        couvert = w[ok].sum() / w.sum()
        lignes.append((code, nom, an + 1 if jour >= 270 else an, milieu.date(),
                       np.average(v[ok], weights=w[ok]) if couvert >= 0.10 else np.nan,
                       np.percentile(v[ok], 10) if couvert >= 0.10 else np.nan,
                       np.percentile(v[ok], 90) if couvert >= 0.10 else np.nan, couvert, seuil))
t = pd.DataFrame(lignes, columns=["adm_id", "province", "campagne", "date", "ndvi", "ndvi_p10", "ndvi_p90", "couvert", "seuil_cereales"])
t.to_csv(cfg.TRAITE / "ndvi_provinces.csv", index=False, float_format="%.5f")
print(f"{len(t)} valeurs écrites, {t.ndvi.isna().mean():.1%} manquantes")
print(t.groupby("campagne").ndvi.max().round(3).to_string())
