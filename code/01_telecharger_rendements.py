"""Étape 1 - Rendements officiels, limites des provinces et masque des céréales.

Sources (libres) :
  - rendements du HCP mis en forme par Elbouchti et Derrouz (Zenodo, 10.5281/zenodo.23443283)
  - limites des provinces geoBoundaries / OpenStreetMap (même archive)
  - part de céréales ESA WorldCereal 2021 à 500 m, préparée par le JRC (dépôt CY-Bench)
"""
import io
import shutil
import zipfile

import rasterio
from rasterio.windows import from_bounds

import config as cfg
from outils import requete

print("1/2 Rendements et limites des provinces (6 Mo)...")
archive = zipfile.ZipFile(io.BytesIO(requete(cfg.ZENODO_MAROC).content))
for dedans, dehors in {"inputs/province_year_yields.csv": "rendements_provinces_hcp.csv",
                       "inputs/province_boundaries.geojson": "provinces.geojson",
                       "README.md": "LISEZMOI_source.md"}.items():
    with archive.open(dedans) as a, open(cfg.BRUT / "rendements" / dehors, "wb") as b:
        shutil.copyfileobj(a, b)
    print("   écrit :", dehors)

print("2/2 Masque des céréales (71 Mo, découpé sur le Maroc)...")
monde = cfg.BRUT / "masque" / "_monde.tif"
if not monde.exists():
    monde.write_bytes(requete(cfg.MASQUE_CEREALES, delai=600).content)
with rasterio.open(monde) as src:
    fen = from_bounds(cfg.OUEST, cfg.SUD, cfg.EST, cfg.NORD, src.transform).round_offsets().round_lengths()
    image = src.read(1, window=fen)
    profil = dict(driver="GTiff", width=image.shape[1], height=image.shape[0], count=1, dtype="uint8",
                  crs=src.crs, transform=src.window_transform(fen), compress="deflate")
with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif", "w", **profil) as d:
    d.write(image, 1)
monde.unlink()
print("   écrit : worldcereal_cereales_maroc_500m.tif", image.shape)
