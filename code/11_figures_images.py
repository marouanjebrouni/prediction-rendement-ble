"""Étape 11 - Figures faites avec les images satellites elles-mêmes."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from rasterio.warp import Resampling, reproject

import config as cfg
from outils import lire_ndvi_modis, lire_provinces, lire_sentinel2

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "savefig.dpi": 220, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
NDVI = LinearSegmentedColormap.from_list("ndvi", ["#c4aa80", "#decd8e", "#b2c468", "#629c48", "#266f38", "#0c422a"])
NDVI.set_bad("#eef1ef")
EMPRISE = [cfg.OUEST, cfg.EST, cfg.SUD, cfg.NORD]
VIRGULE = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
MOIS = {1: "janvier", 2: "février", 3: "mars", 4: "avril", 5: "mai", 6: "juin", 11: "novembre", 12: "décembre"}


def contours(ax, lw=0.35, c="#1d2b2a"):
    for f in json.load(open(cfg.BRUT / "rendements" / "provinces.geojson", encoding="utf-8"))["features"]:
        g = f["geometry"]
        for p in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            a = np.array(p[0])
            ax.plot(a[:, 0], a[:, 1], color=c, lw=lw)
    ax.set(xlim=(-10, -1), ylim=(30, 36), xticks=[-9, -6, -3], yticks=[30, 32, 34, 36])
    ax.set_xticklabels(["9°O", "6°O", "3°O"])
    ax.set_yticklabels(["30°N", "32°N", "34°N", "36°N"])
    ax.set_aspect(1 / np.cos(np.radians(33)))


# --- Figure 1 : bonne année, mauvaise année, même date ---
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True, layout="constrained")
for ax, (an, titre) in zip(axs, [(2021, "Mars 2021, campagne pluvieuse"), (2022, "Mars 2022, campagne sèche")]):
    im = ax.imshow(lire_ndvi_modis(cfg.BRUT / "modis" / f"MOD13Q1_{an}065.tif"), extent=EMPRISE, cmap=NDVI, vmin=0.1, vmax=0.85, interpolation="nearest")
    contours(ax)
    ax.set_title(titre)
fig.colorbar(im, ax=axs, shrink=0.8, label="NDVI MODIS", format=VIRGULE)
fig.savefig(cfg.FIGURES / "01_modis_2021_2022.png")
plt.close(fig)

# --- Figure 2 : de l'image brute aux pixels utiles ---
f = cfg.BRUT / "modis" / "MOD13Q1_2018065.tif"
with rasterio.open(f) as d:
    brut, fiab, T, crs = d.read(1).astype(float), d.read(2), d.transform, d.crs
brut[brut <= -3000] = np.nan
part = np.zeros(brut.shape, "float32")
with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif") as m:
    reproject(m.read(1).astype("float32"), part, src_transform=m.transform, src_crs=m.crs, dst_transform=T, dst_crs=crs, resampling=Resampling.average)
propre = lire_ndvi_modis(f)
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True, sharey=True, layout="constrained")
axs[0, 0].imshow(brut / 1e4, extent=EMPRISE, cmap=NDVI, vmin=0.1, vmax=0.85)
axs[0, 0].set_title("a. NDVI reçu, mars 2018")
c = np.where(fiab < 0, np.nan, np.where(fiab > 1, 1, 0)).astype(float)
axs[0, 1].imshow(c, extent=EMPRISE, cmap=LinearSegmentedColormap.from_list("n", ["#dfe6e1", "#a83a2a"]), vmin=0, vmax=1)
axs[0, 1].set_title(f"b. Pixels nuageux ou enneigés ({np.nanmean(c) * 100:.0f} %), retirés")
axs[1, 0].imshow(np.where(np.isnan(brut), np.nan, part), extent=EMPRISE, cmap="YlOrBr", vmin=0, vmax=100)
axs[1, 0].set_title("c. Part de céréales (WorldCereal), 0 à 100 %")
axs[1, 1].imshow(np.where(part >= 30, propre, np.nan), extent=EMPRISE, cmap=NDVI, vmin=0.1, vmax=0.85)
axs[1, 1].set_title("d. NDVI des terres à céréales, gardé")
for ax in axs.flat:
    contours(ax)
fig.savefig(cfg.FIGURES / "02_etapes_masque.png")
plt.close(fig)

# --- Figure 3 : une saison vue par Sentinel-2, sèche puis pluvieuse ---
cat = pd.read_csv(cfg.BRUT / "sentinel2" / "catalogue_sentinel2.csv", parse_dates=["date"])
zone = "chaouia_settat"
mois = [11, 1, 2, 3, 4, 5]
fig, axs = plt.subplots(4, 6, figsize=(7.4, 4.5), layout="constrained", gridspec_kw={"hspace": 0.0, "wspace": 0.02})
for k, camp in enumerate((2022, 2026)):
    c = cat[(cat.zone == zone) & (cat.date > f"{camp - 1}-10-01") & (cat.date < f"{camp}-07-01")]
    for j, mm in enumerate(mois):
        a, b = axs[2 * k, j], axs[2 * k + 1, j]
        for ax in (a, b):
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
        l = c[c.date.dt.month == mm]
        if len(l) == 0:
            a.text(0.5, 0.5, "pas d'image\nclaire", ha="center", va="center", transform=a.transAxes, color="#5c6b68", fontsize=8)
            continue
        l = l.iloc[0]
        refl, n, _ = lire_sentinel2(cfg.BRUT / "sentinel2" / l.fichier, l.baseline)
        a.imshow(np.clip(np.moveaxis(refl[[2, 1, 0]], 0, 2) / 0.28, 0, 1) ** 0.8, aspect="auto")
        h = b.imshow(n, cmap=NDVI, vmin=0.1, vmax=0.9, aspect="auto")
        a.set_title(f"{l.date.day} {MOIS[mm]}", fontsize=8.5, loc="center", pad=2)
    axs[2 * k, 0].set_ylabel(f"{camp}\ncouleurs", fontsize=9)
    axs[2 * k + 1, 0].set_ylabel(f"{camp}\nNDVI", fontsize=9)
fig.colorbar(h, ax=axs, shrink=0.5, label="NDVI Sentinel-2", format=VIRGULE)
fig.savefig(cfg.FIGURES / "03_sentinel2_saison.png")
plt.close(fig)

# --- Figure 4 : le même endroit vu par MODIS et par Sentinel-2 ---
l = cat[(cat.zone == "saiss_el_hajeb") & (cat.date.dt.year == 2026) & (cat.date.dt.month == 3)].iloc[0]
refl, n, _ = lire_sentinel2(cfg.BRUT / "sentinel2" / l.fichier, l.baseline)
la, lo = cfg.ZONES_S2["saiss_el_hajeb"]
e = [lo - 0.0275, lo + 0.0275, la - 0.0225, la + 0.0225]
debut = 1 + 16 * ((l.date.dayofyear - 1) // 16)
mod = lire_ndvi_modis(cfg.BRUT / "modis" / f"MOD13Q1_{l.date.year}{debut:03d}.tif")
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), layout="constrained")
axs[0].imshow(np.clip(np.moveaxis(refl[[2, 1, 0]], 0, 2) / 0.28, 0, 1) ** 0.8, extent=e)
axs[0].set_title("a. Sentinel-2, couleurs, 10 m")
axs[1].imshow(n, extent=e, cmap=NDVI, vmin=0.1, vmax=0.9)
axs[1].set_title("b. Sentinel-2, NDVI, 10 m")
h = axs[2].imshow(mod, extent=EMPRISE, cmap=NDVI, vmin=0.1, vmax=0.9, interpolation="nearest")
axs[2].set(xlim=e[:2], ylim=e[2:])
axs[2].set_title("c. MODIS, NDVI, 500 m")
for ax in axs:
    ax.set(xticks=[], yticks=[])
    ax.set_aspect(1 / np.cos(np.radians(la)))
fig.colorbar(h, ax=axs, shrink=0.85, label="NDVI", format=VIRGULE)
fig.savefig(cfg.FIGURES / "04_s2_contre_modis.png")
plt.close(fig)
print("4 figures d'images écrites dans", cfg.FIGURES.name)
