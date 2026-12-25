"""Étape 3 - Météo journalière NASA POWER sur les points de grille qui couvrent le blé.

POWER donne température, humidité, vent, rayonnement et pluie, chaque jour, sans compte.
On télécharge exactement la source que le portail utilisera ensuite : le modèle
apprend et prédit donc avec la même météo.
"""
import gzip
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio

import config as cfg
from outils import lire_provinces, requete


def points_de_grille():
    """Points POWER (0,5 x 0,625 degré) contenant au moins 5 % des céréales d'une province."""
    with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif") as m:
        part, T = m.read(1).astype(float), m.transform
    prov, zone = lire_provinces(T, part.shape)
    LON, LAT = np.meshgrid(T.c + T.a * (np.arange(part.shape[1]) + 0.5), T.f + T.e * (np.arange(part.shape[0]) + 0.5))
    noeuds = set()
    for i in range(len(prov)):
        k = (zone == i + 1) & (part > 0)
        if k.any():
            s = pd.Series(part[k]).groupby([np.round(LAT[k] / 0.5) * 0.5, np.round(LON[k] / 0.625) * 0.625]).sum()
            noeuds |= set(s[s / s.sum() >= 0.05].index)
    return sorted(noeuds)


def telecharger(noeud, debut="20140901", fin="20260630"):
    la, lo = noeud
    p = requete(cfg.POWER, params={"parameters": ",".join(cfg.VARIABLES_METEO), "community": "AG", "latitude": la,
                                   "longitude": lo, "start": debut, "end": fin, "format": "JSON"}).json()
    t = pd.DataFrame(p["properties"]["parameter"]).rename_axis("date").reset_index()
    t.insert(0, "noeud", f"{la}_{lo}")
    return t


if __name__ == "__main__":
    pts = points_de_grille()
    print(f"{len(pts)} points de grille à télécharger")
    with ThreadPoolExecutor(4) as pool:
        morceaux = []
        for k, t in enumerate(pool.map(telecharger, pts), 1):
            morceaux.append(t)
            print(f"  {k}/{len(pts)} point {t.noeud[0]} : {len(t)} jours")
    chemin = cfg.BRUT / "meteo" / "power_maroc_journalier.csv.gz"
    with gzip.open(chemin, "wt", encoding="utf-8", newline="") as f:
        pd.concat(morceaux).to_csv(f, index=False)
    print("Écrit :", chemin.name)
