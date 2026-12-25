"""Fonctions partagées : lecture des images, agronomie, variables, scores."""
import time

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- téléchargement
def requete(url, params=None, json=None, essais=6, delai=180):
    """GET (ou POST si json est donné) qui réessaie si le serveur est occupé."""
    import requests
    for k in range(essais):
        try:
            r = (requests.post(url, json=json, timeout=delai) if json is not None
                 else requests.get(url, params=params, timeout=delai))
            if r.status_code == 200:
                return r
            print(f"   réponse {r.status_code}, nouvel essai dans {5 * (k + 1)} s")
        except requests.RequestException as e:
            print(f"   {type(e).__name__}, nouvel essai dans {5 * (k + 1)} s")
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"Échec après {essais} essais : {url}")


# ---------------------------------------------------------------- provinces
def lire_provinces(grille, forme):
    """Lit les limites des provinces et renvoie leur liste et une image « numéro de province »."""
    import json
    import config as cfg
    from rasterio.features import rasterize
    g = json.load(open(cfg.BRUT / "rendements" / "provinces.geojson", encoding="utf-8"))["features"]
    liste = [(f["properties"]["adm_id"], f["properties"]["name"]) for f in g]
    zone = rasterize([(f["geometry"], i + 1) for i, f in enumerate(g)], out_shape=forme,
                     transform=grille, fill=0, dtype="int16")
    return liste, zone


# ---------------------------------------------------------------- images
def ecrire_modis(contenu, chemin):
    """Décode une image MODIS reçue en PNG et la range dans un GeoTIFF compressé.

    Bande 1 du PNG : NDVI codé de 0 à 255 (pour -0,2 à 1,0) ; bande 2 : fiabilité ;
    bande 3 : 0 là où il n'y a pas d'image.
    """
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds
    import config as cfg
    with MemoryFile(contenu) as m, m.open() as src:
        code, fiab, masque = src.read(1), src.read(2), src.read(3)
    ndvi = np.round((code.astype("float32") + 0.5) / 255 * 12000 - 2000)
    ndvi = np.where((masque == 0) | (code == 0), -3000, ndvi).astype("int16")
    fiab = np.where(masque == 0, -1, fiab.astype("int16")).astype("int16")
    h, l = ndvi.shape
    profil = dict(driver="GTiff", width=l, height=h, count=2, dtype="int16", crs="EPSG:4326",
                  transform=from_bounds(cfg.OUEST, cfg.SUD, cfg.EST, cfg.NORD, l, h),
                  compress="deflate", predictor=2, tiled=True, blockxsize=256, blockysize=256, nodata=-3000)
    with rasterio.open(chemin, "w", **profil) as d:
        d.write(ndvi, 1)
        d.write(fiab, 2)
        d.set_band_description(1, "NDVI x 10000")
        d.set_band_description(2, "fiabilite (0 bon, 1 moyen, 2 neige, 3 nuage)")


def lire_ndvi_modis(chemin):
    """NDVI réel, avec NaN là où le pixel est absent, nuageux ou enneigé."""
    import rasterio
    with rasterio.open(chemin) as d:
        n, f = d.read(1).astype("float32"), d.read(2)
    n[(n <= -3000) | (f < 0) | (f > 1)] = np.nan
    return n * 1e-4


def ecrire_sentinel2(contenu, chemin):
    """Range B02, B03, B04, B08 et SCL dans un GeoTIFF compressé (la bande alpha est retirée)."""
    import rasterio
    from rasterio.io import MemoryFile
    with MemoryFile(contenu) as m, m.open() as src:
        a = src.read()[:5].astype("uint16")
        profil = dict(driver="GTiff", width=src.width, height=src.height, count=5, dtype="uint16",
                      crs=src.crs, transform=src.transform, compress="deflate", predictor=2,
                      tiled=True, blockxsize=256, blockysize=256, nodata=0)
    with rasterio.open(chemin, "w", **profil) as d:
        d.write(a)
        for i, nom in enumerate(["B02 bleu", "B03 vert", "B04 rouge", "B08 proche infrarouge", "SCL"], 1):
            d.set_band_description(i, nom)


def lire_sentinel2(chemin, baseline):
    """Réflectances (0 à 1) et NDVI d'une image Sentinel-2, pixels nuageux en NaN.

    Depuis janvier 2022 (baseline 04.00), l'ESA ajoute 1000 à toutes les valeurs.
    Sans cette correction, le NDVI de 2022 et après serait trop bas.
    """
    import rasterio
    with rasterio.open(chemin) as d:
        a = d.read().astype("float32")
    decalage = 1000.0 if float(baseline) >= 4 else 0.0
    vide = a[2] == 0
    refl = np.clip((a[:4] - decalage) / 10000.0, 0, 1.2)
    scl = a[4]
    propre = np.isin(scl, [4, 5, 6, 7]) & ~vide       # végétation, sol nu, eau, non classé
    rouge, pir = refl[2], refl[3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (pir - rouge) / (pir + rouge)
    ndvi[~propre] = np.nan
    return refl, ndvi, propre


# ---------------------------------------------------------------- agronomie
def et0_penman_monteith(tmoy, tmax, tmin, hr, vent2, rs, lat_deg, jour, altitude=300.0):
    """Évapotranspiration de référence FAO-56 (mm/jour). rs en MJ/m2/jour."""
    es = (0.6108 * np.exp(17.27 * tmax / (tmax + 237.3)) + 0.6108 * np.exp(17.27 * tmin / (tmin + 237.3))) / 2
    ea = es * np.clip(hr, 1, 100) / 100
    delta = 4098 * 0.6108 * np.exp(17.27 * tmoy / (tmoy + 237.3)) / (tmoy + 237.3) ** 2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * altitude) / 293) ** 5.26
    phi = np.radians(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * jour / 365)
    dec = 0.409 * np.sin(2 * np.pi * jour / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(dec))
    ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    rso = (0.75 + 2e-5 * altitude) * ra
    rnl = 4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 * (0.34 - 0.14 * np.sqrt(ea)) \
        * (1.35 * np.clip(rs / rso, 0.3, 1.0) - 0.35)
    rn = 0.77 * rs - rnl
    et0 = (0.408 * delta * rn + gamma * 900 / (tmoy + 273) * vent2 * (es - ea)) / (delta + gamma * (1 + 0.34 * vent2))
    return np.maximum(et0, 0.1)


# Coefficient cultural du blé (FAO-56) selon le nombre de jours après le semis
KC_JOURS = np.array([0, 30, 100, 150, 185])
KC_VALEURS = np.array([0.35, 0.35, 1.15, 1.15, 0.30])
SEMIS = (11, 20)            # semis moyen retenu : 20 novembre
RESERVE_UTILE = 130.0       # mm d'eau que le sol peut stocker pour le blé
PLUIE_MAX = 80.0            # mm/jour : au-delà, POWER donne parfois des pics absurdes (jusqu'à 831 mm)


def bilan_hydrique(pluie, et0, jours_apres_semis):
    """Bilan « réservoir » jour par jour. Renvoie ETR et ETM (mm/jour).

    Le sol est un réservoir de 130 mm. La pluie le remplit, le blé le vide.
    Quand il reste moins de 45 % d'eau, la plante commence à fermer ses stomates.
    """
    n = len(pluie)
    etr, etm = np.zeros(n), np.zeros(n)
    stock = 0.25 * RESERVE_UTILE
    for i in range(n):
        j = jours_apres_semis[i]
        kc = np.interp(j, KC_JOURS, KC_VALEURS) if 0 <= j <= 185 else 0.25
        etm[i] = kc * et0[i]
        ks = min(1.0, stock / (0.45 * RESERVE_UTILE))
        etr[i] = min(stock, ks * etm[i])
        stock = min(RESERVE_UTILE, stock + 0.9 * pluie[i] - etr[i])
        stock = max(stock, 0.0)
    return etr, etm


# ---------------------------------------------------------------- variables du modèle
FENETRES = {                       # nom : (début, fin) en (mois, jour)
    "installation": ((10, 1), (11, 30)),
    "tallage": ((12, 1), (1, 31)),
    "montaison": ((2, 1), (3, 10)),
    "epiaison": ((3, 11), (4, 15)),
    "remplissage": ((4, 16), (5, 31)),
}
DATES_PREVISION = {"fin_fevrier": (2, 28), "fin_mars": (3, 31), "fin_avril": (4, 30), "fin_mai": (5, 31)}


def _date(campagne, mois_jour):
    m, j = mois_jour
    return pd.Timestamp(campagne - 1 if m >= 9 else campagne, m, j)


def variables_ndvi(dates, valeurs, campagne, fin):
    """Résume une courbe NDVI (dates au milieu des composites) jusqu'à la date « fin »."""
    jours = pd.date_range(_date(campagne, (10, 8)), fin)
    ok = ~np.isnan(valeurs)
    x = np.array([(pd.Timestamp(d) - jours[0]).days for d in np.asarray(dates)[ok]], float)
    if len(x) < 4:
        return None
    c = np.interp(np.arange(len(jours)), x, np.asarray(valeurs, float)[ok])
    c = pd.Series(c, index=jours)
    pic = float(c.max())
    base = float(c[:_date(campagne, (12, 15))].min())
    v = {"ndvi_pic": pic, "ndvi_jour_pic": float((c.idxmax() - jours[0]).days),
         "ndvi_amplitude": pic - base, "ndvi_moyen": float(c.mean()),
         "ndvi_jours_verts": float((c > 0.40).sum())}
    for nom, (d, f) in FENETRES.items():
        s = c[_date(campagne, d):min(_date(campagne, f), fin)]
        v[f"ndvi_{nom}"] = float(s.mean()) if len(s) >= 8 else np.nan
    return v


def variables_meteo(m, campagne, fin):
    """m : tableau journalier avec date, tmoy, tmax, tmin, pluie, et0."""
    m = m[(m.date >= _date(campagne, (10, 1))) & (m.date <= fin)].reset_index(drop=True)
    jas = (m.date - _date(campagne, SEMIS)).dt.days.to_numpy()
    etr, etm = bilan_hydrique(m.pluie.to_numpy(), m.et0.to_numpy(), jas)
    v = {"pluie_totale": float(m.pluie.sum()),
         "degres_jours": float(np.clip(m.tmoy[jas >= 0], 0, 30).sum())}
    sec = longue = 0
    for p, j in zip(m.pluie, jas):
        sec = sec + 1 if p < 2 else 0
        if j >= 0:
            longue = max(longue, sec)
    v["secheresse_max_jours"] = float(longue)
    for nom, (d, f) in FENETRES.items():
        k = ((m.date >= _date(campagne, d)) & (m.date <= min(_date(campagne, f), fin))).to_numpy()
        assez = k.sum() >= 8
        v[f"pluie_{nom}"] = float(m.pluie[k].sum()) if assez else np.nan
        v[f"tmax_{nom}"] = float(m.tmax[k].mean()) if assez else np.nan
        v[f"eau_{nom}"] = float(etr[k].sum() / etm[k].sum()) if assez else np.nan
    k = jas >= 0
    v["eau_cycle"] = float(etr[k].sum() / etm[k].sum())
    k = (m.date >= _date(campagne, (3, 11))).to_numpy()
    v["jours_chauds"] = float((m.tmax[k] > 30).sum())
    return v


# ---------------------------------------------------------------- scores
def scores(obs, pred, poids=None):
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    w = np.ones_like(obs) if poids is None else np.asarray(poids, float)
    moy = np.average(obs, weights=w)
    r2 = 1 - np.sum(w * (obs - pred) ** 2) / np.sum(w * (obs - moy) ** 2)
    return {"R2": r2, "RMSE": np.sqrt(np.average((obs - pred) ** 2, weights=w)),
            "MAE": np.average(np.abs(obs - pred), weights=w),
            "biais": np.average(pred - obs, weights=w), "n": len(obs)}
