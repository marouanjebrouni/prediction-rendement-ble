"""Étape 10 - Mettre le modèle et les références dans le portail.

Le portail n'a pas de serveur : tout le calcul se fait dans le navigateur. On écrit donc
dans portail/js/donnees.js :
  - les quatre modèles (points d'appui, coefficients alpha, réglages) ;
  - les limites simplifiées et l'historique des provinces, et ce qui est hors de la zone couverte ;
  - la saison moyenne et l'éventail des courbes NDVI de chaque province ;
  - un champ d'exemple.
Les prévisions par province de 2016 à 2026 vont dans les tableaux de résultats, pas dans le portail.
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

import config as cfg
from modele_gp import NOMS
from outils import DATES_PREVISION

r = lambda v, n=4: None if v is None or not np.isfinite(v) else round(float(v), n)
T = pd.read_csv(cfg.TRAITE / "table_apprentissage.csv", dtype={"adm_id": str})
V = pd.read_csv(cfg.TRAITE / "variables_provinces.csv", dtype={"adm_id": str})
pos = pd.read_csv(cfg.TRAITE / "provinces_centres.csv", dtype={"adm_id": str}).set_index("adm_id")
ndvi = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
inter = json.load(open(cfg.TRAITE / "intercalibration.json"))
par_date = pd.read_csv(cfg.TABLES / "scores_par_date.csv")
suivies = sorted(T.adm_id.unique())

# ---- modèles ----
modeles = {}
for date in DATES_PREVISION:
    gp = joblib.load(cfg.MODELES / f"gp_{date}.joblib")
    e = gp.entrainement
    s = gp.reglages()
    di = par_date[par_date.date == date].set_index("examen").demi_intervalle_80
    modeles[date] = {
        "groupes": {g: [{"nom": c, "moy": r(gp.moy[c], 6), "ect": r(gp.ect[c], 6), "med": r(gp.mediane[c], 6)} for c in cs]
                    for g, cs in gp.cols.items()},
        "reglages": {k: r(v, 6) for k, v in s.items()}, "y_moy": r(gp.y_moy, 6),
        "alpha": [r(v, 6) for v in gp.alpha.numpy()],
        "X": [[[r(v, 3) for v in ligne] for ligne in x.numpy()] for x in gp.X],
        "province": [suivies.index(c) for c in e.adm_id], "dur": e.ble_dur.astype(int).tolist(),
        "campagne": e.campagne.astype(int).tolist(), "lat": [r(v) for v in e.lat], "lon": [r(v) for v in e.lon],
        "demi_intervalle": {"prevision": r(di["prevision"], 3), "estimation": r(di["estimation"], 3)}}

# ---- provinces : géométrie simplifiée (Douglas-Peucker, environ 500 m) ----
def simplifier(p, tol=0.006):
    p = np.asarray(p, float)
    garde = np.zeros(len(p), bool)
    garde[[0, -1]] = True
    pile = [(0, len(p) - 1)]
    while pile:
        a, b = pile.pop()
        if b <= a + 1:
            continue
        u, q = p[b] - p[a], p[a + 1:b] - p[a]
        n = np.hypot(*u)
        d = np.abs(u[0] * q[:, 1] - u[1] * q[:, 0]) / n if n > 1e-12 else np.hypot(q[:, 0], q[:, 1])
        k = int(d.argmax())
        if d[k] > tol:
            garde[a + 1 + k] = True
            pile += [(a, a + 1 + k), (a + 1 + k, b)]
    return p[garde].round(4).tolist()


formes = []
for f in json.load(open(cfg.BRUT / "rendements" / "provinces.geojson", encoding="utf-8"))["features"]:
    if f["properties"]["adm_id"] not in suivies:
        continue                                             # le portail ne dessine que les provinces céréalières suivies
    g = f["geometry"]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    polys = [[simplifier(p[0])] for p in polys]
    polys = [p for p in polys if len(p[0]) >= 4]
    formes.append({"type": "Feature", "properties": {"code": f["properties"]["adm_id"], "nom": f["properties"]["name"]},
                   "geometry": {"type": "MultiPolygon", "coordinates": polys}})

# ---- ce que le portail assombrit : tout, sauf les provinces couvertes ----
couvert = unary_union([shape(f["geometry"]).buffer(0.012) for f in formes]).buffer(-0.012).simplify(0.008)
dehors = mapping(box(-60, 5, 45, 62).difference(couvert))
arrondir = lambda c: [arrondir(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 4), round(c[1], 4)]
zone = {"type": "Feature", "properties": {}, "geometry": {"type": dehors["type"], "coordinates": arrondir(dehors["coordinates"])}}

# ---- historique, saison moyenne, courbes ----
une = T[T.date_prevision == "fin_mai"]
annees = cfg.CAMPAGNES_ENTRAINEMENT
historique, saison, courbes = {}, {}, {}
for code in suivies:
    historique[code] = {}
    for nom, k in (("tendre", 0), ("dur", 1)):
        s = une[(une.adm_id == code) & (une.ble_dur == k)].set_index("campagne").rendement
        if len(s):
            historique[code][nom] = {"annees": annees, "valeurs": [r(s.get(a, np.nan), 3) for a in annees], "moyenne": r(s.mean(), 3)}
    for nom, autre in (("tendre", "dur"), ("dur", "tendre")):
        historique[code].setdefault(nom, historique[code].get(autre))
    v = V[V.adm_id == code]
    saison[code] = {d: {c: r(x) for c, x in v[v.date_prevision == d].drop(columns=["adm_id", "campagne", "date_prevision"]).mean().items()
                        if np.isfinite(x)} for d in DATES_PREVISION}
    n = ndvi[ndvi.adm_id == code].copy()
    n["rang"] = n.date.map(lambda d: int(((d - pd.Timestamp(d.year if d.month < 9 else d.year, 1, 1)).days - 8) / 16 + 0.5) if d.month < 9
                           else int(((d - pd.Timestamp(d.year, 1, 1)).days - 8) / 16 + 0.5))
    ordre = [17, 18, 19, 20, 21, 22, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    q = n.groupby("rang").ndvi.quantile([0.1, 0.9]).unstack()
    q = q.reindex(ordre).interpolate(limit_direction="both")
    courbes[code] = {"bas": [r(x, 3) for x in q[0.1]], "haut": [r(x, 3) for x in q[0.9]]}

# ---- prévisions par province ----
P = pd.read_csv(cfg.TABLES / "predictions_prevision.csv", dtype={"adm_id": str})
gp = joblib.load(cfg.MODELES / "gp_fin_mai.joblib")
derniere = une.sort_values("campagne").groupby(["adm_id", "ble_dur"]).surface_ha.last()
futur = []
for (code, dur), surface in derniere.items():
    for camp in cfg.CAMPAGNES_PREVISION:
        x = V[(V.adm_id == code) & (V.campagne == camp) & (V.date_prevision == "fin_mai")]
        if len(x):
            futur.append({**x.iloc[0].to_dict(), "ble_dur": dur, "surface_ha": surface, "lat": pos.lat[code], "lon": pos.lon[code], "province": pos.province[code]})
F = pd.DataFrame(futur)
F["prevision"], F["ecart_type"] = gp.predict(F, ecart_type=True)
F[["adm_id", "province", "campagne", "ble_dur", "surface_ha", "prevision", "ecart_type"]].to_csv(
    cfg.TABLES / "previsions_2025_2026.csv", index=False, float_format="%.4f")
national, lignes = {}, []
for camp in cfg.CAMPAGNES:
    d = P[P.campagne == camp].rename(columns={"Processus gaussien": "prevision"}) if camp <= 2024 else F[F.campagne == camp].assign(rendement=np.nan)
    national[camp] = {}
    for nom, k in (("tendre", 0), ("dur", 1)):
        e = d[d.ble_dur == k]
        o = np.average(e.rendement, weights=e.surface_ha) if camp <= 2024 else np.nan
        national[camp][nom] = [r(np.average(e.prevision, weights=e.surface_ha), 3), r(o, 3)]
        lignes.append({"campagne": camp, "espece": nom, "prevu_t_ha": national[camp][nom][0], "officiel_t_ha": national[camp][nom][1]})
pd.DataFrame(lignes).to_csv(cfg.TABLES / "national.csv", index=False)
print(pd.DataFrame(lignes).pivot(index="campagne", columns="espece").round(2).to_string())

# ---- le fichier du portail ----
exemple = json.load(open(cfg.PORTAIL / "exemple.json", encoding="utf-8"))
D = {"suivies": suivies, "noms": {c: pos.province[c] for c in suivies}, "provinces": {"type": "FeatureCollection", "features": formes},
     "historique": historique, "saisonMoyenne": saison, "courbes": courbes, "modeles": modeles, "zone": zone,
     "intercalibration": {"a": inter["a"], "b": inter["b"]}, "exemple": exemple}
sortie = cfg.PORTAIL / "js" / "donnees.js"
sortie.write_text("/* Fichier écrit par code/10_exporter_portail.py : ne pas modifier à la main. */\nwindow.SANABIL = "
                  + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"Écrit : portail/js/donnees.js ({sortie.stat().st_size / 1e6:.1f} Mo)")

# ---- cas de contrôle pour le test Python = JavaScript ----
cas = []
for date in DATES_PREVISION:
    g = joblib.load(cfg.MODELES / f"gp_{date}.joblib")
    e = T[T.date_prevision == date].sample(12, random_state=1)
    e = e.assign(lat=e.adm_id.map(pos.lat), lon=e.adm_id.map(pos.lon)).reset_index(drop=True)
    for i, v in enumerate(g.predict(e)):
        cas.append({"date": date, "attendu": float(v), "ligne": {k: (x if isinstance(x, str) else None if pd.isna(x) else float(x)) for k, x in e.loc[i].items()}})
json.dump(cas, open(cfg.RACINE / "tests" / "cas_modele.json", "w"))
