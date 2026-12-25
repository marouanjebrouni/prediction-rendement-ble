"""Étape 6b - Un deuxième pays pour tester la méthode : l'Espagne (CY-Bench).

L'Espagne a un climat proche du Maroc et des rendements par province depuis 1998.
On calcule exactement les mêmes variables que pour le Maroc, avec les fichiers
CY-Bench (NDVI MODIS, météo AgERA5). Dépôt : github.com/WUR-AI/sample_data
"""
import numpy as np
import pandas as pd

import config as cfg
from outils import DATES_PREVISION, _date, requete, variables_meteo, variables_ndvi

D = cfg.BRUT / "espagne"
D.mkdir(exist_ok=True)
for v in ("yield", "ndvi", "meteo", "location"):
    f = D / f"{v}_wheat_ES.csv"
    if not f.exists():
        print("Téléchargement :", f.name)
        f.write_bytes(requete(f"https://raw.githubusercontent.com/WUR-AI/sample_data/main/wheat/ES/{f.name}", delai=600).content)

y = pd.read_csv(D / "yield_wheat_ES.csv").rename(columns={"harvest_year": "campagne", "yield": "rendement", "harvest_area": "surface_ha"})
y = y[(y.surface_ha >= 1000) & (y.rendement < 8) & (y.campagne >= 2002)]
n = pd.read_csv(D / "ndvi_wheat_ES.csv")
n["date"] = pd.to_datetime(n.date.astype(str))
n["ndvi"] = (n.ndvi - 50) / 200                       # échelle MOD09CMG vers NDVI réel
m = pd.read_csv(D / "meteo_wheat_ES.csv")
m["date"] = pd.to_datetime(m.date.astype(str))
m = m.rename(columns={"tavg": "tmoy", "prec": "pluie"})
lignes = []
for code, gy in y.groupby("adm_id"):
    gn, gm = n[n.adm_id == code].sort_values("date"), m[m.adm_id == code].sort_values("date")
    for camp in gy.campagne.unique():
        fin = _date(camp, DATES_PREVISION["fin_mai"])
        g2 = gn[(gn.date >= _date(camp, (10, 1))) & (gn.date <= fin)]
        a = variables_ndvi(g2.date.to_numpy(), g2.ndvi.to_numpy(), camp, fin) if len(g2) else None
        if a:
            lignes.append({"adm_id": code, "campagne": camp, **a, **variables_meteo(gm, camp, fin)})
t = y[["adm_id", "campagne", "surface_ha", "rendement"]].merge(pd.DataFrame(lignes), on=["adm_id", "campagne"])
t.to_csv(cfg.TRAITE / "table_espagne.csv", index=False, float_format="%.5f")
print(f"Espagne : {len(t)} lignes, {t.adm_id.nunique()} provinces, {t.campagne.min()}-{t.campagne.max()}")
