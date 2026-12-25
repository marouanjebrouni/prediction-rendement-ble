"""Étape 7b - Deux questions de jury : qu'apporte chaque source ? la méthode marche-t-elle ailleurs ?

1. Ablation : on retire les images, puis la météo, et on repasse les examens.
2. Espagne : même modèle, mêmes variables, sur 42 provinces espagnoles de 2002 à 2020.
"""
import importlib

import pandas as pd

import config as cfg
from modele_gp import GPHierarchique, colonnes

etape7 = importlib.import_module("07_modeles")
T = etape7.T
fin = T[T.date_prevision == "fin_mai"].reset_index(drop=True)
g = colonnes(fin)
lignes = []
for nom, retirer in {"Images et météo": [], "Images seules": g["eau"] + g["chaleur"], "Météo seule": g["vegetation"]}.items():
    d = fin.copy()
    d[retirer] = 0.0                                    # colonne constante = information retirée
    for examen in ("prevision", "estimation"):
        s = etape7.tableau(etape7.examiner(d, examen, tous=False)).loc["Processus gaussien"]
        lignes.append({"sources": nom, "examen": examen, **s})
a = pd.DataFrame(lignes)
a.to_csv(cfg.TABLES / "ablation.csv", index=False, float_format="%.4f")
print(a.round(3).to_string(index=False))

E = pd.read_csv(cfg.TRAITE / "table_espagne.csv")
E["ble_dur"] = 0
lieu = pd.read_csv(cfg.BRUT / "espagne" / "location_wheat_ES.csv").set_index("adm_id")
E["lat"], E["lon"], E["province"] = E.adm_id.map(lieu.latitude), E.adm_id.map(lieu.longitude), E.adm_id
r = {}
for examen in ("prevision", "estimation"):
    P = etape7.examiner(E, examen, tous=False)
    P.to_csv(cfg.TABLES / f"predictions_espagne_{examen}.csv", index=False, float_format="%.4f")
    r[examen] = etape7.tableau(P)
    print(f"\nEspagne, examen {examen} ({len(P)} lignes)\n{r[examen].round(3).to_string()}")
pd.concat(r, names=["examen", "modele"]).to_csv(cfg.TABLES / "scores_espagne.csv", float_format="%.4f")
