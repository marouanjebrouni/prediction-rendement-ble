"""Étape 7 - Entraîner, comparer et juger les modèles sans tricher.

Deux questions différentes, donc deux examens :
  PRÉVISION  : on cache une année entière. Le modèle doit prédire une saison jamais vue.
  ESTIMATION : on cache 10 % des couples province-année. Les autres provinces de la même
               année sont connues (cas d'une carte faite après une enquête partielle).
Un troisième examen cache des provinces entières (le modèle connaît-il un lieu nouveau ?).
Les deux espèces d'une même province et d'une même année sont toujours cachées ensemble.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

import config as cfg
from modele_gp import GPHierarchique, colonnes
from outils import DATES_PREVISION, scores

# ---- données ----
T = pd.read_csv(cfg.TRAITE / "table_apprentissage.csv", dtype={"adm_id": str})
pos = pd.read_csv(cfg.TRAITE / "provinces_centres.csv", dtype={"adm_id": str}).set_index("adm_id")
T["lat"], T["lon"] = T.adm_id.map(pos.lat), T.adm_id.map(pos.lon)


def niveau_habituel(tr, te, k=1):
    """Rendement moyen de la province, calculé sans la ligne elle-même (sinon le modèle verrait la réponse)."""
    g = tr.groupby(["adm_id", "ble_dur"]).rendement.agg(["sum", "count"])
    m = tr.rendement.mean()
    a, b = tr.join(g, on=["adm_id", "ble_dur"]), te.join(g, on=["adm_id", "ble_dur"])
    return ((a["sum"] - a.rendement + k * m) / (a["count"] - 1 + k)).to_numpy(), \
        ((b["sum"].fillna(0) + k * m) / (b["count"].fillna(0) + k)).to_numpy()


def modeles_classiques(n):
    return {
        "Régression ridge": make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 20))),
        "Forêt aléatoire": RandomForestRegressor(400, min_samples_leaf=2, max_features=0.4, random_state=cfg.GRAINE, n_jobs=-1),
        "Extra-Trees": ExtraTreesRegressor(400, min_samples_leaf=2, max_features=0.4, random_state=cfg.GRAINE, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.7, colsample_bytree=0.5,
                                min_child_weight=4, reg_lambda=3, random_state=cfg.GRAINE),
        "SVR": make_pipeline(StandardScaler(), SVR(C=2, epsilon=0.1, gamma=0.3 / n)),
    }


def groupes(d, examen):
    """Numéro de pli de chaque ligne."""
    if examen == "prevision":
        return d.campagne.to_numpy()
    cle = d.adm_id if examen == "province" else d.adm_id + "_" + d.campagne.astype(str)
    u = np.sort(cle.unique())
    n = 14 if examen == "province" else 10
    pli = dict(zip(u, np.random.default_rng(cfg.GRAINE).permutation(len(u)) % n))
    return cle.map(pli).to_numpy()


def examiner(d, examen, tous=True):
    """Fait passer l'examen à tous les modèles. Renvoie les prévisions hors échantillon."""
    d = d.reset_index(drop=True)
    plis = groupes(d, examen)
    X = [c for g in colonnes(d).values() for c in g if d[c].notna().any()] + ["ble_dur"]
    P = d[["adm_id", "province", "campagne", "ble_dur", "surface_ha", "rendement"]].copy()
    P["pli"] = plis
    for k in sorted(set(plis)):
        tr, te = d[plis != k], d[plis == k]
        h, g = niveau_habituel(tr, te)
        P.loc[te.index, "Moyenne de la province"] = g
        A, B = tr[X].fillna(tr[X].median()).assign(habituel=h), te[X].fillna(tr[X].median()).assign(habituel=g)
        P.loc[te.index, "NDVI maximal seul"] = LinearRegression().fit(tr[["ndvi_pic"]], tr.rendement).predict(te[["ndvi_pic"]])
        if tous:
            for nom, m in modeles_classiques(A.shape[1]).items():
                P.loc[te.index, nom] = m.fit(A, tr.rendement).predict(B)
        gp = GPHierarchique().fit(tr)
        m, s = gp.predict(te, ecart_type=True)
        P.loc[te.index, "Processus gaussien"], P.loc[te.index, "ecart_type"] = m, s
    return P


NON_MODELES = {"adm_id", "province", "campagne", "ble_dur", "surface_ha", "rendement", "pli", "ecart_type"}


def tableau(P):
    r = {}
    for m in [c for c in P.columns if c not in NON_MODELES]:
        s, w = scores(P.rendement, P[m]), scores(P.rendement, P[m], P.surface_ha)
        r[m] = {"R2": s["R2"], "R2_surface": w["R2"], "RMSE_t_ha": s["RMSE"], "MAE_t_ha": s["MAE"], "biais_t_ha": s["biais"]}
    return pd.DataFrame(r).T


if __name__ == "__main__":
    finale = T[T.date_prevision == "fin_mai"].reset_index(drop=True)
    resume = {}
    for examen in ("prevision", "estimation", "province"):
        P = examiner(finale, examen)
        P.to_csv(cfg.TABLES / f"predictions_{examen}.csv", index=False, float_format="%.4f")
        t = tableau(P)
        t.to_csv(cfg.TABLES / f"scores_{examen}.csv", float_format="%.4f", index_label="modele")
        couv = float((np.abs(P.rendement - P["Processus gaussien"]) < 1.2816 * P.ecart_type).mean())
        resume[examen] = {"couverture_80": couv, "demi_intervalle_80": float(1.2816 * P.ecart_type.mean())}
        print(f"\n=== Examen {examen.upper()} ({len(P)} lignes) ===\n{t.round(3).to_string()}\nIntervalle 80 % : contient {couv:.1%} des vraies valeurs")

    print("\n=== À partir de quand peut-on prévoir ? (processus gaussien, année cachée) ===")
    lignes = []
    for date in DATES_PREVISION:
        d = T[T.date_prevision == date].reset_index(drop=True)
        for examen in ("prevision", "estimation"):
            P = examiner(d, examen, tous=False)
            s = tableau(P).loc["Processus gaussien"]
            lignes.append({"date": date, "examen": examen, **s, "demi_intervalle_80": 1.2816 * P.ecart_type.mean(),
                           "couverture_80": (np.abs(P.rendement - P["Processus gaussien"]) < 1.2816 * P.ecart_type).mean()})
            if examen == "prevision":
                P.to_csv(cfg.TABLES / f"predictions_prevision_{date}.csv", index=False, float_format="%.4f")
    dates = pd.DataFrame(lignes)
    dates.to_csv(cfg.TABLES / "scores_par_date.csv", index=False, float_format="%.4f")
    print(dates.round(3).to_string(index=False))

    # ---- modèles finaux, entraînés sur les neuf campagnes ----
    for date in DATES_PREVISION:
        gp = GPHierarchique().fit(T[T.date_prevision == date])
        joblib.dump(gp, cfg.MODELES / f"gp_{date}.joblib")
        if date == "fin_mai":
            resume["reglages"] = gp.reglages()
    json.dump(resume, open(cfg.TABLES / "resume_modeles.json", "w"), indent=1)
    print("\nImportance des composantes (t/ha) :", {k: round(v, 2) for k, v in resume["reglages"].items()})
