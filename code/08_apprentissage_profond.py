"""Étape 8 - Le deep learning fait-il mieux ? Un CNN 1D et un LSTM sur les séries brutes.

Au lieu de variables calculées à la main, le réseau reçoit la saison comme un film de
15 images (pas de 16 jours) à cinq canaux : NDVI, pluie, température maximale, ET0 et
satisfaction en eau. Mêmes examens que l'étape 7. On moyenne 5 réseaux par pli.
"""
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as cfg
from outils import PLUIE_MAX, SEMIS, _date, bilan_hydrique, et0_penman_monteith, scores

torch.set_default_dtype(torch.float32)

# ---- séries : une matrice (15 pas x 5 canaux) par province et campagne ----
ndvi = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
poids = json.load(open(cfg.TRAITE / "poids_meteo.json"))
m = pd.read_csv(cfg.BRUT / "meteo" / "power_maroc_journalier.csv.gz")
m["date"] = pd.to_datetime(m.date.astype(str))
la = m.noeud.str.split("_").str[0].astype(float)
m["et0"] = et0_penman_monteith(m.T2M, m.T2M_MAX, m.T2M_MIN, m.RH2M, m.WS2M, m.ALLSKY_SFC_SW_DWN, la, m.date.dt.dayofyear)
m["PRECTOTCORR"] = m.PRECTOTCORR.clip(upper=PLUIE_MAX)
cube = {c: m.pivot(index="date", columns="noeud", values=c) for c in ["T2M_MAX", "PRECTOTCORR", "et0"]}
SERIES = {}
for (code, camp), g in ndvi[ndvi.campagne <= 2024].groupby(["adm_id", "campagne"]):
    w = pd.Series(poids[code])
    j = pd.date_range(_date(camp, (10, 1)), _date(camp, (5, 29)))
    d = {c: (cube[c].loc[j, w.index] * w).sum(axis=1).to_numpy() for c in cube}
    etr, etm = bilan_hydrique(d["PRECTOTCORR"], d["et0"], (j - _date(camp, SEMIS)).days.to_numpy())
    g = g.dropna(subset=["ndvi"])                            # Berkane a quelques dates trop nuageuses
    v = np.interp(np.arange(len(j)), (g.date - j[0]).dt.days, g.ndvi)
    b = np.minimum(np.arange(len(j)) // 16, 14)
    moy = lambda x: np.array([x[b == k].mean() for k in range(15)])
    SERIES[(code, camp)] = np.stack([moy(v), moy(d["PRECTOTCORR"]), moy(d["T2M_MAX"]), moy(d["et0"]), moy(etr) / moy(etm)])

T = pd.read_csv(cfg.TABLES / "predictions_prevision.csv", dtype={"adm_id": str})
X = np.stack([SERIES[(a, c)] for a, c in zip(T.adm_id, T.campagne)]).astype("float32")


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(5, 24, 3, padding=1), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Conv1d(24, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(3))
        self.tete = nn.Sequential(nn.Linear(24 * 3 + 2, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x, s):
        return self.tete(torch.cat([self.conv(x).flatten(1), s], 1))[:, 0]


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.LSTM(5, 32, batch_first=True)
        self.tete = nn.Sequential(nn.Dropout(0.3), nn.Linear(34, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x, s):
        h, _ = self.r(x.transpose(1, 2))
        return self.tete(torch.cat([h[:, -1], s], 1))[:, 0]


def apprendre(Classe, tr, te, hab_tr, hab_te, graine):
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    mu, sd = X[tr].mean((0, 2), keepdims=True), X[tr].std((0, 2), keepdims=True)
    s = lambda i, h: torch.tensor(np.stack([(h - 1.7) / 0.6, T.ble_dur.to_numpy()[i] - 0.5], 1).astype("float32"))
    A, B = torch.tensor((X[tr] - mu) / sd), torch.tensor((X[te] - mu) / sd)
    sa, sb = s(tr, hab_tr), s(te, hab_te)
    y = torch.tensor(T.rendement.to_numpy()[tr].astype("float32"))
    annees = T.campagne.to_numpy()[tr]                       # une année interne sert à savoir quand s'arrêter
    val = annees == rng.choice(np.unique(annees))
    val, app = torch.tensor(np.flatnonzero(val)), np.flatnonzero(~val)
    r = Classe()
    opt = torch.optim.AdamW(r.parameters(), lr=3e-3, weight_decay=1e-2)
    meilleur, garde, attente = 9e9, None, 0
    for _ in range(150):
        r.train()
        for lot in np.array_split(rng.permutation(app), max(1, len(app) // 32)):
            opt.zero_grad()
            nn.functional.huber_loss(r(A[lot], sa[lot]), y[lot]).backward()
            opt.step()
        r.eval()
        with torch.no_grad():
            e = float(((r(A[val], sa[val]) - y[val]) ** 2).mean())
        if e < meilleur - 1e-4:
            meilleur, garde, attente = e, {k: v.clone() for k, v in r.state_dict().items()}, 0
        else:
            attente += 1
            if attente > 20:
                break
    r.load_state_dict(garde)
    with torch.no_grad():
        return r(B, sb).numpy()


def habituel(tr, te):
    d = T.iloc[tr].groupby(["adm_id", "ble_dur"]).rendement.agg(["sum", "count"])
    g = T.rendement.iloc[tr].mean()
    a, b = T.iloc[tr].join(d, on=["adm_id", "ble_dur"]), T.iloc[te].join(d, on=["adm_id", "ble_dur"])
    return (((a["sum"] - a.rendement + g) / a["count"]).to_numpy(), ((b["sum"].fillna(0) + g) / (b["count"].fillna(0) + 1)).to_numpy())


for examen in ("prevision", "estimation"):
    P = pd.read_csv(cfg.TABLES / f"predictions_{examen}.csv", dtype={"adm_id": str})
    for nom, Classe in {"CNN 1D": CNN, "LSTM": LSTM}.items():
        p = np.zeros(len(P))
        for k in sorted(P.pli.unique()):
            tr, te = np.flatnonzero(P.pli != k), np.flatnonzero(P.pli == k)
            ha, hb = habituel(tr, te)
            p[te] = np.mean([apprendre(Classe, tr, te, ha, hb, g) for g in range(5)], axis=0)
        P[nom] = p
        s, w = scores(P.rendement, p), scores(P.rendement, p, P.surface_ha)
        print(f"{examen:11s} {nom:7s} R2 = {s['R2']:.3f}   R2 pondéré = {w['R2']:.3f}   RMSE = {s['RMSE']:.3f} t/ha", flush=True)
        t = pd.read_csv(cfg.TABLES / f"scores_{examen}.csv", index_col=0)
        t.loc[nom] = [s["R2"], w["R2"], s["RMSE"], s["MAE"], s["biais"]]
        t.to_csv(cfg.TABLES / f"scores_{examen}.csv", float_format="%.4f", index_label="modele")
    P.to_csv(cfg.TABLES / f"predictions_{examen}.csv", index=False, float_format="%.4f")
