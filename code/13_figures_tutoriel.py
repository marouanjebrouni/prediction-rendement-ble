"""Étape 13 - Figures du tutoriel : les idées du projet montrées avec ses vraies données."""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import FuncFormatter, ScalarFormatter

import config as cfg
from outils import PLUIE_MAX, _date, bilan_hydrique, et0_penman_monteith, lire_sentinel2

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "savefig.dpi": 220, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
VERT, BLEU, ROUGE, GRIS = "#2f6b3c", "#2c6e9e", "#a83a2a", "#8a9793"
NDVI = LinearSegmentedColormap.from_list("ndvi", ["#c4aa80", "#decd8e", "#b2c468", "#629c48", "#266f38", "#0c422a"])
virgule = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")


def finir(fig, nom):
    for ax in fig.axes:
        for axe in (ax.xaxis, ax.yaxis):
            if isinstance(axe.get_major_formatter(), ScalarFormatter):
                axe.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    fig.savefig(cfg.FIGURES / nom)
    plt.close(fig)


# --- T1 : ce que mesure le satellite, et le calcul du NDVI sur deux pixels ---
cat = pd.read_csv(cfg.BRUT / "sentinel2" / "catalogue_sentinel2.csv")
l = cat[cat.fichier == "S2_chaouia_settat_2026-03-16.tif"].iloc[0]
refl, n, _ = lire_sentinel2(cfg.BRUT / "sentinel2" / l.fichier, l.baseline)
h0, l0, c = 215, 330, 130                                           # un carré de 1,3 km
f = np.s_[h0:h0 + c, l0:l0 + c]
rouge, pir, nd = refl[2][f], refl[3][f], n[f]
haut, bas = np.unravel_index(np.nanargmax(nd), nd.shape), np.unravel_index(np.nanargmin(nd), nd.shape)
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.35), layout="constrained")
axs[0].imshow(np.clip(np.moveaxis(refl[[2, 1, 0]][(slice(None), *f)], 0, 2) / 0.28, 0, 1) ** 0.8)
axs[1].imshow(rouge, cmap="Greys_r", vmin=0, vmax=0.3)
axs[2].imshow(pir, cmap="Greys_r", vmin=0, vmax=0.55)
axs[3].imshow(nd, cmap=NDVI, vmin=0.1, vmax=0.9)
for ax, t in zip(axs, ("couleurs", "bande rouge", "proche infrarouge", "NDVI")):
    ax.set(title=t, xticks=[], yticks=[])
    for (i, j), m, co in ((haut, "o", "white"), (bas, "s", "#ffd75e")):
        ax.plot(j, i, m, ms=8, mfc="none", mec="black", mew=3.2)
        ax.plot(j, i, m, ms=8, mfc="none", mec=co, mew=1.5)
    ax.set(xlim=(-0.5, c - 0.5), ylim=(c - 0.5, -0.5))
finir(fig, "t1_bandes_ndvi.png")
for nom, (i, j) in (("rond (blé)", haut), ("carré (sol nu)", bas)):
    r, p = rouge[i, j], pir[i, j]
    print(f"{nom} : rouge = {r:.3f}, infrarouge = {p:.3f}, NDVI = ({p:.3f} - {r:.3f}) / ({p:.3f} + {r:.3f}) = {(p - r) / (p + r):.2f}")

# --- T2 : le blé a-t-il eu assez d'eau ? Safi, 2022 (sèche) et 2026 (pluvieuse) ---
import json
w = pd.Series(json.load(open(cfg.TRAITE / "poids_meteo.json"))["07.431"])
m = pd.read_csv(cfg.BRUT / "meteo" / "power_maroc_journalier.csv.gz")
m = m[m.noeud.isin(w.index)].copy()
m["date"] = pd.to_datetime(m.date.astype(str))
m["et0"] = et0_penman_monteith(m.T2M, m.T2M_MAX, m.T2M_MIN, m.RH2M, m.WS2M, m.ALLSKY_SFC_SW_DWN,
                               m.noeud.str.split("_").str[0].astype(float), m.date.dt.dayofyear)
m["pluie"] = m.PRECTOTCORR.clip(upper=PLUIE_MAX)
j = pd.DataFrame({k: (m.pivot(index="date", columns="noeud", values=k)[w.index] * w).sum(axis=1) for k in ("pluie", "et0")})
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True, layout="constrained")
for ax, camp in zip(axs, (2022, 2026)):
    s = j[_date(camp, (10, 1)):_date(camp, (5, 31))]
    jas = (s.index - _date(camp, (11, 20))).days.to_numpy()
    etr, etm = bilan_hydrique(s.pluie.to_numpy(), s.et0.to_numpy(), jas)
    a, b = (pd.Series(v, s.index).rolling(10, center=True, min_periods=3).mean() for v in (etr, etm))
    ax.fill_between(s.index, a, b, color=ROUGE, alpha=0.25, lw=0)
    ax.plot(s.index, b, color=ROUGE, lw=1.8)
    ax.plot(s.index, a, color=BLEU, lw=1.8)
    k = jas >= 0
    ax.set_title(f"{camp} : pluie {s.pluie.sum():.0f} mm, besoin couvert à {etr[k].sum() / etm[k].sum() * 100:.0f} %")
    ax.set(xticks=[_date(camp, d) for d in ((10, 1), (12, 1), (2, 1), (4, 1), (5, 31))], ylim=(0, 6.2))
    ax.set_xticklabels(["oct.", "déc.", "févr.", "avr.", "juin"])
    print(f"Safi {camp} : pluie {s.pluie.sum():.0f} mm, besoin couvert {etr[k].sum() / etm[k].sum():.0%}")
axs[0].set_ylabel("eau, mm par jour")
axs[0].text(0.03, 0.90, "ce dont le blé a besoin", color=ROUGE, transform=axs[0].transAxes)
axs[0].text(0.03, 0.80, "ce qu'il trouve dans le sol", color=BLEU, transform=axs[0].transAxes)
finir(fig, "t2_bilan_eau.png")

# --- T3 : les trois examens, sur les vraies lignes du tableau ---
e7 = importlib.import_module("07_modeles")
d = e7.T[(e7.T.date_prevision == "fin_mai") & (e7.T.ble_dur == 0)].reset_index(drop=True)
prov = d.groupby("adm_id").size().sort_values(ascending=False).index[:24]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True, layout="constrained")
for ax, (ex, t) in zip(axs, (("prevision", "a. Une année cachée"), ("estimation", "b. Des cases au hasard"), ("province", "c. Des provinces cachées"))):
    p = e7.groupes(d, ex)
    cible = 2021 if ex == "prevision" else 3
    g = np.full((len(prov), 9), np.nan)
    for r, q in zip(d.itertuples(), p):
        if r.adm_id in prov:
            g[list(prov).index(r.adm_id), r.campagne - 2016] = float(q == cible)
    ax.pcolormesh(np.arange(10), np.arange(len(prov) + 1), g, cmap=ListedColormap(["#cfdcd3", ROUGE]), vmin=0, vmax=1, edgecolor="white", lw=1)
    ax.set(title=t, xticks=np.arange(9) + 0.5, yticks=[])
    ax.set_xticklabels([f"{a % 100:02d}" for a in range(2016, 2025)])
    ax.set_xlabel("campagne (16 = 2016)")
axs[0].set_ylabel("24 provinces, une par ligne")
finir(fig, "t3_examens.png")

# --- T4 : l'idée du processus gaussien avec une seule variable ---
d = d[d.surface_ha >= 5000]
x, y = d.ndvi_pic.to_numpy(), d.rendement.to_numpy() * 10
noyau = lambda a, b: A ** 2 * np.exp(-0.5 * ((a[:, None] - b[None]) / L) ** 2)
essais = []
for A in (6, 9, 12, 16):                                          # amplitude (q/ha)
    for L in (0.1, 0.15, 0.2, 0.3):                               # portée (NDVI)
        for B in (5, 6, 7, 8):                                    # bruit (q/ha)
            C = np.linalg.cholesky(noyau(x, x) + B ** 2 * np.eye(len(x)))
            z = np.linalg.solve(C, y - y.mean())
            essais.append((0.5 * z @ z + np.log(np.diag(C)).sum(), A, L, B))
_, A, L, B = min(essais)                                          # les réglages les plus vraisemblables
C = np.linalg.cholesky(noyau(x, x) + B ** 2 * np.eye(len(x)))
g = np.linspace(0.12, 0.98, 200)
K = noyau(g, x)
moy = y.mean() + K @ np.linalg.solve(C.T, np.linalg.solve(C, y - y.mean()))
v = np.linalg.solve(C, K.T)
s = np.sqrt(A ** 2 - (v ** 2).sum(0) + B ** 2) * 1.2816
fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
ax.fill_between(g, np.maximum(moy - s, 0), moy + s, color=VERT, alpha=0.16, lw=0)
ax.scatter(x, y, s=9, color=GRIS, lw=0)
ax.plot(g, moy, color=VERT, lw=2.2)
ax.set(xlabel="NDVI le plus haut de la saison", ylabel="Rendement officiel, q/ha", xlim=(0.12, 0.98), ylim=(0, 48))
ax.text(0.14, 41, f"{len(x)} situations réelles (blé tendre)", color="#5c6b68")
ax.text(0.14, 37, "ligne : réponse du modèle", color=VERT)
ax.text(0.14, 33, "zone claire : intervalle à 80 %", color=VERT)
finir(fig, "t4_idee_gp.png")
print("4 figures du tutoriel écrites ;", f"T4 : amplitude {A}, portée {L}, bruit {B} ; {np.mean(np.abs(y - np.interp(x, g, moy)) < np.interp(x, g, s)):.0%} des points dans la zone")
