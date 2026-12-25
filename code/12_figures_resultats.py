"""Étape 12 - Figures des résultats, à partir des tableaux de l'étape 7 à 10."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, ScalarFormatter

import config as cfg
from outils import scores

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "savefig.dpi": 220, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
VERT, PAILLE, BLEU, ROUGE, GRIS = "#2f6b3c", "#c08a12", "#2c6e9e", "#a83a2a", "#8a9793"
Q = 10
virgule = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")


def finir(fig, nom):
    for ax in fig.axes:                                  # virgule décimale sur les axes de nombres
        for axe in (ax.xaxis, ax.yaxis):
            if isinstance(axe.get_major_formatter(), ScalarFormatter):
                axe.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    fig.savefig(cfg.FIGURES / nom)
    plt.close(fig)


# --- 5 : courbes NDVI d'une province ---
n = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
COULEURS = {2021: VERT, 2022: ROUGE, 2026: BLEU}
ETIQUETTES = {"Settat": {2021: (118, 0.585), 2022: (197, 0.475), 2026: (188, 0.745)},
              "Taounate": {2021: (126, 0.80), 2022: (205, 0.455), 2026: (212, 0.63)}}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True, layout="constrained")
for ax, (code, nom) in zip(axs, [("06.461", "Settat"), ("03.531", "Taounate")]):
    for camp, g in n[n.adm_id == code].groupby("campagne"):
        x = (g.date - pd.Timestamp(camp - 1, 10, 1)).dt.days
        c, lw = (COULEURS[camp], 2.2) if camp in COULEURS else ("#ccd5d0", 1)
        ax.plot(x, g.ndvi, color=c, lw=lw, zorder=3 if lw > 2 else 1)
    for camp, (x0, y0) in ETIQUETTES[nom].items():
        ax.text(x0, y0, str(camp), color=COULEURS[camp], fontweight="bold")
    ax.set(title=nom, xticks=[0, 61, 123, 182, 243], xlim=(0, 262))
    ax.set_xticklabels(["oct.", "déc.", "févr.", "avr.", "juin"])
axs[0].set_ylabel("NDVI des terres à céréales")
axs[0].text(6, 0.79, "en gris : les autres campagnes, 2016 à 2025", color="#5c6b68", fontsize=8)
finir(fig, "05_courbes_ndvi.png")

# --- 6 : intercalibration ---
p, k = pd.read_csv(cfg.TRAITE / "paires_s2_modis.csv"), json.load(open(cfg.TRAITE / "intercalibration.json"))
fig, ax = plt.subplots(figsize=(4.0, 3.5), layout="constrained")
h = ax.hexbin(p.ndvi_s2, p.ndvi_modis, gridsize=48, cmap="YlGn", mincnt=1, bins="log", extent=(0, 1, 0, 1))
x = np.array([0.05, 0.98])
ax.plot(x, x, color=GRIS, lw=1, ls="--")
ax.plot(x, k["a"] * x + k["b"], color=ROUGE, lw=2)
ax.text(0.04, 0.93, f"MODIS = {virgule(k['a'])} × S2 + {virgule(k['b'])}\nR² = {virgule(k['r2'])}, {k['n']} pixels", transform=ax.transAxes, va="top", color=ROUGE)
ax.annotate("égalité", (0.3, 0.3), (0.42, 0.13), color="#5c6b68", arrowprops=dict(arrowstyle="-", color=GRIS, lw=0.8))
ax.set(xlabel="NDVI Sentinel-2 (moyenne sur 500 m)", ylabel="NDVI MODIS (500 m)", xlim=(0, 1), ylim=(0, 1))
fig.colorbar(h, label="nombre de pixels")
finir(fig, "06_intercalibration.png")

# --- 7 : comparaison des modèles ---
s = {e: pd.read_csv(cfg.TABLES / f"scores_{e}.csv", index_col=0) for e in ("prevision", "estimation")}
o = s["prevision"].R2.sort_values().index
fig, ax = plt.subplots(figsize=(7.0, 3.7), layout="constrained")
for i, m in enumerate(o):
    a, b = s["prevision"].R2[m], s["estimation"].R2[m]
    ax.plot([a, b], [i, i], color="#ccd5d0", lw=2, zorder=1)
    ax.scatter(a, i, color=ROUGE, s=46, zorder=3)
    ax.scatter(b, i, color=VERT, marker="s", s=42, zorder=3)
i = len(o) - 1
ax.text(s["prevision"].R2[o[-1]] + 0.01, i + 0.42, "année jamais vue", color=ROUGE, ha="right")
ax.text(s["estimation"].R2[o[-1]] - 0.05, i + 0.42, "année en partie connue", color=VERT, ha="left")
ax.set(yticks=range(len(o)), xlabel="R² sur des rendements cachés au modèle", xlim=(0.15, 0.9), ylim=(-0.6, len(o) + 0.1))
ax.set_yticklabels(o)
ax.xaxis.grid(True, color="#e6ebe8")
ax.set_axisbelow(True)
finir(fig, "07_comparaison_modeles.png")

# --- 8 : prévu contre officiel ---
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.7), sharex=True, sharey=True, layout="constrained")
for ax, (e, titre) in zip(axs, [("prevision", "a. Année jamais vue"), ("estimation", "b. Année en partie connue")]):
    d = pd.read_csv(cfg.TABLES / f"predictions_{e}.csv")
    r = s[e].loc["Processus gaussien"]
    ax.plot([0, 60], [0, 60], color=GRIS, lw=1, ls="--")
    ax.scatter(d.rendement * Q, d["Processus gaussien"] * Q, s=np.sqrt(d.surface_ha) / 9, color=VERT, alpha=0.4, lw=0)
    ax.text(0.04, 0.96, f"R² = {virgule(r.R2)}\nR² pondéré par la surface = {virgule(r.R2_surface)}\nerreur moyenne = {virgule(r.MAE_t_ha * Q, 1)} q/ha", transform=ax.transAxes, va="top")
    ax.set(title=titre, xlabel="Rendement officiel, q/ha", xlim=(0, 56), ylim=(0, 56), aspect="equal")
axs[0].set_ylabel("Rendement du modèle, q/ha")
finir(fig, "08_prevu_officiel.png")

# --- 9 : à partir de quand ? ---
d = pd.read_csv(cfg.TABLES / "scores_par_date.csv")
fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
for e, c, mk, t in (("estimation", VERT, "s", "année en partie connue"), ("prevision", ROUGE, "o", "année jamais vue")):
    g = d[d.examen == e]
    ax.plot(range(4), g.R2_surface, color=c, marker=mk, lw=2)
    for i, v in enumerate(g.R2_surface):
        ax.annotate(virgule(v), (i, v), xytext=(0, 7), textcoords="offset points", ha="center", color=c)
    ax.text(3.12, g.R2_surface.iloc[-1], t, color=c, va="center")
ax.set(xticks=range(4), ylim=(0.4, 0.95), xlim=(-0.3, 4.6), ylabel="R² pondéré par la surface")
ax.set_xticklabels(["fin février", "fin mars", "fin avril", "fin mai"])
ax.set_xlabel("Date de la prévision")
finir(fig, "09_date_prevision.png")

# --- 10 : apport de chaque source ---
a = pd.read_csv(cfg.TABLES / "ablation.csv").pivot(index="sources", columns="examen", values="R2").loc[["Météo seule", "Images seules", "Images et météo"]]
fig, ax = plt.subplots(figsize=(5.6, 2.3), layout="constrained")
y = np.arange(3)
ax.barh(y + 0.19, a.estimation, 0.34, color=VERT)
ax.barh(y - 0.19, a.prevision, 0.34, color=ROUGE, hatch="///", edgecolor="white", lw=0)
for i in range(3):
    ax.text(a.estimation.iloc[i] + 0.01, i + 0.19, virgule(a.estimation.iloc[i]) + ("  année en partie connue" if i == 2 else ""), va="center", color=VERT)
    ax.text(a.prevision.iloc[i] + 0.01, i - 0.19, virgule(a.prevision.iloc[i]) + ("  année jamais vue" if i == 2 else ""), va="center", color=ROUGE)
ax.set(yticks=y, xlim=(0, 1.15), xticks=[0, 0.2, 0.4, 0.6, 0.8], xlabel="R²")
ax.set_yticklabels(a.index)
finir(fig, "10_apport_sources.png")

# --- 11 : le pays entier, année par année, et le test 2025-2026 ---
nat = pd.read_csv(cfg.TABLES / "national.csv")
brut = pd.read_csv(cfg.BRUT / "rendements" / "rendements_provinces_hcp.csv")
brut = brut[brut.crop.isin(["soft_wheat", "durum_wheat", "barley"])].dropna(subset=["production_t"])
trois = brut.groupby("campaign_end_year").apply(lambda g: g.production_t.sum() / g.area_ha.sum(), include_groups=False)
surf = pd.read_csv(cfg.TABLES / "predictions_prevision.csv").groupby("ble_dur").surface_ha.sum()
w = {"tendre": surf[0] / surf.sum(), "dur": surf[1] / surf.sum()}
nat["w"] = nat.espece.map(w)
ble = nat.groupby("campagne").apply(lambda g: pd.Series({"prevu": (g.prevu_t_ha * g.w).sum(), "officiel": (g.officiel_t_ha * g.w).sum(min_count=2)}), include_groups=False)
rapport = float((trois.loc[2016:2024] / ble.officiel.loc[2016:2024]).mean())
MINISTERE = {2025: 16.4, 2026: 23.1}            # trois céréales réunies, chiffres repris par Le360 (octobre 2026)
ble["ministere_trois_cereales"] = pd.Series(MINISTERE)
ble["prevu_trois_cereales"] = ble.prevu * rapport * Q
ble.to_csv(cfg.TABLES / "national_ble.csv", float_format="%.3f")
fig, ax = plt.subplots(figsize=(7.4, 3.2), layout="constrained")
c = ble.index
ax.bar(c[:9], ble.officiel[:9] * Q, 0.62, color="#ccd5d0")
ax.plot(c[:9], ble.prevu[:9] * Q, color=ROUGE, marker="o", lw=0, ms=7)
ax.plot(c[9:], ble.prevu[9:] * Q, color=ROUGE, marker="o", lw=0, ms=8, mfc="white", mew=2)
for a_ in c[9:]:
    ax.annotate(virgule(ble.prevu[a_] * Q, 1), (a_, ble.prevu[a_] * Q), xytext=(0, 9), textcoords="offset points", ha="center", color=ROUGE)
ax.text(2021.45, 25.7, "officiel (HCP)", color="#5c6b68", ha="left")
ax.text(2019.5, 18.6, "modèle,\nannée cachée", color=ROUGE, ha="center")
ax.text(2025.5, 4, "prévisions,\naucun chiffre\npar province", color="#5c6b68", ha="center", fontsize=8.5)
ax.set(xticks=c, ylabel="Rendement national du blé, q/ha", ylim=(0, 32))
finir(fig, "11_national.png")
print(ble.round(2).to_string(), "\nrapport trois céréales / blé :", round(rapport, 3))

# --- 12 : où le modèle se trompe ---
d = pd.read_csv(cfg.TABLES / "predictions_prevision.csv")
d["e"] = (d["Processus gaussien"] - d.rendement) * Q
b = d.groupby("campagne").e.agg(["mean", "std", "count"])
fig, ax = plt.subplots(figsize=(5.6, 2.8), layout="constrained")
ax.axhline(0, color="#1d2b2a", lw=0.8)
ax.bar(b.index, b["mean"], 0.6, color=[ROUGE if v > 0 else BLEU for v in b["mean"]])
for x_, v in b["mean"].items():
    ax.annotate(f"{v:+.1f}".replace(".", ",").replace("-", "−"), (x_, v), xytext=(0, 4 if v > 0 else -12), textcoords="offset points", ha="center")
ax.set(xticks=b.index, ylabel="Erreur moyenne, q/ha\n(modèle − officiel)", ylim=(min(b["mean"]) - 1.8, max(b["mean"]) + 1.6))
finir(fig, "12_erreur_par_annee.png")
print("8 figures de résultats écrites")

# --- contrôle : une valeur officielle étonnante (El Hajeb 2024) pèse-t-elle sur le score ? ---
v = brut[(brut.campaign_end_year == 2024) & brut.name.isin(["El Hajeb", "Meknès", "Ifrane", "Khémisset"])]
print("\nRendements officiels 2024 (t/ha)\n", v.pivot(index="name", columns="crop", values="target").round(2).to_string())
lignes = []
for e in ("prevision", "estimation"):
    d = pd.read_csv(cfg.TABLES / f"predictions_{e}.csv")
    for nom, g in (("toutes les lignes", d), ("sans El Hajeb 2024", d[~((d.province == "El Hajeb") & (d.campagne == 2024))])):
        lignes.append({"examen": e, "lignes": nom, "n": len(g), "R2": scores(g.rendement, g["Processus gaussien"])["R2"],
                       "R2_surface": scores(g.rendement, g["Processus gaussien"], g.surface_ha)["R2"]})
pd.DataFrame(lignes).to_csv(cfg.TABLES / "controle_el_hajeb.csv", index=False, float_format="%.4f")
print(pd.DataFrame(lignes).round(3).to_string(index=False))

# --- robustesse : et si les neuf campagnes avaient été un peu différentes ? ---
alea = np.random.default_rng(cfg.GRAINE)
lignes = []
for e, cle in (("prevision", "campagne"), ("estimation", "pli")):
    d = pd.read_csv(cfg.TABLES / f"predictions_{e}.csv")
    groupes = [g for _, g in d.groupby(cle)]
    tirages = [pd.concat([groupes[i] for i in alea.integers(0, len(groupes), len(groupes))]) for _ in range(2000)]
    r = np.array([scores(t.rendement, t["Processus gaussien"], t.surface_ha)["R2"] for t in tirages])
    par_annee = d.groupby("campagne").apply(lambda g: pd.Series({m: scores(g.rendement, g[m])["RMSE"] for m in ("Processus gaussien", "XGBoost", "Forêt aléatoire", "Extra-Trees", "SVR")}), include_groups=False)
    gagne = {m: int((par_annee["Processus gaussien"] < par_annee[m]).sum()) for m in par_annee.columns[1:]}
    lignes.append({"examen": e, "R2_surface_bas": np.quantile(r, 0.05), "R2_surface_haut": np.quantile(r, 0.95),
                   **{f"campagnes_gagnees_contre_{m}": v for m, v in gagne.items()}})
pd.DataFrame(lignes).to_csv(cfg.TABLES / "robustesse.csv", index=False, float_format="%.4f")
print("\nIntervalle à 90 % du R² pondéré (groupes retirés au sort 2000 fois) et campagnes gagnées sur 9\n",
      pd.DataFrame(lignes).round(3).T.to_string(header=False))
