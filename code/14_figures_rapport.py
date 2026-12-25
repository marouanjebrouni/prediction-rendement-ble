"""Étape 14 - Figures propres au rapport : contexte, zone d'étude, organigramme, analyse des données."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter, ScalarFormatter

import config as cfg
from outils import lire_provinces, lire_sentinel2

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "savefig.dpi": 220, "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})
VERT, PAILLE, BLEU, ROUGE, GRIS = "#2f6b3c", "#c08a12", "#2c6e9e", "#a83a2a", "#8a9793"


def finir(fig, nom):
    for ax in fig.axes:
        for axe in (ax.xaxis, ax.yaxis):
            if isinstance(axe.get_major_formatter(), ScalarFormatter):
                axe.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    fig.savefig(cfg.FIGURES / nom)
    plt.close(fig)


# --- R1 : surfaces et rendements nationaux des trois céréales d'automne ---
b = pd.read_csv(cfg.BRUT / "rendements" / "rendements_provinces_hcp.csv", dtype={"adm_id": str})
g = b.groupby(["campaign_end_year", "crop"])[["area_ha", "production_t"]].sum()
s, r = (g.area_ha / 1e6).unstack(), (g.production_t / g.area_ha * 10).unstack()
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
for c, nom, co, mk in (("soft_wheat", "Blé tendre", PAILLE, "o"), ("barley", "Orge", ROUGE, "s"), ("durum_wheat", "Blé dur", VERT, "^")):
    for ax, t in zip(axs, (s, r)):
        ax.plot(t.index, t[c], color=co, marker=mk, lw=1.8, ms=5, label=nom)
axs[0].set(title="a. Superficie (millions d'hectares)", ylim=(0, 2.6))
axs[1].set(title="b. Rendement (q/ha)", ylim=(0, 30))
for ax in axs:
    ax.set_xticks(range(2016, 2025), range(2016, 2025), rotation=45)
    ax.yaxis.grid(True, color="#e2e7e4")
    ax.set_axisbelow(True)
axs[0].legend(ncols=3, loc="upper center", fontsize=8, columnspacing=1, handletextpad=0.4)
finir(fig, "r1_production_nationale.png")

# --- R2 : le cycle du blé lu par le satellite ---
n = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
d = n[(n.province == "Khémisset") & (n.campagne == 2021)]
fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
stades = [("Semis et levée", "2020-10-08", "2020-12-01"), ("Tallage", "2020-12-01", "2021-02-01"), ("Montaison", "2021-02-01", "2021-03-11"),
          ("Épiaison,\nfloraison", "2021-03-11", "2021-04-16"), ("Remplissage\ndu grain", "2021-04-16", "2021-06-01"), ("Maturité", "2021-06-01", "2021-06-20")]
for k, (nom, a, z) in enumerate(stades):
    a, z = pd.Timestamp(a), pd.Timestamp(z)
    ax.axvspan(a, z, color="#eef2ec" if k % 2 == 0 else "#dfe8dd", lw=0)
    ax.text(a + (z - a) / 2, 0.93, nom, ha="center", va="center", fontsize=8)
ax.plot(d.date, d.ndvi, color=VERT, lw=2.4, marker="o", ms=4)
ax.set(ylim=(0.1, 1.0), xlim=(pd.Timestamp("2020-10-08"), pd.Timestamp("2021-06-20")), ylabel="NDVI des terres à céréales")
mois = pd.date_range("2020-11-01", "2021-06-01", freq="MS")
ax.set_xticks(mois, ["nov.", "déc.", "janv.", "févr.", "mars", "avr.", "mai", "juin"])
finir(fig, "r2_cycle_ble_ndvi.png")

# --- R3 : signature spectrale du blé et du sol nu, mesurée sur une image du projet ---
cat = pd.read_csv(cfg.BRUT / "sentinel2" / "catalogue_sentinel2.csv")
l = cat[cat.fichier == "S2_chaouia_settat_2026-03-16.tif"].iloc[0]
refl, nd, propre = lire_sentinel2(cfg.BRUT / "sentinel2" / l.fichier, l.baseline)
onde = [490, 560, 665, 842]
fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
for masque, nom, co, mk in ((nd > 0.85, "Blé dense (NDVI > 0,85)", VERT, "o"), (nd < 0.25, "Sol nu et bâti (NDVI < 0,25)", PAILLE, "s")):
    v = refl[:, masque]
    m, q1, q3 = np.median(v, 1), np.percentile(v, 25, 1), np.percentile(v, 75, 1)
    ax.fill_between(onde, q1 * 100, q3 * 100, color=co, alpha=0.18, lw=0)
    ax.plot(onde, m * 100, color=co, marker=mk, lw=2, label=nom)
    print(nom, int(masque.sum()), "pixels ; réflectance médiane (%) :", dict(zip(("bleu", "vert", "rouge", "PIR"), (m * 100).round(1))))
ax.set_xticks(onde, ["bleu\n490", "vert\n560", "rouge\n665", "proche infrarouge\n842"])
ax.set(xlabel="Bande et longueur d'onde (nm)", ylabel="Réflectance (%)", ylim=(0, 55), xlim=(460, 890))
ax.legend(loc="upper left")
finir(fig, "r3_signature_spectrale.png")

# --- R4 : localisation de la zone d'étude ---
suivies = set(pd.read_csv(cfg.TRAITE / "table_apprentissage.csv", dtype={"adm_id": str}).adm_id)
with rasterio.open(cfg.BRUT / "masque" / "worldcereal_cereales_maroc_500m.tif") as m:
    part, e = m.read(1).astype(float), [m.bounds.left, m.bounds.right, m.bounds.bottom, m.bounds.top]
    part[lire_provinces(m.transform, part.shape)[1] == 0] = np.nan          # on efface ce qui est hors des provinces
fig, ax = plt.subplots(figsize=(6.8, 5.0), layout="constrained")
im = ax.imshow(np.where(part < 5, np.nan, part), extent=e, cmap="YlOrBr", vmin=0, vmax=100, zorder=2)
for f in json.load(open(cfg.BRUT / "rendements" / "provinces.geojson", encoding="utf-8"))["features"]:
    q = f["geometry"]
    for p in ([q["coordinates"]] if q["type"] == "Polygon" else q["coordinates"]):
        a = np.array(p[0])
        dedans = f["properties"]["adm_id"] in suivies
        ax.fill(a[:, 0], a[:, 1], color="#f3f6f1" if dedans else "#d9dddb", lw=0, zorder=1)
        ax.plot(a[:, 0], a[:, 1], color="#4d5a55", lw=0.45, zorder=3)
noms = {"saiss_el_hajeb": ("Saïss", (6, -13)), "chaouia_settat": ("Chaouia", (-52, 4)), "gharb_sidi_kacem": ("Gharb", (-40, 5)), "doukkala_sidi_bennour": ("Doukkala", (-58, 2)),
        "tadla_fquih_ben_salah": ("Tadla", (8, -10)), "zaer_khemisset": ("Zaër", (7, 4)), "prerif_taounate": ("Prérif", (8, 6)), "rehamna": ("Rehamna", (8, -4))}
for z, (la, lo) in cfg.ZONES_S2.items():
    ax.plot(lo, la, marker="s", ms=7, mfc=BLEU, mec="white", mew=1.1, zorder=5)
    ax.annotate(noms[z][0], (lo, la), xytext=noms[z][1], textcoords="offset points", fontsize=8.5, fontweight="bold", color="#163f5c", zorder=6,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.75))
ax.set(xlim=(-10, -1), ylim=(30, 36), aspect=1 / np.cos(np.radians(33)))
ax.set_xticks([-9, -7, -5, -3], ["9°O", "7°O", "5°O", "3°O"])
ax.set_yticks([31, 33, 35], ["31°N", "33°N", "35°N"])
ax.plot([-3.6, -3.6 + 200 / 93.4], [30.35, 30.35], color="black", lw=2.5)
ax.text(-3.6 + 100 / 93.4, 30.47, "200 km", ha="center", fontsize=8.5)
ax.annotate("N", (-1.5, 35.85), (-1.5, 35.15), ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5), fontsize=10, fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.7, label="Part de céréales dans le pixel (%)")
finir(fig, "r4_zone_etude.png")

# --- R5 : organigramme méthodologique ---
A, P, N = ("#9cc3e6", "#2e74b5"), ("#ffd18a", "#d98f1f"), ("#a8d08d", "#548235")
fig, ax = plt.subplots(figsize=(7.0, 7.6))
L, H = 2.55, 0.62
boites = {}


def boite(cle, x, y, texte, c, l=L, h=H):
    ax.add_patch(Rectangle((x - l / 2, y - h / 2), l, h, fc=c[0], ec=c[1], lw=1.2, zorder=3))
    ax.text(x, y, texte, ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=4, linespacing=1.15)
    boites[cle] = (x, y, l, h)


def fleche(points):
    for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
        ax.plot([x0, x1], [y0, y1], color="black", lw=1.2, zorder=2, solid_capstyle="projecting")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=11, color="black", lw=1.2, shrinkA=0, shrinkB=0, zorder=2))


bas = lambda k: (boites[k][0], boites[k][1] - boites[k][3] / 2)
haut = lambda k: (boites[k][0], boites[k][1] + boites[k][3] / 2)
x1, x2, x3 = 1.4, 4.55, 7.7
boite("modis", x1, 10, "Images MODIS\n2015 à 2026", A); boite("meteo", x2, 10, "Météo quotidienne\nNASA POWER", A); boite("rdt", x3, 10, "Rendements officiels\n(HCP)", A)
boite("nuages", x1, 8.8, "Retrait des nuages\net de la neige", P); boite("eau", x2, 8.8, "Bilan hydrique\nFAO-56", P); boite("tri", x3, 8.8, "Tri des surfaces\n(1 000 ha et plus)", P)
boite("masque", x1, 7.6, "Masque des céréales\n(WorldCereal)", P); boite("varm", x2, 7.6, "Variables d'eau\net de chaleur", P)
boite("courbe", x1, 6.4, "Courbe de NDVI\npar province", P)
boite("table", x2, 5.2, "Tableau d'apprentissage\n834 lignes, 56 provinces", P, 2.9)
boite("modeles", x2, 4.0, "Entraînement\nde dix méthodes", N); boite("examens", x2, 2.8, "Trois examens\nsur données cachées", N)
boite("choix", x2, 1.6, "Choix du\nmeilleur modèle", N)
boite("s2", x1, 4.0, "Images Sentinel-2\nà 10 m", A); boite("inter", x1, 2.8, "Intercalibration\nSentinel-2 et MODIS", P)
boite("portail", x2, 0.35, "Portail Sanabil\nprévision à la parcelle", N, 2.9)
for a, z in (("modis", "nuages"), ("nuages", "masque"), ("masque", "courbe"), ("meteo", "eau"), ("eau", "varm"), ("rdt", "tri"), ("varm", "table"),
             ("table", "modeles"), ("modeles", "examens"), ("examens", "choix"), ("choix", "portail"), ("s2", "inter")):
    fleche([bas(a), haut(z)])
fleche([bas("courbe"), (x1, 5.2), (x2 - 1.45, 5.2)])
fleche([bas("tri"), (x3, 5.2), (x2 + 1.45, 5.2)])
fleche([bas("inter"), (x1, 0.35), (x2 - 1.45, 0.35)])
for k, (t, c) in enumerate((("Acquisition des données", A), ("Prétraitement des données", P), ("Analyse et diffusion", N))):
    ax.add_patch(Rectangle((6.75, 2.35 - 0.6 * k), 0.6, 0.36, fc=c[0], ec=c[1], lw=1.2))
    ax.text(7.5, 2.53 - 0.6 * k, t, va="center", fontsize=8)
ax.set(xlim=(0, 9.7), ylim=(-0.1, 10.45))
ax.axis("off")
fig.savefig(cfg.FIGURES / "r5_organigramme.png")
plt.close(fig)

# --- R6 : distribution des rendements officiels, et lien simple avec chaque variable ---
t = pd.read_csv(cfg.TRAITE / "table_apprentissage.csv", dtype={"adm_id": str})
t = t[t.date_prevision == "fin_mai"]
fig, ax = plt.subplots(figsize=(6.8, 2.9), layout="constrained")
an = sorted(t.campagne.unique())
bp = ax.boxplot([t[t.campagne == a].rendement * 10 for a in an], widths=0.55, patch_artist=True, medianprops=dict(color=ROUGE, lw=2),
                flierprops=dict(marker=".", ms=4, mec=GRIS), boxprops=dict(fc="#dfe8dd", ec="#4d5a55"), whiskerprops=dict(color="#4d5a55"), capprops=dict(color="#4d5a55"))
ax.set_xticks(range(1, len(an) + 1), an)
ax.set(ylabel="Rendement officiel, q/ha", ylim=(0, 53))
finir(fig, "r6_distribution_rendements.png")
print(t.groupby("campagne").rendement.describe()[["count", "min", "25%", "50%", "75%", "max"]].mul([1, 10, 10, 10, 10, 10]).round(1).to_string())
num = [c for c in t.columns if c.startswith(("ndvi_", "pluie_", "eau_", "secheresse_", "tmax_", "degres_", "jours_"))]
c = t[num].corrwith(t.rendement).sort_values(key=abs, ascending=False)
c.to_csv(cfg.TABLES / "correlations_variables.csv", header=["r"], index_label="variable", float_format="%.3f")
print(c.round(2).to_string())
