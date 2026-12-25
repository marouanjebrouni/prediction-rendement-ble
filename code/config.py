"""Réglages communs à tout le projet (chemins, dates, zones).

Tous les scripts importent ce fichier : pour changer une année, une zone ou un
dossier, on le fait ici et nulle part ailleurs.
"""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
BRUT = RACINE / "donnees" / "brutes"
TRAITE = RACINE / "donnees" / "traitees"
MODELES = RACINE / "modeles"
FIGURES = RACINE / "resultats" / "figures"
TABLES = RACINE / "resultats" / "tables"
PORTAIL = RACINE / "portail"

for dossier in (BRUT / "rendements", BRUT / "masque", BRUT / "meteo", BRUT / "modis",
                BRUT / "sentinel2", TRAITE, MODELES, FIGURES, TABLES, PORTAIL):
    dossier.mkdir(parents=True, exist_ok=True)

# --- Campagnes agricoles : « 2021 » veut dire semis fin 2020, récolte en 2021 ---
CAMPAGNES_ENTRAINEMENT = list(range(2016, 2025))   # rendements HCP disponibles
CAMPAGNES_PREVISION = [2025, 2026]                 # jamais vues par le modèle
CAMPAGNES = CAMPAGNES_ENTRAINEMENT + CAMPAGNES_PREVISION

# --- Emprise et grille MODIS (Maroc au nord du 30e parallèle) ---
OUEST, SUD, EST, NORD = -10.0, 30.0, -1.0, 36.0
LARGEUR, HAUTEUR = 1800, 1200                      # pixel de 0,005 degré, soit environ 500 m

# Débuts des composites de 16 jours (jour de l'année) d'octobre à juin
JOURS_AUTOMNE = [273, 289, 305, 321, 337, 353]     # année de semis
JOURS_PRINTEMPS = [1, 17, 33, 49, 65, 81, 97, 113, 129, 145, 161]  # année de récolte

# --- Zones d'étude Sentinel-2 : (latitude, longitude) du centre ---
ZONES_S2 = {
    "saiss_el_hajeb": (33.5201, -5.6853),
    "chaouia_settat": (32.8638, -7.7924),
    "gharb_sidi_kacem": (34.5201, -5.6362),
    "doukkala_sidi_bennour": (32.4487, -8.5692),
    "tadla_fquih_ben_salah": (32.4710, -6.9754),
    "zaer_khemisset": (33.2522, -6.7076),
    "prerif_taounate": (34.0603, -4.6808),
    "rehamna": (32.2433, -8.2969),
}
CAMPAGNES_S2 = [2021, 2022, 2026]                  # bonne, sèche, exceptionnelle

# --- Adresses des services (gratuits, sans compte ni clé) ---
MPC = "https://planetarycomputer.microsoft.com/api"
POWER = "https://power.larc.nasa.gov/api/temporal/daily/point"
ZENODO_MAROC = "https://zenodo.org/api/records/23443283/files/Morocco_data_only.zip/content"
MASQUE_CEREALES = ("https://raw.githubusercontent.com/WUR-AI/AgML-CY-Bench/main/data_preparation/"
                   "global_crop_AFIs_ESA_WC/crop_mask_winter_spring_cereals_WC.tif")

VARIABLES_METEO = ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN", "PRECTOTCORR"]
GRAINE = 42
