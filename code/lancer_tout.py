"""Relance tout le projet dans l'ordre. Exemples :

    python code/lancer_tout.py                 toutes les étapes
    python code/lancer_tout.py --depuis 5      à partir de l'étape 5 (données déjà téléchargées)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ETAPES = [(1, "01_telecharger_rendements"), (2, "02_telecharger_modis"), (3, "03_telecharger_meteo"), (4, "04_telecharger_sentinel2"),
          (5, "05_ndvi_provinces"), (6, "06_variables"), (6, "06b_espagne"), (7, "07_modeles"), (7, "07b_analyses"),
          (8, "08_apprentissage_profond"), (9, "09_intercalibration"), (10, "10_exporter_portail"),
          (11, "11_figures_images"), (12, "12_figures_resultats"),
          (13, "13_figures_tutoriel"), (14, "14_figures_rapport")]
p = argparse.ArgumentParser()
p.add_argument("--depuis", type=int, default=1)
depuis = p.parse_args().depuis
ici = Path(__file__).resolve().parent
for n, nom in ETAPES:
    if n < depuis:
        continue
    print(f"\n######## {nom} ########", flush=True)
    t = time.time()
    if subprocess.run([sys.executable, str(ici / f"{nom}.py")]).returncode:
        sys.exit(f"Arrêt : l'étape {nom} a échoué. Corrigez, puis relancez avec --depuis {n}")
    print(f"-------- {nom} terminée en {time.time() - t:.0f} s", flush=True)
