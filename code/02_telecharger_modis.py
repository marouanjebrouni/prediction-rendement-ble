"""Étape 2 - Images MODIS NDVI (MOD13Q1) du Maroc, une tous les 16 jours d'octobre à juin.

On ne télécharge pas les tuiles entières : le serveur Planetary Computer découpe
l'image sur notre emprise et nous l'envoie en PNG (1,2 Mo au lieu de 13 Mo en TIFF).
Le NDVI y est codé de 0 à 255, soit un pas de 0,0047 : bien plus fin que l'erreur du
capteur (environ 0,02). On le décode et on le range en GeoTIFF. 17 images par campagne.
"""
from concurrent.futures import ThreadPoolExecutor

import config as cfg
from outils import ecrire_modis, requete

DOSSIER = cfg.BRUT / "modis"
EMPRISE = f"{cfg.OUEST},{cfg.SUD},{cfg.EST},{cfg.NORD}"


def catalogue(campagne):
    """Identifiants des 17 composites Terra de la campagne."""
    ids = []
    for periode in (f"{campagne - 1}-09-28/{campagne - 1}-12-31", f"{campagne}-01-01/{campagne}-06-20"):
        rep = requete(f"{cfg.MPC}/stac/v1/search", json={
            "collections": ["modis-13Q1-061"], "bbox": [-7.1, 33.4, -7.0, 33.5], "datetime": periode, "limit": 100})
        ids += [f["id"] for f in rep.json()["features"]]
    voulus = [f"{campagne - 1}{j:03d}" for j in cfg.JOURS_AUTOMNE] + [f"{campagne}{j:03d}" for j in cfg.JOURS_PRINTEMPS]
    return {d: i for d in voulus for i in ids if i.startswith(f"MOD13Q1.A{d}.h17v05")}


def telecharger(date_id):
    date, identifiant = date_id
    chemin = DOSSIER / f"MOD13Q1_{date}.tif"
    if chemin.exists():
        return f"{chemin.name} déjà là"
    r = requete(f"{cfg.MPC}/data/v1/item/bbox/{EMPRISE}/{cfg.LARGEUR}x{cfg.HAUTEUR}.png", params=[
        ("collection", "modis-13Q1-061"), ("item", identifiant),
        ("assets", "250m_16_days_NDVI"), ("assets", "250m_16_days_pixel_reliability"),
        ("rescale", "-2000,10000"), ("rescale", "0,255")])
    ecrire_modis(r.content, chemin)
    return f"{chemin.name} ({chemin.stat().st_size / 1e6:.1f} Mo)"


if __name__ == "__main__":
    for c in cfg.CAMPAGNES:
        images = catalogue(c)
        print(f"Campagne {c} : {len(images)} images")
        with ThreadPoolExecutor(3) as pool:
            for message in pool.map(telecharger, images.items()):
                print("  ", message)
