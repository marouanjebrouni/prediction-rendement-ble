"""Étape 4 - Images Sentinel-2 à 10 m sur huit zones de blé.

Pour chaque zone et chaque mois, on garde la scène la moins nuageuse, découpée sur
un carré de 5 km. Bandes : bleu, vert, rouge, proche infrarouge et SCL (carte des nuages).
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import config as cfg
from outils import ecrire_sentinel2, requete

DOSSIER = cfg.BRUT / "sentinel2"


def meilleures_scenes(zone, campagne):
    la, lo = cfg.ZONES_S2[zone]
    rep = requete(f"{cfg.MPC}/stac/v1/search", json={
        "collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lo, la]},
        "datetime": f"{campagne - 1}-11-01/{campagne}-06-20", "query": {"eo:cloud_cover": {"lt": 30}}, "limit": 200})
    mois = {}
    for f in rep.json()["features"]:
        p = f["properties"]
        note = p["eo:cloud_cover"] + 0.2 * p.get("s2:nodata_pixel_percentage", 0)
        cle = p["datetime"][:7]
        if cle not in mois or note < mois[cle][0]:
            mois[cle] = (note, f)
    return [mois[m][1] for m in sorted(mois)]


def telecharger(tache):
    zone, scene = tache
    la, lo = cfg.ZONES_S2[zone]
    p = scene["properties"]
    nom = f"S2_{zone}_{p['datetime'][:10]}.tif"
    if not (DOSSIER / nom).exists():
        boite = f"{lo - 0.0275:.4f},{la - 0.0225:.4f},{lo + 0.0275:.4f},{la + 0.0225:.4f}"
        r = requete(f"{cfg.MPC}/data/v1/item/bbox/{boite}/550x450.tif", params=[
            ("collection", "sentinel-2-l2a"), ("item", scene["id"]), ("nodata", "0"),
            *[("assets", b) for b in ("B02", "B03", "B04", "B08", "SCL")]])
        ecrire_sentinel2(r.content, DOSSIER / nom)
    print("  ", nom)
    return dict(fichier=nom, zone=zone, date=p["datetime"][:10], id_scene=scene["id"],
                baseline=p["s2:processing_baseline"], nuages_scene_pct=p["eo:cloud_cover"])


if __name__ == "__main__":
    taches = [(z, s) for c in cfg.CAMPAGNES_S2 for z in cfg.ZONES_S2 for s in meilleures_scenes(z, c)]
    print(f"{len(taches)} images à télécharger")
    with ThreadPoolExecutor(3) as pool:
        t = pd.DataFrame(pool.map(telecharger, taches))
    t.sort_values("fichier").to_csv(DOSSIER / "catalogue_sentinel2.csv", index=False)
