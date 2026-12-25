"""Contrôle : le portail (JavaScript) doit donner les mêmes chiffres que Python.

1. le modèle, sur 48 lignes tirées au hasard aux quatre dates ;
2. les variables (NDVI, météo, bilan hydrique), sur trois provinces.
Il faut Node.js (https://nodejs.org). Lancer : python tests/test_parite.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "code"))
import config as cfg  # noqa: E402
from outils import DATES_PREVISION, PLUIE_MAX, _date, et0_penman_monteith, variables_meteo, variables_ndvi  # noqa: E402

cas = json.load(open(RACINE / "tests" / "cas_modele.json"))
ndvi = pd.read_csv(cfg.TRAITE / "ndvi_provinces.csv", dtype={"adm_id": str}, parse_dates=["date"])
m = pd.read_csv(cfg.BRUT / "meteo" / "power_maroc_journalier.csv.gz")
essais = []
for code, noeud, camp in [("06.461", "33.0_-7.5", 2021), ("03.531", "34.5_-5.0", 2022), ("05.255", "32.5_-6.875", 2024)]:
    d = m[m.noeud == noeud].copy()
    d["date"] = pd.to_datetime(d.date.astype(str))
    d = d[(d.date >= _date(camp, (10, 1))) & (d.date <= _date(camp, (5, 31)))]
    lat = float(noeud.split("_")[0])
    d["et0"] = et0_penman_monteith(d.T2M, d.T2M_MAX, d.T2M_MIN, d.RH2M, d.WS2M, d.ALLSKY_SFC_SW_DWN, lat, d.date.dt.dayofyear)
    d["PRECTOTCORR"] = d.PRECTOTCORR.clip(upper=PLUIE_MAX)
    j = d.rename(columns={"T2M": "tmoy", "T2M_MAX": "tmax", "T2M_MIN": "tmin", "PRECTOTCORR": "pluie"})
    g = ndvi[(ndvi.adm_id == code) & (ndvi.campagne == camp)]
    for nom, md in DATES_PREVISION.items():
        fin = _date(camp, md)
        g2 = g[g.date <= fin]
        py = {**variables_ndvi(g2.date.to_numpy(), g2.ndvi.to_numpy(), camp, fin), **variables_meteo(j, camp, fin)}
        essais.append({"camp": camp, "date": nom, "lat": lat, "points": [[int(t.timestamp() * 1000), v] for t, v in zip(g2.date, g2.ndvi)],
                       "jours": [[int(r.date.timestamp() * 1000), r.tmoy, r.tmax, r.tmin, r.RH2M, r.WS2M, r.ALLSKY_SFC_SW_DWN, r.pluie, int(r.date.dayofyear)] for r in j.itertuples()],
                       "py": {k: (None if np.isnan(v) else float(v)) for k, v in py.items()}})
js = """
const fs=require('fs'),P=process.argv[2];globalThis.window=globalThis;
for(const f of ['agronomie','modele','donnees'])eval.call(globalThis,fs.readFileSync(P+'/portail/js/'+f+'.js','utf8'));
const D=globalThis.SANABIL,A=globalThis.Agronomie,M=globalThis.Modele;let em=0,ev=0,nv=0;
for(const c of JSON.parse(fs.readFileSync(P+'/tests/cas_modele.json'))){const l=c.ligne,v={};for(const k in l)if(typeof l[k]==='number')v[k]=l[k];
 em=Math.max(em,Math.abs(M.predire(D.modeles[c.date],{variables:v,province:l.adm_id,dur:l.ble_dur,campagne:l.campagne,lat:l.lat,lon:l.lon},D.suivies)-c.attendu));}
for(const e of JSON.parse(fs.readFileSync(process.argv[3]))){const fin=A.dateCampagne(e.camp,A.DATES_PREVISION[e.date]);
 const j=e.jours.map(q=>{const d={t:q[0],tmoy:q[1],tmax:q[2],tmin:q[3],hr:q[4],vent:q[5],rs:q[6],pluie:q[7],jour:q[8]};d.et0=A.et0(d,e.lat);return d});
 const v={...A.variablesNdvi(e.points.map(p=>({t:p[0],v:p[1]===null?NaN:p[1]})),e.camp,fin),...A.variablesMeteo(j,e.camp,fin)};
 for(const k in e.py){const a=e.py[k],b=v[k];nv++;if(a===null){if(Number.isFinite(b))throw new Error(k+' devrait etre vide')}else{const r=Math.abs(a-b)/Math.max(1,Math.abs(a));if(!(r<1e-6))console.log('ECART',e.camp,e.date,k,a,b);ev=Math.max(ev,r)}}}
console.log(JSON.stringify({modele:em,variables:ev,n:nv}));
"""
with tempfile.TemporaryDirectory() as t:
    (Path(t) / "t.js").write_text(js, encoding="utf-8")
    (Path(t) / "e.json").write_text(json.dumps(essais))
    r = subprocess.run(["node", str(Path(t) / "t.js"), str(RACINE), str(Path(t) / "e.json")], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
s = json.loads(r.stdout.strip().splitlines()[-1])
assert s["modele"] < 0.01, "le modèle du portail s'écarte de plus de 0,1 quintal"
assert s["variables"] < 1e-6, "les variables du portail diffèrent"
print(f"OK. Modèle : écart maximal {s['modele'] * 10:.3f} q/ha sur {len(cas)} cas. Variables : {s['n']} valeurs identiques.")
