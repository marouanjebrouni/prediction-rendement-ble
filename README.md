# Prédire le rendement du blé au Maroc deux mois avant la moisson

![Python](https://img.shields.io/badge/Python-3.13-2f6b1f) ![scikit--learn](https://img.shields.io/badge/scikit--learn-processus%20gaussien-2f6b1f) ![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20%7C%20LSTM-2f6b1f) ![Satellites](https://img.shields.io/badge/Satellites-MODIS%20%7C%20Sentinel--2-b8860b) ![Météo](https://img.shields.io/badge/M%C3%A9t%C3%A9o-NASA%20POWER-b8860b)

Des images satellites, la météo de chaque jour et neuf saisons de rendements officiels, transformées en une prédiction pour chaque province, puis pour un seul champ. **[Ouvrir le portail Sanabil](https://sanabil-ma.github.io/)** · **[Voir la page du projet](https://marouanjebrouni.github.io/wheat-yield.html)** · **Rapport : [français](rapport/Rapport_professionnel.pdf), [English](rapport/Report_EN.pdf)**

[![Sanabil : un champ de Berrechid et son rendement estimé](captures/sanabil.jpg)](https://sanabil-ma.github.io/)

## Le problème

La récolte de blé du Maroc dépend de la pluie et change beaucoup d'une année à l'autre. Les chiffres officiels arrivent après la moisson. Ce projet cherche à savoir, dès la fin de mars, ce que chaque province va récolter, et avec quelle marge d'erreur.

## Le résultat

Le vrai examen consiste à cacher une année entière au modèle, puis à lui demander de la prévoir.

| Usage | R² pondéré par la surface | Erreur moyenne |
|---|---|---|
| Prévoir une année jamais vue, à la fin de mars | **0,67** | 4,7 q/ha |
| Prévoir une année jamais vue, à la fin de mai | **0,64** | 4,9 q/ha |
| Compléter une année en partie connue | 0,82 | 3,6 q/ha |

Dans l'examen de fin mars, l'intervalle annoncé à 80 % contient la vraie valeur 80 fois sur 100.

![Rendement prévu contre rendement officiel](resultats/figures/08_prevu_officiel.png)

| | |
|---|---|
| ![Deux printemps vus par MODIS](resultats/figures/01_modis_2021_2022.png) | ![Comparaison des modèles](resultats/figures/07_comparaison_modeles.png) |
| ![Date de la prévision](resultats/figures/09_date_prevision.png) | ![Accord entre Sentinel-2 et MODIS](resultats/figures/06_intercalibration.png) |

## Les modèles comparés

Année entièrement cachée, prévision à la fin de mai. R² sans pondération.

| Modèle | R² | Erreur moyenne |
|---|---|---|
| **Processus gaussien (retenu)** | **0,63** | **4,9 q/ha** |
| LSTM | 0,59 | 5,1 q/ha |
| Extra-Trees | 0,58 | 5,3 q/ha |
| Forêt aléatoire | 0,58 | 5,3 q/ha |
| XGBoost | 0,57 | 5,3 q/ha |
| SVR | 0,57 | 5,3 q/ha |
| CNN 1D | 0,53 | 5,4 q/ha |
| NDVI maximal seul | 0,43 | 6,1 q/ha |
| Régression ridge | 0,28 | 7,1 q/ha |
| Moyenne de la province | 0,26 | 7,0 q/ha |

## Comment ça marche

| Étape | Ce qui se passe | Fichier |
|---|---|---|
| 1 à 4. Télécharger | rendements, 182 images MODIS, météo, 192 images Sentinel-2 | `code/01_…` à `code/04_…` |
| 5. Images vers courbes | nuages retirés, terres à céréales gardées, NDVI moyen par province | `code/05_ndvi_provinces.py` |
| 6. Variables | végétation, pluie, chaleur, bilan hydrique, à quatre dates | `code/06_variables.py` |
| 7. Modèles | entraînement et examens sans fuite, apport de chaque source | `code/07_modeles.py`, `code/07b_analyses.py` |
| 8. Deep learning | CNN 1D et LSTM sur les séries brutes | `code/08_apprentissage_profond.py` |
| 9. Deux satellites | droite de passage entre Sentinel-2 (champ) et MODIS (province) | `code/09_intercalibration.py` |
| 10. Portail | le modèle est écrit en JavaScript pour tourner dans le navigateur | `code/10_exporter_portail.py` |
| 11 à 14. Figures | cartes, scores et figures du rapport | `code/11_…` à `code/14_…` |

La méthode a aussi été essayée sur 42 provinces d'Espagne (`code/06b_espagne.py`).

## Relancer le projet

Avec Python 3.13, sous Windows :

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Les données déjà préparées sont dans le dépôt. Les étapes suivantes marchent donc tout de suite :

    python code/06_variables.py
    python code/07_modeles.py                   # environ 10 minutes
    python code/08_apprentissage_profond.py     # ajoute le CNN et le LSTM aux tableaux
    python code/12_figures_resultats.py

Les images satellites (environ 500 Mo) ne sont pas dans le dépôt. Il faut les télécharger pour les étapes 5, 9, 11, 13 et 14. Pour tout refaire depuis le début :

    python code/lancer_tout.py

Pour vérifier que le portail donne les mêmes chiffres que Python (il faut Node.js) :

    git clone https://github.com/sanabil-ma/sanabil-ma.github.io portail
    python tests/test_parite.py

## Limites

- **Aucun champ n'a été pesé à la récolte.** La précision est mesurée à la province. Celle d'une parcelle n'est pas encore connue.
- Neuf campagnes, c'est peu : les années extrêmes sont lissées.
- Le rendement officiel d'El Hajeb en 2024 (2,6 q/ha) semble faux. Il est gardé et signalé dans le rapport.
- Les scripts de téléchargement 2 à 4 n'ont pas été exécutés de bout en bout : les fichiers du projet ont été téléchargés depuis un navigateur, avec les mêmes adresses. Les requêtes ont été contrôlées sur des exemples, avec des réponses identiques.

## Sources et licences des données

- **Rendements** : Haut-Commissariat au Plan, mis en forme par Elbouchti et Derrouz (2026), [Zenodo](https://doi.org/10.5281/zenodo.23443283), CC BY 4.0. Les données du HCP gardent leurs propres conditions.
- **MODIS MOD13Q1 v6.1** : NASA LP DAAC, [doi.org/10.5067/MODIS/MOD13Q1.061](https://doi.org/10.5067/MODIS/MOD13Q1.061), servi par Microsoft Planetary Computer.
- **Sentinel-2 L2A** : contient des données Copernicus Sentinel modifiées, 2020 à 2026, servies par Microsoft Planetary Computer.
- **Météo** : NASA POWER, Langley Research Center.
- **Carte des céréales** : ESA WorldCereal 2021, version à 500 m du dépôt AgML-CY-Bench.
- **Limites des provinces** : geoBoundaries et contributeurs OpenStreetMap (ODbL). Support statistique, sans valeur officielle.
- **Espagne** : extrait de CY-Bench, dépôt [WUR-AI/sample_data](https://github.com/WUR-AI/sample_data).

**Marouan Jebrouni**, ingénieur d'État agronome, IAV Hassan II, filière Data Science en Agriculture · [Portfolio](https://marouanjebrouni.github.io/)
