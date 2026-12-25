# Morocco provincial cereal prediction — research data

Dataset DOI: https://doi.org/10.5281/zenodo.23443283

This data-only deposit contains provincial response and predictor tables, model predictions, evaluation tables, acquisition-equalisation data, rainfall/climatology data, cropland-mask comparisons and the additional-province spatial evaluation. CSV values retain the precision of the analysis exports. Missing cells and undefined statistics must not be replaced with zero. `manifest.json` lists every dataset, its columns, row count and SHA-256 digest.

The original common test panel contains 63 province-year records per cereal from 16 provinces during 2020–2024. The spatial common panel contains 181 records from 48 additional provinces in those same campaigns. Native memberships differ. Repeated model, cutoff, crop, support and seed rows are not independent observations. Twenty acquisition seeds are sensitivity replicates, not confidence intervals. Five common campaigns limit temporal inference; compact-family undefined inference remains undefined in the data.

Folder contents are explained in DATA_DICTIONARY.md. Administrative identifiers are strings; preserve leading zeros. Campaign years identify the year the agricultural campaign ended. Prediction/error units are tonnes per hectare unless a column explicitly states a relative scale or transform.

Source attribution: cereal responses were derived from Haut-Commissariat au Plan, Annuaire statistique du Maroc, Agriculture chapters for campaigns 2015–2016 through 2023–2024 (https://www.hcp.ma/). Environmental data derive from Copernicus Sentinel-2 SR Harmonized and AgERA5, CHIRPS v2 rainfall, and ESA WorldCover 2021 for the generic cropland comparison. Administrative geometry derives from archived geoBoundaries Morocco ADM2 (represented year 2017), OpenStreetMap contributors and Wambacher, under ODbL 1.0 (https://www.geoboundaries.org/). Boundaries are archived spatial supports, not validated historical boundaries or a statement of territorial sovereignty. Product-specific terms and attribution continue to apply; this package assigns no new blanket licence to third-party inputs.
