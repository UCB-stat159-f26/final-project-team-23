# Berkeley Police Transparency Data: Final Project (Team 23)

Analysis of datasets from the [Berkeley Police Transparency Hub](https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/) for STAT 159/259.
We use the Stop Data, Calls for Service, Use of Force, Arrests Log, and Collision datasets.

## Research questions

Edward Lu:

1. Are traffic stops concentrated in the areas of Berkeley with the most traffic collisions? ([notebook](notebooks/01_stops_vs_collisions.ipynb))
2. How do calls for service vary by time of day and day of week, and how does that compare with police stop activity? ([notebook](notebooks/02_calls_vs_stops_by_time.ipynb))

Alyssa Chiu:

3. How often is force used in connection with an arrest, and does that frequency vary by the type of arrest? ([notebook](notebooks/03_force_and_arrests.ipynb))
4. How does the frequency of force vary across encounters involving suspected alcohol or drug impairment, vehicle stops, and other police stops? ([notebook](notebooks/04_force_by_encounter_type.ipynb))

CJ Santos:

5.  Have the number of collisions decreased since 2011? ([notebook](notebooks/05_collision_frequency.ipynb))
6.  Which intersections have the most unsafe speed / unsafe turn collisions? ([notebook](notebooks/06_unsafe_speed_or_turn.ipynb))



Jeffrey Ding:

7. How does the distribution of reported subject altered states in use-of-force encounters vary across Berkeley police beats? ([notebook](notebooks/07_force_influences_by_beat.ipynb))
8. How has the distribution of reported use-of-force levels changed over time across racial groups? ([notebook](notebooks/08_force_level_by_race.ipynb))

## Supplemental geographic data

Q7 uses official City of Berkeley GIS data to match reported street blocks to police beat boundaries:

- [Berkeley GIS address points](https://gis.cityofberkeley.info/arcgis3/rest/services/Public/Catalis/MapServer/41): downloaded by `src/download_data.py` and stored as `data/raw/berkeley_address_points.csv.gz`.
- Police beat boundaries: stored in `data/raw/police_beats.geojson`.

The analysis applies a fixed set of police beat boundaries across the observation period. Address normalization, geographic matching, coverage diagnostics, and sensitivity analyses are documented in notebook 07.

### GIS snapshot provenance

The address-point dataset used for the submitted analysis was retrieved
on December 10, 2026, from the City of Berkeley GIS service.

- Records: 68,846
- Fields: OBJECTID, StreetNumber, StreetName, StreetSuffix, lon, lat
- SHA-256 (uncompressed CSV): `c4ee8ccca4820624d52a149dfcf4d42958c5e1fb0f4caf6f00e5b771971058f5`

The address-point file is maintained as a local download rather than
redistributed through this repository. Notebook 07 automatically downloads
it if it is missing. Because the source is a live GIS service, subsequent
downloads may differ from the original snapshot.

## Layout

```
src/bpd_utils.py       helper functions (download, harmonize stops, grid counts, weekly tables)
src/force_utils.py     helper functions (force data cleaning, stop outcomes, impairment flags, rates with CIs, geographic matching, temporal force-level summaries)
src/collision_utils.py helper functions (clean intersection data for collision dataset)
src/download_data.py   downloads raw data into data/raw/
tests/                 pytest unit tests for analysis helper functions
notebooks/             analysis notebooks, numbered in execution order
data/raw/              raw datasets and supplemental geographic data
data/processed/        intermediate tables written by the notebooks
figures/               figures written by the notebooks
```

## Running

```bash
make env          # create or update the conda environment (bpd-final)
conda activate bpd-final
make test         # run unit tests
make all          # acquire missing supported datasets and execute analysis notebooks
```

The repository includes raw data snapshots used in the analyses. The data acquisition script downloads supported datasets that are missing locally, including the supplemental GIS address points required for Q7.

An internet connection is required when downloading missing datasets. Once all required raw files are available locally, the analysis notebooks can be executed offline.

Retain the committed raw data snapshots for reproducibility. Downloads from live ArcGIS services may differ from the snapshots used in the submitted analysis.

## Website

Rendered with Quarto and published to GitHub Pages on every push to `main` (`.github/workflows/publish.yml`).
Preview locally with `quarto preview`.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/UCB-stat159-f26/final-project-team-23/HEAD?labpath=notebooks)
