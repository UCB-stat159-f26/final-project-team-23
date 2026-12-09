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



## Layout

```
src/bpd_utils.py       helper functions (download, harmonize stops, grid counts, weekly tables)
src/force_utils.py     helper functions (clean use of force, harmonize stop persons, force flags, stop outcomes, impairment flags, rates with CIs)
src/collision_utils.py helper functions (clean intersection data for collision dataset)
src/download_data.py   downloads raw data into data/raw/
tests/                 pytest unit tests for src/bpd_utils.py and src/force_utils.py
notebooks/             analysis notebooks, numbered in execution order
data/raw/              raw downloads (committed, gzip compressed)
data/processed/        intermediate tables written by the notebooks
figures/               figures written by the notebooks
```

## Running

```bash
make env          # create or update the conda environment (bpd-final)
conda activate bpd-final
make test         # run unit tests
make all          # download data if missing, then execute every notebook
```

Raw data is committed, so `make all` works offline.
Delete files in `data/raw/` to re-download from the ArcGIS feature services.

## Website

Rendered with Quarto and published to GitHub Pages on every push to `main` (`.github/workflows/publish.yml`).
Preview locally with `quarto preview`.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/UCB-stat159-f26/final-project-team-23/HEAD?labpath=notebooks)
