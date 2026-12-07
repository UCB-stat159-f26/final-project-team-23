"""Download the raw BPD datasets used in this project into data/raw/.

Run from the repository root:  python src/download_data.py
Files already present are skipped, so re-running is cheap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bpd_utils import (  # noqa: E402
    BEATS_LAYER,
    CFS_LAYER,
    COLLISION_LAYER,
    STOPS_2020_2023_CSV,
    STOPS_2024_CSV,
    fetch_arcgis_layer,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _save(df: pd.DataFrame, name: str) -> None:
    path = RAW / name
    df.to_csv(path, index=False, compression="gzip")
    print(f"wrote {path} ({len(df):,} rows)")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)

    for url, name in [
        (STOPS_2020_2023_CSV, "stops_2020_2023.csv.gz"),
        (STOPS_2024_CSV, "stops_2024_current.csv.gz"),
    ]:
        if not (RAW / name).exists():
            _save(pd.read_csv(url, low_memory=False), name)

    if not (RAW / "collisions.csv.gz").exists():
        _save(fetch_arcgis_layer(COLLISION_LAYER, return_geometry=True), "collisions.csv.gz")

    if not (RAW / "calls_for_service.csv.gz").exists():
        _save(fetch_arcgis_layer(CFS_LAYER), "calls_for_service.csv.gz")

    beats = RAW / "police_beats.geojson"
    if not beats.exists():
        r = requests.get(
            f"{BEATS_LAYER}/query",
            params={"where": "1=1", "outFields": "*", "outSR": 4326, "f": "geojson"},
            timeout=120,
        )
        r.raise_for_status()
        beats.write_bytes(r.content)
        print(f"wrote {beats}")


if __name__ == "__main__":
    main()
