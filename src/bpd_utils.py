"""Helper functions for the Berkeley PD transparency-data analysis.

All functions are pure (no global state) so they can be unit tested
with small synthetic inputs. See tests/test_bpd_utils.py.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

# Public ArcGIS feature services on the Berkeley Police Transparency Hub.
ARCGIS_BASE = "https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services"
CFS_LAYER = f"{ARCGIS_BASE}/callsforservice_csv/FeatureServer/0"
COLLISION_LAYER = f"{ARCGIS_BASE}/Collision_Data_(2011_to_Current)/FeatureServer/0"
BEATS_LAYER = f"{ARCGIS_BASE}/Balanced_Beats_V2/FeatureServer/0"

# CSV items (not feature services) hosted on arcgis.com.
STOPS_2020_2023_CSV = (
    "https://www.arcgis.com/sharing/rest/content/items/"
    "35cc0ccb17ba400b93cba5db5a37b140/data"
)
STOPS_2024_CSV = (
    "https://www.arcgis.com/sharing/rest/content/items/"
    "078f7d987228453ca30cf7a99311d8de/data"
)

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def fetch_arcgis_layer(
    layer_url: str,
    where: str = "1=1",
    out_fields: str = "*",
    page_size: int = 1000,
    return_geometry: bool = False,
    pause: float = 0.1,
) -> pd.DataFrame:
    """Download every record of an ArcGIS FeatureServer layer as a DataFrame.

    The REST API caps each response (usually at 1000 records), so this pages
    through the layer with ``resultOffset`` until a short page comes back.

    Parameters
    ----------
    layer_url : str
        URL of the layer, ending in ``/FeatureServer/<n>``.
    where : str
        SQL ``WHERE`` clause filter. Defaults to all rows.
    out_fields : str
        Comma-separated field list, or ``"*"`` for all attributes.
    page_size : int
        Records requested per page. Must not exceed the layer's
        ``maxRecordCount``.
    return_geometry : bool
        If True, add ``lon`` and ``lat`` columns (WGS84) from point geometry.
    pause : float
        Seconds to sleep between requests, to be polite to the server.

    Returns
    -------
    pandas.DataFrame
        One row per feature, columns = attribute fields (+ ``lon``/``lat``).
    """
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "returnGeometry": str(return_geometry).lower(),
            "outSR": 4326,
            "f": "json",
        }
        resp = requests.get(f"{layer_url}/query", params=params, timeout=120)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ArcGIS error: {payload['error']}")
        feats = payload.get("features", [])
        for f in feats:
            rec = dict(f["attributes"])
            if return_geometry:
                geom = f.get("geometry") or {}
                rec["lon"] = geom.get("x")
                rec["lat"] = geom.get("y")
            rows.append(rec)
        if len(feats) < page_size:
            break
        offset += page_size
        time.sleep(pause)
    return pd.DataFrame(rows)


def epoch_ms_to_datetime(series: pd.Series, tz: str = "America/Los_Angeles") -> pd.Series:
    """Convert ArcGIS epoch-millisecond timestamps to local naive datetimes.

    Parameters
    ----------
    series : pandas.Series
        Integer (or float) milliseconds since 1970-01-01 UTC. NaN allowed.
    tz : str
        IANA time zone the result is expressed in.

    Returns
    -------
    pandas.Series
        ``datetime64[ns]`` values in local wall-clock time, tz-naive.
    """
    utc = pd.to_datetime(series, unit="ms", utc=True)
    return utc.dt.tz_convert(tz).dt.tz_localize(None)


def harmonize_stops(stops_2020_2023: pd.DataFrame, stops_2024: pd.DataFrame) -> pd.DataFrame:
    """Combine the two BPD stop-data releases into one per-stop table.

    The 2020-2023 and 2024+ files use different column names and codings.
    Both are person-level (one row per person stopped), so rows are
    deduplicated to one row per stop record ID.

    Parameters
    ----------
    stops_2020_2023 : pandas.DataFrame
        Raw ``Berkeley PD - Stop Data (Oct 2020 - Dec 2023)`` CSV.
    stops_2024 : pandas.DataFrame
        Raw ``Berkeley PD Stop Data (2024 - Current)`` CSV.

    Returns
    -------
    pandas.DataFrame
        Columns: ``stop_id``, ``datetime``, ``stop_type`` (Vehicle /
        Pedestrian / Bicycle), ``call_for_service`` (bool), ``lat``,
        ``lon``, ``source`` (which release the row came from).
    """
    a = pd.DataFrame(
        {
            "stop_id": stops_2020_2023["LEA_RecordID"],
            "datetime": pd.to_datetime(
                stops_2020_2023["DateTimeOfStop"], format="%m/%d/%Y %H:%M", errors="coerce"
            ),
            "stop_type": stops_2020_2023["TypeOfStop"].str.strip(),
            "call_for_service": stops_2020_2023["RespToServiceCall"].str.strip().str.lower()
            == "yes",
            "lat": pd.to_numeric(stops_2020_2023["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(stops_2020_2023["Longitude"], errors="coerce"),
        }
    )
    a["source"] = "2020-2023"

    b_type = (
        stops_2024["TypeOfStopDesc"]
        .str.strip()
        .str.replace(" Stop", "", regex=False)
        .replace({"Vehicular": "Vehicle"})
    )
    b = pd.DataFrame(
        {
            "stop_id": stops_2024["LEA_Record_ID"],
            "datetime": pd.to_datetime(
                stops_2024["StopDate"].astype(str) + " " + stops_2024["StopTime"].astype(str),
                format="%m/%d/%Y %H:%M",
                errors="coerce",
            ),
            "stop_type": b_type,
            "call_for_service": stops_2024["CallForService"].str.strip().str.upper() == "Y",
            "lat": pd.to_numeric(stops_2024["Latitude"], errors="coerce"),
            "lon": pd.to_numeric(stops_2024["Longitude"], errors="coerce"),
        }
    )
    b["source"] = "2024+"

    out = pd.concat([a, b], ignore_index=True)
    out = out.drop_duplicates(subset="stop_id").reset_index(drop=True)
    # Zero / out-of-range coordinates mean "unknown location".
    bad = (out["lat"].abs() < 1) | (out["lon"].abs() < 1)
    out.loc[bad, ["lat", "lon"]] = np.nan
    return out


def grid_counts(
    df: pd.DataFrame,
    cell_size: float = 0.01,
    lat_col: str = "lat",
    lon_col: str = "lon",
    value_name: str = "n",
) -> pd.DataFrame:
    """Count points falling in each square lat/lon grid cell.

    Each point is snapped to the lower-left corner of its cell
    (``floor(coord / cell_size) * cell_size``). Rows with missing
    coordinates are dropped.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with coordinate columns.
    cell_size : float
        Cell edge in degrees. 0.01 deg is roughly 1.1 km N-S and 0.9 km E-W
        at Berkeley's latitude.
    lat_col, lon_col : str
        Names of the latitude / longitude columns.
    value_name : str
        Name of the output count column.

    Returns
    -------
    pandas.DataFrame
        Columns ``cell_lat``, ``cell_lon``, ``value_name``; one row per
        non-empty cell, sorted by cell.
    """
    pts = df[[lat_col, lon_col]].dropna()
    cell_lat = (np.floor(pts[lat_col] / cell_size) * cell_size).round(6)
    cell_lon = (np.floor(pts[lon_col] / cell_size) * cell_size).round(6)
    out = (
        pd.DataFrame({"cell_lat": cell_lat, "cell_lon": cell_lon})
        .value_counts()
        .rename(value_name)
        .reset_index()
        .sort_values(["cell_lat", "cell_lon"])
        .reset_index(drop=True)
    )
    return out


def hour_weekday_table(datetimes: pd.Series, normalize: bool = False) -> pd.DataFrame:
    """Tabulate events by weekday (rows) and hour of day (columns).

    Parameters
    ----------
    datetimes : pandas.Series
        ``datetime64`` values. NaT entries are ignored.
    normalize : bool
        If True, divide by the total so cells sum to 1 (a share), which
        makes datasets of different sizes comparable.

    Returns
    -------
    pandas.DataFrame
        7 x 24 table indexed ``Mon..Sun`` with integer hour columns 0..23.
        Missing combinations are filled with 0.
    """
    dt = pd.Series(datetimes).dropna()
    table = (
        pd.crosstab(dt.dt.day_of_week, dt.dt.hour)
        .reindex(index=range(7), columns=range(24), fill_value=0)
    )
    table.index = pd.Index(WEEKDAYS, name="weekday")
    table.columns.name = "hour"
    if normalize:
        total = table.to_numpy().sum()
        table = table / total if total else table.astype(float)
    return table


# ---------------------------------------------------------------------------
# Use of force and arrests (Alyssa Chiu)
# ---------------------------------------------------------------------------

# The source spells alcohol two ways ("Alchohol" and "Alcohol").
ALTERED_STATE_GROUPS = {
    "Alcohol": "Alcohol",
    "Alchohol": "Alcohol",
    "Unknown Drugs": "Drugs",
    "Alcohol and unknown drugs": "Alcohol and drugs",
    "Alchohol and unknown drugs": "Alcohol and drugs",
    "Mentally unstable": "Mental health",
    "None detected": "None detected",
    "Unknown": "Unknown",
    "Not Applicable": "Not applicable",
}


def clean_use_of_force(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize the raw Use of Force table, keeping every row.

    Parameters
    ----------
    raw : pandas.DataFrame
        Use of Force CSV as read by ``pandas.read_csv``.

    Returns
    -------
    pandas.DataFrame
        snake_case columns, with ``occurred_date`` as a datetime,
        ``force_level`` as 1-4, boolean ``subject_arrested``, and added
        ``altered_state_group``, ``alcohol_suspected`` and ``drugs_suspected``.

    Raises
    ------
    ValueError
        If an altered-state value is not in ``ALTERED_STATE_GROUPS``.
    """
    df = raw.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    df = df.rename(columns={"occurreddate": "occurred_date"})
    df["occurred_date"] = pd.to_datetime(df["occurred_date"], errors="coerce")
    df["force_level"] = (
        df["use_of_force_level"].str.extract(r"Level\s*(\d)", expand=False).astype("Int64")
    )
    df["subject_arrested"] = df["subject_arrested"].str.lower().eq("yes")

    altered_state = df["subject_altered_state"].fillna("Unknown").replace("", "Unknown")
    unrecognized = sorted(set(altered_state) - set(ALTERED_STATE_GROUPS))
    if unrecognized:
        raise ValueError(f"Unrecognized Subject Altered State value(s): {unrecognized}")
    df["altered_state_group"] = altered_state.map(ALTERED_STATE_GROUPS)
    df["alcohol_suspected"] = df["altered_state_group"].isin(["Alcohol", "Alcohol and drugs"])
    df["drugs_suspected"] = df["altered_state_group"].isin(["Drugs", "Alcohol and drugs"])
    return df


SUBJECT_COLUMNS = [
    "occurred_date",
    "sex",
    "race",
    "subject_age",
    "subject_role",
    "subject_arrested",
    "use_of_force_reason",
    "subject_altered_state",
    "altered_state_group",
    "alcohol_suspected",
    "drugs_suspected",
    "block_address",
    "city",
    "nonberkeley_address",
]


def collapse_force_to_subject(force: pd.DataFrame) -> pd.DataFrame:
    """Collapse cleaned Use of Force rows to one row per subject per incident.

    Parameters
    ----------
    force : pandas.DataFrame
        Output of ``clean_use_of_force``.

    Returns
    -------
    pandas.DataFrame
        ``SUBJECT_COLUMNS`` plus incident-level ``incident_max_force_level``,
        ``n_force_records``, ``n_officers`` and ``n_subjects``.

    Raises
    ------
    ValueError
        If a subject column varies within a subject-incident.
    """
    df = force.copy()
    df["subject_incident_number"] = df["subject_incident_number"].astype("Int64")

    by_subject = df.groupby(["incident_number", "subject_incident_number"], dropna=False)
    inconsistent = [c for c in SUBJECT_COLUMNS if (by_subject[c].nunique(dropna=False) > 1).any()]
    if inconsistent:
        raise ValueError(f"Subject column(s) vary within a subject-incident: {inconsistent}")
    subject_rows = by_subject[SUBJECT_COLUMNS].first().reset_index()

    # Every force record is paired with every subject in its incident, so
    # force can only be attributed to the incident, not to one subject.
    incident_summary = df.groupby("incident_number").agg(
        incident_max_force_level=("force_level", "max"),
        n_force_records=("use_of_force_number", "nunique"),
        n_officers=("officer_incident_number", "nunique"),
    )
    incident_summary["n_subjects"] = subject_rows.groupby("incident_number").size()
    return subject_rows.merge(incident_summary, on="incident_number", how="left")
