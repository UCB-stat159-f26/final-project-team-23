"""Unit tests for src/bpd_utils.py (run with: pytest)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bpd_utils import (  # noqa: E402
    clean_use_of_force,
    collapse_force_to_subject,
    epoch_ms_to_datetime,
    fetch_arcgis_layer,
    grid_counts,
    harmonize_stops,
    hour_weekday_table,
)


def test_epoch_ms_to_datetime_converts_to_local_time():
    # 2022-01-01 19:38 Pacific == 2022-01-02 03:38 UTC == 1641094680000 ms
    out = epoch_ms_to_datetime(pd.Series([1641094680000]))
    assert out.iloc[0] == pd.Timestamp("2022-01-01 19:38:00")
    assert out.dt.tz is None


def test_epoch_ms_to_datetime_keeps_nan():
    out = epoch_ms_to_datetime(pd.Series([np.nan, 0.0]))
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == pd.Timestamp("1969-12-31 16:00:00")


def _raw_2023():
    return pd.DataFrame(
        {
            "LEA_RecordID": ["A1", "A1", "A2"],
            "DateTimeOfStop": ["10/01/2020 00:13", "10/01/2020 00:13", "11/05/2021 23:59"],
            "TypeOfStop": ["Vehicle", "Vehicle", "Pedestrian"],
            "RespToServiceCall": ["No", "No", "Yes"],
            "Latitude": ["37.866", "37.866", "0"],
            "Longitude": ["-122.294", "-122.294", "0"],
        }
    )


def _raw_2024():
    return pd.DataFrame(
        {
            "LEA_Record_ID": ["B1", "B2"],
            "StopDate": ["01/01/2024", "02/29/2024"],
            "StopTime": ["01:20", "13:05"],
            "TypeOfStopDesc": ["Vehicular Stop", "Bicycle Stop"],
            "CallForService": ["Y", "N"],
            "Latitude": ["37.87", ""],
            "Longitude": ["-122.28", ""],
        }
    )


def test_harmonize_stops_dedupes_and_maps_codes():
    out = harmonize_stops(_raw_2023(), _raw_2024())
    assert list(out["stop_id"]) == ["A1", "A2", "B1", "B2"]
    assert list(out["stop_type"]) == ["Vehicle", "Pedestrian", "Vehicle", "Bicycle"]
    assert list(out["call_for_service"]) == [False, True, True, False]
    assert out.loc[2, "datetime"] == pd.Timestamp("2024-01-01 01:20")
    assert set(out["source"]) == {"2020-2023", "2024+"}


def test_harmonize_stops_blanks_unknown_coordinates():
    out = harmonize_stops(_raw_2023(), _raw_2024())
    assert pd.isna(out.loc[1, "lat"]) and pd.isna(out.loc[1, "lon"])  # "0" coords
    assert pd.isna(out.loc[3, "lat"])  # empty string
    assert out.loc[0, "lat"] == pytest.approx(37.866)


def test_grid_counts_snaps_to_cell_corner():
    df = pd.DataFrame(
        {"lat": [37.871, 37.879, 37.881, np.nan], "lon": [-122.293, -122.291, -122.293, -122.3]}
    )
    out = grid_counts(df, cell_size=0.01)
    assert len(out) == 2
    first = out.iloc[0]
    assert first["cell_lat"] == pytest.approx(37.87)
    assert first["cell_lon"] == pytest.approx(-122.30)
    assert first["n"] == 2
    assert out["n"].sum() == 3  # NaN row dropped


def test_hour_weekday_table_shape_and_counts():
    dt = pd.Series(
        pd.to_datetime(
            ["2024-01-01 08:00", "2024-01-01 08:30", "2024-01-07 23:10", None]  # Mon, Mon, Sun
        )
    )
    t = hour_weekday_table(dt)
    assert t.shape == (7, 24)
    assert list(t.index) == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert t.loc["Mon", 8] == 2
    assert t.loc["Sun", 23] == 1
    assert t.to_numpy().sum() == 3


def test_hour_weekday_table_normalized_sums_to_one():
    dt = pd.Series(pd.to_datetime(["2024-01-01 08:00", "2024-01-02 09:00"]))
    t = hour_weekday_table(dt, normalize=True)
    assert t.to_numpy().sum() == pytest.approx(1.0)
    assert t.loc["Tue", 9] == pytest.approx(0.5)


class _FakeResp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def test_fetch_arcgis_layer_pages_until_short_page(monkeypatch):
    pages = {
        0: [{"attributes": {"id": i}, "geometry": {"x": -122.0, "y": 37.0}} for i in range(2)],
        2: [{"attributes": {"id": 2}, "geometry": {"x": -122.1, "y": 37.1}}],
    }
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params["resultOffset"])
        return _FakeResp({"features": pages[params["resultOffset"]]})

    monkeypatch.setattr("bpd_utils.requests.get", fake_get)
    df = fetch_arcgis_layer("http://x/FeatureServer/0", page_size=2, return_geometry=True, pause=0)
    assert calls == [0, 2]
    assert list(df["id"]) == [0, 1, 2]
    assert df.loc[2, "lat"] == 37.1


def test_fetch_arcgis_layer_raises_on_api_error(monkeypatch):
    monkeypatch.setattr(
        "bpd_utils.requests.get",
        lambda url, params, timeout: _FakeResp({"error": {"code": 400, "message": "bad"}}),
    )
    with pytest.raises(RuntimeError, match="ArcGIS error"):
        fetch_arcgis_layer("http://x/FeatureServer/0")


# ---------------------------------------------------------------------------
# Use of force and arrests (Alyssa Chiu)
# ---------------------------------------------------------------------------


def _raw_force():
    return pd.DataFrame(
        {
            "Incident Number": [1, 1, 2, 3],
            "Use of Force Level": ["Level 1 ", "Level 2 ", "Not Appl", "Level 4 "],
            "OccurredDate": ["2021-01-02", "2021-01-02", "2024-05-01", "2026-12-06"],
            "Subject Arrested": ["Yes", "Yes", "No", "Yes"],
            "Subject Altered State": ["Alchohol", "Alcohol and unknown drugs", "Unknown Drugs", None],
        }
    )


def test_clean_use_of_force_renames_and_converts():
    df = clean_use_of_force(_raw_force())
    assert len(df) == 4  # rows are not collapsed
    assert "incident_number" in df.columns and "occurreddate" not in df.columns
    assert list(df["force_level"].astype("float").fillna(-1)) == [1, 2, -1, 4]
    assert list(df["subject_arrested"]) == [True, True, False, True]
    assert df.loc[0, "occurred_date"] == pd.Timestamp("2021-01-02")


def test_clean_use_of_force_groups_altered_state():
    df = clean_use_of_force(_raw_force())
    assert list(df["altered_state_group"]) == ["Alcohol", "Alcohol and drugs", "Drugs", "Unknown"]
    assert list(df["alcohol_suspected"]) == [True, True, False, False]
    assert list(df["drugs_suspected"]) == [False, True, True, False]


def test_clean_use_of_force_rejects_new_altered_state():
    raw = _raw_force()
    raw.loc[0, "Subject Altered State"] = "Something new"
    with pytest.raises(ValueError, match="Something new"):
        clean_use_of_force(raw)


def _raw_force_incidents():
    """Incident 10: 2 subjects x 2 force records. Incident 11: 1 unidentified subject."""
    subj = {
        1: dict(Sex="Male", Race="Black", Age=30.0, Role="Arrested", Arrested="Yes", State="Alchohol"),
        2: dict(Sex="Female", Race="White", Age=25.0, Role="Witness", Arrested="No", State="None detected"),
    }
    rows = []
    for sid in (1, 2):
        for uof, level, officer in [(100, "Level 1 ", 7), (101, "Level 2 ", 8)]:
            s = subj[sid]
            rows.append({"Incident Number": 10, "Subject_Incident Number": float(sid),
                         "Sex": s["Sex"], "Race": s["Race"], "Subject Age": s["Age"],
                         "Subject Role": s["Role"], "Block Address": "2100 Block of Shattuck",
                         "City": "Berkeley", "Use of Force Number": uof,
                         "Officer_Incident Number": officer, "Use of Force Level": level,
                         "OccurredDate": "2024-05-01", "Subject Arrested": s["Arrested"],
                         "Use of Force Reason": "Effect an Arrest",
                         "Subject Altered State": s["State"], "NonBerkeley Address": False})
    rows.append({"Incident Number": 11, "Subject_Incident Number": None, "Sex": None,
                 "Race": None, "Subject Age": None, "Subject Role": None,
                 "Block Address": None, "City": None, "Use of Force Number": 102,
                 "Officer_Incident Number": 9, "Use of Force Level": "Level 1 ",
                 "OccurredDate": "2025-01-01", "Subject Arrested": "No",
                 "Use of Force Reason": "Fleeing", "Subject Altered State": "",
                 "NonBerkeley Address": False})
    return pd.DataFrame(rows)


def test_collapse_force_to_subject_one_row_per_subject():
    out = collapse_force_to_subject(clean_use_of_force(_raw_force_incidents()))
    assert len(out) == 3  # 2 subjects in incident 10 + 1 unidentified in 11
    inc10 = out[out["incident_number"] == 10].set_index("subject_incident_number")
    assert list(inc10.index) == [1, 2]
    assert list(inc10["subject_arrested"]) == [True, False]
    assert list(inc10["altered_state_group"]) == ["Alcohol", "None detected"]


def test_collapse_force_to_subject_incident_level_force():
    out = collapse_force_to_subject(clean_use_of_force(_raw_force_incidents()))
    inc10 = out[out["incident_number"] == 10]
    # Force is incident-level: both subjects get the incident's max level.
    assert list(inc10["incident_max_force_level"]) == [2, 2]
    assert list(inc10["n_force_records"]) == [2, 2]
    assert list(inc10["n_officers"]) == [2, 2]
    assert list(inc10["n_subjects"]) == [2, 2]
    inc11 = out[out["incident_number"] == 11].iloc[0]
    assert pd.isna(inc11["subject_incident_number"])
    assert inc11["n_subjects"] == 1 and inc11["incident_max_force_level"] == 1


def test_collapse_force_to_subject_rejects_inconsistent_subject():
    raw = _raw_force_incidents()
    raw.loc[0, "Subject Arrested"] = "No"  # subject 1 now both arrested and not
    with pytest.raises(ValueError, match="subject_arrested"):
        collapse_force_to_subject(clean_use_of_force(raw))


def test_collapse_force_to_subject_counts_unidentified_subject():
    raw = _raw_force_incidents()
    unidentified = raw.iloc[[0]].assign(**{"Subject_Incident Number": None, "Sex": None,
                                           "Race": None, "Subject Age": None,
                                           "Subject Role": None, "Subject Arrested": "No",
                                           "Subject Altered State": ""})
    out = collapse_force_to_subject(clean_use_of_force(pd.concat([raw, unidentified])))
    assert list(out.loc[out["incident_number"] == 10, "n_subjects"]) == [3, 3, 3]
