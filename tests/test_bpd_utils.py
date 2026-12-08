"""Unit tests for src/bpd_utils.py (run with: pytest)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bpd_utils import (  # noqa: E402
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
