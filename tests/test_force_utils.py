"""Unit tests for src/force_utils.py (run with: pytest)."""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from scipy import stats
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from force_utils import (  # noqa: E402
    build_block_beat_lookup,
    classify_stop_outcome,
    clean_use_of_force,
    collapse_force_to_subject,
    flag_impairment,
    harmonize_stop_persons,
    match_force_to_beats,
    normalize_street_name,
    parse_block_address,
    prepare_force_level_data,
    rate_with_ci,
    stop_force_flags,
    summarize_force_levels,
)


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


def test_stop_force_flags_reads_both_releases():
    actions = pd.Series([
        "Handcuffed or flex cuffed| Search of person was conducted",
        "Curbside detention| Other physical or vehicle contact",
        "Handcuffed or flex cuffed| Physical compliance tactics and techniques",
        "Impact projectile discharged or used (e.g.| blunt impact projectile| rubber bullets)",
        None,
    ])
    flags = stop_force_flags(actions)
    assert list(flags["handcuffed"]) == [True, False, True, False, False]
    assert list(flags["physical_force"]) == [False, True, True, False, False]
    assert list(flags["weapon_force"]) == [False, False, False, True, False]
    assert list(flags["force_beyond_handcuffs"]) == [False, True, True, True, False]


def test_stop_force_flags_ignores_actions_only_recorded_since_2024():
    flags = stop_force_flags(pd.Series(["Firearm unholstered", "Baton or other impact weapon drawn"]))
    assert not flags.to_numpy().any()


def _raw_stops_2020_2023():
    return pd.DataFrame(
        {
            "LEA_RecordID": ["A1", "A1"],
            "PersonNum": [1, 2],
            "DateTimeOfStop": ["10/01/2020 00:13", "10/01/2020 00:13"],
            "TypeOfStop": ["Vehicle", "Vehicle"],
            "RespToServiceCall": ["No", "No"],
            "ResultOfStop": ["Custodial arrest without warrant", "Warning (verbal or written)"],
            "CustodialArrestNoWarrant": ["VC 23152(A) DUI ALCOHOL (M)", None],
            "CitationForInfraction": [None, None],
            "InFieldCiteAndRelease": [None, None],
            "ActionsTaken": ["Field sobriety test conducted| Handcuffed or flex cuffed", None],
        }
    )


def _raw_stops_2024():
    return pd.DataFrame(
        {
            "LEA_Record_ID": ["B1"],
            "PersonNum": [1],
            "StopDate": ["02/29/2024"],
            "StopTime": ["13:05"],
            "TypeOfStopDesc": ["Pedestrian Stop"],
            "CallForService": ["Y"],
            "ResultOfStop": ["Custodial arrest without warrant"],
            "CustodialArrestNoWarrantOffense": ["PC 647(F) DISORD CONDUCT:ALCOHOL (M)"],
            "CitationForInfractionOffense": [None],
            "InfieldCiteRelOffense": [None],
            "NonForceActionsTaken": ["Search of person was conducted"],
            "ForceActionsTaken": ["Physical compliance tactics and techniques"],
        }
    )


def test_harmonize_stop_persons_keeps_every_person():
    out = harmonize_stop_persons(_raw_stops_2020_2023(), _raw_stops_2024())
    assert list(zip(out["stop_id"], out["person_num"])) == [("A1", 1), ("A1", 2), ("B1", 1)]
    assert list(out["source"]) == ["2020-2023", "2020-2023", "2024+"]


def test_harmonize_stop_persons_maps_codes():
    out = harmonize_stop_persons(_raw_stops_2020_2023(), _raw_stops_2024())
    assert list(out["stop_type"]) == ["Vehicle", "Vehicle", "Pedestrian"]
    assert list(out["call_for_service"]) == [False, False, True]
    assert out.loc[2, "datetime"] == pd.Timestamp("2024-02-29 13:05")
    assert out.loc[2, "arrest_offense"] == "PC 647(F) DISORD CONDUCT:ALCOHOL (M)"


def test_harmonize_stop_persons_combines_actions_and_flags_force():
    out = harmonize_stop_persons(_raw_stops_2020_2023(), _raw_stops_2024())
    assert out.loc[2, "actions_taken"] == (
        "Search of person was conducted| Physical compliance tactics and techniques"
    )
    assert list(out["handcuffed"]) == [True, False, False]
    assert list(out["force_beyond_handcuffs"]) == [False, False, True]


def test_classify_stop_outcome_takes_most_serious_result():
    results = pd.Series([
        "Warning (verbal or written)| Custodial arrest without warrant",
        "Custodial arrest pursuant to outstanding warrant| Custodial arrest without warrant",
        "Citation for infraction| Written warning",
        "Psychiatric hold (W&I Code 5150 or 5585.20)",
        "Verbal warning",
        "Field interview card completed",
    ])
    assert list(classify_stop_outcome(results)) == [
        "Custodial arrest, no warrant",
        "Custodial arrest, no warrant",
        "Citation",
        "Psychiatric hold",
        "Warning",
        "No enforcement action",
    ]


def test_classify_stop_outcome_rejects_unknown_result():
    with pytest.raises(ValueError, match="Something new"):
        classify_stop_outcome(pd.Series(["Citation for infraction", "Something new"]))


def _harmonized_stops():
    return pd.DataFrame(
        {
            "arrest_offense": [
                "VC 23152(A) DUI ALCOHOL (M)",
                "PC 148(A)(1) OBSTRUCT/ETC PUB OFCR/ETC (M),PC 647(F) DISORD CONDUCT:UI/DRUG (M)",
                None,
                "VC 14601.2(A) DRIV:SUSP/ETC LIC:DUI:VIO (M)",
                None,
            ],
            "citation_offense": [None, None, None, None, "BP 25620 POSS OPEN ALCOHOL:PUBLIC (I)"],
            "cite_release_offense": [None, None, "HS 11550 UNDER INFLUENCE CNTL SUB (M)", None, None],
            "actions_taken": [
                "Field sobriety test conducted| Handcuffed or flex cuffed",
                None,
                None,
                "Field sobriety test conducted",
                "Curbside detention",
            ],
        }
    )


def test_flag_impairment_reads_offenses_and_sobriety_tests():
    flags = flag_impairment(_harmonized_stops())
    assert list(flags["sobriety_test"]) == [True, False, False, True, False]
    assert list(flags["impairment_offense"]) == [True, True, True, False, False]
    assert list(flags["impairment_related"]) == [True, True, True, True, False]


def test_flag_impairment_ignores_lookalike_offenses():
    flags = flag_impairment(_harmonized_stops())
    assert not flags.loc[3, "impairment_offense"]
    assert not flags.loc[4, "impairment_related"]


def test_rate_with_ci_counts_and_matches_scipy():
    df = pd.DataFrame({"group": ["a"] * 40 + ["b"] * 10, "force": [True] * 4 + [False] * 36 + [False] * 10})
    out = rate_with_ci(df, "force", "group")
    assert list(out["n"]) == [40, 10]
    assert list(out["events"]) == [4, 0]
    assert out.loc["a", "rate"] == pytest.approx(0.1)
    for group, k, n in [("a", 4, 40), ("b", 0, 10)]:
        expected = stats.binomtest(k, n).proportion_ci(method="wilson")
        assert out.loc[group, "ci_low"] == pytest.approx(expected.low)
        assert out.loc[group, "ci_high"] == pytest.approx(expected.high)


def test_rate_with_ci_keeps_category_order():
    groups = pd.Categorical(["low", "high", "low"], categories=["high", "low"], ordered=True)
    out = rate_with_ci(pd.DataFrame({"g": groups, "f": [True, False, False]}), "f", "g")
    assert list(out.index) == ["high", "low"]


# Tests for geographic processing of use-of-force records.

@pytest.mark.parametrize("name, expected", [
    ("  Telegraph   Avenue  ", "TELEGRAPH AVE"),
    ("Shattuck Pl.", "SHATTUCK PL"),
    ("Shattuck Square", "SHATTUCK SQ"),
    ("Martin Luther King Jr Way", "M L KING JR WAY"),
    ("Martin Luther King", "M L KING JR"),
    ("MLK", "M L KING JR"),
    ("M L KING JR WAY", "M L KING JR WAY"),
    ("The Alameda", "THE ALAMEDA"),
    ("", None),
    (None, None),
    (float("nan"), None),
])
def test_normalize_street_name(name, expected):
    assert normalize_street_name(name) == expected


@pytest.mark.parametrize("address, expected", [
    ("2100 Block of Martin Luther King Jr", (2100, "M L KING JR")),
    ("2600 Block of Telegraph Ave.", (2600, "TELEGRAPH AVE")),
    ("2300 Block of Dwight Way#2", (2300, "DWIGHT WAY")),
    ("2300 Block of Block of Dana", (2300, "DANA")),
    ("1300 Block of block of Russell Street", (1300, "RUSSELL ST")),
    ("400 Block of Gilman Street, California, United", (400, "GILMAN ST")),
    ("1700 Block of Walnut Street - (IFO)", (1700, "WALNUT ST")),
    ("2100 Block of Shattuck", (2100, "SHATTUCK")),
    ("2100 Block of Shattuck Avenue", (2100, "SHATTUCK AVE")),
    ("2100 Block of Shattuck Place", (2100, "SHATTUCK PL")),
    ("MLK/Haste St", None),
    ("Telegraph Avenue and Durant Avenue", None),
    ("", None),
    (None, None),
])
def test_parse_block_address(address, expected):
    assert parse_block_address(address) == expected


@pytest.fixture
def synthetic_geography():
    """Two adjacent beats with unique, ambiguous and unmatched blocks."""
    beats = gpd.GeoDataFrame(
        {"Sector": ["1", "2"]},
        geometry=[
            box(0, 0, 1, 1),
            box(1, 0, 2, 1),
        ],
        crs="EPSG:4326",
    )

    addresses = pd.DataFrame({
        "OBJECTID": range(1, 11),
        "StreetNumber": [
            110, 120, 130, 210, 220,
            310, 320, 410, 510, 610,
        ],
        "StreetName": ["SHATTUCK"] * 9 + ["THE ALAMEDA"],
        "StreetSuffix": [
            "AVE", "AVE", "PL", "AVE", "AVE",
            "AVE", "AVE", "AVE", "AVE", None,
        ],
        "lon": [
            0.25, 0.75, 1.5, 0.5, 1.5,
            0.5, 2.5, 2.5, 1.0, 0.5,
        ],
        "lat": [0.5] * 10,
    })

    return addresses, beats


def test_build_block_beat_lookup_preserves_suffixes(synthetic_geography):
    addresses, beats = synthetic_geography
    lookup = build_block_beat_lookup(addresses, beats)
    lookup = lookup.set_index(["block_number", "street_name"])

    # Explicit suffixes identify distinct streets.
    assert lookup.loc[(100, "SHATTUCK AVE"), "candidate_beats"] == ("1",)
    assert lookup.loc[(100, "SHATTUCK PL"), "candidate_beats"] == ("2",)

    # Omitting the suffix preserves both possible streets.
    assert lookup.loc[(100, "SHATTUCK"), "candidate_beats"] == ("1", "2")

    assert lookup.loc[(100, "SHATTUCK AVE"), "n_address_points"] == 2


def test_build_block_beat_lookup_handles_boundaries(synthetic_geography):
    addresses, beats = synthetic_geography
    lookup = build_block_beat_lookup(addresses, beats)
    lookup = lookup.set_index(["block_number", "street_name"])

    # Address points on opposite sides of a beat boundary.
    assert lookup.loc[(200, "SHATTUCK"), "candidate_beats"] == ("1", "2")

    # One address point outside the beat polygons.
    assert lookup.loc[(300, "SHATTUCK"), "candidate_beats"] == ("1",)
    assert lookup.loc[(300, "SHATTUCK"), "n_outside_points"] == 1

    # Entire block outside the beat polygons.
    assert lookup.loc[(400, "SHATTUCK"), "candidate_beats"] == ()

    # A single address point exactly on a shared boundary.
    assert lookup.loc[(500, "SHATTUCK"), "candidate_beats"] == ("1", "2")
    assert lookup.loc[(500, "SHATTUCK"), "n_address_points"] == 1


def test_build_block_beat_lookup_missing_suffix(synthetic_geography):
    addresses, beats = synthetic_geography
    lookup = build_block_beat_lookup(addresses, beats)

    row = lookup.loc[lookup["street_name"].eq("THE ALAMEDA")]

    assert len(row) == 1
    assert row.iloc[0]["candidate_beats"] == ("1",)
    assert row.iloc[0]["n_address_points"] == 1


def test_match_force_to_beats_statuses(synthetic_geography):
    addresses, beats = synthetic_geography
    lookup = build_block_beat_lookup(addresses, beats)

    subjects = pd.DataFrame({
        "incident_number": range(1, 11),
        "block_address": [
            "100 Block of Shattuck Avenue",
            "100 Block of Shattuck Place",
            "100 Block of Shattuck",
            "200 Block of Shattuck",
            "300 Block of Shattuck",
            "400 Block of Shattuck",
            "500 Block of Shattuck",
            "900 Block of Shattuck",
            "Shattuck and University",
            None,
        ],
    })

    matched = match_force_to_beats(subjects, lookup)

    assert list(matched["match_status"]) == [
        "Unique beat",
        "Unique beat",
        "Multiple beats",
        "Multiple beats",
        "Partial coverage",
        "Outside beats",
        "Multiple beats",
        "Unmatched block",
        "Nonstandard address",
        "Missing address",
    ]

    assert matched["beat"].iloc[:2].tolist() == ["1", "2"]
    assert matched["beat"].iloc[2:].isna().all()


def test_match_force_to_beats_preserves_subject_records(synthetic_geography):
    addresses, beats = synthetic_geography
    lookup = build_block_beat_lookup(addresses, beats)

    subjects = pd.DataFrame({
        "incident_number": [1, 1, 2],
        "subject_incident_number": [1, 2, 1],
        "block_address": ["100 Block of Shattuck Avenue"] * 3,
        "altered_state_group": ["Alcohol", "Drugs", "None detected"],
    })

    matched = match_force_to_beats(subjects, lookup)

    assert len(matched) == len(subjects)
    pd.testing.assert_frame_equal(matched[subjects.columns], subjects)
    assert list(matched["beat"]) == ["1", "1", "1"]
    assert "beat" not in subjects.columns


# Tests for temporal and demographic force-level analysis.

@pytest.fixture
def synthetic_force_levels():
    """Subject records with multiple force levels and missing values."""
    return pd.DataFrame({
        "incident_number": [1, 2, 3, 4, 4, 5, 6, 7, 8],
        "subject_incident_number": [1, 1, 1, 1, 2, None, 1, 1, 1],
        "n_subjects": [1, 1, 1, 2, 2, 1, 1, 1, 1],
        "race": [
            "Black", "Black", "White", "Black", "White",
            "Unknown", None, "White", "Black",
        ],
        "occurred_date": pd.to_datetime([
            "2022-01-01", "2022-06-01", "2023-01-01",
            "2023-02-01", "2023-02-01", "2023-03-01",
            "2024-01-01", None, "2024-02-01",
        ]),
        "incident_max_force_level": pd.array(
            [1, 3, 2, 4, 4, 2, 4, 1, None],
            dtype="Int64",
        ),
    })


def test_prepare_force_level_data_single_subject(synthetic_force_levels):
    out = prepare_force_level_data(synthetic_force_levels)

    assert list(out["incident_number"]) == [1, 2, 3, 6]
    assert out["n_subjects"].eq(1).all()
    assert out["subject_incident_number"].notna().all()


def test_prepare_force_level_data_all_subjects(synthetic_force_levels):
    out = prepare_force_level_data(
        synthetic_force_levels,
        single_subject_only=False,
    )

    assert list(out["incident_number"]) == [1, 2, 3, 4, 4, 5, 6]
    assert len(out) == 7


def test_prepare_force_level_data_year_and_high_force(synthetic_force_levels):
    out = prepare_force_level_data(synthetic_force_levels)

    assert list(out["year"]) == [2022, 2022, 2023, 2024]
    assert list(out["high_force"]) == [False, True, False, True]
    assert out["high_force"].dtype == bool


def test_prepare_force_level_data_missing_values(synthetic_force_levels):
    out = prepare_force_level_data(
        synthetic_force_levels,
        single_subject_only=False,
    )

    assert out["occurred_date"].notna().all()
    assert out["incident_max_force_level"].notna().all()
    assert out["race"].notna().all()

    assert out.loc[
        out["incident_number"].eq(5), "race"
    ].iloc[0] == "Unknown"

    assert out.loc[
        out["incident_number"].eq(6), "race"
    ].iloc[0] == "Missing"


def test_prepare_force_level_data_invalid_level(synthetic_force_levels):
    raw = synthetic_force_levels.copy()
    raw.loc[0, "incident_max_force_level"] = 5

    with pytest.raises(ValueError, match="Unexpected incident force level"):
        prepare_force_level_data(raw)


def test_prepare_force_level_data_preserves_input(synthetic_force_levels):
    original = synthetic_force_levels.copy(deep=True)

    prepare_force_level_data(synthetic_force_levels)

    pd.testing.assert_frame_equal(synthetic_force_levels, original)


def test_summarize_force_levels_counts(synthetic_force_levels):
    prepared = prepare_force_level_data(synthetic_force_levels)
    summary = summarize_force_levels(prepared, "race")

    black = summary.loc[summary["race"].eq("Black")]

    assert list(black["force_level"]) == [1, 2, 3, 4]
    assert list(black["count"]) == [1, 0, 1, 0]
    assert list(black["n"]) == [2, 2, 2, 2]

    assert list(black["proportion"]) == pytest.approx(
        [0.5, 0.0, 0.5, 0.0]
    )


def test_summarize_force_levels_multiple_groups(synthetic_force_levels):
    prepared = prepare_force_level_data(synthetic_force_levels)
    summary = summarize_force_levels(prepared, ["race", "year"])

    groups = summary.groupby(["race", "year"])

    assert groups.ngroups == 3
    assert groups.size().eq(4).all()
    assert summary["count"].sum() == len(prepared)

    assert list(groups["proportion"].sum()) == pytest.approx(
        [1.0, 1.0, 1.0]
    )


def test_summarize_force_levels_empty_data(synthetic_force_levels):
    with pytest.raises(ValueError, match="empty dataset"):
        summarize_force_levels(
            synthetic_force_levels.iloc[:0],
            "race",
        )


@pytest.mark.parametrize("level", [0, 5, None])
def test_summarize_force_levels_invalid_levels(level):
    data = pd.DataFrame({
        "race": ["Black", "White"],
        "incident_max_force_level": [1, level],
    })

    with pytest.raises(ValueError, match="Missing or invalid"):
        summarize_force_levels(data, "race")
