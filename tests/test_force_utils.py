"""Unit tests for src/force_utils.py (run with: pytest)."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from force_utils import (  # noqa: E402
    classify_stop_outcome,
    clean_use_of_force,
    collapse_force_to_subject,
    flag_impairment,
    harmonize_stop_persons,
    rate_with_ci,
    stop_force_flags,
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
