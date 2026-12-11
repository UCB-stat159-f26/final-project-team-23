"""Helper functions for the use-of-force and stop-outcome analysis."""

from __future__ import annotations

import re

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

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


# Only actions recorded in both stop releases, so rates are comparable across
# years. 2024+ also lists weapons drawn or unholstered, which 2020-2023 did not.
FORCE_ACTION_PATTERNS = {
    "handcuffed": r"Handcuffed or flex cuffed",
    "physical_force": (
        r"Physical compliance tactics|Other physical or vehicle contact"
        r"|removed from vehicle by physical contact|Use of vehicle in apprehension"
        r"|canine bit or held"
    ),
    "weapon_force": (
        r"Firearm pointed|Firearm discharged|Impact projectile discharged"
        r"|impact weapon used|Chemical spray used|Electronic control device used"
    ),
}


def stop_force_flags(actions: pd.Series) -> pd.DataFrame:
    """Flag the force actions recorded for each person in the stop data.

    Parameters
    ----------
    actions : pandas.Series
        ``ActionsTaken`` (2020-2023) or ``ForceActionsTaken`` (2024+) text.

    Returns
    -------
    pandas.DataFrame
        Boolean columns ``handcuffed``, ``physical_force``, ``weapon_force``
        and ``force_beyond_handcuffs``, indexed like ``actions``.
    """
    text = actions.fillna("")
    flags = pd.DataFrame(
        {name: text.str.contains(pattern, case=False, regex=True)
         for name, pattern in FORCE_ACTION_PATTERNS.items()},
        index=actions.index,
    )
    flags["force_beyond_handcuffs"] = flags["physical_force"] | flags["weapon_force"]
    return flags


def harmonize_stop_persons(stops_2020_2023: pd.DataFrame, stops_2024: pd.DataFrame) -> pd.DataFrame:
    """Combine the two stop releases into one row per person per stop.

    Parameters
    ----------
    stops_2020_2023 : pandas.DataFrame
        Raw Stop Data (Oct 2020 - Dec 2023) CSV.
    stops_2024 : pandas.DataFrame
        Raw Stop Data (2024 - Current) CSV.

    Returns
    -------
    pandas.DataFrame
        ``stop_id``, ``person_num``, ``datetime``, ``stop_type``,
        ``call_for_service``, ``result_of_stop``, ``arrest_offense``,
        ``citation_offense``, ``cite_release_offense``, ``actions_taken``,
        ``source``, and the columns from ``stop_force_flags``.
    """
    older = pd.DataFrame(
        {
            "stop_id": stops_2020_2023["LEA_RecordID"],
            "person_num": stops_2020_2023["PersonNum"],
            "datetime": pd.to_datetime(
                stops_2020_2023["DateTimeOfStop"], format="%m/%d/%Y %H:%M", errors="coerce"
            ),
            "stop_type": stops_2020_2023["TypeOfStop"].str.strip(),
            "call_for_service": stops_2020_2023["RespToServiceCall"].str.strip().str.lower().eq("yes"),
            "result_of_stop": stops_2020_2023["ResultOfStop"],
            "arrest_offense": stops_2020_2023["CustodialArrestNoWarrant"],
            "citation_offense": stops_2020_2023["CitationForInfraction"],
            "cite_release_offense": stops_2020_2023["InFieldCiteAndRelease"],
            "actions_taken": stops_2020_2023["ActionsTaken"],
            "source": "2020-2023",
        }
    ).join(stop_force_flags(stops_2020_2023["ActionsTaken"]))

    # The 2024+ release splits actions into force and non-force columns.
    newer_actions = (
        stops_2024[["NonForceActionsTaken", "ForceActionsTaken"]]
        .apply(lambda row: "| ".join(row.dropna()), axis=1)
        .replace("", None)
    )
    newer = pd.DataFrame(
        {
            "stop_id": stops_2024["LEA_Record_ID"],
            "person_num": stops_2024["PersonNum"],
            "datetime": pd.to_datetime(
                stops_2024["StopDate"].astype(str) + " " + stops_2024["StopTime"].astype(str),
                format="%m/%d/%Y %H:%M",
                errors="coerce",
            ),
            "stop_type": stops_2024["TypeOfStopDesc"]
            .str.strip()
            .str.removesuffix(" Stop")
            .replace({"Vehicular": "Vehicle"}),
            "call_for_service": stops_2024["CallForService"].str.strip().str.upper().eq("Y"),
            "result_of_stop": stops_2024["ResultOfStop"],
            "arrest_offense": stops_2024["CustodialArrestNoWarrantOffense"],
            "citation_offense": stops_2024["CitationForInfractionOffense"],
            "cite_release_offense": stops_2024["InfieldCiteRelOffense"],
            "actions_taken": newer_actions,
            "source": "2024+",
        }
    ).join(stop_force_flags(stops_2024["ForceActionsTaken"]))

    return pd.concat([older, newer], ignore_index=True)


# Most serious first: a stop with several results takes the first match.
STOP_OUTCOME_PATTERNS = {
    "Custodial arrest, no warrant": r"Custodial arrest without warrant",
    "Custodial arrest, warrant": r"Custodial arrest pursuant to outstanding warrant",
    "Psychiatric hold": r"Psychiatric hold",
    "Cite and release": r"In-field cite and release",
    "Citation": r"Citation for infraction",
    "Warning": r"warning",
    "No enforcement action": (
        r"No action|Field interview card|Noncriminal transport|Contacted parent"
    ),
}


def classify_stop_outcome(result_of_stop: pd.Series) -> pd.Series:
    """Assign each person-stop its most serious result.

    Parameters
    ----------
    result_of_stop : pandas.Series
        ``result_of_stop`` from ``harmonize_stop_persons``.

    Returns
    -------
    pandas.Series
        Ordered categorical with the keys of ``STOP_OUTCOME_PATTERNS``.

    Raises
    ------
    ValueError
        If a result matches none of ``STOP_OUTCOME_PATTERNS``.
    """
    text = result_of_stop.fillna("")
    matches = pd.DataFrame(
        {outcome: text.str.contains(pattern, case=False, regex=True)
         for outcome, pattern in STOP_OUTCOME_PATTERNS.items()}
    )
    unmatched = text[~matches.any(axis=1)]
    if not unmatched.empty:
        raise ValueError(f"Unrecognized result(s) of stop: {sorted(unmatched.unique())}")
    return pd.Series(
        pd.Categorical(matches.idxmax(axis=1), categories=list(STOP_OUTCOME_PATTERNS), ordered=True),
        index=result_of_stop.index,
        name="stop_outcome",
    )


# Offenses where the person stopped was impaired: DUI (incl. under 21),
# public intoxication, and being under the influence of a controlled substance.
IMPAIRMENT_OFFENSE_PATTERN = (
    r"\bVC 2315[234]\b|\bVC 23140\b|\bVC 23136\b|\bPC 647\(F\)|\bHS 11550\b"
)
OFFENSE_COLUMNS = ["arrest_offense", "citation_offense", "cite_release_offense"]


def flag_impairment(stops: pd.DataFrame) -> pd.DataFrame:
    """Flag person-stops with signs of alcohol or drug impairment.

    Parameters
    ----------
    stops : pandas.DataFrame
        Output of ``harmonize_stop_persons``.

    Returns
    -------
    pandas.DataFrame
        Boolean columns ``sobriety_test``, ``impairment_offense`` and
        ``impairment_related`` (either), indexed like ``stops``.
    """
    offenses = stops[OFFENSE_COLUMNS].fillna("").agg(" | ".join, axis=1)
    flags = pd.DataFrame(
        {
            "sobriety_test": stops["actions_taken"].str.contains(
                "Field sobriety test", case=False, na=False
            ),
            "impairment_offense": offenses.str.contains(
                IMPAIRMENT_OFFENSE_PATTERN, case=False, regex=True
            ),
        },
        index=stops.index,
    )
    flags["impairment_related"] = flags["sobriety_test"] | flags["impairment_offense"]
    return flags


def rate_with_ci(
    df: pd.DataFrame, flag: str, by: str | list[str], confidence: float = 0.95
) -> pd.DataFrame:
    """Rate of a boolean column per group, with a Wilson confidence interval.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with the flag and grouping columns.
    flag : str
        Boolean column to take the rate of.
    by : str or list of str
        Column(s) to group by.
    confidence : float
        Confidence level of the interval.

    Returns
    -------
    pandas.DataFrame
        One row per group with ``n``, ``events``, ``rate``, ``ci_low`` and
        ``ci_high``.
    """
    out = df.groupby(by, observed=True)[flag].agg(n="size", events="sum")
    n, p = out["n"], out["events"] / out["n"]
    z = stats.norm.ppf(0.5 + confidence / 2)
    # Wilson interval: stays within [0, 1] and is accurate for rare events.
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half_width = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return out.assign(rate=p, ci_low=center - half_width, ci_high=center + half_width)


# Geographic processing for use-of-force records.
STREET_SUFFIXES = {
    "STREET": "ST",
    "AVENUE": "AVE",
    "ROAD": "RD",
    "BOULEVARD": "BLVD",
    "DRIVE": "DR",
    "PLACE": "PL",
    "COURT": "CT",
    "LANE": "LN",
    "TERRACE": "TER",
    "CRESCENT": "CRES",
    "CIRCLE": "CIR",
    "HIGHWAY": "HWY",
    "SQUARE": "SQ",
}

STREET_ALIASES = {
    "MARTIN LUTHER KING JR": "M L KING JR",
    "MARTIN LUTHER KING": "M L KING JR",
    "MLK": "M L KING JR",
    "MLK JR": "M L KING JR",
}


def normalize_street_name(name: str | None) -> str | None:
    """Standardize a street name for geographic matching.

    Parameters
    ----------
    name : str or None
        Street name, optionally including a street suffix.

    Returns
    -------
    str or None
        Normalized street name with standardized capitalization,
        whitespace, suffixes and known aliases. Missing or empty
        names return None.
    """
    if pd.isna(name):
        return None

    name = re.sub(r"\s+", " ", name.upper().replace(".", "")).strip()

    if not name:
        return None

    words = name.split()
    suffix = ""

    valid_suffixes = set(STREET_SUFFIXES.values()) | {"WAY", "WALK", "PATH"}

    last_word = STREET_SUFFIXES.get(words[-1], words[-1])
    if len(words) > 1 and last_word in valid_suffixes:
        suffix = last_word
        words = words[:-1]

    street = " ".join(words)
    street = STREET_ALIASES.get(street, street)

    return f"{street} {suffix}".strip()


def parse_block_address(address: str | None) -> tuple[int, str] | None:
    """Extract a block number and normalized street name.

    Parameters
    ----------
    address : str or None
        Reported use-of-force location, such as
        "2100 Block of Shattuck".

    Returns
    -------
    tuple of int and str, or None
        Block number and normalized street name. Missing locations
        and locations not in block-address format return None.
    """
    if pd.isna(address):
        return None

    match = re.fullmatch(
        r"\s*(\d+)\s+(?:block of\s+)+(.+?)\s*",
        address,
        flags=re.IGNORECASE,
    )

    if match is None:
        return None

    block = int(match.group(1))
    street = match.group(2)

    # Remove location annotations that are not part of the street name.
    street = re.sub(r"\s*#\s*\d+$", "", street)
    street = re.sub(r"\s*-?\s*\(IFO\)$", "", street, flags=re.IGNORECASE)
    street = re.sub(
        r",\s*California(?:,\s*United(?: States)?)?$",
        "",
        street,
        flags=re.IGNORECASE,
    )

    street = normalize_street_name(street)

    if street is None:
        return None

    return block, street


def build_block_beat_lookup(
    addresses: pd.DataFrame,
    beats: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Identify candidate police beats for each street block.

    Parameters
    ----------
    addresses : pandas.DataFrame
        Official Berkeley GIS address records containing OBJECTID,
        StreetNumber, StreetName, StreetSuffix, lon and lat.
    beats : geopandas.GeoDataFrame
        Police beat boundaries containing Sector and geometry.

    Returns
    -------
    pandas.DataFrame
        One row per block number and normalized street name, with
        candidate beats, number of address points, and number of
        address points outside all beat boundaries.
        Street names are indexed both with and without suffixes.
    """
    points = gpd.GeoDataFrame(
        addresses.copy(),
        geometry=gpd.points_from_xy(
            addresses["lon"], addresses["lat"]
        ),
        crs="EPSG:4326",
    )

    joined = gpd.sjoin(
        points,
        beats[["Sector", "geometry"]].to_crs(points.crs),
        how="left",
        predicate="intersects",
    )

    joined["block_number"] = joined["StreetNumber"] // 100 * 100
    joined["street_name"] = joined["StreetName"].map(
        normalize_street_name
    )
    joined["outside_beat"] = joined["Sector"].isna()

    # Index full street names separately to preserve suffix distinctions.
    full_names = joined.copy()
    full_names["street_name"] = (
        joined["StreetName"] + " "
        + joined["StreetSuffix"].fillna("")
    ).map(normalize_street_name)

    # Avoid duplicating entries for streets without suffixes.
    full_names = full_names.loc[
        full_names["street_name"].ne(joined["street_name"])
    ]

    indexed = pd.concat([joined, full_names], ignore_index=True)

    return (
        indexed.groupby(["block_number", "street_name"])
        .agg(
            candidate_beats=(
                "Sector",
                lambda s: tuple(sorted(s.dropna().astype(str).unique())),
            ),
            n_address_points=("OBJECTID", "nunique"),
            n_outside_points=("outside_beat", "sum"),
        )
        .reset_index()
    )


def match_force_to_beats(
    subjects: pd.DataFrame,
    lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Match reported use-of-force block addresses to police beats.

    Parameters
    ----------
    subjects : pandas.DataFrame
        Subject-incident records containing block_address.
    lookup : pandas.DataFrame
        Output of build_block_beat_lookup.

    Returns
    -------
    pandas.DataFrame
        Original subject-incident records with normalized address
        components, candidate beats, address point counts,
        match status and assigned beat. A beat is assigned only
        when all matching address points fall within one beat.
    """
    df = subjects.copy()

    parsed = df["block_address"].map(parse_block_address)

    df["block_number"] = pd.array(
        [p[0] if p is not None else None for p in parsed],
        dtype="Int64",
    )
    df["street_name"] = [
        p[1] if p is not None else None for p in parsed
    ]

    df = df.merge(
        lookup,
        on=["block_number", "street_name"],
        how="left",
        validate="many_to_one",
    )

    df["candidate_beats"] = df["candidate_beats"].map(
        lambda x: x if isinstance(x, tuple) else ()
    )
    df["n_candidate_beats"] = df["candidate_beats"].map(len)

    for col in ["n_address_points", "n_outside_points"]:
        df[col] = df[col].fillna(0).astype(int)

    df["match_status"] = "Unmatched block"

    df.loc[df["block_number"].isna(),
           "match_status"] = "Nonstandard address"

    df.loc[df["block_address"].isna(),
           "match_status"] = "Missing address"

    df.loc[
        df["n_address_points"].gt(0)
        & df["n_candidate_beats"].eq(0),
        "match_status",
    ] = "Outside beats"

    df.loc[
        df["n_candidate_beats"].eq(1)
        & df["n_outside_points"].gt(0),
        "match_status",
    ] = "Partial coverage"

    df.loc[
        df["n_candidate_beats"].gt(1),
        "match_status",
    ] = "Multiple beats"

    df.loc[
        df["n_candidate_beats"].eq(1)
        & df["n_outside_points"].eq(0),
        "match_status",
    ] = "Unique beat"

    df["beat"] = [
        candidates[0] if status == "Unique beat" else None
        for candidates, status in zip(
            df["candidate_beats"], df["match_status"]
        )
    ]

    return df


# Temporal and demographic analysis of use-of-force levels.

FORCE_LEVELS = [1, 2, 3, 4]


def prepare_force_level_data(
    subjects: pd.DataFrame,
    single_subject_only: bool = True,
) -> pd.DataFrame:
    """Prepare subject-incident records for force-level analysis.

    Parameters
    ----------
    subjects : pandas.DataFrame
        Output of collapse_force_to_subject.
    single_subject_only : bool, default True
        Restrict the analysis to identified single-subject incidents
        to avoid attributing incident-level force to individual
        subjects in multi-subject incidents.

    Returns
    -------
    pandas.DataFrame
        Eligible subject-incident records with valid dates and force
        levels, a calendar year, and a boolean high_force indicator
        for incidents involving Level 3 or Level 4 force.
        Missing race values are retained as a separate category.

    Raises
    ------
    ValueError
        If a nonmissing incident force level is outside Levels 1-4.
    """
    df = subjects.copy()

    levels = df["incident_max_force_level"].dropna()
    if not levels.isin(FORCE_LEVELS).all():
        raise ValueError("Unexpected incident force level.")

    if single_subject_only:
        df = df.loc[
            df["n_subjects"].eq(1)
            & df["subject_incident_number"].notna()
        ].copy()

    df = df.dropna(
        subset=["occurred_date", "incident_max_force_level"]
    ).copy()

    df["year"] = df["occurred_date"].dt.year
    df["race"] = df["race"].fillna("Missing")
    df["high_force"] = df["incident_max_force_level"].ge(3).astype(bool)

    return df


def summarize_force_levels(
    df: pd.DataFrame,
    by: str | list[str],
) -> pd.DataFrame:
    """Calculate force-level distributions within specified groups.

    Parameters
    ----------
    df : pandas.DataFrame
        Prepared force data containing incident_max_force_level.
    by : str or list of str
        Columns defining the comparison groups, such as race,
        year, or a combination of both.

    Returns
    -------
    pandas.DataFrame
        Long-format table containing grouping columns, force_level,
        count, n and proportion. All four force levels are retained
        within each observed group, including levels with zero counts.

    Raises
    ------
    ValueError
        If the input is empty or contains missing or invalid
        incident force levels.
    """
    if df.empty:
        raise ValueError("Cannot summarize an empty dataset.")

    if not df["incident_max_force_level"].isin(FORCE_LEVELS).all():
        raise ValueError("Missing or invalid incident force level.")

    groups = [by] if isinstance(by, str) else list(by)

    counts = (
        df.groupby(
            groups + ["incident_max_force_level"],
            observed=True,
            dropna=False,
        )
        .size()
        .unstack(fill_value=0)
        .reindex(columns=FORCE_LEVELS, fill_value=0)
    )

    counts["n"] = counts.sum(axis=1)

    summary = counts.reset_index().melt(
        id_vars=groups + ["n"],
        value_vars=FORCE_LEVELS,
        var_name="force_level",
        value_name="count",
    )

    summary["force_level"] = summary["force_level"].astype(int)
    summary["proportion"] = summary["count"] / summary["n"]

    return summary.sort_values(
        groups + ["force_level"]
    ).reset_index(drop=True)
