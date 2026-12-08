"""Helper functions for the use-of-force and stop-outcome analysis."""

from __future__ import annotations

import pandas as pd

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
