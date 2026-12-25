"""Build one row per station and date from the raw Water Quality Portal chunks.

Usage:  python -m src.data_preprocessing

This step only standardises, filters and labels. Imputation, scaling and
feature selection belong in the model pipeline, fitted on training folds.
"""
import json

import numpy as np
import pandas as pd

from src.config import (BRACKISH_MEDIAN_USCM, COASTAL_LONGITUDE, ECOLI_NAME, ECOLI_THRESHOLD,
                        ECOLI_UNITS, FEATURES, LAST_DEVELOPMENT_YEAR, NITRATE_AS_NO3_TO_N,
                        ORGANIZATIONS, PHYSICAL_LIMITS, PROCESSED_DIR, RAW_DIR, UNIT_CONVERSIONS)

KEY = ["station_id", "date"]
UNIT = "ResultMeasure/MeasureUnitCode"
LIMIT = "DetectionQuantitationLimitMeasure/MeasureValue"
# Agencies flag censored results in a condition field, a comment, or a "<"/">" sign.
# Comments are free text ("sampled below bridge"), so only full phrases count there.
CONDITION_LEFT, CONDITION_RIGHT = r"below|not detected|non-detect", r"above"
COMMENT_LEFT = r"analyzed for, but not detected|known to be less than"
COMMENT_RIGHT = r"known to be greater than|too numerous to count"


def load_raw(state):
    files = sorted((RAW_DIR / state).glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No raw data for {state}; run python -m src.download_data")
    return pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                     ignore_index=True)


def clean_results(raw, log):
    """Drop repeats, quality-control samples and rejected results; parse values."""
    log["raw_rows"] = len(raw)
    df = raw.drop_duplicates("ResultIdentifier")
    log["duplicate_result_ids"] = len(raw) - len(df)
    qc = df["ActivityTypeCode"].str.startswith("Quality Control")
    log["quality_control_rows"] = int(qc.sum())
    rejected = ~qc & df["ResultStatusIdentifier"].str.lower().eq("rejected")
    log["rejected_rows"] = int(rejected.sum())
    not_water = ~qc & ~rejected & df["ActivityMediaName"].ne("Water")
    log["non_water_rows"] = int(not_water.sum())
    df = df[~qc & ~rejected & ~not_water].copy()

    df["station_id"] = df["MonitoringLocationIdentifier"]
    df["date"] = pd.to_datetime(df["ActivityStartDate"])
    df["unit"] = df[UNIT].str.strip()

    text = df["ResultMeasureValue"].str.strip()
    condition, comment = df["ResultDetectionConditionText"], df["ResultCommentText"]
    left = (text.str.startswith("<") | condition.str.contains(CONDITION_LEFT, case=False)
            | comment.str.contains(COMMENT_LEFT, case=False))
    right = (text.str.startswith(">") | condition.str.contains(CONDITION_RIGHT, case=False)
             | comment.str.contains(COMMENT_RIGHT, case=False))
    df["censor"] = np.select([left & right, left, right], ["unclear", "left", "right"], "none")
    df["value"] = pd.to_numeric(text.str.strip("<> ").str.replace(",", ""), errors="coerce")
    # A censored result with no value is represented by its reporting limit.
    use_limit = df["value"].isna() & df["censor"].isin(["left", "right"])
    df.loc[use_limit, "value"] = pd.to_numeric(df.loc[use_limit, LIMIT], errors="coerce")
    df.loc[use_limit & df["unit"].eq(""), "unit"] = (
        df["DetectionQuantitationLimitMeasure/MeasureUnitCode"].str.strip())
    return df


def label_ecoli(df, log):
    """Label each station-day, dropping those whose class cannot be determined."""
    e = df[df["CharacteristicName"].eq(ECOLI_NAME)]
    log["ecoli_results"] = len(e)
    ok_unit = e["unit"].isin(ECOLI_UNITS)
    log["ecoli_bad_unit"] = int((~ok_unit).sum())
    e = e[ok_unit]
    # Bacteria grow or die in storage, so late-tested samples are not reliable.
    late = e["ResultCommentText"].str.contains(r"beyond (?:normal )?hold(?:ing)? time", case=False)
    log["ecoli_held_too_long"] = int(late.sum())
    # The collector states in the record that these plates were misread.
    misread = ~late & e["ResultCommentText"].str.contains("new to reading the petri", case=False)
    log["ecoli_misread_by_collector"] = int(misread.sum())
    e = e[~late & ~misread]
    ok_value = e["value"].ge(0) & e["censor"].ne("unclear")
    log["ecoli_no_usable_value"] = int((~ok_value).sum())
    e = e[ok_value]
    log["ecoli_censoring"] = {k: int(v) for k, v in e["censor"].value_counts().items()}

    e = e.assign(log_value=np.log(e["value"].clip(lower=1)),  # a count of 0 is treated as 1
                 is_left=e["censor"].eq("left"), is_right=e["censor"].eq("right"))
    day = e.groupby(KEY).agg(ecoli=("log_value", "mean"), n_ecoli=("value", "size"),
                             any_left=("is_left", "any"), any_right=("is_right", "any"),
                             ecoli_unit=("unit", lambda u: u.iloc[0] if u.nunique() == 1 else "mixed"))
    # Rounding stops exp(log(410)) landing a hair above 410.
    day["ecoli"] = np.exp(day["ecoli"]).round(6)
    above = day["ecoli"].gt(ECOLI_THRESHOLD)
    # With left-censored values the mean is an upper bound, so only "not above" is certain.
    # With right-censored values it is a lower bound, so only "above" is certain.
    certain_1 = ~day["any_left"] & (above | (day["any_right"] & day["ecoli"].ge(ECOLI_THRESHOLD)))
    certain_0 = ~day["any_right"] & ~above
    day["exceeds_410"] = np.select([certain_1, certain_0], [1, 0], -1)
    log["station_days_with_ecoli"] = len(day)
    log["station_days_unclear_label"] = int(day["exceeds_410"].eq(-1).sum())
    log["station_days_with_replicates"] = int(day["n_ecoli"].gt(1).sum())
    return day[day["exceeds_410"].ge(0)]


def standardise_features(df, log):
    """Convert units and take the median per station-day for each parameter."""
    f = df[df["CharacteristicName"].isin(FEATURES)].copy()
    f["feature"] = f["CharacteristicName"].map(FEATURES)
    f["std"] = np.nan
    unit = f["unit"].str.lower()
    for feature, conversions in UNIT_CONVERSIONS.items():
        for name, convert in conversions.items():
            rows = f["feature"].eq(feature) & unit.eq(name)
            f.loc[rows, "std"] = convert(f.loc[rows, "value"])
    as_no3 = f["feature"].eq("nitrate_mgl") & f["MethodSpeciationName"].eq("as NO3")
    f.loc[as_no3, "std"] *= NITRATE_AS_NO3_TO_N

    dropped = f["std"].isna()
    log["feature_rows_unusable"] = {
        f"{a} [{b or 'no unit'}]": int(n)
        for (a, b), n in f[dropped].groupby(["feature", "unit"]).size().items()}
    low = f["feature"].map(lambda c: PHYSICAL_LIMITS.get(c, (0, np.inf))[0]).astype(float)
    high = f["feature"].map(lambda c: PHYSICAL_LIMITS.get(c, (0, np.inf))[1]).astype(float)
    impossible = ~dropped & ~f["std"].between(low, high)
    log["feature_rows_impossible"] = {k: int(v) for k, v in
                                      f.loc[impossible, "feature"].value_counts().items()}
    f = f[~dropped & ~impossible]
    return f.pivot_table(index=KEY, columns="feature", values="std", aggfunc="median"
                         ).reindex(columns=list(FEATURES.values()))


def add_stations(table, state):
    s = pd.read_csv(RAW_DIR / f"stations_{state}.csv", dtype=str)
    s = s.rename(columns={"MonitoringLocationIdentifier": "station_id",
                          "HUCEightDigitCode": "huc8", "LatitudeMeasure": "latitude",
                          "LongitudeMeasure": "longitude"})
    s[["latitude", "longitude"]] = s[["latitude", "longitude"]].apply(pd.to_numeric)
    s = s[["station_id", "huc8", "latitude", "longitude"]].drop_duplicates("station_id")
    return table.merge(s, on="station_id", how="left", validate="many_to_one")


def flag_brackish(table):
    """Mark persistently salty coastal stations, using input readings only."""
    median = table.groupby("station_id")["conductance_uscm"].transform("median")
    return table.assign(brackish=median.gt(BRACKISH_MEDIAN_USCM)
                        & table["longitude"].gt(COASTAL_LONGITUDE))


def load_analysis(state, development_only=True):
    """Freshwater rows; by default without the final test year, to keep it unseen."""
    t = pd.read_parquet(PROCESSED_DIR / f"{state}_station_days.parquet")
    t = t[~t["brackish"]]
    if development_only:
        t = t[t["date"].dt.year <= LAST_DEVELOPMENT_YEAR]
    return t.reset_index(drop=True)


def build_table(raw, log):
    df = clean_results(raw, log)
    table = label_ecoli(df, log).join(standardise_features(df, log), how="left").reset_index()
    angle = 2 * np.pi * table["date"].dt.day_of_year / 365.25
    return table.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    logs = {}
    for state in ORGANIZATIONS:
        logs[state] = {}
        table = flag_brackish(add_stations(build_table(load_raw(state), logs[state]), state))
        logs[state]["brackish_station_days"] = int(table["brackish"].sum())
        table.to_parquet(PROCESSED_DIR / f"{state}_station_days.parquet", index=False)
        print(state, table.shape, f"exceedance={table['exceeds_410'].mean():.3f}")
    (PROCESSED_DIR / "processing_log.json").write_text(json.dumps(logs, indent=2))


if __name__ == "__main__":
    main()
