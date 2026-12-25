import itertools

import pandas as pd
import pytest

from src.data_preprocessing import build_table, flag_brackish
from src.download_data import KEEP, half_months

ids = itertools.count()


def row(name="Escherichia coli", value="100", unit="MPN/100mL", station="S1", **extra):
    base = dict.fromkeys(KEEP, "")
    base.update({"ActivityTypeCode": "Sample-Routine", "ActivityMediaName": "Water",
                 "ActivityStartDate": "2023-07-10", "MonitoringLocationIdentifier": station,
                 "ResultIdentifier": str(next(ids)), "CharacteristicName": name,
                 "ResultMeasureValue": value, "ResultMeasure/MeasureUnitCode": unit})
    return {**base, **extra}


def build(*rows):
    log = {}
    return build_table(pd.DataFrame(rows), log), log


BELOW = {"ResultDetectionConditionText": "Present Below Quantification Limit"}
ABOVE = {"ResultDetectionConditionText": "Present Above Quantification Limit"}


def limit(value, flag):
    return {**flag, "DetectionQuantitationLimitMeasure/MeasureValue": value}


@pytest.mark.parametrize("value, extra, expected", [
    ("410", {}, 0),                       # the threshold itself is not an exceedance
    ("411", {}, 1),
    ("", limit("1", BELOW), 0),
    ("", limit("2419.6", ABOVE), 1),
    (">2000", {}, 1),
    ("10", {"ResultCommentText": "Material analyzed for, but not detected."}, 0),
    ("900", {"ResultCommentText": "Sampled below bridge"}, 1),
    ("500", {"ResultCommentText": "Actual value not known, but known to be greater than value shown."}, 1),
])
def test_label(value, extra, expected):
    table, _ = build(row(value=value, **extra))
    assert table["exceeds_410"].tolist() == [expected]


@pytest.mark.parametrize("extra", [limit("200", ABOVE), limit("1000", BELOW)])
def test_undeterminable_label_is_dropped_and_counted(extra):
    table, log = build(row(value="", **extra))
    assert table.empty and log["station_days_unclear_label"] == 1


def test_replicates_use_geometric_mean():
    table, _ = build(row(value="100"), row(value="10000"))
    assert table["ecoli"].iloc[0] == pytest.approx(1000)
    assert table["n_ecoli"].iloc[0] == 2


def test_quality_control_and_wrong_units_are_excluded():
    table, log = build(row(value="50"), row(value="9000", unit="hours"),
                       row(value="9000", ActivityTypeCode="Quality Control Sample-Field Replicate"))
    assert table["exceeds_410"].tolist() == [0]
    assert log["ecoli_bad_unit"] == 1 and log["quality_control_rows"] == 1


@pytest.mark.parametrize("comment", ["Sample held beyond normal holding time.",
                                     "Sample beyond hold time. Analyte detected above MDL below RL."])
def test_late_tested_ecoli_is_excluded(comment):
    table, log = build(row(ResultCommentText=comment))
    assert table.empty and log["ecoli_held_too_long"] == 1


def test_fahrenheit_labelled_as_celsius_becomes_missing():
    table, log = build(row(), row("Temperature, water", "72", "deg C"))
    assert pd.isna(table["temperature_c"].iloc[0])
    assert log["feature_rows_impossible"] == {"temperature_c": 1}


def test_feature_units():
    table, log = build(
        row(), row("Temperature, water", "68", "deg F"), row("Specific conductance", "0.5", "mS/cm"),
        row("Dissolved oxygen (DO)", "95", "%"), row("pH", "15", "None"),
        row("Nitrate", "62.004", "mg/L", MethodSpeciationName="as NO3"))
    r = table.iloc[0]
    assert r["temperature_c"] == pytest.approx(20)
    assert r["conductance_uscm"] == pytest.approx(500)
    assert r["nitrate_mgl"] == pytest.approx(14.007)
    assert pd.isna(r["dissolved_oxygen_mgl"]) and pd.isna(r["ph"])
    assert log["feature_rows_impossible"] == {"ph": 1}


def test_features_from_another_station_do_not_leak_in():
    table, _ = build(row(), row("pH", "7", "None", station="S2"))
    assert table["station_id"].tolist() == ["S1"] and pd.isna(table["ph"].iloc[0])


def test_half_months_cover_every_day_once():
    chunks = half_months("2021-01-01", "2025-12-31")
    days = [d for a, b in chunks for d in pd.date_range(a, b)]
    assert days == list(pd.date_range("2021-01-01", "2025-12-31"))


def test_only_persistently_salty_coastal_stations_are_brackish():
    t = pd.DataFrame({"station_id": ["bay"] * 3 + ["road_salt"] * 3 + ["mine"] * 3,
                      "conductance_uscm": [4000, 5000, 300, 400, 9000, 350, 2800, 2900, 2700],
                      "longitude": [-76.0] * 6 + [-87.0] * 3})
    f = flag_brackish(t)
    assert f.groupby("station_id")["brackish"].all().to_dict() == {
        "bay": True, "mine": False, "road_salt": False}
