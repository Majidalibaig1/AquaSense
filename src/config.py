"""Shared settings: paths, study period, parameters and accepted units."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

START_DATE = "2021-01-01"
END_DATE = "2025-12-31"
ORGANIZATIONS = {"virginia": "21VASWCB", "indiana": "INSTOR_WQX"}

# EPA 2012 recreational criteria, Recommendation 1 statistical threshold value.
ECOLI_THRESHOLD = 410.0
ECOLI_NAME = "Escherichia coli"
ECOLI_UNITS = {"cfu/100mL", "MPN/100mL"}

# WQP characteristic name -> column name in the processed table.
FEATURES = {
    "Temperature, water": "temperature_c",
    "pH": "ph",
    "Dissolved oxygen (DO)": "dissolved_oxygen_mgl",
    "Specific conductance": "conductance_uscm",
    "Turbidity": "turbidity_ntu",
    "Total suspended solids": "tss_mgl",
    "Total dissolved solids": "tds_mgl",
    "Hardness, Ca, Mg": "hardness_mgl",
    "Chloride": "chloride_mgl",
    "Sulfate": "sulfate_mgl",
    "Nitrate": "nitrate_mgl",
}
CORE_FEATURES = ["temperature_c", "ph", "dissolved_oxygen_mgl", "conductance_uscm"]

# Accepted unit (lower case) -> function converting to the column's unit.
# A unit that is not listed is dropped and counted, never guessed.
_same = lambda v: v
UNIT_CONVERSIONS = {
    "temperature_c": {"deg c": _same, "deg f": lambda v: (v - 32) * 5 / 9},
    "ph": {"none": _same, "std units": _same, "": _same},
    "dissolved_oxygen_mgl": {"mg/l": _same},  # percent saturation is not accepted
    "conductance_uscm": {"us/cm": _same, "us/cm @25c": _same, "umho/cm": _same,
                         "ms/cm": lambda v: v * 1000},
    "turbidity_ntu": {"ntu": _same, "fnu": _same, "ntru": _same},
    **{c: {"mg/l": _same, "ug/l": lambda v: v / 1000, "g/l": lambda v: v * 1000}
       for c in ["tss_mgl", "tds_mgl", "chloride_mgl", "sulfate_mgl"]},
    "hardness_mgl": {"mg/l": _same, "mg/l caco3": _same},
    "nitrate_mgl": {"mg/l": _same, "mg/l as n": _same},
}

NITRATE_AS_NO3_TO_N = 14.007 / 62.004  # molar mass ratio N / NO3

# Only values that cannot be real readings in the stated unit are removed; unusual ones are kept.
# Temperature: one Indiana project has readings labelled "deg C" that track the seasons in
# Fahrenheit (33-40 in January, 70-80 in July). Above 35 they are set to missing, not converted.
PHYSICAL_LIMITS = {
    "temperature_c": (-2, 35),
    "ph": (2, 12),  # one 12.60 equals that day's temperature, a typing error; real acid sites reach 2.9
    "dissolved_oxygen_mgl": (0, 30),
    "conductance_uscm": (5, 100_000),  # below 5 is purer than rain, probably mS/cm mislabelled
    "tds_mgl": (0, 100_000),  # some Indiana mg/L values are labelled g/L
}

# Coastal stations whose median conductance exceeds about 1 part per thousand salinity.
# They are flagged and left out of the main analysis, which is about freshwater streams.
BRACKISH_MEDIAN_USCM = 2000
COASTAL_LONGITUDE = -77.5  # inland mine-drainage streams are salty but fresh, so they stay
LAST_DEVELOPMENT_YEAR = 2024
