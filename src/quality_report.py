"""Write reports/phase2_data_quality.md from the processed tables.

Usage:  python -m src.quality_report
Every number in the report is computed here; none is typed by hand.
"""
import json

import pandas as pd

from src.config import CORE_FEATURES, END_DATE, FEATURES, PROCESSED_DIR, REPORTS_DIR, START_DATE

# Go/no-go limits fixed in the Phase 1 design, before the data were seen.
MIN_ROWS, MIN_COMPLETE, RATE_RANGE = 10_000, 0.90, (0.05, 0.50)
FEATURE_COLUMNS = list(FEATURES.values())


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy()])


DECISIONS = """## Cleaning decisions added in Phases 2 and 3

These were made after inspecting raw records and before any modelling.

- **Late *E. coli* tests removed.** Samples marked as held beyond the normal holding time are
  dropped, because bacteria grow or die in storage.
- **Temperatures above 35 C set to missing.** One Indiana project labels some Fahrenheit readings
  as Celsius: they run 33 to 40 in January and 70 to 80 in July. They are not converted, because a
  few low winter readings cannot be told apart.
- **Misread plates removed.** A few Indiana results carry the collector's note that they were
  misread.
- **Dissolved solids will not be a model input.** Virginia reports none for these samples, and
  some Indiana values have the wrong unit.
- **Non-detects in comments.** Virginia stores the detection limit as the value and explains this
  only in a comment. Those rows are treated as below the limit.
- **pH outside 2 to 12 and conductance below 5 uS/cm set to missing.** These are entry or unit
  errors. Repeated pH values near 3 at one station are consistent over years and are kept.
- **Brackish coastal stations flagged** (`brackish`): median conductance above 2,000 uS/cm near
  the coast. They stay in the table and are left out of the main analysis. Virginia sets the
  fresh/transition boundary by map, so this is a scope choice, not a legal classification.
- **Quality-control replicates and blanks removed.** Several routine results on one day are
  combined by geometric mean."""


def pct(x):
    return f"{100 * x:.1f}%"


def gates(t):
    rows = [("Usable station-days", f"{len(t):,}", f"at least {MIN_ROWS:,}", len(t) >= MIN_ROWS)]
    for c in CORE_FEATURES:
        share = t[c].notna().mean()
        rows.append((f"`{c}` complete", pct(share), f"at least {pct(MIN_COMPLETE)}",
                     share >= MIN_COMPLETE))
    rate = t["exceeds_410"].mean()
    rows.append(("Exceedance rate", pct(rate), f"{pct(RATE_RANGE[0])} to {pct(RATE_RANGE[1])}",
                 RATE_RANGE[0] <= rate <= RATE_RANGE[1]))
    out = pd.DataFrame(rows, columns=["Check", "Value", "Limit", "Result"])
    out["Result"] = out["Result"].map({True: "Pass", False: "**Fail**"})
    return out


def by_group(t, key, name):
    g = t.groupby(key).agg(n=("exceeds_410", "size"), stations=("station_id", "nunique"),
                           rate=("exceeds_410", "mean"),
                           **{c: (c, lambda s: s.notna().mean())
                              for c in [*CORE_FEATURES, "turbidity_ntu"]}).reset_index()
    for c in g.columns[3:]:
        g[c] = g[c].map(pct)
    return g.rename(columns={key.name if hasattr(key, "name") else key: name, "n": "Station-days",
                             "stations": "Stations", "rate": "Exceed 410"})


def section(state, t, log):
    core = t[CORE_FEATURES].notna().all(axis=1)
    per_station = t.groupby("station_id").size()
    dev, test = t[t["date"].dt.year <= 2024], t[t["date"].dt.year == 2025]
    unseen = ~test["station_id"].isin(dev["station_id"])
    facts = pd.DataFrame([
        ("Station-days", f"{len(t):,}"), ("Stations", f"{per_station.size:,}"),
        ("Dates", f"{t['date'].min():%Y-%m-%d} to {t['date'].max():%Y-%m-%d}"),
        ("Visits per station (median, max)", f"{per_station.median():.0f}, {per_station.max()}"),
        ("Exceedances", f"{t['exceeds_410'].sum():,} ({pct(t['exceeds_410'].mean())})"),
        ("All four core readings present", f"{core.sum():,} ({pct(core.mean())})"),
        ("Core readings and turbidity present",
         f"{(core & t['turbidity_ntu'].notna()).sum():,}"),
        ("Development rows, 2021 to 2024", f"{len(dev):,}"),
        ("Test rows, 2025", f"{len(test):,}"),
        ("2025 rows at stations unseen before", f"{unseen.sum():,}"),
        ("Results within 20% of 410",
         pct(t["ecoli"].between(410 * 0.8, 410 * 1.2).mean())),
        ("Missing coordinates", f"{t['latitude'].isna().sum():,}"),
    ], columns=["Item", "Value"])
    stats = t[FEATURE_COLUMNS].describe(percentiles=[.01, .5, .99]).T
    stats = pd.DataFrame({
        "Parameter": [f"`{c}`" for c in stats.index],
        "Present": [pct(t[c].notna().mean()) for c in stats.index],
        **{h: [("" if pd.isna(v) else f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}")
               for v in stats[c]]
           for h, c in [("Min", "min"), ("1%", "1%"), ("Median", "50%"), ("99%", "99%"),
                        ("Max", "max")]}})
    flat = [(k.replace("_", " "), json.dumps(v) if isinstance(v, dict) else f"{v:,}")
            for k, v in log.items()]
    unit = by_group(t, "ecoli_unit", "Unit")[["Unit", "Station-days", "Exceed 410"]]
    return "\n\n".join([
        f"## {state.title()}", md_table(facts),
        "### By year", md_table(by_group(t, t["date"].dt.year.rename("Year"), "Year")),
        "### By month", md_table(by_group(t, t["date"].dt.month.rename("Month"), "Month")),
        "### By *E. coli* unit", md_table(unit),
        "### Parameters", md_table(stats),
        "### Processing log", md_table(pd.DataFrame(flat, columns=["Step", "Count"]))])


def main():
    logs = json.loads((PROCESSED_DIR / "processing_log.json").read_text())
    tables = {s: pd.read_parquet(PROCESSED_DIR / f"{s}_station_days.parquet") for s in logs}
    checks = gates(tables["virginia"])
    passed = not checks["Result"].str.contains("Fail").any()
    text = "\n\n".join([
        "# AquaSense Phase 2: Data Quality Report",
        f"Generated by `python -m src.quality_report`. Study period: {START_DATE} to {END_DATE}. "
        "Source: Water Quality Portal, https://doi.org/10.5066/P9QRKUVJ. One row is one station "
        "on one date.",
        "## Go/no-go checks (Virginia, main dataset)",
        "**All checks passed.**" if passed else "**At least one check failed.**",
        md_table(checks), DECISIONS, *[section(s, t, logs[s]) for s, t in tables.items()]])
    (REPORTS_DIR / "phase2_data_quality.md").write_text(text + "\n", encoding="utf-8")
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
