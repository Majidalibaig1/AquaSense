# Data

Data files are not committed. Rebuild them from the repository root:

```
python -m src.download_data        # one to two hours; safe to stop and rerun
python -m src.data_preprocessing
python -m src.quality_report
python -m src.eda
```

**Source:** Water Quality Portal (USGS, EPA, National Water Quality Monitoring Council),
https://doi.org/10.5066/P9QRKUVJ. Agencies: Virginia DEQ (`21VASWCB`) and Indiana (`INSTOR_WQX`).
I found no explicit data licence on the portal; cite the source and check its current terms.

- `raw/<state>/`: half-month chunks with selected columns, otherwise as served. Each chunk's row
  count is checked against the count reported by the server.
- `processed/<state>_station_days.parquet`: one row per station and date.

The portal is live and agencies revise records, so a later download may differ slightly.

## Processed columns

| Column | Meaning |
|---|---|
| `station_id`, `date` | Unit of analysis |
| `ecoli` | Geometric mean of that day's results, per 100 mL. Censored results use the reporting limit |
| `n_ecoli`, `ecoli_unit` | Number of results combined; cfu, MPN or mixed |
| `any_left`, `any_right` | A result was below or above a reporting limit |
| `exceeds_410` | **Target.** 1 if `ecoli` > 410 |
| `temperature_c` to `nitrate_mgl` | Median reading that day, in the unit named |
| `season_sin`, `season_cos` | Cyclic day of year |
| `brackish` | Persistently salty coastal station; left out of the main analysis |
| `huc8`, `latitude`, `longitude` | For maps and grouping only |

**Never use as model inputs:** `ecoli`, `n_ecoli`, `ecoli_unit`, `any_left`, `any_right`,
`station_id`, `brackish`, `huc8`, `latitude`, `longitude`.
