"""Download stream results from the Water Quality Portal in resumable chunks.

Usage:  python -m src.download_data [--workers 4]

Each half-month chunk is saved only when its row count equals the count the
server states in the response header, so a cut-off download is never kept.
Re-running the script fetches only missing chunks.
"""
import argparse
import calendar
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import pandas as pd
import requests

from src.config import ECOLI_NAME, END_DATE, FEATURES, ORGANIZATIONS, RAW_DIR, START_DATE

BASE = "https://www.waterqualitydata.us/data"
KEEP = [
    "OrganizationIdentifier", "ActivityIdentifier", "ActivityTypeCode", "ActivityMediaName",
    "ActivityStartDate", "ActivityStartTime/Time", "ProjectIdentifier",
    "MonitoringLocationIdentifier", "ResultIdentifier", "ResultDetectionConditionText",
    "CharacteristicName", "ResultSampleFractionText", "MethodSpeciationName",
    "ResultMeasureValue", "ResultMeasure/MeasureUnitCode", "MeasureQualifierCode",
    "ResultStatusIdentifier", "ResultValueTypeName", "ResultCommentText",
    "ResultAnalyticalMethod/MethodIdentifier", "DetectionQuantitationLimitTypeName",
    "DetectionQuantitationLimitMeasure/MeasureValue",
    "DetectionQuantitationLimitMeasure/MeasureUnitCode",
]


def half_months(start, end):
    """Return (first_day, last_day) pairs that cover start..end without overlap."""
    start, end = date.fromisoformat(start), date.fromisoformat(end)
    chunks = []
    for year in range(start.year, end.year + 1):
        for month in range(1, 13):
            last = calendar.monthrange(year, month)[1]
            for a, b in ((1, 15), (16, last)):
                lo, hi = max(date(year, month, a), start), min(date(year, month, b), end)
                if lo <= hi:
                    chunks.append((lo, hi))
    return chunks


def fetch_chunk(state, lo, hi, attempts=4):
    path = RAW_DIR / state / f"{lo}_{hi}.csv.gz"
    if path.exists():
        return f"{state} {lo} cached"
    params = {
        "organization": ORGANIZATIONS[state], "siteType": "Stream",
        "startDateLo": lo.strftime("%m-%d-%Y"), "startDateHi": hi.strftime("%m-%d-%Y"),
        "characteristicName": [ECOLI_NAME, *FEATURES],
        "mimeType": "csv", "zip": "no", "dataProfile": "resultPhysChem", "sorted": "no",
    }
    for attempt in range(1, attempts + 1):
        try:
            began = time.time()
            r = requests.get(f"{BASE}/Result/search", params=params, timeout=(20, 180))
            r.raise_for_status()
            expected = int(r.headers["Total-Result-Count"])
            if expected:
                df = pd.read_csv(io.BytesIO(r.content), dtype=str, keep_default_na=False)
            else:
                df = pd.DataFrame(columns=KEEP)
            if len(df) != expected:
                raise ValueError(f"incomplete: {len(df)} of {expected} rows")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            df[KEEP].to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)
            return f"{state} {lo} rows={expected} {time.time() - began:.0f}s"
        except (requests.RequestException, ValueError, KeyError) as err:
            if attempt == attempts:
                raise RuntimeError(f"{state} {lo}: {err}") from err
            time.sleep(5 * 2 ** attempt)


def fetch_stations(state):
    path = RAW_DIR / f"stations_{state}.csv"
    if path.exists():
        return
    r = requests.get(f"{BASE}/Station/search", timeout=(20, 180), params={
        "organization": ORGANIZATIONS[state], "siteType": "Stream",
        "characteristicName": ECOLI_NAME, "mimeType": "csv", "zip": "no", "sorted": "no"})
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content), dtype=str, keep_default_na=False)
    if len(df) != int(r.headers["Total-Site-Count"]):
        raise RuntimeError(f"incomplete station list for {state}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="keep low; public service")
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    args = parser.parse_args()
    jobs = [(s, lo, hi) for lo, hi in half_months(args.start, args.end) for s in ORGANIZATIONS]
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(fetch_chunk, *job) for job in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            try:
                print(f"[{n}/{len(jobs)}] {future.result()}", flush=True)
            except RuntimeError as err:
                failures.append(str(err))
                print(f"[{n}/{len(jobs)}] FAILED {err}", flush=True)
    for state in ORGANIZATIONS:
        fetch_stations(state)
    if failures:
        raise SystemExit(f"{len(failures)} chunk(s) failed; run again to retry them.")
    print("All chunks complete.")


if __name__ == "__main__":
    main()
