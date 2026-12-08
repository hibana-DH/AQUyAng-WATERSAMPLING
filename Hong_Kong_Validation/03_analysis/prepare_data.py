"""Extract EPD observations / annual coordinates and HKO dates from frozen public files."""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA = ROOT / "01_raw", ROOT / "02_data"
YEARS = (2023, 2024, 2025)
NITRATE = "Nitrate-Nitrogen (mg/L)"


def save(table, name):
    table.to_csv(DATA / name, index=False, encoding="utf-8-sig", lineterminator="\n")


def coordinates(year):
    src = f"river_report_{year}.pdf"
    page = PdfReader(RAW / src).pages[41].extract_text()
    assert "WGS84" in page and "D - 2" in page and str(year) in page
    # The 2023 PDF text layer spaces TR13 and occasionally joins an E to the next station.
    page = re.sub(r"\bT\s+R\s+1\s+3\b", "TR13", page)
    page = re.sub(r'("\s*E)(?=[A-Z])', r"\1 ", page)
    dms = r"(\d+)°\s*(\d+)'\s*([\d.]+)\""
    pattern = re.compile(r"\b([A-Z]{1,5}\d+[A-Z]?)\s+" + dms + r"\s*N\s*" + dms + r"\s*E")

    def degrees(parts):
        d, m, s = map(float, parts)
        assert 0 <= m < 60 and 0 <= s < 60
        return d + m / 60 + s / 3600

    rows = []
    for match in pattern.finditer(page):
        station, *parts = match.groups()
        rows.append(dict(year=year, station=station, latitude=degrees(parts[:3]),
                         longitude=degrees(parts[3:]), original_location=match.group(),
                         source=src, pdf_page=42, appendix_page="D-2", datum="WGS84"))
    assert len(rows) * 2 == page.count("°"), f"Unparsed DMS records in {src}"
    frame = pd.DataFrame(rows)
    assert frame.station.is_unique and frame.latitude.between(22, 23).all()
    assert frame.longitude.between(113, 115).all()
    return frame


def chemistry(year):
    src = f"chemistry_{year}.csv"
    raw = pd.read_csv(RAW / src, dtype=str, keep_default_na=False)
    out = raw[["Water Control Zone", "River", "Station", "Dates", "Sample No", NITRATE]].copy()
    out.columns = ["zone", "river", "station", "date", "sample_no", "nitrate_raw"]
    out["date"] = pd.to_datetime(out.date, format="%Y-%m-%d")
    assert out.date.dt.year.eq(year).all()
    out["year"] = year
    out["month"] = out.date.dt.month
    out["source"] = src
    out["source_csv_row"] = np.arange(2, len(out) + 2)
    text = out.nitrate_raw.str.strip()
    missing = text.str.lower().isin(["", "null", "na", "n/a", "-"])
    number = text.str.extract(r"^(<?)\s*(\d+(?:\.\d*)?|\.\d+)$")
    assert (~number[1].isna() | missing).all(), "Unrecognized concentration qualifier"
    value = pd.to_numeric(number[1])
    out["below_limit"] = number[0].eq("<")
    out["reporting_limit_mgN_L"] = value.where(out.below_limit)
    for label, fraction in [("lower", 0.0), ("half", 0.5), ("upper", 1.0)]:
        out[f"nitrate_{label}_mgN_L"] = value.where(~out.below_limit, value * fraction)
    return out


def rainfall():
    rows = []
    for year in (2024, 2025):
        src = f"hko_daily_rain_{year}.csv"
        with (RAW / src).open(encoding="utf-8-sig") as f:
            for line_no, fields in enumerate(csv.reader(f), start=1):
                if len(fields) != 5 or fields[0] != str(year):
                    continue
                y, m, d, value, completeness = fields
                complete = completeness.strip() == "C"
                mm = (0.0 if value == "Trace" else float(value)) if complete else np.nan
                rows.append(dict(date=pd.Timestamp(int(y), int(m), int(d)), hko_rain_raw=value,
                                 hko_rain_mm=mm, hko_completeness=completeness, hko_source=src,
                                 hko_csv_row=line_no))
    frame = pd.DataFrame(rows).sort_values("date")
    days = pd.date_range("2024-01-01", "2025-12-31")
    assert pd.DatetimeIndex(frame.date).equals(days)
    frame["hko_prev3_mm"] = frame.hko_rain_mm.shift().rolling(3, min_periods=3).sum()
    return frame


def main():
    DATA.mkdir(exist_ok=True)
    for row in pd.read_csv(RAW / "source_manifest.csv").itertuples():
        assert hashlib.sha256((RAW / row.file).read_bytes()).hexdigest() == row.sha256, row.file
    observations = pd.concat([chemistry(y) for y in YEARS], ignore_index=True)
    coords = pd.concat([coordinates(y) for y in YEARS], ignore_index=True)
    identity = observations[["year", "station", "river", "zone"]].drop_duplicates()
    assert not identity.duplicated(["year", "station"]).any()
    common = set.intersection(*(set(identity.loc[identity.year.eq(y), "station"]) for y in YEARS))
    cross = identity.merge(coords, how="outer", on=["year", "station"], indicator=True)
    cross["common_station"] = cross.station.isin(common)
    # The River field distinguishes six channels of the Shing Mun River (Appendix A, A-1).
    shing_mun = {"Shing Mun Main Channel", "Siu Lek Yuen Nullah", "Fo Tan Nullah",
                 "Kwun Yam Shan Stream", "Tai Wai Nullah", "Tin Sum Nullah"}
    cross["report_watercourse"] = cross.river.mask(cross.river.isin(shing_mun), "Shing Mun River")
    cross.loc[cross.station.eq("TPR1"), "report_watercourse"] = "Tsui Ping River"
    cross["coordinate_match"] = cross.pop("_merge").astype(str).map({
        "both": "exact published station ID", "left_only": "chemistry ID only",
        "right_only": "annual-report ID only"})
    cross["exclusion_note"] = ""
    cross.loc[cross.station.eq("DB8"), "exclusion_note"] = "No 2025 chemistry; common-cohort exclusion"
    cross.loc[cross.station.eq("TSU3"), "exclusion_note"] = (
        "2025 chemistry only. Tsui Ping River is TPR1 in annual report; different ID, not merged.")
    cross.loc[cross.station.eq("TPR1"), "exclusion_note"] = (
        "Tsui Ping River report entry; chemistry uses TSU3; not merged or used in analysis.")
    assert cross.loc[cross.common_station, "latitude"].notna().all()
    changes = cross.groupby("station").agg(lat_n=("latitude", "nunique"), lon_n=("longitude", "nunique"),
                                           river_n=("river", "nunique"), zone_n=("zone", "nunique"))
    cross["published_coordinate_changes"] = cross.station.map(changes.lat_n.gt(1) | changes.lon_n.gt(1))
    cross["river_or_zone_label_changes"] = cross.station.map(changes.river_n.gt(1) | changes.zone_n.gt(1))
    cross = cross.sort_values(["year", "station"])
    save(cross, "station_crosswalk.csv")
    obs = observations.merge(cross[["year", "station", "latitude", "longitude", "report_watercourse", "common_station",
                                    "coordinate_match"]], on=["year", "station"], validate="many_to_one")
    obs = obs.sort_values(["date", "station", "sample_no"])
    rain = rainfall()
    weather_on_sample_dates = obs.loc[obs.year.eq(2025)].groupby("date", as_index=False).agg(
        all_stations=("station", "nunique"), common_stations=("common_station", "sum"))
    weather_on_sample_dates = weather_on_sample_dates.merge(rain, on="date", validate="one_to_one")
    assert weather_on_sample_dates[["hko_rain_mm", "hko_prev3_mm"]].notna().all().all()
    save(weather_on_sample_dates, "sampling_days_weather_2025.csv")
    save(obs, "nitrate_observations.csv")
    daily = obs.groupby(["year", "month", "station", "date"], as_index=False).agg(
        nitrate_half_mgN_L=("nitrate_half_mgN_L", "median"), nitrate_lower_mgN_L=("nitrate_lower_mgN_L", "median"),
        nitrate_upper_mgN_L=("nitrate_upper_mgN_L", "median"), censored_records=("below_limit", "sum"),
        n_records=("station", "size"))
    monthly = daily.groupby(["year", "month", "station"], as_index=False).agg(
        nitrate_half_mgN_L=("nitrate_half_mgN_L", "median"), nitrate_lower_mgN_L=("nitrate_lower_mgN_L", "median"),
        nitrate_upper_mgN_L=("nitrate_upper_mgN_L", "median"), censored_records=("censored_records", "sum"),
        first_date=("date", "min"), last_date=("date", "max"), n_dates=("date", "size"), n_records=("n_records", "sum"))
    monthly = monthly.merge(cross[["year", "station", "river", "zone", "report_watercourse", "latitude", "longitude", "common_station"]],
                            on=["year", "station"], how="left", validate="many_to_one")
    save(monthly, "station_months.csv")
    # This snapshot contains exactly one dated observation at every eligible station-month.
    # Expose the original chemistry and row locator alongside the values used in the replay.
    cohort = obs.loc[obs.common_station].copy()
    assert not cohort.duplicated(["year", "month", "station"]).any()
    cohort["calendar_quarter"] = (cohort.month - 1) // 3 + 1
    cohort["analysis_role"] = np.where(cohort.year < 2025, "training", "temporal_holdout")
    save(cohort, "HK_nitrate_analysis_cohort.csv")
    qc = []
    for year, g in obs.groupby("year"):
        year_months = monthly[monthly.year.eq(year)]
        c = g[g.common_station]
        qc.append(dict(year=year, raw_rows=len(g), station_dates=len(g.drop_duplicates(["station", "date"])),
                       duplicate_station_dates=g.duplicated(["station", "date"]).sum(),
                       stations=g.station.nunique(), river_labels=g.river.nunique(), common_stations=c.station.nunique(),
                       common_rows=len(c), common_rivers=c.river.nunique(), common_report_watercourses=c.report_watercourse.nunique(),
                       nitrate_missing=g.nitrate_half_mgN_L.isna().sum(),
                       below_limit=g.below_limit.sum(), common_below_limit=c.below_limit.sum(),
                       months_multiple_dates=int((year_months.n_dates > 1).sum()),
                       max_stations_on_one_day=g.groupby("date").station.nunique().max(),
                       coordinate_matched_rows=g.latitude.notna().sum()))
    save(pd.DataFrame(qc), "yearly_qc.csv")
    print(pd.DataFrame(qc).to_string(index=False))
    print("Station-coordinate discrepancies:", cross[cross.coordinate_match.ne("exact published station ID")]
          [["year", "station", "coordinate_match"]].to_dict("records"))
    print("Common station changes:", sorted(cross.loc[cross.common_station & (
        cross.published_coordinate_changes | cross.river_or_zone_label_changes), "station"].unique()))


if __name__ == "__main__":
    main()
