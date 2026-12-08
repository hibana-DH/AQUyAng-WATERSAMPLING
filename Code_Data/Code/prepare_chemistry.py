"""Check laboratory records and reconstruct site-level chemical inputs."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"


def main():
    records = pd.read_csv(DATA / "OriginalProcessed/chemistry_master_long.csv")
    sources = {}
    for name, sheets, coordinate_column in [
        ("1_ICP数据(2)_cleaned.xlsx", [("Sheet1", 2023), ("Sheet2", 2024)], 0),
        ("1_TOC改_cleaned.xlsx", [("2023年", 2023), ("2024年", 2024)], 1),
        ("ph_cleaned.xlsx", [("2023年", 2023), ("2024年", 2024)], 0),
        ("三维荧光光谱分析(2)_cleaned.xlsx", [("2023", 2023), ("2024", 2024)], 0),
    ]:
        for sheet, year in sheets:
            frame = pd.read_excel(DATA / "LaboratoryRecords" / name,
                                  sheet_name=sheet, header=None)
            for _, values in frame.iterrows():
                key = name, year, str(values.iloc[coordinate_column])
                sources.setdefault(key, []).append(values.tolist())
    columns = dict(zip(("As", "Cd", "Co", "Cr", "Cu", "Ni", "Pb", "V", "Zn"),
                       range(1, 10)))
    columns.update(TOC=2, TC=3, IC=4, pH_primary=1,
                   pH_replicate_1=2, pH_replicate_2=3, pH_replicate_3=4)
    checked = 0
    for row in records.itertuples():
        values = sources[(row.source_file, row.sampling_year, str(row.coordinate_raw))]
        column = columns.get(row.analyte)
        if column is None:
            continue
        parsed = []
        for cells in values:
            try:
                parsed.append(float(re.sub("[Hh]", "", str(cells[column]).replace(" ", ""))))
            except (ValueError, TypeError, IndexError):
                parsed.append(np.nan)
        if not any((pd.isna(v) and pd.isna(row.value)) or
                   (np.isfinite(v) and np.isfinite(row.value) and
                    abs(v - row.value) < 1e-10) for v in parsed):
            raise ValueError(f"Worksheet mismatch for long-table row {row.Index + 1}")
        checked += 1

    water = records.loc[records.spatial_point_id.notna() &
                        records.value.notna() & records.matrix.eq("water")].copy()
    water["variable"] = water.modality + "_" + water.analyte
    keys = ["spatial_point_id", "sampling_year"]
    values = water.pivot_table(index=keys, columns="variable", values="value",
                              aggfunc="median")
    flags = water.pivot_table(index=keys, columns="variable", values="h_flag",
                             aggfunc="max")
    metals = ["ICP_" + name for name in
              ("As", "Cd", "Co", "Cr", "Cu", "Ni", "Pb", "V", "Zn")]
    rebuilt = pd.DataFrame(index=values.index)
    rebuilt["metal_burden_raw"] = np.log1p(
        values[metals].where(flags[metals].eq(0)).clip(lower=0)).mean(axis=1)
    for source, name in (("TOC_TOC", "toc_positive"),
                         ("TOC_TC", "tc_positive"), ("TOC_IC", "ic_positive")):
        rebuilt[name] = values[source].where(values[source].ge(0))
    rebuilt["ph_deviation"] = abs(values["pH_pH_primary"] - 7)
    reference = pd.read_csv(
        DATA / "OriginalProcessed/chemistry_sample_summary.csv").set_index(keys)
    maximum = 0.
    for column in rebuilt.columns:
        a, b = rebuilt[column].align(reference[column])
        if not np.array_equal(a.isna(), b.isna()):
            raise ValueError(f"Missing-value mismatch in {column}")
        maximum = max(maximum, float((a - b).abs().max()))
    if maximum > 1e-10:
        raise ValueError(f"Chemical-input mismatch: {maximum}")
    output = DATA / "RecomputedChemistry"
    output.mkdir(exist_ok=True)
    rebuilt.reset_index().to_csv(output / "chemical_inputs.csv", index=False)
    print(f"Checked {checked} numerical records. Maximum input difference: {maximum:.3g}")


if __name__ == "__main__":
    main()
