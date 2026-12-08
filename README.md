# Coverage gaps and monitoring objectives govern water sampling value in transforming cities

Custom analysis and figure-reproduction software for the Nature Communications
submission by Hao Ding, Qiuyue Yan, Dan Yang, Pan He, Yu Ye, Congcong Zhang and
Nengmin Zhu. This package compares how limited water-sampling visits serve
coverage, prediction, priority auditing and uncertainty calibration in Chengdu,
Baltimore's Dead Run and Hong Kong.

## Package layout

| Path | Content |
| --- | --- |
| `Code_Data/Code/` | Core selection, simulation and Dead Run analyses |
| `Code_Data/Data/` | Cleaned Chengdu records and frozen selection/simulation inputs |
| `Hong_Kong_Validation/` | Public raw records, station metadata, analysis and independent verification |
| `Diagnostics/` | Maturity, prediction-interval calibration and GHSL analysis |
| `FigureInputs/` | Frozen numerical inputs for the final main and supplementary figures |
| `PlotData/` | Additional plotting inputs and cartographic resources |
| `Plotting/` | All main and supplementary figure scripts |
| `Main_Figures/`, `Figure_7/` | Companion final figure source data |
| `Hong_Kong_Paired_Endpoints/`, `Hong_Kong_Budget_Returns/` | Companion Fig. 6 source tables |
| `Maturity_Calibration_GHSL/` | Companion cross-city diagnostic source data |

The journal delivery divides this tree between `Supplementary_Software_1.zip`
and `Source_Data.zip`. Extract BOTH into the SAME empty working directory.
Their file paths do not overlap. The core selection demonstration needs only
the software archive. Reproduction of all figures also needs the source-data
archive, particularly `PlotData/SourceData/osm_display_geometries.npz`.
The repository upload directory already combines both archives.

## System requirements

Tested packaging environment: Windows 11, Python 3.12.16, standard CPU desktop.
No non-standard hardware was required for the small demonstration or figure
reproduction. Linux and macOS were not tested in this packaging audit.

Fixed dependency versions in `requirements.txt`: NumPy 2.2.1, pandas 2.2.3,
SciPy 1.15.2, matplotlib 3.10.0, Pillow 11.1.0, openpyxl 3.1.5, pyproj 3.8.0,
Shapely 2.2.0 and pypdf 6.21.4. Existing component requirement files are retained
for provenance; use the root requirements for the combined package.

## Installation

Create an isolated Python 3.12 environment and install the requirements:

```text
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Activate the environment or replace `python` below with its interpreter path.
The original component quick start estimates roughly two minutes for dependency
installation with some wheels cached. This is an approximate, environment-
dependent estimate, not a clean-machine timing measured during packaging.

## Small demonstration

From `Code_Data/`, run:

```text
python Code/run_selection.py --bank 0 --pool 1000 --samples 10 --output demo
```

Expected zero-based selected indices:

```text
[167, 139, 436, 75, 205, 178, 202, 681, 132, 631]
```

The demonstration writes a selection trace CSV and selected-index JSON. It took
approximately 2.95 seconds in the packaging verification. Runtime depends on
hardware and the environment.

## Reproduce final results and figures

Run from the combined package root:

```text
python Hong_Kong_Validation/03_analysis/verify_results.py
python Hong_Kong_Validation/03_analysis/paired_endpoints.py --out Recomputed_HK
python Hong_Kong_Validation/03_analysis/verify_paired.py --results Recomputed_HK
python Hong_Kong_Validation/03_analysis/budget_returns.py --out Recomputed_Budgets
python build_all_figures.py
```

The final command writes seven main and twenty supplementary figures to
`RenderedFigures/` and took about 79 seconds in the packaging check. Rebuilt
PNGs matched all 27 finalized manuscript/SI embedded figures pixel for pixel.
`PLOTTING_README.md` maps individual scripts to figure numbers.
`README_SOURCE_DATA.txt` maps companion data to figures and tables.
`Code_Data/README.txt` and `Code_Data/Reviewer quick start.txt` describe the
additional Chengdu, Dead Run and simulation analyses.

Full GHSL raster re-extraction additionally requires the 15 external JRC tiles
identified by `Diagnostics/download_ghsl_tiles.py`. Those downloads are not
required to reproduce figures from frozen inputs. The packaging checks did
not rerun every large simulation, download all GHSL tiles or remeasure peak
algorithm memory. Timings above concern the tested demonstration and plotting.

## Use with new data

Retain the supplied input schemas. New candidate networks need aligned
historical responses, candidate covariates, independent evaluation targets,
coverage inputs and depot coordinates. See `Code_Data/README.txt` and the
individual command-line entry points for input arguments. Keep historical,
currently revealed and held-out chemistry separate.

Hong Kong paired replays use 13 visits per fold and compare different outcomes
using the same revealed samples. Equal visit counts do not mean matched route
expenditure. Block intervals are descriptive and folds are not independent
experimental replications. The full-roster comparison always evaluates the
same monthly top-17 reference list at different visit allowances.

## Integrity and license

`MANIFEST_SHA256.txt` covers the software archive before execution.
`SOURCE_DATA_SHA256.txt` covers the companion source-data archive.
The combined repository also has `REPOSITORY_SHA256.txt`.
Some verification scripts update output records, so run on a working copy.

Custom code is released under the MIT License, Copyright (c) 2026 Hao Ding.
See `LICENSE` and `THIRD_PARTY_NOTICES.md`. The MIT software license does not
relicense third-party data or dependencies, and does not assign a separate
license to author-generated observations.

## Citation and contacts

`CITATION.cff` identifies the software and all manuscript authors. The manuscript
is a submission, and no article DOI or archival software DOI has been assigned
in this package. Correspondence: Congcong Zhang (cczhang@rcees.ac.cn) and
Nengmin Zhu (zhunengmin2004@163.com).
