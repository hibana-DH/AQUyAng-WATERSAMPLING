Custom code: MIT License. Copyright (c) 2026 Hao Ding.
See LICENSE, THIRD_PARTY_NOTICES.md and README.md for tested versions,
installation timing, demo commands, expected results and reuse scope.

Supplementary Software 1 — installation and package layout

This software archive contains the analysis and plotting source code and the
small demonstration inputs. Source_Data.zip is its companion data archive.
Extract BOTH ZIP files into the SAME empty working directory, retaining their
relative paths. The archives use different root README and manifest names and
do not overwrite one another.

The cartographic input PlotData/SourceData/osm_display_geometries.npz is in
Source_Data.zip. Figures 1 and 5 use it. Moving this unchanged binary input to
the source-data archive keeps both upload files below 30 MB. All source code
and numerical input values retain the finalized scientific implementation.
Two Python files have editorial changes to comments/docstrings only.

Install the dependencies in an isolated Python 3.12 environment:
    python -m pip install -r requirements.txt

The root requirements.txt combines the original plotting dependency versions
with the additional dependencies used by the analysis, metadata and geospatial
scripts. The original component requirement files remain in their subfolders.
No special hardware is required for the small selection demonstration.

Run every manuscript figure:
    python build_all_figures.py

Run one figure, for example:
    python Plotting/figure6.py

Output figures are written to RenderedFigures/. PLOTTING_README.md maps scripts
to the seven main figures and twenty supplementary figures.
MANIFEST_SHA256.txt covers this software archive.
SOURCE_DATA_SHA256.txt covers the companion Source_Data.zip.
Run programs on an extracted working copy; some verification scripts update
verification output files. The manifests describe the files BEFORE execution.

Full GHSL re-extraction additionally needs the external JRC GeoTIFF tiles,
which are referenced and downloadable through the included diagnostics.
They are not needed to plot the frozen GHSL results.

Original analysis and provenance instructions
--------------------------------------------

Coverage gaps and monitoring objectives govern water sampling value in transforming cities
Supplementary Software 1

Unpack the whole archive to an ordinary directory. No drive-letter configuration is required for the commands below. Use Python 3 with NumPy, pandas, SciPy, matplotlib, Pillow, openpyxl, pyproj and shapely. Original environment notes and dependency lists are retained in Code_Data and Hong_Kong_Validation. Run from the unpacked archive root using a working copy. The manifest covers file contents before running the programs.

1. Hong Kong fixed-count, paired endpoints (exploratory; Fig. 6a,b and Supplementary Table 44)
   python Hong_Kong_Validation/03_analysis/paired_endpoints.py --out Recomputed_HK
   python Hong_Kong_Validation/03_analysis/verify_paired.py --results Recomputed_HK
   Every active rule uses 13 visits from the same 64 or 65 eligible stations, in each of 5 folds and 12 months of 2025. Rank recovery uses eligible stations; predictive RMSE uses other stations. The same revealed values feed both tasks. Calendar constraints are not imposed in this additional analysis. The analysis is post hoc and not a comparison at matched route cost. The reference files are in FigureInputs/Hong_Kong_Paired_Endpoints/. Paired block intervals are descriptive; folds are not independent experimental replicates.

2. Primary Hong Kong 17-of-81 replay, visit-day sensitivity and spatial prediction
   python Hong_Kong_Validation/03_analysis/verify_results.py
   The cleaned tables and the original public chemistry CSVs accompany this archive; see the supplier's source manifest for reports, download URLs, hashes, rainfall and metadata. Public annual reports are referenced, not redistributed. To rebuild station metadata from the reports, use the source download script first.

3. Chengdu and Baltimore algorithms, benchmark and input records
   See Code_Data/Reviewer quick start.txt and Code_Data/README.txt. The Chengdu chemistry workbooks are cleaned archival tables, not original instrument exports. These algorithms retain the frozen model, selector and evaluation inputs.

4. Additional Hong Kong decision comparisons (Fig. 6c,d and Supplementary Table 45)
   python Hong_Kong_Validation/03_analysis/budget_returns.py --out Recomputed_Budgets
   This command reads the full-roster priority and visit-day tables in Hong_Kong_Validation/06_results. It checks monthly values against saved runs and reconstructed list overlaps, and produces the five reference CSVs in FigureInputs/Hong_Kong_Budget_Returns. The budget contrasts use 12 months at each limit, with the same within-month reference list.

5. Figures and other diagnostics
   python Plotting/figure6.py
   python Plotting/figure7.py
   python Plotting/supplementary18_20.py
   python Plotting/figure1.py through python Plotting/figure5.py (one command per file)
   python Plotting/plot_supp_priority.py
   python Plotting/plot_supp_remaining.py
   python Plotting/plot_supp_fig17_hongkong.py
   Figures write to RenderedFigures/. Data for the current main-figure numbering are in FigureInputs/. Original numbers 2, 3, 4, 5 and 1 correspond, in order, to current Figures 1 through 5. The original cross-city synthesis is retained as Figure 7. Figure 6 uses the paired Hong Kong endpoints, the recorded visit calendar and the full-roster budget comparison. Supplementary Figures 18-20 retain the spatial and GHSL diagnostics.
   Diagnostics/ contains phase0_maturity_diagnostic.py (spacing), phase1_interval_calibration.py (historical calibration), phase2_ghsl_urbanization.py (GHSL extraction), and download_ghsl_tiles.py. Published GHSL GeoTIFFs are external; the extraction expects the 15 corresponding JRC tiles in GHSL_Tiles/. Recomputed diagnostics write to RecomputedDiagnostics/, separate from the frozen figure inputs. Phase 0 exploratory output graphics are not manuscript figures.
