Source Data — archive layout

This archive supplies the finalized numerical figure inputs and an unchanged
OpenStreetMap cartographic geometry input used by Supplementary Software 1.
Extract Source_Data.zip and Supplementary_Software_1.zip into the same empty
working directory, preserving paths. There are no overlapping file paths
between the two archives.

The cartographic resource is:
    PlotData/SourceData/osm_display_geometries.npz
It was relocated from the original combined software archive only to keep
each upload below 30 MB. No numerical values or geometries were changed.
The source-data README was renamed to avoid overwriting the software README.
SOURCE_DATA_SHA256.txt covers all files in this source-data archive.

Original data-to-figure mapping
------------------------------

Coverage gaps and monitoring objectives govern water sampling value in transforming cities
Source Data

Figures 1–5: Main_Figures/ uses the figure numbers in the manuscript. Related row-level inputs are also at the archive root. The Chengdu support metric is a modelled hydrological index.
Figure 6a,b and Supplementary Table 44: Hong_Kong_Paired_Endpoints/. fold_audits.csv records predicted and reference priority lists among eligible stations and the ordered visits for each policy, month and fold. heldout_predictions.csv contains the disjoint prediction targets. monthly.csv and summary.csv contain the endpoints plotted in the figure. Positive differences in rmse_log indicate higher error.
Figure 6c: Hong_Kong_Budget_Returns/panel_c_schedule.csv contains 12 monthly comparisons for the full 81-station roster at a 17-visit allowance.
Figure 6d and Supplementary Table 45: Hong_Kong_Budget_Returns/levels.csv, monthly_levels.csv, monthly_contrasts.csv and contrasts.csv. The reference top 17 stays fixed within each month across the 9-, 17- and 25-visit runs. Each row for the historical baseline uses zero visits regardless of allowance. delta_sites means the change in the number of correctly listed stations per month. Route values are geographic proxies in kilometres. Contrast differences are destination minus starting policy/budget. Interval columns contain the 2.5th and 97.5th percentiles of 10,000 circular three-month block resamples.
Figure 7: Main_Figures/Figure_1_Source_Data.txt (30-design grid) and Maturity_Calibration_GHSL/ (diagnostic JSON, interval calibration and GHSL inputs). Figure_7/panel_b_interval_ratios.csv retains the width and interval-score ratios for the three-city comparison.
Supplementary Figure 17 and Tables 39–40: Hong_Kong_Validation/. Supplementary Figures 18–20 and Tables 41–43: Maturity_Calibration_GHSL/. The input records for Supplementary Figures 1–16 and the original Hong Kong chemistry CSVs are in Supplementary Software 1.
