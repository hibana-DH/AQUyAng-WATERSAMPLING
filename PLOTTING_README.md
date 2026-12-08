# Figure reproduction

Extract both companion ZIP files to the same directory and install
`requirements.txt`. Run `python build_all_figures.py` from that directory.

| Figures | Script in Plotting/ |
| --- | --- |
| Main Figures 1–7 | figure1.py through figure7.py |
| Supplementary Figures 1, 11–13 and 15–16 | plot_supp_priority.py |
| Supplementary Figures 2–10 and 14 | plot_supp_remaining.py |
| Supplementary Figure 17 | plot_supp_fig17_hongkong.py |
| Supplementary Figures 18–20 | supplementary18_20.py |

RenderedFigures/ receives the exports. Figures 1 and 5 require the map resource
from Source_Data.zip. The input directory names retained from earlier analyses
are stable program paths and are not manuscript version identifiers.
Frozen figure inputs are in FigureInputs/ and PlotData/. Newly recomputed
results are separate from those frozen inputs. Font rendering or encoding can
differ across platforms even when the numerical inputs are identical.
