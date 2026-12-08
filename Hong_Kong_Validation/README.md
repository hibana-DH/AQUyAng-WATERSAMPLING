# 香港河溪监测验证

香港结果见正文图 6、补充图 17，以及补充表 39、40、44 和 45。本目录使用香港环保署 2023–2025 年公开河溪水质和逐年坐标，以及香港天文台总部的日雨量。官方资源的准确下载地址、获取日期、字节数及 SHA-256 见 [原始文件清单](01_raw/source_manifest.csv)。

## 从哪里取数据

| 文件或目录 | 用途 |
|---|---|
| `01_raw/chemistry_2023.csv` 至 `chemistry_2025.csv` | 环保署原始全参数表，保留原始行、站号、浓度文本及全部字段 |
| `01_raw/river_report_*.pdf`、`river_dictionary.pdf` | 运行下载脚本后可查阅年报附录 A 的水道分组、附录 D 印刷页 D-2（PDF 第 42 页）的 WGS84 经纬度，以及公开数据字典 |
| `01_raw/hko_daily_rain_*.csv` | 香港天文台总部逐日总雨量。2024 年文件供跨年累计雨量使用 |
| `02_data/HK_nitrate_analysis_cohort.csv` | **主分析用的 2,916 条站月记录**。含 81 个共同站、训练或验证标记、日期、坐标、原始化学记录行号、浓度文本和检出限替代值 |
| `02_data/nitrate_observations.csv` | 全部 2,944 行，包括未纳入共同队列的站号 |
| `02_data/station_months.csv` | 站日→站月汇总，供分析脚本读取。共同队列行的结果与上面的分析用表相同 |
| `02_data/station_crosswalk.csv`、`yearly_qc.csv` | 逐年坐标、水道分组、站号匹配、排除原因及质控计数 |
| `02_data/sampling_days_weather_2025.csv` | 132 个实际访问日的总部雨量（含 Trace 标记）、此前 3 个完整日的累计值及站数 |
| `06_results/priority/` | 月、预算、方法的结果、100 次随机重复、抽查顺序、金标准及预测名单、训练先验及留年预测误差 |
| `06_results/calendar/` | 实际日期配额回放的每日配额、抽查记录、逐月及配对结果 |
| `06_results/prediction/` | 固定留出站折、抽查计划、逐站预测与误差、每月汇总。随机预测列给重复均值，误差列先逐重复计算再取均值 |
| `06_results/Supplementary_Table_39.csv` | 可并入 SI 的主预算表，12 行含两种日程和全部六种策略 |
| `05_figures/`、`05_figures/source_data/` | 运行 `04_plot/plot_hongkong.py` 后生成补充图 17 的可编辑 PDF/SVG、600 dpi TIFF、PNG 预览及各图版 CSV |
| `06_results/verification.json` | 从原始 CSV 重建名单、候选分母、路线、固定配额和留出站误差的复核结果 |

## 复现

从本目录运行以下命令。本包收录原始化学 CSV 和清洗数据。既有站点交叉表支持离线复算；重新从年报提取元数据时，先运行下载脚本补齐 PDF。在线下载脚本会保留已有文件，并检验冻结清单中的校验和。若官方资源后来修订，下载脚本会报告字节差异。

```powershell
.\03_analysis\download_sources.ps1
python -m pip install -r requirements.txt
python -B 03_analysis/prepare_data.py
python -B 03_analysis/priority_audit.py
python -B 03_analysis/calendar_sensitivity.py
python -B 03_analysis/spatial_prediction.py
python -B 03_analysis/export_table.py
python -B 03_analysis/verify_results.py
python -B 04_plot/plot_hongkong.py
```

本次在 Windows 上分别使用 Python 3.12.16、pypdf 6.21.4、pandas 3.0.1、NumPy 2.3.5 处理原始资料，使用 Python 3.13.1、pandas 2.2.3、NumPy 2.2.1、Matplotlib 3.10.0、Pillow 11.1.0 分析和绘图。图中使用 Arial，可编辑文字随 PDF 嵌入。复核脚本从原始 CSV 独立重建名单及留出站预测误差。

## 正文图 6 和补充说明 17

在本目录运行 `python 03_analysis/paired_endpoints.py --out Recomputed_Paired`，再运行 `python 03_analysis/verify_paired.py --results Recomputed_Paired`，即可复算和独立核对 13 个名额的双终点比较。运行 `python 03_analysis/budget_returns.py --out Recomputed_Budgets` 可生成全网三个名额水平及两两差值。两种试验均基于 2025 年观测回放。正文图 6 的绘图入口为上一级目录中的 `Plotting/figure6.py`。该脚本也接受 `--data` 和 `--out` 指定输入与输出。

## 读数口径

- `nitrate_raw` 是官方 `Nitrate-Nitrogen (mg/L)` 字段，浓度按氮计。`nitrate_half_mgN_L`、`nitrate_lower_mgN_L`、`nitrate_upper_mgN_L` 对 `<0.002` 分别取 0.001、0、0.002 mg N/L。其他观测保留报告值。
- `river` 保留化学表中的河流或支流标签。沙田城门河的主河道及支流分列六项。共同队列有 34 个标签，按年报附录 A 归并为 29 个水道。覆盖对照按 34 个标签等权。
- `recovered` 是更新后的预测名单和当月实测名单的共同站数。`directly_audited_high` 是被实际抽中的实测高值站数。月度排序各找 17 站，类别数与站点数也分别保存。`recall` 与 `tie_recall` 均为 0–1 比例，主预算表已换成百分数。
- `route_km` 是球面直线距离计算的假想闭合路线长度，仅用于比较所选站的地理分布。`rivers_audited` 统计抽到的不同河流或支流标签。所有复算结果均为对固定站网的回顾性估计。
- 方法口径及写入条件见 `03_analysis/analysis_protocol.md`。实际日期配额是看到全月结果后增加的敏感性分析，说明见 `03_analysis/calendar_sensitivity.md`。各方法的随机重复使用脚本中的 SHA-256 种子构造，不以重跑结果选种子。
- `paired_comparisons.csv` 报告各月配对差值。`priority/` 和 `calendar/` 为“边界＋路线减去对照”的百分点差。`prediction/paired_reductions.csv` 为“对照减去信息法”的对数尺度 RMSE 差。95% 区间为三个月循环块的描述性自助区间。

## 来源与署名

Environmental Protection Department, Government of the Hong Kong Special Administrative Region. *Historical River Water Quality Data (English Version)*, 2023–2025. [政府开放数据目录](https://data.gov.hk/en-data/dataset/hk-epd-riverteam-river-water-quality-historical-data-en)

Environmental Protection Department, Government of the Hong Kong Special Administrative Region. *River Water Quality in Hong Kong*, annual reports for 2023, 2024 and 2025, Appendices A and D. [官方年报目录](https://www.epd.gov.hk/epd/english/environmentinhk/water/hkwqrc/waterquality/river-2.html)

Hong Kong Observatory, Government of the Hong Kong Special Administrative Region. *Daily total rainfall*, Hong Kong Observatory Headquarters station, 2024–2025. [政府开放数据目录](https://data.gov.hk/en-data/dataset/hk-hko-rss-daily-total-rainfall)
