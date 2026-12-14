# canada_grid_check 绘图任务

对比加拿大 10 省 2022/2024 年**发电量**与**发电碳强度**的公布数据（ECCC《加拿大官方温室气体清单》Annex 7、
Statistics Canada Table 25-10-0021-01）与 ReEDS-USCAN 案例 `v0810_G0-T0-S0-M0` 的模型运行结果，形成 2×2 组合图。
不包含 Electricity-sector GHG emissions。发电量子图（a/b）为三组柱（Published / StatCan / Model）；
碳强度子图（c/d）为两组柱（Published / Model），因 StatCan 未发布官方碳强度数据。

## 脚本职责

- `canada_grid_check_process.py`：读取 `../data/processed/canada_provincial_model_vs_published_2022_2024.csv`
  （由 `../scripts/download_canada_electricity_data.py` 与 `../scripts/extract_model_results.py` 生成，
  已完成公布数据下载解析与模型 `runs_save` 结果抓取/合并）与
  `../data/processed/canada_provincial_electricity_validation_2022_2024.csv`（含 StatCan 发电量交叉校验值），
  拆分为每个子图一个的 `data/{generation,intensity}_{2022,2024}.csv`（单位保留原始 GWh；
  发电量列：`province_code, province, published, model, statcan`；碳强度列不含 `statcan`），
  并把合并后的完整表写入 `process/canada_grid_check_merged.csv` 备查。
  `canada_grid_check_plot.py` 在绘图时将发电量由 GWh 换算为 TWh（除以 1000）。
- `canada_grid_check_plot.py`：仅读取 `data/` 中的 4 个 CSV 绘图，输出：
  - `canada_grid_check_composite.png` / `pdf/canada_grid_check_composite.pdf` —— 2×2 组合图
    （a 发电量-2022，b 发电量-2024，c 碳强度-2022，d 碳强度-2024）
  - `canada_grid_check_<metric>_<year>.png` / `pdf/canada_grid_check_<metric>_<year>.pdf` ——
    与组合图中对应子图完全一致的单图文件（相同绘图函数 `draw_panel()`、相同样式参数）

## 运行方式

```bash
python canada_grid_check_process.py
python canada_grid_check_plot.py
```

## 绘图规范（参照 result_plot/README.md）

- 组合图总宽 180 mm；字体统一 Arial，默认 7pt。
- PNG/PDF 背景及绘图区背景均透明；PDF 为矢量图（`pdf.fonttype=42`，文字可编辑）。
- 每个子图左上角以加粗 7pt 小写字母（a/b/c/d）标注。
- 坐标轴标题、图标题仅首词首字母大写。
- 配色：Published (ECCC) = `#80acd5`（蓝），StatCan = `#9dcb8e`（绿，仅发电量子图），
  Model (ReEDS-USCAN) = `#ef97a2`（红）。

## 数据口径说明

- Published：ECCC Annex 7 "Overall Total"（发电量、发电碳强度）。
- StatCan：Table 25-10-0021-01，`Electric power, components == 'Total generation of electricity'`，
  作为发电量的独立交叉校验来源，仅用于发电量子图。
- Model：ReEDS-USCAN 案例 `outputs/gen_ann.csv`（全部技术加总，MWh→GWh）与
  `outputs/emit_r.csv`（`etype=process`、`eall=CO2e`，与 ECCC 的直接/工艺排放口径最接近，
  已剔除 upstream 燃料链排放），碳强度 = 模型排放 (kt) × 1000 / 模型发电量 (GWh)。
- 模型区域中 BC_N/BC_S、ON_E/ON_GTA/ON_N、QC_N/QC_S、NL_LBR/NL_NFL 已加总为对应省份。
- 该案例并未针对 2022/2024 历史年份做校准，属于模型自身前瞻/情景假设下的近期年份结果，
  与公布历史数据存在差异属预期现象，是本次核对任务的核心内容而非必然的解析错误。
