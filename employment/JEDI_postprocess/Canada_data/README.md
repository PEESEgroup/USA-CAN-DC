# Canada Province JEDI Templates

### Canada wage index in other JEDI workbooks

Every generated Canada JEDI workbook contains a visible `Canada Wage Index` sheet. For biomass,
hydro, coal, natural gas, PV, land-based wind, and geothermal, wage inputs used to derive direct
FTE are multiplied by the 2022 StatCan province/Canada all-occupations wage index when a Canadian
province is selected. US locations retain the original state or national wage formulas. CSP gets
the audit sheet but no duplicate wage adjustment because its average salary is derived from the
input-output Jobs and Earnings multipliers. Transmission continues to use the three five-digit NOC
absolute provincial wages and does not stack the general index on top.

这个目录用于准备加拿大省级数据，并把这些数据并入现有美国版 JEDI `.xlsm` workbook。

## 当前范围

当前加拿大增强路径只保留这些技术：

- `utility pv`
- `rooftop pv`
- `ng-cc`
- `ng-ct`
- `hydro`
- `pumped storage`
- `land-based wind`
- `biopower`
- `coal`
- `csp`
- `geothermal`
- `transmission-line` (the standalone NREL Transmission Line JEDI workbook; used for ReEDS
  AC/LCC/VSC interregional expansions, not distribution-grid assets)

For the transmission workbook, the merger treats the Canadian StatCan multiplier and household-
expenditure columns as 2022 data while retaining 2014 for US IMPLAN columns.  Province lookups use
exact matching because Canadian columns are appended after the alphabetically sorted US columns.
The workbook has no Canadian transmission-wage source yet, so its `Wage Data` sheet receives
explicit US proxy columns using each province's `default_state_proxy` (for example,
Ontario -> Michigan and Quebec -> New York); these proxy columns are also looked up exactly.

**`offshore wind` 现状（2026-08 更正）：** 没有专属的加拿大增强版 offshore workbook
（`merge_canada_into_jedi.py` 的 `WORKBOOK_SPECS` 里没有 offwind 条目，`merge_offwind_workbook()`
是空函数）。但 `case_construction_jedi.py` **仍然**处理加拿大离岸风事件 —— `resolve_workbook_path`
在找不到 `jedi_canada/jedi-offwind-model/...` 时会静默回退到原始美国版 `jedi_us` workbook；除了
`offwind_region_proxy` 里的地理气候代理字段（analysis_area/project_area/orbit_region/weather，
均为工程/气候类输入，非经济统计），经济乘数（Jobs/Earnings/Output/Value Added）目前完全没有省级
校准，直接使用该美国 workbook 自带的默认地区。截至目前 ReEDS-USCAN 情景里加拿大近期离岸风电装机
基本为零，所以这个缺口暂无实际影响，但如果未来场景里出现加拿大离岸风电容量，这里需要照搬下面
"陆上风电经济乘数"一节的思路单独修。

## 目录内容

- `CA_<省缩写>.xlsx`
  加拿大省级模板。只有 `meta` sheet 中 `enabled=true` 的模板才会参与合并。
- `US_NY_example.xlsx`
- `US_WA_example.xlsx`
- `US_MN_example.xlsx`
  这 3 个文件是美国参考样例，用来说明模板填写格式。
- `build_canada_templates.py`
  重新生成模板和美国参考样例。
- `merge_canada_into_jedi.py`
  读取启用的模板，生成 `employment/JEDI_postprocess/jedi_canada/` 下的加拿大增强版 workbook。
- `canada_state_lookup.xlsx`
  合并脚本默认写入本目录（见下方"运行方法"中的路径不一致说明）。
- `merge_report.csv`
  合并脚本生成。用于检查每个省、每个 workbook 的注入状态。

## 模板中的风电相关 sheet

### `onwind_state_defaults`（仍然是美国州代理，不含经济数据）

用于在岸风 `jedi-onwind-model/jedi-lbw-model.xlsm` 的**风资源/工程造价**代理字段，与经济乘数无关。

- `region_proxy`
  加拿大省份映射到 workbook 内部风区的代理值（风资源分区）。
- `default_state_proxy`
  加拿大省份复制哪个美国州列的风况/成本缺省值、隐含税费和 LandBOSSE 缺省列——这些是工程参数，
  StatCan 不发布对应数据，因此这两个字段仍然、也应该继续保持美国州代理。

### `onwind_multipliers` / `onwind_household_exp`（2026-08 新增，真实 2022 StatCan 数据）

陆上风电专属的 Jobs/Earnings/Output/Value Added 乘数表（168 行）和家庭消费诱发效应表（14 行），
行结构、`row_key` 与 `standard_multipliers`/`standard_household_exp` 完全一致，复用同一套
`jedi_statcan_multiplier_mapping.yaml`/`jedi_statcan_household_mapping.yaml` 映射规则（见
`can_source_data/build_canada_statcan_fill.py`），已对全部 10 省完成填充、0 个未解析 gap。

**这两张表不是通过给 `onwind_state_defaults` 增加新列来生效的**——最早的实现尝试是在 Multipliers/
Household Exp 表里为每个省新增一列（做法与 standard/pv 一致），但陆上风电 workbook 内部还有大量
`HLOOKUP` 公式引用同一份省份表却缺少 sheet 前缀（例如 `DefaultData!D140` 写成
`HLOOKUP(Calculations!$E$1,D137:BE138,2)`，没有 `'DefaultData'!` 前缀），导致
`merge_canada_into_jedi.py` 的公式区间自动扩展机制（`extend_formula_ranges`）找不到这些引用、
从未把它们扩展到新增列——一旦把 Location 指向真实省份（而非美国代理州），这些遗漏的引用就会
精确匹配失败返回 `#N/A`，再被下游代码 `pd.to_numeric(..., errors="coerce").fillna(0.0)` 悄悄
吃成 0（2026-08-20 曾在 ON/SK 上复现：18,816 MW 风电存量对应的 jobs/value-added 输出变成 0）。

因此改用更保守的实现：`merge_canada_into_jedi.py` 的 `build_onwind_province_workbooks()` 给
**每个省单独生成一份** `jedi-lbw-model__<省缩写>.xlsm`（而不是一份所有省共用的合并 workbook），
workbook 里 Location 仍然照常指向该省的 `default_state_proxy`（例如安大略仍然是 "Michigan"），
**但把该代理美国州自己原有的那一列数据，原地覆写成该省真实的 StatCan 乘数**（`Multipliers`/
`Household Exp` 两张表，`overwrite_proxy_state_column()`）。这样：

- 不新增任何列、不新增任何行，workbook 里原有的 200 多处 `HLOOKUP`/字母序假设完全不受影响。
- `case_construction_jedi.py` 也完全不需要改 —— 它照旧把 `state_caps` 设成代理州（见
  `prepare_supported_builds` 里保留至今、附带 2026-08-20 教训说明的那段代理替换逻辑），只是
  `resolve_workbook_path()` 改成为陆上风电事件按 `event["st"]`（省份缩写）挑选对应的
  `jedi-lbw-model__<ABBR>.xlsm`，而不是一份共用文件。
- 每个省一份独立文件也顺带解决了 NB/NS/PE/NL 四省共用 "Maine" 代理州的潜在冲突——如果仍然共用
  一份 workbook，同一时间只能把 Maine 那一列覆写成其中一个省的数据。
- 每份 workbook 里新增了一个 `province_override_note` sheet，写明该 workbook 标着的美国州名字
  现在其实装的是哪个省的真实数据，避免有人直接打开文件时被列标签误导。

`onwind_state_defaults` 的 `default_state_proxy` 仍然决定"用哪一列"（即经济数据被覆写进哪个美国
州的位置），但覆写进去的**内容**已经不再是那个美国州自己的数据。

### `offwind_region_proxy`

只用于加拿大离岸风电的地理气候代理（analysis_area/project_area/orbit_region/weather），和风电
经济乘数无关。**离岸风电目前完全没有加拿大专属经济乘数**（见上面"当前范围"一节的更正说明），这张
表本身没有过时，只是它能覆盖的范围（工程气候参数）从一开始就没有包含经济数据。

## 运行方法

### 1. 重新生成模板

```powershell
python employment\JEDI_postprocess\Canada_data\build_canada_templates.py
```

从零重新生成的 `CA_*.xlsx` 现在已经原生包含 `onwind_multipliers`/`onwind_household_exp` 两张
空白模板 sheet（`value` 列留空），和 `standard_multipliers` 等四张表一样，可以直接用下面的
`can_source_data/build_canada_statcan_fill.py --all-provinces --write-workbook --output-audit`
产出预览 workbook 后核对、回填。

**只有在对着已经存在、已经手工核对过的 `CA_*.xlsx`（比如本仓库当前这 10 份）追加这两张新 sheet
时**，才需要用 `Canada_data\add_onwind_economic_sheets.py`（只新增两张空白 sheet，不改动其他
sheet 已经填好的数据）加 `Canada_data\apply_onwind_fill.py`（把
`can_source_data\build_canada_statcan_fill.py --write-workbook` 生成的预览值，原样拷贝进这两张
新 sheet）这两个一次性迁移脚本——2026-08-20 就是用这条路径给 10 个已启用的省份模板补上陆上风电
经济数据的。如果是从零跑 `build_canada_templates.py`，不需要这两个脚本。

### 2. 合并启用的模板

```powershell
python employment\JEDI_postprocess\Canada_data\merge_canada_into_jedi.py
```

默认输出：

- 标准/PV 增强版 workbook（每个技术一份，覆盖全部启用省份）：`employment\JEDI_postprocess\jedi_canada\`
- **陆上风电增强版 workbook（每个省一份，2026-08 起）**：
  `employment\JEDI_postprocess\jedi_canada\jedi-onwind-model\jedi-lbw-model__<省缩写>.xlsm`
  （例如 `jedi-lbw-model__ON.xlsm`），不再有一份所有省共用的
  `jedi-onwind-model\jedi-lbw-model.xlsm`——原因见上面"`onwind_multipliers` / `onwind_household_exp`"
  一节。`case_construction_jedi.py` 的 `resolve_workbook_path()` 会按事件的省份自动挑选对应文件；
  找不到对应省份文件时会打印警告并回退到美国版共用 workbook（只有代理州 Location 匹配，没有该省
  StatCan 经济数据覆盖）。
- 加拿大 lookup：`employment\JEDI_postprocess\Canada_data\canada_state_lookup.xlsx`
- 合并报告：`employment\JEDI_postprocess\Canada_data\merge_report.csv`（陆上风电这几行的 `detail`
  列现在是每个省自己的输出路径，不是同一份共用路径）

**路径不一致注意事项：** `case_construction_jedi.py` 实际读取加拿大 lookup 的位置是
`employment\JEDI_postprocess\auxiliary_data\runtime_inputs\canada_state_lookup.xlsx`
（`--canada-lookup-path` 默认值），**不是**本脚本默认写入的 `Canada_data\canada_state_lookup.xlsx`。
仓库当前 `auxiliary_data\runtime_inputs\canada_state_lookup.xlsx` 是手动放置/复制过去的。若重新运行
合并脚本，必须显式传入 `--lookup-output employment\JEDI_postprocess\auxiliary_data\runtime_inputs\canada_state_lookup.xlsx`
（或运行后手动复制过去），否则新生成的 lookup 不会被 `case_construction_jedi.py` 自动识别。

### 3. 跑案例

`case_construction_jedi.py` 默认优先使用：

- `employment\JEDI_postprocess\jedi_canada\`
- `employment\JEDI_postprocess\auxiliary_data\runtime_inputs\canada_state_lookup.xlsx`
  （可用 `--canada-lookup-path` 覆盖）

如果这两者不存在，则自动回退到原始美国版 workbook。
### 输电工资数据

每个 `CA_*.xlsx` 现在都包含 `transmission_wages` 工作表。该表保存加拿大统计局
14-10-0444-01 的 2022 年省级输电相关职业工资、CAD/USD 转换值、NOC 映射以及数据依据。
输电工作簿生成时直接读取该表，不再复制 `onwind_state_defaults.default_state_proxy` 所指向的
美国州工资。省级职业观测被抑制时，采用加拿大全国同职业工资按本省全部职业工资指数校准，
并在 `data_basis` 和 `calculation_notes` 中明确记录。
