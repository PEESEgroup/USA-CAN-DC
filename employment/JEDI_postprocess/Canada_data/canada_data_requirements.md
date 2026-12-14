# 加拿大省级 JEDI 模板数据 —— 完成状态说明

本文档原本是一份"待补数据"任务指南（引导人工或 ChatGPT 去搜集加拿大省级经济数据），当时
`CA_*.xlsx` 模板里的经济乘数大多还是美国州代理值。**这些数据现在已经全部补齐**，本文档
2026-08 改写为现状说明，供后续维护者快速了解每张 sheet 的数据来源和完成度，不再是任务清单。

## 1. 当前涉及的 10 个省

- `AB` Alberta
- `BC` British Columbia
- `MB` Manitoba
- `NB` New Brunswick
- `NL` Newfoundland and Labrador
- `NS` Nova Scotia
- `ON` Ontario
- `PE` Prince Edward Island
- `QC` Quebec
- `SK` Saskatchewan

全部 10 个省的模板都已启用（`meta.enabled = true`）。

## 2. 各 sheet 完成状态

| sheet | 覆盖技术 | 数据来源 | 状态 |
| --- | --- | --- | --- |
| `standard_multipliers`（168 行/省） | ng-cc/ng-ct/hydro/pumped storage/land-based wind/biopower/coal/csp/geothermal | StatCan 36-10-0595-01（省级投入产出乘数） | 10 省全部完成，0 个未解析 gap |
| `standard_household_exp`（14 行/省） | 同上 | StatCan 36-10-0478-01（省级供需表，家庭消费明细） | 10 省全部完成 |
| `pv_multipliers`（264 行/省） | utility pv / rooftop pv | StatCan 36-10-0595-01 | 10 省全部完成 |
| `pv_household_exp`（22 行/省） | utility pv / rooftop pv | StatCan 36-10-0478-01 | 10 省全部完成 |
| `onwind_multipliers`（168 行/省，2026-08 新增） | land-based wind | StatCan 36-10-0595-01，复用 `standard_multipliers` 同一套映射规则 | 10 省全部完成 |
| `onwind_household_exp`（14 行/省，2026-08 新增） | land-based wind | StatCan 36-10-0478-01 | 10 省全部完成 |
| `onwind_state_defaults` | land-based wind 的风资源分区 + LandBOSSE 工程造价缺省值 | **有意保留美国州代理**（`region_proxy`/`default_state_proxy`），非经济统计，StatCan 无对应数据 | 按设计维持代理，不是待办事项 |
| `offwind_region_proxy` | offshore wind 的地理气候代理 | 同上，工程气候参数，非经济统计 | 按设计维持代理；offshore wind 目前**没有**专属经济乘数（见下方"已知剩余缺口"） |
| `transmission_wages` | transmission-line | StatCan 14-10-0444-01（省级职业工资） | 10 省全部完成 |
| `provincial_wage_index` | 所有技术的工资缩放 | StatCan 14-10-0444-01 | 10 省全部完成 |

具体的行业映射规则、StatCan 表编号、乘数聚合公式，见
`can_source_data/canada_jedi_statcan_sources_appendix.md`（论文附录式的方法说明）。

## 3. `onwind_multipliers`/`onwind_household_exp` 的合并方式和其他表不一样

`standard_multipliers` 等四张表在合并时是"新增一列"（每个省在 workbook 里各占一个新列，
`inject_sheet_columns`）。`onwind_multipliers`/`onwind_household_exp` **没有**用这个办法——陆上
风电 workbook 内部有一批缺少 sheet 前缀的同表引用，新增列会让这些引用越界返回 `#N/A`，被下游
静默吃成 0（2026-08-20 曾实际复现这个回归）。现在改为给每个省生成一份独立 workbook
（`jedi_canada/jedi-onwind-model/jedi-lbw-model__<ABBR>.xlsm`），把 Location 仍指向的那个代理
美国州，其自身列的经济数据原地覆写成该省真实值。细节见 `Canada_data/README.md` 对应章节。

## 4. 已知剩余缺口

- **`offshore wind` 没有专属加拿大经济乘数**：`case_construction_jedi.py` 仍会处理加拿大离岸风
  事件，但找不到 Canada 专属 workbook 时回退到原始美国版，经济乘数完全没有省级校准。目前
  ReEDS-USCAN 情景里加拿大离岸风电装机基本为零，暂无实际影响；如果未来场景出现可观的加拿大离岸
  风电容量，需要照搬第 3 节的思路单独修一次。
- **`onwind_state_defaults`/`offwind_region_proxy` 的美国州代理**：不是缺口，是设计如此——这两
  处是风资源/工程造价参数，StatCan 不发布，只能靠气候地形相似性做工程判断，无法替换成统计局数据。

## 5. 如果要重新生成模板

见 `Canada_data/README.md` 的"运行方法"一节：`build_canada_templates.py` 从零生成的模板已经
原生包含 `onwind_multipliers`/`onwind_household_exp` 两张空白表；`can_source_data/
build_canada_statcan_fill.py --all-provinces --write-workbook --output-audit` 用于计算 StatCan
填充值（写入预览 workbook，不直接改动 `CA_*.xlsx`）；`Canada_data/apply_onwind_fill.py`
把陆上风电这两张表的预览值拷贝进活跃模板（标准/PV 四张表目前没有对应的通用拷贝脚本，历史上是
人工核对后合并的）。
