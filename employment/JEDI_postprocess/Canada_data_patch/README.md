# Canada_data_patch

补充加拿大省份缺失数据,修复 `case_construction_jedi.py` 中两个静默 fallback 导致的失真问题:

1. `nameplate_value` fallback(`fillna(build_mw)`)— 加拿大所有省份在
   `LoCaTED/data/energy_system/nameplate_capacity/all_cap_fac_scenarios.csv`(只有美国 50 州)里都查不到值,
   导致整省/整年聚合建设量被当成单个"电厂项目"喂给 JEDI/LandBOSSE,经济影响估算严重失真
   (例如风电 jobs/MW 在不同省份/年份之间从 1.04 跳到 15.0;水电、生物质的人均产值被系统性低估 2~3.5 倍)。
2. `local_gas_share` / `local_coal_share` fallback(`fillna(0.0)`)— 加拿大省份在
   `localshare_ng_state.xlsx` / `localshare_coal_state.xlsx`(同样只有美国 50 州)里也查不到值,
   导致所有加拿大燃气/煤电建设事件被当成"本地完全不产气/不产煤"。对阿尔伯塔(AB)、不列颠哥伦比亚(BC)这类
   实际产气大省,这会让燃气电厂运营期的本地经济影响(就业、产值)被低估一个数量级左右。

本目录下的 3 个 CSV 是需要人工核实/补充的数据模板,`merge_canada_data_patch.py` 负责把核实后的数据
合并进"美国+加拿大"的合并数据文件,并直接写入 `employment/JEDI_postprocess/auxiliary_data/runtime_inputs/`
(`case_construction_jedi.py` 默认就从这个目录按相同文件名读取),不会修改 `LoCaTED/` 原始文件
(因为它是参考项目,保持只读)。

## 文件清单

| 文件 | 对应原始数据 | 用途 |
|---|---|---|
| `canada_nameplate_capacity_patch.csv` | `LoCaTED/data/energy_system/nameplate_capacity/all_cap_fac_scenarios.csv` | 各省份每种技术的"典型单项目装机规模"(MW),用于把 ReEDS 聚合建设量折算成 JEDI 模型校准范围内的单个项目再线性放大 |
| `canada_local_gas_share_patch.csv` | `LoCaTED/data/energy_system/fuel_production/localshare_ng_state.xlsx` | 各省份"电厂消耗的天然气中有多少比例是本省自产"(0~100%),决定燃气电厂运营期上游产气环节的本地经济影响有多大 |
| `canada_local_coal_share_patch.csv` | `LoCaTED/data/energy_system/fuel_production/localshare_coal_state.xlsx` | 同上,针对煤炭 |

## 1. `canada_nameplate_capacity_patch.csv`

列说明:

- `province`:省份缩写(AB/BC/MB/NB/NL/NS/ON/PE/QC/SK,与 `inputs/hierarchy_usacan.csv` 的 `st` 一致)
- `province_name`:省份全称,仅供阅读
- `tech`:JEDI 支持的技术名,取值见 `case_construction_jedi.py` 的 `SUPPORTED_JEDI_TECHS`
  (biopower / coal / csp / geothermal / hydro / land-based wind / ng-cc / ng-ct /
  offshore wind / pumped storage / rooftop pv / utility pv)
- `scenario`:`low` / `mid` / `high` 三档,对应 `--nameplate-scenario` 参数;主流程默认用 `mid`
- `suggested_value_mw`:本仓库自动计算出的建议起始值,**只读参考,不要直接当最终答案**
- `value_mw`:**真正会被合并脚本读取的列**,已预填为 `suggested_value_mw`,请核实/修改后再使用
- `data_basis`:建议值的来源,取值含义见下
- `notes`:针对该行建议值的具体说明

`data_basis` 取值含义:

| 取值 | 含义 | 可信度 |
|---|---|---|
| `us_national_constant` | 该技术在美国参考表里本来就是全国统一常数(不分州),land-based wind / offshore wind / rooftop pv / utility pv / pumped storage 都是这种情况,这里直接原样套用到加拿大各省 | 中——沿用了美方既有假设,但没有针对加拿大风资源/光伏系统规模做区域化调整 |
| `province_existing_unit_median` | 用该省份在 `inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv` 中该技术现有机组的装机中位数作为起点 | 中——反映该省历史电厂规模,但 JEDI/LandBOSSE 的经济影响曲线是按"典型新建项目"校准的,历史机组规模未必等同于未来新建项目规模 |
| `canada_wide_existing_unit_median` | 该省该技术没有现有机组记录,改用全加拿大同技术机组中位数兜底 | 较低——province 内可能完全没有该技术的产业基础 |
| `no_data_please_fill_in` | 仓库内没有任何可用数据,`suggested_value_mw`/`value_mw` 留空 | 需要人工研究填写 |

**需要重点核实的行**(本次实际 ReEDS 案例 `v0622_G0-F0-S0` 跑出来有真实建设量的技术,按优先级从高到低):

1. `land-based wind`(陆上风电)—— 已知问题最严重的一项(`AB` 单个年份建设量被当成 15,784 MW 的单一项目)
2. `ng-ct` / `ng-cc`(燃气调峰 / 联合循环)
3. `hydro`(水电)
4. `biopower`(生物质)
5. `coal`(煤电,目前案例中只有 1 个加拿大煤电建设事件,优先级较低)
6. `offshore wind` / `utility pv` —— 当前直接沿用美国全国常数,问题不严重,可以先不改

`csp` / `geothermal` / `rooftop pv` / `pumped storage` 在已跑的案例里没有加拿大建设事件,可以先留空,
等以后出现相关案例再补。

建议数据来源(按可信度从高到低):

- 加拿大国家能源局(Canada Energy Regulator, CER)电力供给报告
- Natural Resources Canada(NRCan)电力基础设施数据库
- 各省电力公司(BC Hydro、Hydro-Québec、Ontario Power Generation 等)年度报告里的典型新建项目规模
- 如果实在找不到加拿大专属数据,可以参考资源条件相近的美国州(如 AB/SK 参考 ND/MT,BC 参考 WA,
  ON/QC 参考五大湖区域各州)

## 2. `canada_local_gas_share_patch.csv` / `canada_local_coal_share_patch.csv`

列说明:

- `province` / `province_name`:同上
- `local_gas_share_pct`(或 `local_coal_share_pct`):**真正会被合并脚本读取的列**,取值范围 0~100,
  代表"该省电厂消耗的天然气/煤炭中,有多少比例是本省自产"
- `data_basis`:数值来源标记(见下)
- `source_year`:计算用的 StatCan 数据年份(可能不是最新年份,见下)
- `notes`:逐省的方法说明和已知注意事项

合并后写入 `auxiliary_data/runtime_inputs/` 的 `localshare_ng_state_with_canada.xlsx` /
`localshare_coal_state_with_canada.xlsx` 里,加拿大各省的值不会写进 `2020` 这一列(那一列名字就是"2020年",但各省 `source_year` 并不
一致,煤炭从2008到2024都有,写进 `2020` 列等于给数据贴错年份标签),而是统一写进新增的
`value_latest_available` 列。`case_construction_jedi.py` 的 loader 读的是"最后一列"(不关心列名),
所以这个新列同时也覆盖了美国各州在 `2020` 列的值(原样照抄,不影响美国结果),美国和加拿大的取值
逻辑保持一致,只是加拿大每个省的真实年份要去对应的 patch CSV 的 `source_year` 列查。

参考:美国对应文件里,产气大州(CO、AR、WY、PA、OH、WV、TX 等)的值接近 100%,基本不产气的州
(RI、CT、DE 等)的值接近 0%。

仓库内现有的 `inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv`
(加拿大机组台账)**不能**用来算这两个份额——它只有电厂层面的容量/热值/燃料成本假设,
不含省级天然气/煤炭开采产量,属于不同数据域。

### 数据来源与计算方法(已自动填好,可直接用,建议核实)

用 `gpt_dataset_search_prompt.md` 检索后得到的结果记录在 `gpt_response.md`。最终采用了其中
推荐的 **StatCan Table 25-10-0030-01**(*Supply and demand of primary and secondary energy in
natural units, annual*,覆盖 1995-2024 全部省份,天然气和煤炭都有)作为唯一数据源,理由:
单表就能同时覆盖天然气和煤炭、覆盖全部 10 个省份、口径统一,不需要拼接多张表
(`gpt_response.md` 里给出了更精细的多表拼接方案,如果要做按年份变化的时间序列,可以参考那个方案
进一步细化)。

- 下载脚本:`can_source_data/statcan_25100030/download_statcan_25100030.py`
  (使用同样的 StatCan WDS API 下载方式,只是默认 PID 设为 `2510003001`)
- 计算脚本:`compute_local_fuel_share.py`,公式(`gpt_response.md` 里的 "LocalSourceShare" /
  pool-mix 方法):

  ```text
  本地份额 = Production / (Production + Imports + max(Inter-regional transfers, 0)
                            + max(-Stock variation, 0))
  ```

  对每个省份/燃料,优先选**有真实 Production 记录的最近一年**(部分省份近年的 `Production` 字段
  被 StatCan 出于保密原因不再公开,这种情况下会自动回退到最后一次有记录的年份,`source_year` 会
  显示具体是哪一年,数据较旧时已在 `notes` 里标注)。
- 两处手动覆盖(数值不是算出来的,是按 `gpt_response.md` 的背景知识强制设定,原因写在 `notes`):
  - `NL` 天然气强制设为 0%——StatCan 记录的"产量"是海上伴生气,直接在平台回注/燃烧,根本没有
    进入纽芬兰与拉布拉多省的天然气市场(该省也没有天然气管网)
  - 没有任何天然气/煤炭供需记录的省份(如 PEI)设为 0%

重新生成(改了下载脚本或想用更新的 StatCan 数据时):

```powershell
python D:\ReEDS-USCAN\employment\JEDI_postprocess\Canada_data_patch\can_source_data\statcan_25100030\download_statcan_25100030.py
python D:\ReEDS-USCAN\employment\JEDI_postprocess\Canada_data_patch\compute_local_fuel_share.py
python D:\ReEDS-USCAN\employment\JEDI_postprocess\Canada_data_patch\merge_canada_data_patch.py
```

**仍需要人工核实的行**(`compute_local_fuel_share.py` 跑完之后,在 `notes` 列已经标注了对应警告):

- `BC`/`SK` 煤炭:StatCan 近年不再公开这两省的产量数字,只能用 2010 年的旧数据,且 BC 的煤炭
  绝大部分是出口用冶金煤,不一定对应到本省电厂烧的煤种
- `NB` 煤炭:用的是 2009 年数据,Minto 煤矿约 2010 年关闭,关闭之后的年份本地份额应视为 0%
- `NS` 煤炭:用的是 2015 年数据,该省近年仍有零星本地煤炭生产(供应 Trenton 电站),但具体年份
  需要再核实
- 如果想要按年份变化的更精细估算(而不是单一截面值),参考 `gpt_response.md` 第七节的多表拼接
  方案(StatCan 25-10-0046-01 煤炭产量 + 25-10-0084-04 电厂燃料消耗 + 25-10-0086-01 天然气省际
  流动数据)

## 3. 如何使用

1. 打开 3 个 CSV,核实/修改 `value_mw`、`local_gas_share_pct`、`local_coal_share_pct` 列
   (尤其是上面列出的高优先级技术行)
2. 运行合并脚本:

   ```powershell
   python D:\ReEDS-USCAN\employment\JEDI_postprocess\Canada_data_patch\merge_canada_data_patch.py
   ```

3. 脚本会直接在 `employment/JEDI_postprocess/auxiliary_data/runtime_inputs/` 下生成/覆盖 3 个合并后的文件
   (美国原始数据 + 核实后的加拿大数据):
   - `all_cap_fac_scenarios_with_canada.csv`
   - `localshare_ng_state_with_canada.xlsx`
   - `localshare_coal_state_with_canada.xlsx`
4. `case_construction_jedi.py` 本来就从 `auxiliary_data/runtime_inputs/` 按这 3 个文件名读取数据,
   所以合并脚本跑完即生效,不需要再手动改主脚本的路径参数,也不需要额外的拷贝步骤。
5. 重新跑一次 `case_construction_jedi.py --coverage-only`(或完整流程),对比
   `supported_build_events.csv` 里加拿大行的 `nameplate_value`/`local_gas_share`/`local_coal_share`
   是否已经不再等于兜底值,确认补丁生效。

## 4. 重新生成模板(可选)

`_build_templates.py` 是生成这 3 个模板初始建议值时用的一次性脚本,**不是**生产流程的一部分。
如果想从头重新生成模板(会覆盖已经手工填写的内容),可以运行:

```powershell
python D:\ReEDS-USCAN\employment\JEDI_postprocess\Canada_data_patch\_build_templates.py
```

正常使用流程中不需要运行这个脚本。

## 5. 加拿大省级输电工资

`compute_provincial_transmission_wages.py` 从加拿大统计局表 14-10-0444-01 提取
2022 年季度平均招聘时薪，并映射到输电 JEDI 的三类施工岗位：

- `72203 Electrical power line and cable workers` → Install and Repair；
- `72202 Power system electricians` → Substation；
- `73400 Heavy equipment operators` → Civil Construction。

优先使用“省 × 五位 NOC”的已公布数值。由于部分小省或小样本职业数据被抑制，缺值采用
`加拿大全国同 NOC 工资 × 本省全部职业工资 / 加拿大全部职业工资`，因此回退值仍全部来自
加拿大统计局，不再使用相邻美国州。季度年值是可用季度的简单平均；原始筛选行保存在
`can_source_data/statcan_14100444/14100444_transmission_wage_extract_2022.csv`。

输出 `canada_transmission_wage_patch.csv` 同时保留原始 CAD/小时、按 1.30 CAD/USD 转换的
JEDI 用 USD/小时、精确/回退标记和计算说明。随后 `merge_canada_data_patch.py` 会把相应三行写入
每个 `Canada_data/CA_*.xlsx` 的 `transmission_wages` 工作表，
`Canada_data/merge_canada_into_jedi.py` 再将这些值导入加拿大输电 JEDI 工作簿。

完整重建命令：

```powershell
python employment\JEDI_postprocess\Canada_data_patch\can_source_data\statcan_14100444\download_statcan_14100444.py
python employment\JEDI_postprocess\Canada_data_patch\compute_provincial_transmission_wages.py
python employment\JEDI_postprocess\Canada_data_patch\merge_canada_data_patch.py
python employment\JEDI_postprocess\Canada_data\merge_canada_into_jedi.py
```

### Other JEDI technologies and AIDC

The same processing script also writes `canada_provincial_wage_index.csv`. The index is the
province all-occupations wage divided by the Canada all-occupations wage. Other JEDI technology
models apply this StatCan index to their existing technology/occupation-specific base wages, so
the original job mix and dollar year are retained while US state wage proxies are removed.
The table is also copied to `employment/shared_data/canada_provincial_wage_index.csv` for the
AIDC employment pipeline's provincial wage audit fields.
