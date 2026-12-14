# 美国与加拿大 AI 数据中心容量预测（2022–2035）

本项目按 [`methodology.tex`](methodology.tex) 实现架构中性的 AI 加速器服务器容量模型。核心结果是年末在役服务器额定 IT 容量（GW-IT），不包含制冷、供配电损耗、PUE 折算设施容量或年均运行负荷。

## 方法口径

- 2022–2030：由 CoWoS 供给、AI 分配比例、参考加速器代际、有效晶圆产出、服务器配置及额定功率计算高端 AI 加速器服务器新增容量；低端服务器容量单独计算。
- 三个主情景均采用统一的 Moderate 服务器功率路径（10.2/14.3/16.5/21.2 kW/server）；低、中情景使用 Standard 代际采用，高情景使用 Accelerated 代际采用。
- CoWoS 派生的高端容量被解释为 GPU 与定制 ASIC 的架构中性等效容量，不再追加独立 ASIC 项，也不再使用 0.85/1.00/1.15 的 ASIC 部署乘数。
- 年度新增容量按 12 个等量月度批次进入五年寿命退役队列，得到年末存量与全年平均存量。
- 2031–2035：对 2022–2030 年完整新增容量轨迹拟合以 2033 年为峰值的约束对数二次扩散函数，并与 2030 年连续衔接。
- 加拿大容量由同年美国容量乘以加拿大/美国容量比例得到；比例从 2024 年的 `1/56` 沿端点归一化 Logistic 路径收敛至 2035 年的 8%/10%/12%。

## 运行

```bash
python scripts/run_pipeline.py
```

该命令依次运行四个阶段、传递中间表、执行审计、写出 2022–2035 年汇总结果并重绘全部情景图。

## 重新拟合的扩散参数

| 情景 | 2030 年新增容量 A(2030)（GW/年） | κ（年⁻²） | log RMSE | log R² |
|---|---:|---:|---:|---:|
| 低 | 12.9012 | 0.01911313 | 0.3188 | 0.8743 |
| 中 | 17.8431 | 0.02315549 | 0.2441 | 0.9395 |
| 高 | 22.7393 | 0.02626145 | 0.2021 | 0.9645 |

完整拟合诊断见 [`results/stage4_topdown_2031_2035/calibration_metrics.csv`](results/stage4_topdown_2031_2035/calibration_metrics.csv)。

## 主要结果

| 年份 | 美国-低 | 美国-中 | 美国-高 | 加拿大-低 | 加拿大-中 | 加拿大-高 |
|---:|---:|---:|---:|---:|---:|---:|
| 2030 | 62.31 | 76.23 | 89.84 | 3.38 | 5.03 | 6.99 |
| 2035 | 73.78 | 104.99 | 136.77 | 5.90 | 10.50 | 16.41 |

单位均为年末在役额定 IT 容量（GW-IT）。2030–2035 年美国容量累计变化为 18.40%、37.73% 和 52.25%。

## 输出

- [`results/us_canada_capacity_2022_2035.csv`](results/us_canada_capacity_2022_2035.csv)：美国/加拿大低、中、高情景年末存量。
- [`results/us_canada_capacity_net_addition_2022_2035.csv`](results/us_canada_capacity_net_addition_2022_2035.csv)：含退役影响的年度净增量。
- [`results/stage4_topdown_2031_2035/annual_new_capacity_2022_2035.csv`](results/stage4_topdown_2031_2035/annual_new_capacity_2022_2035.csv)：用于拟合及外推的年度毛新增容量。
- [`results/us_canada_stock_2022_2035.png`](results/us_canada_stock_2022_2035.png)：两国容量存量图。
- [`results/us_canada_net_addition_2022_2035.png`](results/us_canada_net_addition_2022_2035.png)：两国净增量图。

各阶段的 `audit_checks.csv` 与 `run_manifest.json` 记录输入恒等式、连续性、情景排序、峰值年份、退役队列和输出口径检查。
