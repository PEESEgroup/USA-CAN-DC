# ReEDS Case JEDI 运行说明

本文档说明如何使用 `D:\ReEDS-USCAN\employment\JEDI_postprocess` 中的脚本，对单个
ReEDS 案例输出运行 JEDI 后处理，并在后台监控 Excel 弹窗错误。

适用主脚本：

- `employment/JEDI_postprocess/case_construction_jedi.py`

相关辅助脚本：

- `employment/JEDI_postprocess/excel_popup_monitor.ps1`
- `employment/JEDI_postprocess/excel_popup_monitor.py`
- `employment/JEDI_postprocess/onshore_landbosse_direct.py`
- `employment/JEDI_postprocess/offshore_orbit_direct.py`

## 1. 作用范围

当前流程会：

- 读取 ReEDS case 的 `outputs/` 结果
- 将 ReEDS 新建机组映射到 JEDI 支持的技术
- 调用美国 workbook `jedi_us/` 或加拿大增强 workbook `jedi_canada/`
- 生成 construction / operating jobs、earnings、output、value added 的 CSV

当前主流程重点是：

- construction impacts 的事件级 JEDI 评估
- 基于事件结果派生 annual construction outputs
- 基于事件结果派生 annual operating outputs

不是完整覆盖所有 JEDI 技术的通用流程。

## 2. 前置条件

需要满足以下条件：

- Windows
- 本机安装 Excel
- Conda / Python 环境可运行 `case_construction_jedi.py`
- `employment/JEDI_postprocess/jedi_us/` 存在
- `employment/JEDI_postprocess/jedi_canada/` 存在时，可用于加拿大支持技术
- `LOCALAPPDATA\\landbosse-runtime\\python.exe` 存在
- `LOCALAPPDATA\\orbit-runtime\\python.exe` 存在

推荐先检查：

```powershell
python --version
Test-Path $env:LOCALAPPDATA\landbosse-runtime\python.exe
Test-Path $env:LOCALAPPDATA\orbit-runtime\python.exe
```

## 3. 输入与输出

案例输入目录格式：

- `<case_dir>\outputs\hierarchy.csv`
- `<case_dir>\outputs\cap_new_ivrt.csv`
- `<case_dir>\outputs\cap.csv`
- `<case_dir>\outputs\gen_ann.csv`

结果输出目录通常放在：

- `employment/JEDI_postprocess/results/<run_name>/`

常见输出文件：

- `build_coverage_report.csv`
- `supported_build_events.csv`
- `construction_impacts_raw.csv`
- `construction_impacts_errors.csv`
- `construction_impacts_annual.csv`
- `construction_impacts_annual_summary.csv`
- `operating_impacts_annual.csv`
- `operating_impacts_annual_summary.csv`
- `excel_popup_monitor.log`

默认会保留完整 modeled range。只有显式传入 `--min-output-impact-year` 时，才会过滤较早年份。

## 4. 推荐运行方式

推荐默认使用：

- 后台启动 Excel 弹窗监控
- 主流程加 `--offshore-direct-runtime`

原因：

- `--offshore-direct-runtime` 会让 offshore wind 走 `offshore_orbit_direct.py`
- 这样可以减少直接依赖 Excel VBA 宏 `RunORBIT`
- 对 ORBIT/NumPy 环境报错时，后台弹窗监控可以尽量自动关闭阻塞窗口

## 5. 运行前清理

如果上一次运行中断，先清理残留进程和旧结果目录。

### 5.1 查看相关进程

```powershell
Get-CimInstance Win32_Process |
Where-Object {
    $_.Name -in @('python.exe','pythonw.exe','EXCEL.EXE','powershell.exe') -and
    ($_.CommandLine -match 'case_construction_jedi|excel_popup_monitor|landbosse|orbit|JEDI_postprocess')
} |
Select-Object Name, ProcessId, CommandLine | Format-List
```

### 5.2 终止残留进程

先确认 PID，再终止：

```powershell
$targetIds = @(15452,11256,54340,32728,46228,56748)
foreach($procId in $targetIds){
    Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
}
```

如果只是想清掉自动化 Excel：

```powershell
Get-Process EXCEL -ErrorAction SilentlyContinue | Stop-Process -Force
```

### 5.3 清理旧输出目录

```powershell
$out = 'D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0'
if (Test-Path $out) {
    Remove-Item -LiteralPath $out -Recurse -Force
}
New-Item -ItemType Directory -Path $out -Force | Out-Null
```

## 6. 启动 Excel 弹窗监控

推荐使用 PowerShell 版本：

```powershell
$logPath = 'D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0\excel_popup_monitor.log'
$proc = Start-Process `
    -FilePath 'powershell.exe' `
    -ArgumentList @(
        '-NoProfile',
        '-ExecutionPolicy','Bypass',
        '-File','D:\ReEDS-USCAN\employment\JEDI_postprocess\excel_popup_monitor.ps1',
        '-LogPath',$logPath,
        '-PollSeconds','0.5'
    ) `
    -WindowStyle Hidden `
    -PassThru

$proc.Id
```

返回值就是监控进程 PID，后续可用于停止监控。

日志文件：

- `employment/JEDI_postprocess/results/<run_name>/excel_popup_monitor.log`

监控脚本会尝试自动处理这些窗口：

- `Error`
- `Microsoft Excel`
- `Microsoft Visual Basic`
- `xlwings`

## 7. 正式运行 JEDI 后处理

示例：

```powershell
python D:\ReEDS-USCAN\employment\JEDI_postprocess\case_construction_jedi.py `
  --case-dir D:\ReEDS-USCAN\runs_save\v0624_G0-F0-S0 `
  --output-dir D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0 `
  --offshore-direct-runtime
```

常用参数：

- `--case-dir`
- `--output-dir`
- `--offshore-direct-runtime`
- `--max-events`
- `--coverage-only`
- `--nameplate-scenario`
- `--money-year`
- `--macro-batch-size`
- `--macro-workers`
- `--static-workers`
- `--jedi-dir`
- `--canada-lookup-path`
- `--min-output-impact-year`

仅生成 coverage，不打开 Excel：

```powershell
python D:\ReEDS-USCAN\employment\JEDI_postprocess\case_construction_jedi.py `
  --case-dir D:\ReEDS-USCAN\runs_save\v0624_G0-F0-S0 `
  --output-dir D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0 `
  --coverage-only
```

## 8. 运行后检查

先检查主结果文件是否已经生成：

```powershell
Get-ChildItem D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0 |
Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
```

再看弹窗监控日志：

```powershell
Get-Content D:\ReEDS-USCAN\employment\JEDI_postprocess\results\v0624_G0-F0-S0\excel_popup_monitor.log -Tail 100
```

如果主命令超时，但以下文件已经写出，通常说明实际计算大概率已经完成：

- `construction_impacts_raw.csv`
- `construction_impacts_annual_summary.csv`
- `operating_impacts_annual_summary.csv`

此时应继续检查是否仍有残留主进程，而不是直接重跑。

## 9. 停止后台监控

```powershell
Stop-Process -Id <monitor_pid> -Force
```

例如：

```powershell
Stop-Process -Id 48776 -Force
```

确认已停止：

```powershell
Get-Process -Id 48776 -ErrorAction SilentlyContinue
```

## 10. 常见问题

### 10.1 Excel 弹窗阻塞

表现：

- Excel 在后台弹出 `Error`
- JEDI 主流程卡住
- `python` 或 `EXCEL.EXE` 长时间不退出

处理：

- 启动 `excel_popup_monitor.ps1`
- 重跑主流程
- 查看 `excel_popup_monitor.log`

### 10.2 ORBIT / NumPy 导入错误

典型报错：

- `ImportError: Unable to import required dependencies: numpy`
- `No module named 'numpy.core._multiarray_umath'`

这类问题通常来自：

- `orbit-runtime` 或 `landbosse-runtime` 的 Python 环境损坏
- runtime 环境里的 `numpy/pandas` 与其 Python 版本不兼容

建议：

- 优先保留 `--offshore-direct-runtime`
- 检查 `LOCALAPPDATA\orbit-runtime\python.exe`
- 必要时重建 runtime 环境

注意：

- 弹窗监控只能关闭窗口，不能修复坏掉的 Python runtime

### 10.3 主命令超时，但结果已写完

表现：

- 外层命令返回 timeout
- 但结果 CSV 已全部生成

处理：

- 先检查是否还有 `case_construction_jedi.py` 主进程
- 如果没有残留进程且结果文件齐全，优先视为“计算已完成”
- 不要立刻清空结果重跑

### 10.4 加拿大 workbook 使用问题

默认逻辑：

- 加拿大支持技术优先用 `employment/JEDI_postprocess/jedi_canada/`
- 美国技术默认用 `employment/JEDI_postprocess/jedi_us/`

当前例外：

- 加拿大 `offshore wind` 没有 Canada 专用 offshore workbook
- 它会回退到 `jedi_us/` 的 offshore workbook，再配合 proxy 输入运行；经济乘数（Jobs/Earnings/
  Output/Value Added）完全没有省级校准，只有地理气候类代理输入（analysis_area/orbit_region/
  weather）——目前 ReEDS-USCAN 情景里加拿大离岸风电装机基本为零，暂无实际影响
- 加拿大 `land-based wind`（2026-08 起）不再依赖一份所有省共用的 `jedi_canada/jedi-onwind-model/
  jedi-lbw-model.xlsm`，而是每个省一份独立 workbook：
  `jedi_canada/jedi-onwind-model/jedi-lbw-model__<省缩写>.xlsm`。`case_construction_jedi.py` 的
  `resolve_workbook_path()` 按事件的 `st` 字段自动选择对应文件；Location 输入仍然是
  `CA_*.xlsx` 模板 `onwind_state_defaults.default_state_proxy` 指定的美国代理州（例如安大略仍是
  "Michigan"），但该代理州自己那一列的 Jobs/Earnings/Output/Value Added 数据，已经被对应省份的
  真实 2022 StatCan 乘数原地覆写——不是"所有省份变成同一个代理"这种需要修复的状态，而是设计如此
  （风资源/工程造价缺省值仍然代理，经济乘数不再代理）。详见
  `Canada_data/README.md` 和 `Canada_data/canada_data_requirements.md`。

## 11. 建议给后续 Codex 的执行顺序

后续如果让 Codex 自动跑 JEDI，建议按这个顺序执行：

1. 检查 case 输出目录是否完整
2. 检查 `landbosse-runtime` / `orbit-runtime` 是否存在
3. 检查是否有残留 `case_construction_jedi.py`、Excel、旧 monitor 进程
4. 清理旧输出目录
5. 启动 `excel_popup_monitor.ps1`
6. 运行 `case_construction_jedi.py --offshore-direct-runtime`
7. 检查结果目录文件是否完整
8. 检查监控日志
9. 关闭 monitor 进程

## 12. 最小可复用命令模板

```powershell
$caseDir = 'D:\ReEDS-USCAN\runs_save\v0624_G0-F0-S0'
$runName = 'v0624_G0-F0-S0'
$outDir = "D:\ReEDS-USCAN\employment\JEDI_postprocess\results\$runName"
$logPath = "$outDir\excel_popup_monitor.log"

if (Test-Path $outDir) {
    Remove-Item -LiteralPath $outDir -Recurse -Force
}
New-Item -ItemType Directory -Path $outDir -Force | Out-Null

$monitor = Start-Process `
    -FilePath 'powershell.exe' `
    -ArgumentList @(
        '-NoProfile',
        '-ExecutionPolicy','Bypass',
        '-File','D:\ReEDS-USCAN\employment\JEDI_postprocess\excel_popup_monitor.ps1',
        '-LogPath',$logPath,
        '-PollSeconds','0.5'
    ) `
    -WindowStyle Hidden `
    -PassThru

python D:\ReEDS-USCAN\employment\JEDI_postprocess\case_construction_jedi.py `
  --case-dir $caseDir `
  --output-dir $outDir `
  --offshore-direct-runtime

Stop-Process -Id $monitor.Id -Force -ErrorAction SilentlyContinue
```
