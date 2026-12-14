# 美国-加拿大州省AIDC的PUE与WUE的区域化估算方法

power usage effectiveness (PUE) 定义为数据中心设施总用电量与信息技术设备用电量之比：
$$
\mathrm{PUE}_r=\frac{E^{\mathrm{facility}}_r}{E^{\mathrm{IT}}_r},
$$
其中，$E^{\mathrm{facility}}_r$ 包括信息技术设备以及冷却、风机、水泵、供配电、不间断电源和照明等辅助系统的用电量，$E^{\mathrm{IT}}_r$ 为信息技术设备用电量。

water usage effectiveness (WUE) 定义为数据中心现场耗水量与信息技术设备用电量之比：
$$
\mathrm{WUE}_r=\frac{W^{\mathrm{onsite}}_r}{E^{\mathrm{IT}}_r},
$$
其中，$W^{\mathrm{onsite}}_r$ 主要包括冷却塔蒸发、飘水、排污以及加湿过程产生的现场耗水。本文以 $\mathrm{L\,kWh^{-1}}$ 单位表示 WUE。

州省一级的基准值由区域气候条件与统一的数据中心技术配置共同决定。室外空气温度、相对湿度和大气压力影响显热与潜热负荷、自然冷却可用时长、冷水机组运行状态、冷却塔换热性能及蒸发耗水需求。一般而言，较冷地区具有更长的自然冷却可用时间和更低的机械制冷需求；较热或较湿地区通常需要更高的冷却能耗，并可能在特定冷却配置下产生更高的现场耗水。

采用\cite{leiStatisticalAnalysisPredicting2020,leiClimateTechnologyspecificPUE2022}中的hybrid statistical and thermodynamics-based approach，并结合文献\cite{xiaoEnvironmentalImpactNetzero2025}中的参数设置，基于美国各州、加拿大各省按照人口密度加权\cite{uscensus_county_2025, statistics_canada_2021_population_density_da}平均的气象数据，计算baseline 场景下的各州省级的基准值 $\mathrm{PUE}^{\mathrm{base}}_r$ 和 $\mathrm{WUE}^{\mathrm{base}}_r$。由于上述基准值是在缺乏数据中心真实配置数据的情况下，通过取给定配置的最差和最优的平均值计算得到的，因此并不能反映真实的hypercale 的 AIDC 的设施配置所对应的PUE和WUE数值，而仅仅能够反映不同州省区域之间的气候差异性。

基于伯克利国家实验室发布的关于2025年美国数据中心的报告\cite{smithUnitedStatesData2026}，使用报告中给出的美国全国 PUE 的两个数值进行锚定：2024 年为 1.145，2030 年为 1.136。两锚点之间的年份采用线性插值，并以线性外推至 2022 年、向后外推至 2035 年。由此，任意年份 $t\in\mathcal{T}$ 的全国目标 PUE 为
$$
\begin{aligned}
\overline{\mathrm{PUE}}^{\mathrm{tar}}_t
&=1.145+
\frac{t-2024}{2030-2024}\left(1.136-1.145\right) \\
&=1.145-0.0015(t-2024).
\end{aligned}
$$
其中，$\overline{\mathrm{PUE}}^{\mathrm{tar}}_t$ 表示年份 $t$ 的全国目标 PUE，$t\in\mathcal{T}$。式（8）对 2024–2030 年给出线性插值，对区间外年份给出线性外推。因此，全国目标 PUE 在研究期内以每年 0.0015 的幅度下降，代表 AIDC 基础设施效率随时间逐步改善的情景假设。

由于 PUE 具有物理下限 1，可以缩放 $\mathrm{PUE}-1$ 所表示的附加设施能耗。首先计算基准状态下全国加权附加能耗强度：
$$
\overline{\Delta}^{\mathrm{base}}_{\mathrm{PUE}}
=\sum_{r\in\mathcal{R}}\omega_r
\left(\mathrm{PUE}^{\mathrm{base}}_r-1\right).
$$
其中，$\overline{\Delta}^{\mathrm{base}}_{\mathrm{PUE}}$ 表示基准状态下全国加权的 PUE 附加能耗强度，$\omega_r$ 为州 $r$ 的归一化数据中心权重，$\mathrm{PUE}^{\mathrm{base}}_r-1$ 为该州的基准附加设施能耗强度。

年份 $t$ 的缩放系数定义为
$$
\lambda_t=
\frac{\overline{\mathrm{PUE}}^{\mathrm{tar}}_t-1}
{\overline{\Delta}^{\mathrm{base}}_{\mathrm{PUE}}}.
$$
其中，$\lambda_t$ 表示年份 $t$ 的 PUE 附加能耗缩放系数，分子为全国目标 PUE 相对于理论下限 1 的附加部分，分母为基准状态下全国加权的附加能耗强度。采用同样的比例缩放，可以获得加拿大各省的PUE值。

最终州省级的 PUE 为
$$
\mathrm{PUE}_{r,t}
=1+\lambda_t\left(\mathrm{PUE}^{\mathrm{base}}_r-1\right).
$$
其中，$\mathrm{PUE}_{r,t}$ 表示州省 $r$ 在年份 $t$ 的hyperscale的 AIDC的 PUE，$\mathrm{PUE}^{\mathrm{base}}_r$ 为该州省的气候敏感型基准 PUE。


通过这种放缩方式，既使得美国州与加拿大各省气候差异的相对结构保持不变，又能够保证美国全国的数据中心比重加权平均严格等于全国目标值

基于伯克利国家实验室发布的关于2025年美国数据中心的报告\cite{smithUnitedStatesData2026}，高密度、AI 专用数据中心的全国 WUE 目标设为 $0.61~\mathrm{L\,kWh^{-1}}$。基准状态下的全国加权 WUE 为
$$
\overline{\mathrm{WUE}}^{\mathrm{base}}
=\sum_{r\in\mathcal{R}}\omega_r\mathrm{WUE}^{\mathrm{base}}_r.
$$
其中，$\overline{\mathrm{WUE}}^{\mathrm{base}}$ 表示基准状态下的全国加权 WUE，$\mathrm{WUE}^{\mathrm{base}}_r$ 表示州 $r$ 的气候敏感型基准 WUE。

WUE 缩放系数为
$$
\gamma=
\frac{0.61}{\overline{\mathrm{WUE}}^{\mathrm{base}}},
$$
其中，$\gamma$ 表示 WUE 整体缩放系数，$0.61~\mathrm{L\,kWh^{-1}}$ 为高密度、AI 专用数据中心的全国 WUE 目标值。采用同样的缩放系数，可以获得加拿大各省的PUE值。

相应的州省级 WUE 为
$$
\mathrm{WUE}_{r,t}
=\gamma\mathrm{WUE}^{\mathrm{base}}_r,
\qquad t\in\mathcal{T}.
$$
其中，$\mathrm{WUE}_{r,t}$ 表示州省 $r$ 在年份 $t$ 的最终 WUE。由于缺乏 WUE 在不同年份的报告值，因此同一州省在 2022–2035 年采用相同数值。


