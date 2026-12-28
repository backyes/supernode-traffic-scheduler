# supernode-traffic-scheduler

面向**超节点 Scale-up 物理共享带宽域（无硬件 QoS 依赖）**的四范式建模与微秒级离散事件仿真（DES）分析平台，用于量化对比**静态带宽分割（Static Partitioning）**与**纯 Runtime 细粒度动态编排（微秒级门控原语 + 三层闭环校正）**的性能差异与物理边界。

## 核心特性

1. **八参数正交输入框架**：实时联动调节 $B, D_{prio}, T_{comp}, \eta, D_{bg}, T_{guard}, M, \alpha$ 以及高级工程扰动项（`f_attn`、微块粒度 `chunk_kb`、MoE 热点路由偏斜 $\sigma_{skew}$、固定通信延迟 $T_{lat}$、计算抖动 `jitter_cv`、跨 Rank 同步偏斜 $\delta_{skew}$、Index Share 非均匀层间分布）。
2. **四范式建模引擎（互相交叉验证）**：
   - **M1 阶段占空比与等效带宽模型**：锚定超节点主流 **DP Attention + EP MoE** 部署（单 Batch / SBO / Mega MoE 范式），量化 DP Attention 空窗期 $1/(1-\alpha)$ 倍瞬时带宽红利与全周期等效背景带宽 $\bar{B}_{bg,dyn} = \gamma_{eff}^{net} B$ vs $(1-\alpha)B$。
   - **M2 关键路径与 Roofline 解析模型**：60 步高精二分精确求解静态上帝视角最优切分交点 $\alpha^*$（严格满足信息论带宽守恒下界 $(D_{prio}+D_{bg})/B$），对比负载压力斜率 $1/B$ vs $1/[(1-\alpha)B]$，内嵌三工况区间分类器与 **EP 吞吐非线性损失评估**（Overlap 溢出拐点 $\alpha_{crit}$ + $\sigma_{skew}$ 放大 + TPOT SLO 二阶降 Batch 估算）。
   - **M3 网络演算服务曲线模型**：对比 $\beta_{dyn}(t)$ 与 $\beta_{static}(t)$，精确定位最坏相位单次交叉临界数据量 $D_{crit} = \frac{1-\alpha}{\alpha}B(T_{ep}+T_{guard})$，严谨界定动态分时的优势与退化边界。
   - **M4 微秒级 DES 离散事件仿真与三层闭环校正**：事件驱动复现设备端无分支状态机 `OrchestratorState`、三原语（`PrioWindow_Enter/Exit`、`BgTransfer_Opportunistic`、`BgTransfer_SyncBarrier`）、SBO 提前关门、Index Share 跨层前瞻及 30-Step Chunk / Step / 多 Step AIMD 闭环收敛。
3. **内置 6 大典型推理/训练工况预设**：覆盖默认 Decode + SBO / Mega MoE、Serial 无重叠基线、Heavy KV 极限卸载、Prefill 高爆发、TBO/DBO 极致重叠退化边界、以及训练侧激活卸载 + 尖峰分布。
4. **可视化与一键导出**：
   - 原生 SVG 微秒级双轨时序甘特图（单层微观 / Index Share $M$ 层全景切换、悬停详情、DES 实测 6 类链路时间占比）；
   - 全 $\alpha$ 扫参 U 型曲线 + 验证矩阵、负载斜率 + 网络演算双图、EP 吞吐损失图、30-Step 三层闭环收敛图；
   - 一键导出**独立离线可交互 HTML 评估报告**与**结构化 Markdown 报告**。

## 内置 6 大工况验证基准（确定性校准模式）

| 预设工况 | 核心配置 ($B / D_{prio} / T_{comp} / \eta / D_{bg} / T_{guard} / M$) | 最优交点 $\alpha^*$ | 静态极限耗时 | Runtime 动态耗时 | 对标 $\alpha^*$ 提速 | DES 误差 | 判定区间 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. Typical Decode + SBO / Mega MoE** | 400 / 30 / 175 / 0.50 / 45 / 10 / 4 | `0.5398` | 244.5 μs | **212.5 μs** | **+15.0%** | 0.0000 μs | 区间一（全速零顺延最优） |
| **2. Serial No-Overlap 基线** | 400 / 30 / 175 / 0.00 / 20 / 10 / 4 | `0.8129` | 267.3 μs | **250.0 μs** | **+6.9%** | 0.0000 μs | 区间一（全速零顺延最优） |
| **3. Heavy KV Prefetch 极限卸载** | 400 / 30 / 175 / 0.50 / 90 / 10 / 4 | `0.2761` | 310.8 μs | **310.0 μs** | **+0.3%** *(vs α=0.8: +262.9%)* | 0.0000 μs | 区间二（部分顺延帕累托） |
| **4. Prefill / Large Batch Burst** | 400 / 240 / 350 / 0.60 / 40 / 15 / 4 | `0.8571` | 700.0 μs | **700.0 μs** | **+0.0%** *(触达物理下界)* | 0.0000 μs | 区间二（部分顺延帕累托） |
| **5. TBO / DBO 极致重叠退化边界** | 400 / 30 / 175 / 0.85 / 42 / 25 / 4 | `0.4719` | 198.8 μs | 205.0 μs | -3.0% *(降级警戒演示)* | 0.0000 μs | 区间三（非最优反超夹缝） |
| **6. 训练侧激活卸载 + 尖峰分布** | 400 / 240 / 450 / 0.40 / 120 / 15 / 4 | `0.6910` | 971.0 μs | **915.0 μs** | **+28.7%** *(跨层前瞻)* | 0.0000 μs | 区间二（部分顺延帕累托） |

## 快速使用

`index.html` 为**零外部依赖单文件自包含 Web 应用**，无需编译或安装依赖：

```bash
# 方式 1：直接用浏览器打开
open index.html        # macOS
xdg-open index.html    # Linux

# 方式 2：本地静态服务预览
python3 -m http.server 8080
# 访问 http://localhost:8080
```

也可在仓库 **Settings → Pages** 中启用 GitHub Pages（选择 `main` 分支根目录）直接在线托管演示。

## 自动化数学一致性与 DES 校验

仓库内置 Node.js 校验脚本，验证所有 6 大预设工况的解析模型与 DES 仿真 `0.0000 μs` 误差、信息论带宽守恒下界 $(D_{prio}+D_{bg})/B$、以及全视图渲染完整性：

```bash
node tests/verify_parity.mjs
```

## 目录结构

```text
supernode-traffic-scheduler/
├── index.html                           # 零依赖离线自包含交互式仿真评估平台
├── docs/
│   └── modeling_and_simulation_plan.md  # 四范式建模理论与微秒级 DES 仿真规格书
├── tests/
│   └── verify_parity.mjs                # 数学守恒性、DES 精度一致性与渲染自检脚本
└── README.md
```
