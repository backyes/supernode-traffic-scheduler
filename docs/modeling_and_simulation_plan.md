# 超节点 Scale-up 共享带宽建模思路与微秒级 DES 仿真计划（定稿版）

> [!NOTE]
> 本文档整合了 [05_02_超节点 Scale-up 带宽调度与细粒度流量编排调研报告（V10/V12）](https://docs.google.com/document/d/1grJwIehqRjhIdP1uZtNGt-pSykDmJ9NR5EHUd0nWpLk/edit) 第 5–7 章与附录 C/D/G 的核心理论，结合 **EP 吞吐非线性衰减**、**EP + DP Attention 阶段占空比建模**、**网络演算服务曲线** 以及 **DeepSeek-V4.1 `DeepInfer` 超节点真实部署范式**，形成完整的建模与仿真实现蓝图，作为平台实现的技术规格基准。

---

## 1. 总体思路：为什么采用「四范式建模 + 双模 DES 仿真」？

单一的解析公式容易被质疑“忽略了微块排空、抖动与闭环收敛”；而单一的离散事件仿真（DES）又容易变成“黑盒”，难以一眼讲清全局拐点与理论边界。因此，整个评估体系设计为**自上而下互相校验的四层建模架构**：

```mermaid
flowchart LR
    Input["八参数正交输入 + 可选扰动项<br/>B, D_prio, T_comp, eta, D_bg, T_guard, M, alpha"]

    subgraph Analytical["宏观解析层（毫秒级闭式/数值求解）"]
        M1["M1 阶段占空比与等效带宽模型<br/>DP Attention 4x 瞬时带宽与全周期判据"]
        M2["M2 关键路径与 Roofline 模型<br/>全局最优 alpha* / 负载斜率 / EP 吞吐损失"]
        M3["M3 网络演算服务曲线模型<br/>最坏相位交叉点 D_crit 与时延上界"]
    end

    subgraph Simulation["微观仿真层（微秒级事件驱动引擎）"]
        M4["M4 微秒级 DES 仿真器<br/>三原语状态机 + SBO 提前关门 + 三层闭环校正"]
    end

    Out["交互式可视化与报告导出<br/>微秒甘特图 / U型曲线 / 斜率图 / 闭环收敛 / 一键导出 HTML & MD"]

    Input --> M1
    Input --> M2
    Input --> M3
    Input --> M4
    M1 --> Out
    M2 --> Out
    M3 --> Out
    M4 --> Out
    M2 -. "确定性模式 1:1 交叉校验" .- M4
```

| 建模范式 | 核心数学/计算手段 | 回答的核心工程问题 |
| :--- | :--- | :--- |
| **M1：阶段占空比 / 等效带宽模型** | 全周期等效背景带宽 $\bar{B}_{bg,dyn} = \gamma_{eff}^{net} B$ vs $(1-\alpha)B$ | 在主流 **DP Attention + EP** 超节点架构下，动态分时拿全带宽（如 4× 静态）在什么空窗占比下稳赢？ |
| **M2：关键路径与 Roofline 模型** | 闭式/数值求 $\alpha^*$、斜率 $1/B$ vs $1/[(1-\alpha)B]$、EP Overlap 溢出拐点 $\alpha_{crit}$ | 静态切分对 **EP 吞吐** 的真实非线性打击多大？对标上帝视角最优 $\alpha^*$ 动态还能赢多少？ |
| **M3：网络演算服务曲线模型** | $\beta_{static}(t)=(1-\alpha)Bt$ vs $\beta_{dyn}(t)=B[t-(T_{ep}+T_{guard})]^+$ | 动态分时是否“无条件永远更好”？极小块撞上高优脉冲的精确反超临界点 $D_{crit}$ 在哪？ |
| **M4：微秒级 DES + 三层闭环** | 事件队列驱动设备端 `OrchestratorState`、三原语、跨层前瞻与多 Step AIMD 闭环 | 真实微块排空、SBO 提前关门、$T_{comp}$ 抖动、跨 Rank `delta_skew` 下，实测空窗利用率与尾延迟如何收敛？ |

---

## 2. 建模思路深度展开

### 2.1 输入变量体系：8 核心正交主参数 + 可选扰动参数

#### A. 8 个核心正交输入参数（严格对齐 V12 报告第 5.6.1 节）

| 参数 | 物理含义 | 调节范围 | 默认基准（SBO） | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| $B$ | Scale-up 单卡共享物理总带宽 | 100 – 1200 GB/s | 400 GB/s | 覆盖 400G / 900G 超节点规格 |
| $D_{prio}$ | 单层高优关键通信总量（EP dispatch + combine / TP） | 5 – 480 MB | 30 MB | 默认按 50% Dispatch + 50% Combine 拆分 |
| $T_{comp}$ | 单层纯计算总耗时（DP Attention + Expert GEMM） | 50 – 800 μs | 175 μs | 内部按可调占比 $f_{attn}$（默认 45%）拆分为 $T_{attn}$ 与 $T_{gemm}$ |
| $\eta$ | MoE EP 通算叠合度（Overlap Ratio） | 0.00 – 1.00 | 0.50 | 0 串行；0.4–0.6 SBO/Mega MoE；≥0.85 DBO/TBO |
| $D_{bg}$ | 单层次优背景卸载总量（稀疏 KV 预取 / 激活卸载回读） | 5 – 200 MB | 45 MB | 支持均匀分布或组内非均匀尖峰分布 |
| $T_{guard}$ | 单层累计排空保护带开销（$k \cdot g$） | 0 – 50 μs | 10 μs | 默认单层 $k=2$ 次关门（Dispatch 前、Combine 前） |
| $M$ | Index Share 共享组内 Shared 层数 | 1 – 16 层 | 4 层 | 对应 GLM-5 / Index Share 组级累计延迟 |
| $\alpha$ | 静态带宽切分高优占比 | 0.05 – 0.95 | 0.80 / 联动 $\alpha^*$ | 高优分得 $\alpha B$，背景分得 $(1-\alpha)B$ |

#### B. 可选扩展工程参数（默认置为理想值，保证解析与 DES 1:1 严格对齐；开启后展示真实扰动）

- **微块粒度 `chunk_size`**：128 KB – 4 MB（默认 512 KB），决定单微块发射时长与在途排空下界。
- **MoE 热点路由偏斜 $\sigma_{skew}$**：1.0 – 2.0（默认 1.0，典型工程值 1.1–1.5，参考 `DeepInfer` EPLB 实测 `moe_lb ≈ 1.09`、未平衡时可达 1.5+）。
- **固定通信延迟项 $T_{lat}$**：0 – 30 μs（默认 0 μs；用于 $\alpha$-$\beta$ 延迟模型评估小 Batch Decode）。
- **计算抖动系数 `jitter_cv`**（0% – 25%）与 **跨 Rank 同步偏斜 `delta_skew`**（0 – 15 μs）：用于驱动 DES 多 Step 三层闭环校正。
- **Index Share 层间负载分布 `bg_profile`**：均匀（Uniform）/ 前重后轻（Front-loaded）/ 尾部突发（Burst），用于检验跨层前瞻预取（报告 5.5.2 节情况 B）的额外收益。

---

### 2.2 范式 M1：阶段占空比与等效带宽倍增模型（EP + DP Attention 视角）

针对超节点单 Batch / SBO / Mega MoE 主流部署（如 `DeepInfer` 在单个超节点内跑 DP Attention + EP64）：

1. **内生基准时序与有效空窗因子**（修正报告 5.1.1 节分母多余 `/ α` 的笔误）：
   $$T_{prio,full} = \frac{D_{prio}}{B}, \qquad T_{base}(\eta) = T_{comp} + (1 - \eta) T_{prio,full}$$
   $$T_{idle}(\eta) = \max\!\left(0,\; T_{comp} - \eta T_{prio,full}\right), \qquad \gamma_{eff}(\eta) = \frac{T_{idle}(\eta)}{T_{base}(\eta)}$$
2. **扣除保护带后的净可用空窗与占空比**：
   $$T_{win,dyn} = \max\!\left(0,\; T_{idle}(\eta) - T_{guard}\right), \qquad \gamma_{eff}^{net} = \frac{T_{win,dyn}}{T_{base}(\eta)}$$
3. **瞬时带宽倍率与全周期等效带宽判据**：
   - **DP Attention 空窗期瞬时带宽倍率**：$R_{inst}(\alpha) = \frac{B}{(1-\alpha)B} = \frac{1}{1-\alpha}$（如静态保高优 $\alpha = 0.75 \sim 0.80$ 时，动态瞬时带宽为静态的 **$4.0\times \sim 5.0\times$**）。
   - **全周期等效背景平均带宽**：$\bar{B}_{bg,dyn} = \gamma_{eff}^{net} \cdot B$。
   - **一阶直观胜负红线**：
     $$\gamma_{eff}^{net} > 1 - \alpha \iff \bar{B}_{bg,dyn} > B_{bg,static}$$
     只要扣除保护带后的净空窗占比高于静态分给背景的比例（例如 60% > 25%），动态编排就在**高优零劣化**的前提下，同时实现**全周期平均背景带宽严格碾压**。

---

### 2.3 范式 M2：关键路径、全局最优 $\alpha^*$ 与 EP 吞吐非线性衰减模型

#### A. 双方案端到端延迟与三工况区间分类
- **Runtime 动态编排**：
  - 无惩罚容量上限：$D_{bg,max,dyn} = B \cdot T_{win,dyn}$
  - 同步 Flush 补齐顺延（超载斜率恒为 $1/B$）：$T_{stall,dyn} = \frac{\max(0,\; D_{bg} - D_{bg,max,dyn})}{B}$
  - 单层总耗时与 $M$ 层组延迟（均匀负载）：$T_{total,dyn} = T_{base} + T_{stall,dyn}$， $T_{group,dyn} = M \cdot T_{total,dyn}$
  - 非均匀负载下采用报告 5.5.2 节**情况 B 跨层前瞻前缀强刷公式**：
    $$T_{group,dyn}^{lookahead} = M \cdot T_{base} + \max_{k \in \{1..M\}} \left[\frac{\max\!\left(0,\; \sum_{i=1}^k D_{bg,i} - k \cdot D_{bg,max,dyn}\right)}{B}\right]$$
- **静态带宽分割与两套前台口径**：
  - **V12 标准解析口径**（与文档公式完全一致）：
    $$T_{fg,static}(\alpha) = T_{comp} + (1 - \eta)\frac{T_{prio,full}}{\alpha}$$
  - **物理 Roofline 截断校准口径**（防止 $\alpha$ 很小时出现“重叠时长超过实际可重叠计算时长 $T_{comp,ovl}$”的非物理假象）：
    $$T_{fg,static}^{phys}(\alpha) = T_{comp} + \max\!\left((1-\eta)\frac{T_{prio,full}}{\alpha},\; \frac{T_{prio,full}}{\alpha} - T_{comp,ovl}\right)$$
    当 $\alpha \ge \alpha_{crit} = \frac{\eta T_{prio,full}}{T_{comp,ovl}}$ 时与 V12 口径完全一致；一旦 $\alpha < \alpha_{crit}$，EP 通信溢出计算掩盖窗口，每少一点带宽均 1:1 暴露在关键路径上！
  - 背景耗时（超载斜率为 $1/[(1-\alpha)B]$）：$T_{bg,static}(\alpha) = \frac{D_{bg}}{(1-\alpha)B}$
  - 单层与组级总耗时：$T_{total,static}(\alpha) = \max\!\left(T_{fg,static}(\alpha),\; T_{bg,static}(\alpha)\right)$，$T_{group,static}(\alpha) = M \cdot T_{total,static}(\alpha)$

#### B. 全局最优切分交点 $\alpha^*$ 的精确求解
令 $c_1 = (1-\eta)T_{prio,full}$，$c_2 = D_{bg}/B$，联立 $T_{comp} + \frac{c_1}{\alpha^*} = \frac{c_2}{1-\alpha^*}$ 化为标准一元二次方程：
$$T_{comp}(\alpha^*)^2 + (c_1 + c_2 - T_{comp})\alpha^* - c_1 = 0$$
取 $(0, 1)$ 内唯一正根（当 $\eta=1$ 即 $c_1=0$ 时退化为 $\alpha^* = \max(0.01, 1 - c_2/T_{comp})$）；在 Roofline 截断口径下则用区间二分法求解至 $10^{-6}$ 精度，并与 0.001 步长全 $\alpha$ 扫描结果交叉校验。

> [!IMPORTANT]
> 按此精确求根公式，典型 SBO 工况（$B=400, D_{prio}=30, T_{comp}=175, \eta=0.5, D_{bg}=45, T_{guard}=10, M=4$）下的精确静态最优交点为 **$\alpha^* \approx 0.5398$**（$T_{total,static}(\alpha^*) = 244.47\ \mu\text{s}$，组延迟 $0.978\text{ ms}$，相对 Runtime 的 $212.5\ \mu\text{s}$ 仍慢 **15.0%**），将自动修正文档示例表 5.6.3 中的 `0.391` 数值笔误。

#### C. 静态带宽切分对 EP 吞吐的非线性影响评估（新增核心指标）
在平台中单独建模静态切分对前台 EP 吞吐的 4 重冲击：
1. **EP 通信耗时膨胀率**：$\text{Inflation}_{ep}(\alpha) = \frac{T_{lat} + \sigma_{skew} D_{prio}/(\alpha B)}{T_{lat} + \sigma_{skew} D_{prio}/B}$
2. **Overlap 溢出临界点 $\alpha_{crit}$**：直观标注“安全掩盖区”与“通信受限悬崖区”分界线。
3. **固定并发下的前台 EP 吞吐保留率**：$\text{Retain}_{ep}(\alpha) = \frac{T_{base}(\sigma_{skew})}{T_{fg,static}^{phys}(\alpha, \sigma_{skew})} \times 100\%$
4. **TPOT SLO 约束下的二阶有效吞吐估算**：假设 Decode 阶段受固定 TPOT 预算约束，展示当步时被静态切分拉长时，为守住 TPOT 被迫压缩并发度带来的综合吞吐衰减区间。

---

### 2.4 范式 M3：网络演算服务曲线模型（回答“是否永远更好”）

- **静态背景服务曲线**：$\beta_{static}(t) = (1 - \alpha) B \cdot t$（连续低速滴灌）。
- **动态背景最坏相位服务曲线**：在单个高优脉冲起点触发的最坏相位下，$\beta_{dyn}^{worst}(t) = B \cdot [t - (T_{ep} + T_{guard})]^+$，跨多周期呈阶梯折线爬升。
- **精确时间/数据量交叉边界**：
  $$t_{cross} = \frac{T_{ep} + T_{guard}}{\alpha}, \qquad D_{crit} = \frac{1-\alpha}{\alpha}\,B\,(T_{ep} + T_{guard})$$
  - 当单次搬运量 $D_{bg} < D_{crit}$ **且**恰好撞在高优脉冲起点（最坏相位）时，静态服务曲线短暂领先；
  - 当 $D_{bg} > D_{crit}$ 或跨越完整周期（且 $\gamma_{eff}^{net} > 1-\alpha$）时，动态服务曲线以斜率 $B$ 永久压制静态的 $(1-\alpha)B$。

---

## 3. 微秒级 DES 离散事件仿真计划

### 3.1 双运行模式设计

1. **确定性校准模式（Deterministic Parity Mode）**
   - 关闭随机抖动与偏斜（`jitter_cv = 0`, `delta_skew = 0`, $\sigma_{skew} = 1.0$），各层 $D_{bg,j}$ 均匀。
   - 目的：验证 DES 事件推进结果的端到端步时、Flush 顺延与解析模型 **1:1 严格一致**，同时生成清晰精确的微秒级双轨甘特图。
2. **工程扰动与三层闭环模式（Stochastic + 3-Layer Closed-Loop Mode）**
   - 连续仿真 $N_{steps} = 30$ 个推理 Step（每 Step 包含 1 个 Index Share 组、$M$ 个 Shared 层，共 $30 \times M$ 层微秒级事件流）。
   - 注入可控扰动：$T_{comp}$ 随机抖动、跨 Rank 偏斜 `delta_skew`、热点路由偏斜 $\sigma_{skew}$、组内各层非均匀 KV 需求 $D_{bg,j}$。
   - 目的：真实检验 **三原语防撞机制**、**跨层前瞻吸收尖峰** 以及 **Chunk / Step / 多 Step 三层闭环的动态收敛过程**。

### 3.2 设备端无分支状态机与事件流设计

DES 引擎维护与报告第 7.2 / 7.4 节完全同构的设备端控制块 `OrchestratorState`：
- `prio_active`（高优活跃门控计数）
- `inflight_bg_bytes`（在途微块字节数，反映无硬件抢占下的排空物理惯性）
- `group_cursor` 与 `layer_prefix_target[0..M-1]`（Index Share 组级累计游标与每层前缀消费红线）
- `budget_chunks_left`（当前空窗剩余微块预算）
- `guard_ticks`（当前动态校准后的排空保护带）

单 Shared 层 $j$ 的主副流离散事件交互流程如下：

```mermaid
sequenceDiagram
    participant Main as "主流 (AI 计算核 + 高优 EP 引擎)"
    participant State as "OrchestratorState (设备端原子控制块)"
    participant DMA as "副流 (独立 DMA 微块引擎)"
    participant Link as "Scale-up 共享物理链路 (带宽 B)"

    Main->>State: "BgTransfer_SyncBarrier(j): 查 group_cursor >= prefix[j]?"
    alt "空窗已提前搬完 (Zero-Wait)"
        State-->>Main: "零等待穿透"
    else "窗口受压未搬完 (Flush 兜底)"
        Main->>Link: "同步流全速 Flush 补齐残差 (斜率 1/B)"
        Link-->>Main: "落盘完成 (记录 T_stall)"
    end

    Note over Main,DMA: "DP Attention 计算阶段 (prio_active == 0)"
    loop "Chunk 级微块伺机发射 (BgTransfer_Opportunistic)"
        DMA->>State: "核验 prio_active==0 且 预算>0 且 距关门>guard_ticks"
        DMA->>Link: "全速 B 发射 chunk_bytes，推进 group_cursor (可跨层前瞻)"
    end

    Main->>State: "PrioWindow_Enter(dispatch): prio_active++"
    Note over State,Link: "排空保护带 guard_ticks: 等待 inflight_bg_bytes 归零"
    Main->>Link: "EP Dispatch 全速独占传输"
    Main->>State: "PrioWindow_Exit: prio_active-- (重开空窗)"

    Note over Main,DMA: "Expert GEMM 阶段 (SBO 模式下在 t_sig0 - guard 提前关门)"
    DMA->>Link: "利用剩余 GEMM 净空窗继续前瞻搬运"
    Main->>State: "PrioWindow_Enter(combine): SBO 提前置忙并排空"
    Main->>Link: "EP Combine 全速独占传输 (零劣化)"
    Main->>State: "PrioWindow_Exit: 进入第 j+1 层"
```

### 3.3 DES 核心细节处理（让仿真真正“像硬件”）

1. **物理在途排空与碰撞真实建模**：
   - 每个微块（如 512 KB）一旦发射，在 `chunk_size / B`（约 1.28 μs @ 400 GB/s）内**不可撤销**。
   - 若用户故意把 $T_{guard}$ 调得过小（小于物理排空时间 + `delta_skew`），DES 会**真实记录碰撞重迭时间**并把这部分争用折算进高优 EP 尾延迟膨胀——让评审直观看到“保护带为什么不能为 0，也不能过大”的真实物理权衡！
2. **SBO 提前关门 vs TBO 空窗挤压**：
   - 当 $\eta = 0$：Attention 与整个 Expert GEMM 均为完整干净空窗。
   - 当 $0 < \eta \le 0.70$（SBO / Mega MoE 风格）：Combine 的 `PrioWindow_Enter` 严格前移至 Down GEMM 首个 signal 触发点 $t_{sig,0} = t_{gemm\_end} - \eta T_{prio,full}$ 之前的 $g$ 处，精确可视化提前关门点。
   - 当 $\eta > 0.70$（TBO/DBO 双微批交错）：另一微批的 EP 通信侵入 DP Attention 空窗，压缩可用时间缝隙，低于最小准入门槛时触发**自动降级策略**（暂停伺机注入，改由 `SyncBarrier` 集中全速补齐）。
3. **三层闭环校正逻辑（L1 / L2 / L3）**：
   - **L1（Chunk 级，微秒）**：每发 1 个微块检查 `prio_active` 与预算，遇高优立停并保留游标。
   - **L2（Step 级，毫秒）**：统计本 Step 的 `collision_us`、`flush_stall_us`、`idle_waste_us` 与实测通信空窗利用率 $\hat{\gamma}_{util}$。
   - **L3（多 Step 级，滑动窗口 AIMD 校正）**：
     - 碰撞检测 → 保护带快速乘性上调（$T_{guard} \leftarrow \min(T_{guard}^{max},\; T_{guard} \cdot 1.25 + 1.5\ \mu\text{s})$），迅速消除高优尾延迟污染；
     - 连续稳定零碰撞且存在空窗冗余 → 保护带缓慢加性回收（$T_{guard} \leftarrow \max(T_{guard}^{min},\; T_{guard} - 0.5\ \mu\text{s})$），逼近最优护城河；
     - 同步更新各桶 `budget_chunks_left`，并在连续步空窗坍塌时输出**安全退出/降级告警**。

### 3.4 DES 实测统计输出（量化通信空窗因子）

每轮 DES 仿真结束后，自动汇总 6 类链路时间占比并与理论 $\gamma_{eff}$ 对照：
- 高优 EP 有效占用时间占比
- 保护带排空税占比（`guard_ticks`）
- 副流空窗有效填充占比（Zero-Penalty 收益）
- `SyncBarrier` 同步补齐占比
- 物理链路闲置浪费占比（重点对比静态分割的闲置黑洞）
- 在途微块碰撞污染占比（$T_{guard}$ 过小时的高优尾延迟警示）

---

## 4. 内置 6 大典型工况预设库（覆盖全生命周期边界）

| 编号 | 预设工况名称 | 核心参数（$B / D_{prio} / T_{comp} / \eta / D_{bg} / T_{guard} / M$） | 验证目标与工业界锚点 |
| :--- | :--- | :--- | :--- |
| **1** | **Typical Decode + SBO / Mega MoE（默认）** | 400 / 30 / 175 / 0.50 / 45 / 10 / 4 | 贴近 `DeepInfer` 超节点单 Batch 主流部署；全速零顺延最优区，对标 $\alpha^* \approx 0.5398$ 仍提速 +15.0% |
| **2** | **Serial No-Overlap（完整 DP Attention 空窗）** | 400 / 30 / 175 / 0.00 / 20 / 10 / 4 | 验证无重叠串行基线下 $\gamma_{eff}=70\%$ 的大空窗红利与 4× 瞬时带宽优势 |
| **3** | **Heavy KV Prefetch（极限长上下文卸载）** | 400 / 30 / 175 / 0.50 / 90 / 10 / 4 | 验证超载区 $1/B$（2.5 μs/MB）对 $1/[(1-\alpha)B]$（12.5 μs/MB @ $\alpha=0.8$）的斜率压制 |
| **4** | **Prefill / Large Batch Burst（高爆发通信）** | 400 / 240 / 350 / 0.60 / 40 / 15 / 4 | 验证大通信量突发下静态切分触发 EP Overlap 溢出悬崖与高优劣化 |
| **5** | **TBO / DBO 极致重叠退化边界** | 400 / 30 / 175 / 0.85 / 42 / 25 / 4 | 诚实展示双微批挤压空窗 + 高保护带税时的非最优临界区与自动降级机制 |
| **6** | **训练侧激活卸载 + EP/TP 混合（附录 G）** | 400 / 240 / 450 / 0.40 / 120 / 15 / 4 | 覆盖分布式训练 Activation Offloading 场景下的重载斜率优势 |

---

## 5. 交互式平台布局与一键导出规划

计划交付为**单文件、零外部依赖的自包含交互式 HTML 仿真评估台**（同时支持直接在线交互预览与离线分发）：

1. **左侧控制栏**：6 大工况一键切换 + 8 核心正交参数滑块（实时联动）+ 可折叠「DES 扰动与三层闭环」开关面板。
2. **顶部决策仪表盘**：三工况区间判定徽章、相对当前 $\alpha$ 与全局最优 $\alpha^*$ 的加速比卡片、DP Attention 瞬时倍率（如 4.0×）与全周期等效带宽对比、EP 吞吐保留率卡片。
3. **5 个核心交互分析视图**：
   - **视图 1：微秒级双轨时序甘特图（原生 SVG）** — 同时间尺上下对比静态分割 vs Runtime 动态编排，支持「单层微观 / Index Share $M$ 层全景」切换，清晰标出 DP Attention、SBO 提前关门、`guard_ticks` 排空、跨层前瞻微块与 SyncBarrier 穿透/Flush，支持悬停查看每块微秒级详情。
   - **视图 2：全 $\alpha$ 扫参 U 型曲线 + 量化验证矩阵表** — 精准标注 $\alpha^*$、Roofline $\alpha_{crit}$ 与当前 $\alpha$ 游标，下方紧跟全 $\alpha \in [0.10, 0.90]$ 含 $\alpha^*$ 高亮行的验证矩阵。
   - **视图 3：负载压力斜率对比（$1/B$ vs $1/[(1-\alpha)B]$）+ 网络演算服务曲线** — 左图扫描 $D_{bg}$ 展示斜率剪刀差与无惩罚上限，右图画 $\beta_{dyn}(t)$ vs $\beta_{static}(t)$ 标出最坏相位交叉点 $D_{crit}$。
   - **视图 4：EP 吞吐非线性损失评估面板** — 绘制随 $\alpha$ 变化的 EP 通信膨胀、Overlap 溢出拐点、热点偏斜 $\sigma_{skew}$ 放大曲线与 TPOT 约束下的有效吞吐保持率。
   - **视图 5：DES 实测空窗拆解 + 三层闭环多 Step 收敛曲线** — 展示 6 类链路时间占比堆叠条，以及 30 个 Step 中 `guard_ticks` 自适应收敛、碰撞清零与 Flush 延迟演进折线。
4. **一键导出双格式报告**：
   - **一键导出交互式评估报告（HTML）**：把当前参数快照、所有 SVG 图表与甘特图、四范式核心推导、全 $\alpha$ 验证矩阵与自动生成的架构评审结论打包为一个独立 HTML 文件，双击即可离线交互浏览。
   - **一键导出结构化 Markdown 报告**：严格对齐调研报告第 5.6 节风格，可直接粘贴回文档。

---

## 6. 已定稿的关键工程实现口径

1. **静态前台步时口径**：在 $\alpha$ 很小时，平台默认采用 **物理 Roofline 截断口径**（避免重叠时长超过计算时长），还是默认采用 **V12 文档原公式** 并提供一个开关切换 Roofline 校准？（我建议：**默认 V12 原公式以 100% 对齐文档数字，同时在曲线图上叠加 Roofline 截断参考线并提供一键切换**。）
2. **微秒甘特图中的层内时间拆分**：单层 $T_{comp}$ 拆为 `DP Attention`（$f_{attn} \cdot T_{comp}$）与 `Expert GEMM`（$(1-f_{attn}) \cdot T_{comp}$），默认取 $f_{attn} = 0.45$ 并在高级面板开放滑块调节，是否符合你的预期？
3. **三层闭环扰动默认状态**：打开页面时默认处于 **「确定性校准模式」**（零抖动、与解析公式 1:1 严格吻合），切换到视图 5 或点击顶部「开启真实扰动 & 三层闭环」开关后立刻运行 30-Step 随机 DES 仿真，这样的体验是否最清晰？
