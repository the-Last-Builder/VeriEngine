# VeriCache 阶段进展汇报（2026-11-25）

> 随附最新编译的 Tech Report 首页样张：`vericache-page1.pdf`

---

## 一、核心进展 TL;DR

1. **全量 1.3 TiB 2-Node Live vLLM v1 端到端实验已全部跑完**：完整回放了 Mooncake 开源的两条生产 trace（`conversation` 12,031 条 + `toolagent` 23,608 条，32K 上下文，共 35,639 条请求、3.18 亿 input tokens）。
   - **吞吐与延迟**：VeriCache 峰值吞吐较纯 GPU vLLM Baseline 提升 **+37%**，并在两条全量 trace 上**持平并小胜原生 Mooncake**（`MooncakeStoreConnector`）；Open-Loop E2E P50 较 Baseline 降低 **3.7×**。
   - **CPU 开销与稳定性**：三场全量测试中，VeriCache Server Host CPU 仅 **31.7%–37.7%**（较纯 GPU Baseline 仅多 ~0.25 核），较原生 Mooncake（**298.9%–361.9%**）稳定低 **9.4–9.7×**；全量三场测试 **0 errors**（Mooncake 在 Open-Loop 下出现 3 次 `ServerDisconnectedError`），`toolagent` 抢占次数减少 **4.7×**（7 vs. 33）。
2. **代码已脱敏推送至远端分支**：本次 E2E 评测框架、Baseline 驱动、Containerfile 与 `vericache-core` / `vericache` / `vericache-python` 优化已清理内网 IP 和个人路径，推送至 **`origin/dev/ljf`**（commit `8ff5c4a`，未覆盖协作者在 `main` 上的提交）。
3. **Tech Report 首页样张与出图管线就绪**：对标 DeepSeek-V3 / Qwen3 技术报告视觉与写作风格，已搭好 Typst + 数据驱动 Python/matplotlib 矢量出图管线，完成了封面页（Title + Abstract + Figure 1，见附件 `vericache-page1.pdf`）与全稿大纲。

---

## 二、最新实验数据汇总

### 2.1 全量 1.3 TiB 2-Node Live vLLM v1 端到端回放（核心主实验）

- **实验配置（Apples-to-Apples）**：`Qwen2.5-7B-Instruct`（`bf16`, `block_size=16`, `max_model_len=32768`），双 NUMA 2×H20 + ConnectX-7 RDMA + 双 NVMe，70/30 sticky routing；每节点等额容量：`16 GiB GPU KV`（VeriCache 切分为 `15.5 GiB` vLLM + `0.5 GiB` GDR HBM pool）+ `128 GiB DRAM` + `512 GiB NVMe`，全集群总计 **1.3 TiB**。
- **基线说明**：同时测过 `Mooncake via LMCache`，但因 Python adapter 开销在 Open-Loop 吞吐跌至 `1.20 req/s`（E2E P50 `49.9s`），因此在主报告中统一采用更强的**原生 `MooncakeStoreConnector`（下表简称 Mooncake）**进行公平对比。

| Trace & Mode | System | Err | Req/s | In tok/s | TTFT P50 (s) | TPOT P50 (ms) | E2E P50 (s) | E2E P99 (s) | Total Hit% | Preempt | Server CPU% | 1st-Char Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Conv. Open** (12,031 reqs, QPS 1.7) | Baseline | 1 | 1.51 | 15,863 | 11.14 | 523.6 | 42.25 | 101.53 | 5.2% | 13 | 8.7% | — |
| | Mooncake | 3 | 1.70 | 17,847 | 4.70 | 125.1 | 11.43 | 50.45 | 33.1% | 12 | 298.9% | 99.78% |
| | **VeriCache** | **0** | **1.70** | 17,840 | **4.64** | **120.3** | **11.35** | 51.01 | **33.3%** | **11** | **31.7%** | **99.82%** |
| **Conv. Closed** (12,031 reqs, C=64) | Baseline | 0 | 1.51 | 15,887 | 11.23 | 517.4 | 42.08 | 102.07 | 5.2% | 6 | 8.9% | — |
| | Mooncake | 0 | 2.06 | 21,688 | **8.80** | 336.6 | 30.54 | 79.04 | **33.2%** | 17 | 358.2% | **99.82%** |
| | **VeriCache** | **0** | **2.07** | **21,765** | 9.03 | **324.1** | **30.19** | **78.55** | 33.0% | **12** | **36.9%** | 99.76% |
| **ToolAgent Closed** (23,608 reqs, C=64) | Baseline | 0 | 2.83 | 22,982 | 5.05 | 383.8 | 18.94 | 69.42 | 36.9% | 19 | 10.5% | — |
| | Mooncake | 0 | 3.83 | 31,060 | **4.01** | 258.9 | 13.87 | 52.85 | 55.1% | 33 | 361.9% | 99.73% |
| | **VeriCache** | **0** | **3.87** | **31,420** | 4.36 | **247.4** | **13.82** | **51.29** | **55.2%** | **7** | **37.7%** | **99.74%** |

### 2.2 底层引擎对照（160 GiB 4-Tier NVMe 压力，零 Python 原生 C++ Mooncake 消融）

为排除 Python 胶水影响，此前也对比了零 Python 的原生 C++/Rust `mooncake-bench`（直接调 `mooncake::TransferEngine` + `libcudart` + `O_DIRECT`）与 `vericache-bench`：
- `conversation`（160 GiB）：VeriCache **9.93 GB/s** vs. Mooncake C++ **9.81 GB/s**，CPU **223.5% vs. 626.2%**（低 **2.8×**）；
- `toolagent`（160 GiB）：VeriCache **14.61 GB/s** vs. Mooncake C++ **14.18 GB/s**，CPU **231.5% vs. 720.0%**（低 **3.1×**）。

---

## 三、Tech Report 进展与架构定位

- **目标受众与风格**：面向开源 AI Infra 社区与系统学者，严格对标 **DeepSeek-V3 / Qwen3 Technical Report**（清晰的系统直觉、克制的措辞、数据驱动的矢量图表、坦诚讨论局限与工程权衡，完整形式化定理和 9 文件 TCB 审计表放附录）。
- **计划章节结构**：
  - **Page 1**：Title + Authors/IPADS/GitHub + Abstract + Figure 1（已出样张，见 `vericache-page1.pdf`）
  - **§1 Introduction**：4-tier 异步驱逐/复用隐患、软件围栏权衡（Table 1）、Verification-Driven Systems Design
  - **§2 Architecture & Co-Design**：3 层拆分、策略与机制解耦、64B `FrameSyncMeta` + `SlidingBitmap`、四层硬件时间线竞态图（已绘 `chronos` 时序图）
  - **§3 Hardware Isolation in Practice**：Type-2B MW 单边吊销 + QP-reset 崩溃恢复 + GPUDirect BAR1 flush + `io_uring`，内嵌微基准 Suites 1 / 2C（+2.9–9.9% 控制面开销）/ Suite 4
  - **§4 Formal Model & Verification Engineering**：Layer 0–2 直觉、Spec/Proof/Exec LoC 解剖、Z3 vs. CVC5 验证耗时、4 条 SMT 工程法则与 `--no-cheating` / `ast-grep` 审计流程
  - **§5 Zero-TCB-Expansion Serving & Battle Scars**：3-stream 解耦、双缓冲 D2H、`BlockingCudaEvent`（CPU 340% → 32–38%），以及“verified core 0 bug vs. 边界外 PyTorch/vLLM 2 起真实 stream race”的实证案例
  - **§6 End-to-End Evaluation**：600 GiB / 160 GiB 集群回放 + 全量 1.3 TiB Live vLLM v1 耐力测试
  - **§7 Limitations & Suggestions for Future AI Infra**（对标 DeepSeek-V3 §3.5）+ Conclusion + Appendices A–C

---

## 四、两个主动收紧的技术口径（请达哥把关）

1. **暂不在本次 Tech Report 中强加 1P1D（Prefill-Decode 分离）实验**
   - 底层 4-tier GDR + Type-2B MW + `ClusterDirectory` 已具备存储池式 PD（对标 `MooncakeStoreConnector` 的 `kv_producer`/`kv_consumer`）所需的数据面能力，仅需在 `vllm_connector.py` 补角色分流与同步交付屏障（零 Core/Verus 改动）；
   - 但在 2×H20 实验机上跑 1P1D 受限于固定 1:1 卡比，吞吐表现往往不如 2 节点对称部署（`kv_both`），反而易分散读者对“形式化验证 4-tier KV 存储正确性”主线的注意力；
   - 因此我们在 Abstract 和正文里已收紧口径（用 `for LLM serving` 而非泛称 `disaggregated LLM serving`），并在 §7 坦诚说明 `kv_both` 定位及与 `NixlConnector` / `MultiConnector` 的正交互补关系。

2. **Suite 4 强制驱逐安全实验（0/39 vs. 39/39）的公平表述**
   - 复核 Suite 4 代码后确认，该实验测的是**无软件 TTL 钉死内存的单边即时驱逐场景下，静态整块 MR（`Mooncake TransferEngine`）与硬件 Type-2B MW 吊销的底层机制对比**，并未经过 `MooncakeDistributedStore` 默认的 10s TTL 租约；
   - 为确保学术绝对公平、经得起 Mooncake 团队逐行审代码，我们已将首页 Figure 1 全部替换为无可争议的全量 E2E 实测，把 Suite 4 放回 §3 硬件隔离小节并严格标注为 `Static-MR (Mooncake TE)` vs. `Type-2B MW (VeriCache)`。

---

## 五、需要达哥拍板的事项

1. **首页样张审阅（`vericache-page1.pdf`）**：
   - 整体基调、Abstract 措辞（另有一位同学建议首句 `distributed KV cache` 加上 `store` 或 `system`，想听听您的倾向）以及 Figure 1 的选图是否合适？
2. **实验边界确认**：
   - 是否认同当前 Tech Report 聚焦 4-tier 分布式缓存 + 全量 1.3 TiB `kv_both` 实测、暂不补 1P1D 实验？（以及后续是否计划在多卡机器上补 PD 实验冲顶会？）
3. **署名与发布节奏**：
   - Tech Report 的作者名单与顺序如何安排？
   - 目标先发 GitHub + arXiv 技术报告的时间节点？
4. **仓库分支合并分工**：
   - 远端 `origin/main` 上已有 `handshaker86` 合并 `vericache-vllm` 到 `vericache-python` 的重构（`a45c22a`），与我刚推到 `origin/dev/ljf`（`8ff5c4a`）的 4 个 `vericache-python` 文件有重叠；想确认一下两边如何分工合流。

---

## 附：微信 / 飞书可直接发送的精简版消息

> 达哥，同步一下 VeriCache 最新进展：
>
> 1. **全量 1.3 TiB 2-Node vLLM v1 端到端实验刚全部跑完**（Mooncake 开源的 `conversation` 12k + `toolagent` 24k 全量 trace，32K 上下文）：
>    - 吞吐较纯 GPU vLLM Baseline **+37%**，在两条全量 trace 上均持平并小胜原生 Mooncake（`2.07 vs 2.06 req/s`、`3.87 vs 3.83 req/s`）；
>    - Open-Loop（QPS 1.7）E2E P50 较 Baseline 降 **3.7×**（`11.35s vs 42.25s`），三场全量均 **0 errors**（Mooncake Open-Loop 3 errors），`toolagent` 抢占减少 **4.7×**（7 vs 33）；
>    - Server Host CPU 仅 **32–38%**，较原生 Mooncake（**299–362%**）低 **9.4–9.7×**。
> 2. **代码已脱敏推到 `origin/dev/ljf`**（避开了 `main` 上 `handshaker86` 的提交）。
> 3. **Tech Report 对标 DeepSeek-V3 / Qwen3 风格已完成首页样张**（附 PDF）和大纲规划，方便的话请您先看看第一页基调和摘要，另外有几个点想跟您确认：署名安排、暂不做 1P1D PD 实验的口径、以及后续 `dev/ljf` 和 `main` 的合并节奏。详细数据整理在附件文档里了。
