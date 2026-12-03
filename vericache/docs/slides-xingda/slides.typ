#import "@preview/touying:0.8.0": *
#import themes.simple: *
#import "@preview/chronos:0.3.0" as chronos

#set text(font: "Noto Sans CJK SC", lang: "zh")

#show: simple-theme.with(
  aspect-ratio: "16-9",
  footer: [VeriCache · SJTU IPADS],
  config-common(new-section-slide-fn: none),
)

#title-slide[
  = VeriCache 阶段进展汇报
  #v(0.5em)
  Formally Verified 4-Tier Distributed KV Caching for LLM Serving

  #v(1.5em)
  Junfeng Lyu · SJTU IPADS \
  2026-11-25
]

= 背景与痛点

== 痛点（一）：本地异步卸载与落盘中的并发驱逐竞态

#grid(
  columns: (1.08fr, 0.92fr),
  gutter: 1.2em,
  [
    #text(size: 13pt, weight: "bold", fill: rgb("#B91C1C"))[Case 1: 异步搬运未完，槽位被提前回收覆写] \
    #text(size: 10pt, fill: rgb("#64748B"))[真实案例：vLLM \#69420（CPU 卸载）、Mooncake \#5649（Rust Store-RS）]
    #v(0.4em)
    #align(center)[
      #chronos.diagram(width: 11.2cm, {
        import chronos: *
        _par("evict", display-name: text(size: 9.5pt, weight: "bold")[驱逐线程], color: rgb("#F1F5F9"))
        _par("dram", display-name: text(size: 9.5pt, weight: "bold")[主机内存], color: rgb("#EFF6FF"))
        _par("disk", display-name: text(size: 9.5pt, weight: "bold")[本地磁盘], color: rgb("#FFFBEB"))

        _seq("dram", "disk", comment: text(size: 9pt)[① 发起异步落盘（读槽位 S）])
        _note("over", text(size: 8.5pt)[DMA 拷贝仍在途...], pos: "disk", color: rgb("#FEF3C7"))
        _seq("evict", "dram", comment: text(size: 9pt, fill: rgb("#B91C1C"))[② 空间紧张：踢掉 S 并写入新 KV], color: rgb("#DC2626"))
        _seq("disk", "dram", comment: text(size: 9pt, fill: rgb("#B91C1C"))[③ 落盘读到新旧混合 / 源块丢失], color: rgb("#DC2626"), dashed: true)
        _note("over", text(size: 8.8pt, weight: "bold", fill: rgb("#991B1B"))[结果：槽位被抢先覆写或缓存丢失], pos: ("evict", "disk"), color: rgb("#FEE2E2"))
      })
    ]
  ],
  [
    #text(size: 13pt, weight: "bold", fill: rgb("#B91C1C"))[Case 2: 后台磁盘清理 × 主线程并发踩踏] \
    #text(size: 10pt, fill: rgb("#64748B"))[真实案例：LMCache \#1858（LocalDiskBackend）]
    #v(0.4em)
    #align(center)[
      #chronos.diagram(width: 8.8cm, {
        import chronos: *
        _par("main", display-name: text(size: 9.5pt, weight: "bold")[主线程], color: rgb("#EFF6FF"))
        _par("bg", display-name: text(size: 9.5pt, weight: "bold")[后台磁盘线程], color: rgb("#FFFBEB"))

        _seq("main", "bg", comment: text(size: 9pt)[① 提交异步写盘任务])
        _note("over", text(size: 8.5pt)[② 后台开始合并块 / 减引用], pos: "bg", color: rgb("#FEF3C7"))
        _note("over", text(size: 8.5pt, fill: rgb("#B91C1C"))[③ 同时分配或删同一块], pos: "main", color: rgb("#FEE2E2"))
        _seq("bg", "main", comment: text(size: 9pt, fill: rgb("#B91C1C"))[④ 回调操作已失效对象], color: rgb("#DC2626"), dashed: true)
        _note("over", text(size: 8.8pt, weight: "bold", fill: rgb("#991B1B"))[结果：并发踩坏内存 / 崩溃], pos: ("main", "bg"), color: rgb("#FEE2E2"))
      })
    ]
  ],
)

== 痛点（二）：跨机 RDMA 零拷贝的在途失效与静默污染

#grid(
  columns: (1fr, 1fr),
  gutter: 1.2em,
  [
    #text(size: 13pt, weight: "bold", fill: rgb("#B91C1C"))[Case 3: 传输在途时，中途把内存从网卡注销] \
    #text(size: 10pt, fill: rgb("#64748B"))[真实案例：Mooncake \#5481（RDMA Transport）]
    #v(0.4em)
    #align(center)[
      #chronos.diagram(width: 10.6cm, {
        import chronos: *
        _par("ctrl", display-name: text(size: 9.5pt, weight: "bold")[本机控制线程], color: rgb("#F1F5F9"))
        _par("nic", display-name: text(size: 9.5pt, weight: "bold")[本机网卡], color: rgb("#F0FDFA"))
        _par("peer", display-name: text(size: 9.5pt, weight: "bold")[远端节点], color: rgb("#EFF6FF"))

        _seq("peer", "nic", comment: text(size: 9pt)[① 发起跨机 RDMA 读写])
        _note("over", text(size: 8.5pt)[请求还在网卡队列执行...], pos: "nic", color: rgb("#CCFBF1"))
        _seq("ctrl", "nic", comment: text(size: 9pt, fill: rgb("#B91C1C"))[② 中途注销该块 RDMA 内存], color: rgb("#DC2626"))
        _seq("nic", "ctrl", comment: text(size: 9pt, fill: rgb("#B91C1C"))[③ 硬件保护报错，触发熔断], color: rgb("#DC2626"), dashed: true)
        _note("over", text(size: 8.8pt, weight: "bold", fill: rgb("#991B1B"))[结果：整张网卡锁死，只能重启进程], pos: ("ctrl", "peer"), color: rgb("#FEE2E2"))
      })
    ]
  ],
  [
    #text(size: 13pt, weight: "bold", fill: rgb("#B91C1C"))[Case 4: 零拷贝只读回半截，却静默当完整命中] \
    #text(size: 10pt, fill: rgb("#64748B"))[真实案例：SGLang \#50130（Mooncake Zero-Copy）]
    #v(0.4em)
    #align(center)[
      #chronos.diagram(width: 10.6cm, {
        import chronos: *
        _par("llm", display-name: text(size: 9.5pt, weight: "bold")[推理引擎], color: rgb("#EFF6FF"))
        _par("cli", display-name: text(size: 9.5pt, weight: "bold")[缓存客户端], color: rgb("#F1F5F9"))
        _par("rem", display-name: text(size: 9.5pt, weight: "bold")[远端存储], color: rgb("#F0FDFA"))

        _seq("llm", "cli", comment: text(size: 9pt)[① 请求拉取前缀 KV 块])
        _seq("cli", "rem", comment: text(size: 9pt)[② 零拷贝 RDMA 读])
        _seq("rem", "cli", comment: text(size: 9pt, fill: rgb("#B91C1C"))[③ 只读回半截数据，状态码“成功”], color: rgb("#DC2626"), dashed: true)
        _seq("cli", "llm", comment: text(size: 9pt, fill: rgb("#B91C1C"))[④ 未验完整性，直接喂给模型], color: rgb("#DC2626"))
        _note("over", text(size: 8.8pt, weight: "bold", fill: rgb("#991B1B"))[结果：静默污染 KV，模型输出变傻], pos: ("llm", "rem"), color: rgb("#FEE2E2"))
      })
    ]
  ],
)
