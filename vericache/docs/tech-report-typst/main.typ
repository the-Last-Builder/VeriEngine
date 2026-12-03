// ============================================================================
// VeriCache Technical Report — Community-Package Typst Template
// Zero hand-rolled layout/widgets: composed purely from Typst Universe packages
// ============================================================================

#import "@preview/diprint:0.1.1": diprint, diprint-appendices
#import "@preview/booktabs:0.0.4": *
#import "@preview/gentle-clues:1.3.3": *
#import "@preview/great-theorems:0.1.2": *
#import "@preview/rich-counters:0.2.2": *
#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.10": *
#import "@preview/subpar:0.2.2"
#import "@preview/chronos:0.3.0" as chronos
#import "@preview/sicons:16.0.0": sicon

// --- Palette (Scheme A: Cobalt & Slate — restrained, colorblind-friendly) ---
#let vc-primary = rgb("#1D4ED8")   // VeriCache Cobalt (signature accent)
#let vc-dark = rgb("#1E3A8A")   // Deep Cobalt (headings / rules)
#let mc-teal = rgb("#0F766E")   // Mooncake Teal
#let lm-amber = rgb("#D97706")   // LMCache Amber
#let base-slate = rgb("#64748B")   // Baseline Slate
#let alert-red = rgb("#B91C1C")   // Silent Corruption / TCB Red

// --- 1. Base Preprint / Tech Report Layout (diprint) ---
#show: diprint.with(
  title: text(font: "TeX Gyre Pagella", weight: "bold", fill: rgb("#0F172A"))[
    VeriCache: Formally Verified Distributed KV Caching for LLM Serving
  ],
  short-title: text(font: "TeX Gyre Pagella", tracking: 0.04em)[V#h(-0.06em)eriCache],
  header-text: context if counter(page).get().first() == 1 { v(-0.35em) },
  authors: (
    (
      name: "[authors]",
      affiliation: [
        #text(
          font: "TeX Gyre Pagella",
          size: 0.90em,
        )[Institute of Parallel and Distributed Systems, Shanghai Jiao Tong University]
        #v(0.3em)
        #text(font: "Latin Modern Mono", size: 0.92em, fill: rgb("#1E293B"))[#box(baseline: 0.22em, sicon(
            slug: "github",
            size: 0.96em,
            icon-color: "#0F172A",
          ))#h(0.35em)#link("https://github.com/the-Last-Builder/vericache")[github.com/the-Last-Builder/vericache]]
        #v(0.8em)
      ],
    ),
  ),
  date: none,
  abstract: pad(x: -3em)[
    #v(0.35em)
    #set text(font: "TeX Gyre Pagella", size: 10.2pt, fill: rgb("#111827"))
    #set par(leading: 0.65em, spacing: 1.20em)
    // Typst raw defaults to 0.8em; 1.28em -> 1.024x body (optically matches Pagella x-height like Qwen3)
    #show raw.where(block: false): set text(font: "Latin Modern Mono", size: 1.28em)
    We present VeriCache, a formally verified distributed KV cache system built in Rust and Verus for LLM serving. VeriCache spans four tiers: GPU HBM, host DRAM, local disk, and remote memory over RDMA. Its verified storage core enforces race-free, read-last-write semantics across asynchronous data movement and reclamation. Unverified eviction and placement policies, metadata controllers, and safe Rust integrations inherit these guarantees with zero runtime verification overhead.

    Across these tiers, concurrent eviction and slot reuse during asynchronous transfers can silently tear KV blocks, while software fences such as TTL leases and reference counts face trade-offs among safety, pinned capacity, and reclamation liveness. VeriCache replaces software fencing with compile-time per-slot ownership, hardware-enforced RDMA access revocation, and explicit GPU visibility barriers. In our evaluation, VeriCache prevents silent RDMA corruption under forced eviction without delaying reclamation; in live vLLM serving on Mooncake's production traces, it matches or exceeds Mooncake throughput.
  ],
)

// --- 2. Typography (Qwen3-aligned: TeX Gyre Pagella + Pagella Math + Latin Modern Mono / CMTT10) ---
// Placed AFTER diprint so it cleanly overrides diprint's internal New Computer Modern default.
#set text(font: "TeX Gyre Pagella", size: 10.2pt, fill: rgb("#111827"))
#show math.equation: set text(font: "TeX Gyre Pagella Math")
#set par(leading: 0.65em, spacing: 1.20em)
// Typst raw defaults to 0.8em:
// - inline raw: 1.28em (= 1.024x surrounding text, matching Pagella x-height 469 vs LMMono 431)
// - block raw:  1.12em (= 0.90x body ~9.1pt, crisp for multi-line Rust code listings)
#show raw.where(block: false): set text(font: "Latin Modern Mono", size: 1.28em)
#show raw.where(block: true): set text(font: "Latin Modern Mono", size: 1.12em)
#show heading: set text(font: "TeX Gyre Pagella", fill: rgb("#0F172A"))
#show heading.where(level: 1): it => {
  set text(weight: "bold")
  block(above: 1.4em, below: 0.7em)[
    #if it.numbering != none {
      text(fill: vc-primary)[#counter(heading).display(it.numbering)]
      h(0.55em)
    }
    #it.body
  ]
}
#show heading.where(level: 2): it => {
  set text(weight: "bold")
  block(above: 1.15em, below: 0.55em)[
    #if it.numbering != none {
      text(fill: vc-primary)[#counter(heading).display(it.numbering)]
      h(0.45em)
    }
    #it.body
  ]
}
#show table.cell.where(y: 0): set text(font: "TeX Gyre Pagella", size: 0.92em, weight: "bold", fill: rgb("#0F172A"))
#show figure.caption: set text(font: "TeX Gyre Pagella", size: 0.90em, fill: rgb("#334155"))
#show cite: set text(fill: vc-dark)

// --- 3. Community Package Show Rules ---
#show: booktabs-default-table-style
#show table: set par(justify: false)
#show: great-theorems-init
#show: codly-init.with()
#codly(languages: codly-languages)

// --- 4. Theorem Environments (great-theorems + rich-counters) ---
#let thm-counter = rich-counter(identifier: "theorems", inherited_levels: 1)

#let definition = mathblock(
  blocktitle: "Definition",
  counter: thm-counter,
  fill: rgb("#F8FAFC"),
  stroke: (left: 2.5pt + vc-primary),
  inset: (x: 10pt, y: 8pt),
  radius: (right: 3pt),
)

#let theorem = mathblock(
  blocktitle: "Theorem",
  counter: thm-counter,
  fill: rgb("#EFF6FF"),
  stroke: (left: 2.5pt + vc-primary),
  inset: (x: 10pt, y: 8pt),
  radius: (right: 3pt),
)

// --- 5. Page 1 Hero Figure (data-driven SVG from experiments/results/*/results.jsonl) ---
#v(1.4em)
#figure(
  image("figures/fig1_hero.svg", width: 100%),
  caption: [End-to-end 2-node vLLM v1 evaluation (`Qwen2.5-7B-Instruct`, 32K context, 1.3~TiB 4-tier cluster) on Mooncake's full `conversation` (12,031 requests) and `toolagent` (23,608 requests) production traces under closed-loop (concurrency 64) and open-loop (QPS 1.7) replay.],
) <fig:hero>

#pagebreak()

= Introduction

Long-context LLM inference, retrieval-augmented generation, and multi-turn agentic workflows have turned KV caches from ephemeral per-request scratchpads into shared, latency-critical distributed state. Modern serving engines such as vLLM @vllm, DistServe @distserve, Mooncake @mooncake, and LMCache @lmcache stripe prefix blocks across four storage tiers: local GPU HBM, host DRAM, local disks, and remote peer memory accessed over one-sided RDMA and GPUDirect RDMA (GDR).

Operating these four tiers concurrently exposes a hardware concurrency hazard: non-coherent asynchronous reclamation races. On a disaggregated cluster, the host CPU, GPU copy and compute streams, disk DMA engine, and Mellanox RNIC execute on independent timelines without shared load/store coherency. When capacity pressure forces a donor node to evict and refill a physical frame while a remote RNIC still holds a static whole-slab Memory Region key (`rkey`), a delayed one-sided `RDMA_READ` completes with `IBV_WC_SUCCESS` yet silently returns a torn hybrid of two unrelated prompt prefixes. Downstream attention layers consume corrupted KV tensors without raising any transport error. Similar lifetime hazards arise locally when a GPU HBM slot is reclaimed before a consumer CUDA stream finishes, when a pinned host buffer is overwritten during an in-flight `O_DIRECT` disk spill, or when a GPUDirect RDMA completion queue entry (CQE) publishes a frame before GPU streaming multiprocessors can observe BAR1 writes @gpudirect.

Production KV engines and classical RDMA systems rely on software mitigations that each carry a structural trade-off, summarized in @tab:design-space. Mooncake @mooncake protects active objects with wall-clock TTL leases (defaulting to 10~s) and soft-pin windows; long TTLs pin hundreds of gigabytes of scarce HBM and DRAM under 20--50~GB/s ingestion churn (causing allocation-failure windows below eviction watermarks), whereas shortening TTLs to milliseconds re-opens silent tearing under GC pauses, scheduling jitter, or RoCE congestion, and wall-clock leases complicate snapshot restore and failover. LMCache @lmcache guards in-flight blocks with cooperative reference counts, which protect local buffers cleanly but allow slow or failed remote peers to stall donor reclamation and still require manual synchronization across asynchronous pipelines. Deregistering Memory Regions (`ibv_dereg_mr`) per eviction invokes slow kernel control paths and NIC page-table invalidations that collapse throughput. Optimistic RDMA stores such as FaRM @farm embed per-cache-line version headers to detect tearing in CPU memory, but inline headers break the contiguous tensor layouts required by zero-copy GPU attention kernels, while whole-block checksums over 2--16~MB GPUDirect buffers burn GPU SMs and add TTFT latency. Conversely, formally verified storage and distributed systems such as IronFleet @ironfleet, VeriBetrFS @veribetrfs, and VeriSMo @verismo prove strong safety properties over RPCs, disks, or CPU memory, but do not model heterogeneous GPU/NVMe/RDMA DMA timelines and rarely compete head-to-head against tuned production serving engines at hundreds-of-gigabytes scale.

#figure(
  {
    set text(size: 8.8pt)
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      align: (left, left, center, center, center, center),
      toprule(),
      table.header(
        [*System*],
        [*Tiers / Media*],
        [*Timing-Free Unilateral Revoke*],
        [*Zero-Copy Contiguous KV*],
        [*Safe Unverified Policy Swap*],
        [*Formally Verified Core*],
      ),
      midrule(), [Mooncake], [HBM / DRAM / Disk / RDMA], [No (TTL lease)], [Yes], [No safety proof],
      [No], [LMCache], [HBM / DRAM / Disk / RDMA], [No (refcount)], [Yes], [No safety proof],
      [No], [FaRM], [DRAM / RDMA], [Optimistic retry], [No (inline ver.)], [No],
      [No],
      [Verified Storage#footnote[Representative systems include IronFleet @ironfleet, VeriBetrFS @veribetrfs, and VeriSMo @verismo.]],
      [CPU / Disk / RPC],
      [N/A],
      [N/A],
      [Limited],

      [Yes], midrule(), [*VeriCache*], [*HBM / DRAM / Disk / RDMA (GDR)*], [*Yes (Type-2B MW)*], [*Yes*],
      [*Yes (proven)*], [*Yes (Dual-SMT)*], bottomrule(),
    )
  },
  caption: [Comparison of VeriCache against production LLM KV caches, classical RDMA stores, and formally verified storage systems.],
) <tab:design-space>

VeriCache challenges the assumption that mechanical verification and hardware-enforced isolation must come at the expense of production throughput. Built in Rust and Verus @verus @verussync, VeriCache embodies *Verification-Driven Systems Design*: the structural discipline required to keep SMT proofs tractable and modular turns out to align directly with high-performance systems engineering. Replacing per-byte permission maps with slot-granular linear ownership (`SlotLoc`, `SlotRef`, `Seq<u8>`) eliminates both SMT quantifier blowup and runtime metadata bloat. Enforcing a zero-`unsafe` borrow graph in the storage kernel removes defensive locks and reference-counting contention. Decoupling safety mechanisms from eviction and routing heuristics allows arbitrary unverified policies and serving facades to evolve freely without re-verification or risk to data integrity.

This report details the architecture, hardware isolation protocols, verification engineering, serving integration, and real-hardware evaluation of VeriCache. Our main contributions are:

- *Hardware-Enforced Asynchronous Isolation:* We design and verify a unilateral quarantine-on-revoke IBTA Type-2B Memory Window protocol (including instant, zero-leak reclamation upon peer crash or network partition via QP reset), mandatory post-CQE GPUDirect BAR1 visibility flushes, and fixed-slot asynchronous `io_uring` direct I/O.
- *Modular Verification and Defense-in-Depth Auditing:* We decompose VeriCache into three layered crates (`vericache-foundation`, `vericache-transfer`, `vericache-core`) connected by three-mode `core_transition` frame preservation. All 1,210 proof items (69,764~LoC) pass both Z3 and CVC5 behind a 9-file, 2,151-LoC (3.0%) TCB mechanically enforced by `--no-cheating` and 10 `tree-sitter-verus` `ast-grep` rules.
- *Zero-TCB Serving Integration and Boundary Lessons:* Without modifying the verified core or TCB, we integrate VeriCache into live vLLM v1 serving via DRAM-first tiering, double-buffered D2H transfers, three-stream CUDA decoupling, and blocking synchronization, and document two subtle PyTorch/vLLM CUDA stream races caught strictly outside the verified boundary.
- *Production-Scale Hardware Evaluation:* On dual NVIDIA H20 GPUs, BlueField-3 ConnectX-7 RoCEv2, and dedicated NVMe drives using FAST'25 Kimi production traces, VeriCache eliminates all 39 silent RDMA corruptions observed in Mooncake, amortizes Type-2B MW isolation overhead to +2.9%--9.9% at 4--16~MB chunks, sustains 50.9--72.2~GB/s on a 600~GiB 4-tier cluster, matches or exceeds a native Rust/C++ Mooncake driver under 160~GiB NVMe pressure at 3x lower CPU, and runs end-to-end under live 2-node vLLM v1 serving.

= Architecture & Verification-Driven Co-Design

VeriCache separates mechanism safety from eviction and routing policy across three audited Rust/Verus crates (`vericache-foundation`, `vericache-transfer`, `vericache-core`). Without a unified asynchronous history model spanning all four hardware timelines, adding backends or optimizations leads to pairwise ad-hoc synchronization patches that miss corner-case interleavings (@fig:4tier-races).

#figure(
  {
    set text(size: 7.8pt)
    chronos.diagram({
      import chronos: *
      _par("CPU", display-name: "Host CPU\n(Evict / Policy)", color: rgb("#EFF6FF"))
      _par("CUDA", display-name: "GPU CUDA\nStreams", color: rgb("#ECFDF5"))
      _par("DISK", display-name: "Disk DMA\n(io_uring / O_DIRECT)", color: rgb("#FEF3C7"))
      _par("RNIC", display-name: "RNIC\n(RDMA + BAR1)", color: rgb("#F1F5F9"))

      _sep("Without Unified Timeline/History: Pairwise Ad-Hoc Patching Across 4 Async Engines")

      _grp("Race 1", desc: "Offload settlement vs. reclaim (cf. Mooncake #5649)", {
        _seq("CPU", "DISK", comment: [`submit_spill(F)` (SQE)])
        _note("over", [Evict & refill `F` before CQE], pos: "CPU", color: rgb("#FEE2E2"))
        _note("over", [Torn disk block!], pos: "DISK", color: rgb("#FEE2E2"))
      })

      _grp("Race 2", desc: "New backend misses stream sync (cf. LMCache #1864)", {
        _seq("DISK", "CUDA", comment: [`async_load(F)` (xfer stream)])
        _seq("CPU", "CUDA", comment: [`launch_attn(F)` (no event wait)], color: alert-red)
        _note("over", [DMA / kernel race!], pos: "CUDA", color: rgb("#FEE2E2"))
      })

      _grp("Race 3", desc: "GPUDirect CQE vs. GPU BAR1 visibility", {
        _seq("RNIC", "CPU", comment: [`IBV_WC_SUCCESS` (CQE)])
        _seq("CPU", "CUDA", comment: [`publish(F)` (no BAR1 flush)], color: alert-red)
        _note("over", [SM reads stale HBM!], pos: "CUDA", color: rgb("#FEE2E2"))
      })

      _grp("Race 4", desc: "Unregister / evict vs. in-flight WR (cf. Mooncake #5481)", {
        _seq("CPU", "RNIC", comment: [`dereg_mr / refill(F)` while WR active], color: alert-red)
        _note("over", [`LOC_PROT_ERR` /\ silent tearing!], pos: "RNIC", color: rgb("#FEE2E2"))
      })

      _sep("VeriCache: Unified History<D>, Linear SlotTokens & 3-Mode core_transition")

      _seq("CPU", "DISK", comment: [consume `SlotToken`, mint `Ticket(tid, seq)`], color: vc-primary)
      _seq("RNIC", "CUDA", comment: [`SealedGpuSlot` forces `complete_gdr_slot()` BAR1 flush], color: vc-primary)
      _note(
        "over",
        [Reclaim `F` ONLY after `SlidingBitmap` retires all `Ticket`s (and `RevokedToken` fences RNIC)],
        pos: ("CPU", "RNIC"),
        color: rgb("#EFF6FF"),
      )
    })
  },
  caption: [Concrete four-tier asynchronous interleaving hazards on a shared physical frame `F` without a unified history model (Races 1--4, mapped to real production bugs), contrasted with VeriCache's unified `History<D>` and linear-token convergence.],
) <fig:4tier-races>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, left, right, right, left),
    toprule(),
    table.header([*Crate / Component*], [*Layer / Role*], [*LoC*], [*Verified*], [*Audit Gate*]),
    midrule(), [`vericache-foundation`], [L0: Fenced history math], [4,817], [92],
    [Z3 ∧ CVC5, `ast-grep`], [`vericache-transfer` (Rust)], [L1: Slot/MW wrappers], [15,994], [343],
    [Z3 ∧ CVC5, `ast-grep`], [`vericache-transfer` (FFI/C)], [L1: Hardware/OS TCB], [2,151], [(premise)],
    [9-file whitelist (3.0%)], [`vericache-core`], [L2: Kernel & 4-tier engine], [48,953], [775],
    [Z3 ∧ CVC5, `--no-cheating`], midrule(), [*Total Verified Core*], [*Layers 0--2*], [*69,764*],
    [*1,210*], [*10/10 rules + `verusfmt`*], bottomrule(),
  ),
  caption: [Workspace code distribution and dual-SMT verification summary (styled with `@preview/booktabs`).],
) <tab:loc>

Below is an example of how Rust/Verus core types appear using `@preview/codly`:

```rust
#[repr(C, align(64))]
pub struct FrameSyncMeta {
    pub state: u8,
    pub flags: u8,
    pub active_remote_leases: u16,
    pub active_local_reads: u32,
    pub version_packed: u64,
    pub last_write_ticket: Ticket,
    pub inline_read_tickets: [Ticket; 4],
}
```

= Hardware Isolation in Practice: Type-2B MW, GDR & `io_uring`

Existing KV engines do employ software-layer fences (wall-clock TTL leases and metadata CAS in Mooncake, cooperative `ref_count` leases in LMCache), yet because static whole-slab Memory Regions (`rkey`) remain valid at the RNIC, software fences face fundamental failure modes under tail jitter, high churn, or peer failure (@fig:fence-soft). @fig:fence-vc contrasts this with VeriCache's hardware-enforced Type-2B Memory Window and QP-reset fencing.

#figure(
  {
    set text(size: 7.8pt)
    chronos.diagram({
      import chronos: *
      _par("M", display-name: "Master / Meta\n(TTL / CAS)", color: rgb("#FEF3C7"))
      _par("D", display-name: "Donor CPU\n(ref_count / Evict)", color: rgb("#EFF6FF"))
      _par("NIC", display-name: "Donor RNIC\n(static rkey)", color: rgb("#F1F5F9"))
      _par("I", display-name: "Initiator\n(Peer vLLM)", color: rgb("#ECFDF5"))

      _sep("Case A: Mooncake Software TTL + Metadata CAS Fence")
      _seq("M", "I", comment: [`GetMeta(K)` $->$ `(addr, static_rkey), lease_ttl = T`])
      _alt(
        "Short TTL: tail jitter > T (GC / scheduling / RoCE pause)",
        {
          _seq("M", "D", comment: [TTL expired: CAS evict & overwrite `F`])
          _seq("I", "NIC", comment: [delayed `RDMA_READ(static_rkey)`], dashed: true, color: alert-red)
          _seq("NIC", "I", comment: [`IBV_WC_SUCCESS` (Silent Torn KV!)], color: alert-red)
        },
        "Long TTL (default 10 s): high churn (20–50 GB/s)",
        {
          _seq("I", "NIC", comment: [`RDMA_READ` finishes in 0.2 ms])
          _note(
            "over",
            [`F` pinned for 10 s: `BatchPutStart` $->$ `ENOSPC` (cf. \#5449)],
            pos: ("M", "D"),
            color: rgb("#FEF3C7"),
          )
        },
      )

      _sep("Case B: LMCache Software ref_count Cooperative Fence")
      _seq("D", "I", comment: [grant read lease (`ref_count = 1`)])
      _note("over", [Crash (`kill -9`)\ or partition], pos: "I", color: rgb("#FEE2E2"))
      _alt(
        "Wait for Release",
        {
          _note("over", [Frame / CUDA-IPC leaked (cf. \#4014)], pos: "D", color: rgb("#FEF3C7"))
        },
        "Timeout: force-clear ref_count = 0 & overwrite F",
        {
          _seq("I", "NIC", comment: [partition heals: zombie `RDMA_READ(static_rkey)`], dashed: true, color: alert-red)
          _seq("NIC", "I", comment: [`IBV_WC_SUCCESS` (Silent Torn KV!)], color: alert-red)
        },
      )
    })
  },
  caption: [Why software-layer fences (TTL leases, metadata CAS, cooperative `ref_count`) fail at the edges: the RNIC has no visibility into CPU-side software state while a static `rkey` remains active.],
) <fig:fence-soft>

#figure(
  {
    set text(size: 7.8pt)
    chronos.diagram({
      import chronos: *
      _par("D", display-name: "Donor CPU\n(CacheCore)", color: rgb("#EFF6FF"))
      _par("NIC", display-name: "Donor RNIC\n(Type-2B MW)", color: rgb("#F1F5F9"))
      _par("I", display-name: "Initiator\n(Peer vLLM)", color: rgb("#ECFDF5"))

      _seq("D", "NIC", comment: [`IBV_WR_BIND_MW` (`F` $->$ `rkey_k`)], color: vc-primary)
      _seq("D", "I", comment: [`ReadGrant(rkey_k, VersionId)`])

      _alt(
        "Unilateral Eviction Under Churn (zero TTL wait)",
        {
          _seq("D", "NIC", comment: [`IBV_WR_LOCAL_INV` + `ibv_dealloc_mw` $->$ `Quarantined`], color: vc-primary)
          _note("over", [Mint `RevokedToken(f)`; reclaim & refill `F` in µs], pos: "D", color: rgb("#EFF6FF"))
          _seq("I", "NIC", comment: [delayed `RDMA_READ(rkey_k)`], dashed: true, color: alert-red)
          _seq("NIC", "I", comment: [`IBV_WC_REM_ACCESS_ERR` (0 corruptions)], color: alert-red)
          _note("over", [`abort_write()` +\ `reset_and_reconnect()`], pos: "I", color: rgb("#ECFDF5"))
        },
        "Peer Crash or Network Partition",
        {
          _seq("D", "NIC", comment: [`reset_qp(IBV_QPS_RESET)` $->$ `QpResetWitness`], color: vc-primary)
          _note(
            "over",
            [`recover_all_leases_on_qp_reset()`: 100% instant reclaim; all QP-bound MWs hardware-invalidated],
            pos: ("D", "NIC"),
            color: rgb("#EFF6FF"),
          )
        },
      )
    })
  },
  caption: [VeriCache hardware-enforced fencing: dynamic Type-2B MW quarantine enables microsecond unilateral reclamation without TTL overhang, and QP reset provides instant, zero-leak recovery against peer crashes or partitions.],
) <fig:fence-vc>

= Formal Model & Verification Engineering

_Placeholder for §4:_ Concise intuition of Layer 0--2 theorems + *Verification Engineering* (Spec/Proof/Exec LoC breakdown, Z3 vs CVC5 timings, 4 SMT-friendly systems rules, and our defense-in-depth audit pipeline).

#definition(title: [Fenced Conflict Resolution (`read_fenced_before`)])[
  A guarded read $r$ and a write $w$ targeting location $ell$ are resolved by unilateral hardware fencing iff $ell in "dom"(h."read_guards"(r))$, the guard $g$ is revoked by fence $f = h."revoked"[(ell, g)]$, and $h."happens_before"(f, w)$.
]

#theorem(title: [Race-Freedom & Read-Last-Write (`succeeded_read_returns_last_write`)])[
  For every reachable history $h$ and valid hardware execution $"run"$, no two conflicting events with non-rejected effective access overlap in $[ "start", "end" )$, and every succeeded read observes the exact byte sequence written by its causally last ordered writer @verus @verussync.
]

= Zero-TCB-Expansion Serving & Battle Scars

_Placeholder for §5:_ `vericache` (`#![forbid(unsafe_code)]`), `vericache-python` double-buffered `PutGpuToDramBatch`, 3-stream decoupling (`435 MB/s` $->$ `5.3 GB/s`), `BlockingCudaEvent` (CPU `340%` $->$ `25--56%`).

#warning(title: "Battle Scar — Why the Verification Boundary Matters")[
  During live vLLM v1 integration, the 69,764-LoC verified core and 9-file TCB required *zero edits* and exhibited *zero bugs*. By contrast, the *unverified* PyTorch/vLLM stream glue immediately hit two subtle CUDA races under stress: (1) allocating `_load_staging` on the default stream caused PyTorch's caching allocator to hand back a buffer with pending default-stream writes; and (2) launching async LOAD scatter without ordering against `kv_block_zeroer` raced on recycled KV pages. Both were isolated and eliminated via strict stream-scoped allocation and pre-forward event fencing.
]

= Evaluation

== Microbenchmarks & Isolation Tax (Suites 1--2)
_Placeholder: Suite 1A/1B local CUDA & `io_uring` + Suite 2C GDR MW isolation tax._

== Safety Under Contention & Forced Revocation (Suite 4)
_Placeholder: 0 vs 39 silent corruptions against Mooncake `0.3.14`._

== 600 GiB & 160 GiB 4-Tier Cluster Replay (Suites 3 & 5)
_Placeholder: Full 600 GiB cluster + 160 GiB NVMe-pressure cascade + Native Rust/C++ Mooncake ablation._

== Full FAST'25 2-Node Live vLLM v1 Serving (End-to-End Endurance)
#info(title: "Pending Full E2E Data Slot")[
  This section is pre-wired for direct `#json(...)` / `#csv(...)` binding from `experiments/results/` once the full FAST'25 2-node vLLM v1 replay completes.
]

= Lessons, Limitations & Open Frontiers
_Placeholder for §7._

= Related Work & Conclusion
_Placeholder for §8._

#bibliography("refs.bib", style: "elsevier-harvard")

#show: diprint-appendices
= Formal Theorems & Contracts
_Placeholder for Appendix A._

= Complete 9-File TCB Audit
_Placeholder for Appendix B._

= Reproducibility & Audit Gates
_Placeholder for Appendix C._
