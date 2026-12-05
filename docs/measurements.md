# Measurements & Hardware Breakdown (`Qwen4-35B-A3B` on Ryzen AI 9 HX 370)

## Test Bench
- **System:** Minisforum AI X1 Pro
- **APU:** AMD Ryzen AI 9 HX 370 (12c/24t Zen 5 + 16-CU Radeon 890M RDNA 3.5 + **32-core `8×4` XDNA 2 AIE2P NPU `0x1022:0x17f0`**)
- **Memory:** 96 GB DDR5-5600 (128-bit dual-channel, `89.6 GB/s` theoretical bus ceiling)
- **OS & Power:** Windows 11 x64 (`power_mode: performance`), `zig-xdna v0.11.0` (Zig 0.17.0 ReleaseFast `-Dcpu=native`) vs `llama.cpp b12977`
- **Model Files:**
  - **Native `.xdna` v1 (Recommended):** `Qwen4-35B-A3B-mse.xdna` (`19.71 GB`, MSE-calibrated IRON INT4 + Planar `Q8_BF16` HC + embedded BPE, `FNV-1a` verified — replaces `41.0 GB` of GGUF + MoE pack cache!)
  - **Original GGUF:** `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (`23.66 GB`, 40L, 256 experts/L + built-in `blk.40.nextn` MTP)
  - **Engram Table:** `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, 10M-entry per-layer n-gram Engram table)

---

## Side-by-Side Comparison (Same Machine, Same Model & Engram)

| Engine / Configuration | Load Time | Prefill (`pp859`/`pp897`) | Live Decode | GPU Used | Idle CPU |
|---|---:|---:|---:|---:|---:|
| **`zig-xdna` v0.10.2 Native `.xdna` v1 Tri-Engine (`VK_PREFILL=1`, Default)** | **`8.98 s`** | **`280.1 tok/s`** (`268.1` `pp1722`) | **`32.0–34.8 tok/s`** (`91.2%` acc) | **890M prefill / `0%` decode** | **`0.00%`** |
| **`zig-xdna` v0.10.2 Native `.xdna` v1 Strict `0%`-GPU (`VK_PREFILL=0`)** | **`0.86 s`** (`23×` vs cold GGUF) | **`164.0 tok/s`** | **`28.4–34.8 tok/s`** | **0% (890M always free)** | **`0.00%`** |
| **`zig-xdna` v0.10.0 GGUF Tri-Engine (`VK_PREFILL=1`)** | `9.3–12.6 s` | **`279.0 tok/s`** (`3.17 s` `pp883`) | **`34.85 tok/s`** (`30.9` @ 81% acc) | **890M prefill / `0%` decode** | **`0.00%`** |
| **`zig-xdna` v0.10.0 GGUF Strict `0%`-GPU (`VK_PREFILL=0`)** | `5.5 s` *(cache)* / `19.8 s` | **`164.0 tok/s`** (`5.47 s` `pp897`) | **`34.85 tok/s`** (`34.99` peak) | **0% (890M always free)** | **`0.00%`** |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` (`26.92` peak) | 100% 890M | — |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram (no MTP) | `32.2 s` | **`329.1 tok/s`** | `17.17 tok/s` | 100% 890M | — |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% | — |

### Key Takeaways
- **Decode:** `zig-xdna` hits **`34.85 tok/s`** (**3.02×** faster than `llama.cpp` CPU, **2.03×** faster than base Radeon 890M Vulkan, and **+46% faster than Vulkan + MTP**) while leaving the **Radeon 890M 100% free**.
- **Prefill Hill-Climb (`v0.8.1 → v0.9.1`):** Improved **2.94×** (`55.77 → 164.01 tok/s` on `pp897` at full `Q8_0` `HC_INT4=0` quality) through concurrent XDNA 2 `B=16` `mmul<4,16,8>` QKV (55/45) & Out (35/65), 64B-aligned Planar `Q8_BF16` AVX-512 VNNI GEMM, L1/L2-fused `HC_up+OutMix` and `MoE_GU+SwiGLU+Quant`, `u`-outer fused `MoE_DN`, and exact Chunkwise-32 Parallel AVX-512 GEMM GDN.
- **Startup:** `MapViewOfFile` MoE pack cache cuts boot time **3.4×** (`19.8 s → 5.8 s` warm, **6.2× faster** than `llama.cpp` Vulkan+MTP).
- **Idle Power/CPU:** Verified **`0.0000 cpu-sec` (`0.00%` of 1 core)** between requests via Win32 manual-reset event parking.

---

## Live Stage-by-Stage Profiles (`v0.9.1`)

### Prefill (`pp897`, `HC_INT4=0`, `ZIG_XDNA_THREADS=16`, `PF_NPU_PCT=55`, `PF_OUT_NPU_PCT=35`)
Total: **`5,469.0 ms` (`164.01 tok/s`)**

| Stage | Time (`ms`) | Effective Rate | Hardware / Kernel |
|---|---:|---:|---|
| `MoE_GU + SwiGLU + Quant` | `1,472.9` | `609 tok/s` | Expert-parallel L1/L2-fused Zen 5 AVX-512 VNNI (32-tok blocks) |
| `Hyper-Connections (HC)` | `1,071.4` | `837 tok/s` | 64B-aligned Planar `Q8_BF16` 4×4 VNNI + fused `HC_up+OutMix` |
| `NPU_QKV` (40L) | `910.4` | `985 tok/s` | **55% XDNA 2 `B=16` `mmul` (`ERT_CMD_CHAIN`) + 45% Zen 5 VNNI** |
| `MoE_DN` | `865.7` | `1,036 tok/s` | `u`-outer L3-hot fused Zen 5 VNNI |
| `GDN (30L) + Attn (10L)` | `481.9` | `1,861 tok/s` | Exact Chunkwise-32 Parallel AVX-512 GEMM GDN + F16 Flash-Attn |
| `Out (2048×4096)` (40L) | `364.9` | `2,458 tok/s` | **35% XDNA 2 `B=16` `mmul` (`exe_b16_out`) + 65% Zen 5 VNNI** |
| `MoE_SH` | `84.4` | `10,628 tok/s` | Planar `Q8_BF16` Zen 5 VNNI (`863 GF/s`) |
| `MTP_KV` (`blk.40`) | `73.4` | `12,221 tok/s` | Single-pass batched `MtpBlock.stepKvOnlyPrefillN` |
| `Router` | `56.5` | `15,876 tok/s` | Planar `Q8_BF16` Zen 5 VNNI |
| `PLE / Engram` | `55.0` | `16,309 tok/s` | Zero-syscall `MapViewOfFile` `Q8_0` gather |

### Decode (`34.71–34.85 tok/s`, `~53.5 ms/step`, `1.86–1.91 tok/step` MTP `K=1`)
- `MoE (deduplicated B=2, Zen 5 VNNI)`: `18.3 ms` (`58 GB/s`)
- `QKV (40L IRON INT4 VNNI)`: `9.5–9.9 ms` (`54 GB/s`)
- `Hyper-Connections (81×)`: `7.4–9.2 ms`
- `LM Head (248K×2048)`: `4.8–5.2 ms` (**10/21 chunks XDNA 2 NPU + 11/21 Zen 5 VNNI concurrently, `58 GB/s`**)
- `Out (40L VNNI)`: `3.4–3.7 ms`
- `GDN + GQA`: `3.4 ms`
- `Draft (blk.40 MTP + 8-chunk LM)`: `3.2 ms`
- `Router`: `1.1 ms`
- `Engram (blk.1 MapViewOfFile Q8_0)`: `0.68–0.86 ms`
- `Catchup (lossless KV-only)`: `0.2 ms`

---

## Multi-Client Concurrency (`v0.11.0` · 4-Slot Continuous Batching · `0%` GPU)

Measured via `python3 tools/bench.py --concurrency 1,2,4,8 --tokens 128 --reps 2` using **8 distinct engineering topics** (Python rate limiter, Raft consensus, Rust BST, compiler SSA, SQL window functions, TCP BBR, Merkle trees, Linux `io_uring`) so MoE routing reflects realistic heterogeneous multi-user traffic rather than artificial identical-prompt expert overlap:

| Concurrency (`c`) | Scheduler Mode | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median / p95 TTFT (`ms`) | Wall Time (`s`) | Live `/health` (`ms`, act/q) |
|---:|---|---:|---:|---:|---:|---:|---:|
| **`1`** | `MTP-1` (solo speculative) | `25.25` | `28.71` | `28.71` | `610 / 610` | `5.07 s` (`128` tok) | `4.1 ms` (`1/0`) |
| **`2`** | `BATCH-2` (2-slot lockstep) | `25.45` | `26.94` | `13.85` | `810 / 1,061` | `10.06 s` (`256` tok) | `3.0 ms` (`2/0`) |
| **`4`** | **`BATCH-4` (4-slot lockstep)** | **`33.38` (`+32%`)** | **`34.49` (`2.10×` vs `B=1`)** | **`9.07` × 4** | **`1,207 / 1,908`** | **`15.34 s` (`512` tok)** | **`2.2 ms` (`2..4`)** |
| **`8`** | **`BATCH-4` + Async FIFO Refill** | **`33.34` (`+32%`)** | **`33.91` (`2.07×` vs `B=1`)** | **`9.07` × 4** | `8,812 / 17,138` | **`30.72 s` (`1,024` tok)** | **`3.3 ms` (`4/4`)** |

### Why Sparse `256`-Expert MoE Scales `2.10×` vs Non-MTP `B=1` on `89.6 GB/s` DDR5-5600
- **Dense weights (`1.10 GB/step`: `QKV + Out + HC + Router + Shared Exp + 248K LM Head`)** are read **once** across all 4 concurrent users (`0.275 GB/tok`, with 50/50 XDNA 2 NPU `104.3 GB/s` eff + Zen 5 VNNI co-execution).
- **Routed MoE experts (`TOP_K = 8` of `256`):** 4 unrelated users activate `256 × (1 - (248/256)^4) ≈ 29.6` unique experts/layer (`2.10 GB/step` across 40 layers). Total `B = 4` memory read is `3.20 GB / 4 tokens = 0.80 GB/tok`, saturating HX 370's dual-channel DDR5-5600 ceiling while streaming to all 4 clients simultaneously with **`0%` GPU** and **`2.2 ms`** non-blocking `/health`.
- **Short-Prompt `< 160`-Token Fast Path:** Prompts under 160 tokens bypass WDDM Vulkan submit latency and run directly on `0%`-GPU XDNA 2 `B=16` `mmul` + Zen 5 VNNI (`474 ms` per-slot prefill vs `740 ms` WDDM, cutting `c = 4` TTFT by **36%**).
