# Measurements, Quality Gates & Hardware Breakdown (`Qwen4-35B-A3B` on Ryzen AI 9 HX 370)

## Test Bench
- **System:** Minisforum AI X1 Pro (wall-powered mini-PC)
- **APU:** AMD Ryzen AI 9 HX 370 (12c/24t Zen 5 + 16-CU Radeon 890M RDNA 3.5 + **32-core `8×4` XDNA 2 AIE2P NPU `0x1022:0x17f0`**)
- **Memory:** 96 GB DDR5-5600 (128-bit dual-channel, `89.6 GB/s` theoretical bus ceiling)
- **OS & Power:** Windows 11 x64 (`power_mode: performance`), `zig-xdna v0.13.2` (Zig 0.17.0 ReleaseFast `-Dcpu=native`, stripped) vs `llama.cpp b12977`
- **Model Files (TriHelix v2 Default):**
  - **Target `.xdna` v2 (`q8_dense_wht128_v2`):** `Qwen4-35B-A3B-v2.xdna` (`21.05 GB`, `946/946` 4096B-aligned tensors, FNV-1a `0xf5921e77a4945a8a` — Two-Term Residual 8-Bit `Hi4+Lo4` dense `QKV`/`Out` at `cos = 0.999984`, exact `F32` routers, lossless `Planar Q8_BF16` shared experts/`HC`/`248K` LM head, and `WHT-128` + Rademacher `±1` + Group-32 MSE `IRON INT4` routed experts at `cos = 0.996242`; **`2.58×` lower overall IRON RMSE** than `.xdna` v1!)
  - **Drafter `.xdna` (`RadixArk/Qwen4-35B-A3B-Dflash2`):** `Qwen4-DFlash2.xdna` (`411.00 MB`, `82/82` 4096B-aligned tensors, FNV-1a `0xb924fb1e31c5a0e4`, `dual8 cos = 0.999986` — 5 GQA layers, `H=2048, FF=6144`, causal `B=8` block, `hc_mixed` @ `{20, 24, 28, 32, 36}`, 256-rank trilinear codebook selector, Dinkelbach adaptive width `1..7`)
  - **Engram Table:** `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (`21.76 GB`, 10M-entry per-layer n-gram Engram table)

---

## 1. Objective Quality Verification (`eval-kl` + `tools/eval_quality.py`)

### A. Teacher-Forced Exact Logit KL-Divergence (`zig-xdna eval-kl`)
Evaluated across `524` predicted positions × `248,320` vocabulary logits (`130.12M` exact logits) across English reasoning, multi-step math, Python code, and Finnish clinical text against the untouched `UD-Q4_K_M` GGUF dequantized to exact `FP32` + `21.76 GB` Engram:

| Checkpoint & Hardware Path | Mean NLL | Perplexity (`PPL`) | `ΔPPL` vs GGUF FP32 | Mean `KL(P\|\|Q)` (nats) | Median `KL` (nats) | P95 `KL` (nats) | Max `KL` (nats) | Top-1 Agree (`runLmHead`) | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Untouched `UD-Q4_K_M` GGUF (`FP32` Reference)** | `1.367914` | **`3.927152`** | `0.000%` | `0.000000` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| Legacy `.xdna` v1 (`19.71 GB`, 4-bit Dense/MoE/LM) | `1.373354` | `3.948574` | `+0.545%` | `0.083256` | `0.014693` | `0.424559` | `1.970424` | `89.50%` (`90.84%` full) | `83.24%` |
| **NEW `.xdna` v2 (`21.05 GB`, Decode/Verify `B=4..8` XDNA2+Zen5)** | **`1.365140`** | **`3.916272`** | **`-0.277%` (better)** | **`0.033912` (`2.46×` lower)** | **`0.004662` (`3.15×` lower)** | **`0.145151` (`2.92×` lower)** | **`1.122226`** | **`92.75%`** (`99.62%` exact shortlist) | **`88.93%` (`+5.69 pp`)** |
| **NEW `.xdna` v2 (`21.05 GB`, Tri-Engine Vulkan+Zen5 Prefill)** | **`1.360627`** | **`3.898635`** | **`-0.726%` (better)** | **`0.031865` (`2.61×` lower)** | **`0.004413` (`3.33×` lower)** | **`0.164976`** | **`0.572280` (`3.44×` lower)** | **`93.51%`** | **`89.08%` (`+5.84 pp`)** |

### B. Reasoning, Code Execution, 4K Needle & Speculative Losslessness (`temperature=0`)
- **Multi-Step Math (`6/6 = 100%` PASS):** `warehouse` (`31008`, `34.8 tok/s`), `mod_pow` (`13`, `36.3 tok/s`), `trains` (`11:05`, `36.7 tok/s`), `combinatorics` (`126`, `32.8 tok/s`), `linear_sys` (`229`, `39.4–40.0 tok/s`), `probability` (`47/66`, `32.4 tok/s`).
- **Live-Executed Python (`2/2 = 100%` PASS):** `lru_ttl` (`TTLLRUCache`, `29.8 tok/s`) and `intervals` (`merge_and_subtract`, `38.5 tok/s`).
- **`4K` Needle-in-a-Haystack (`OBSIDIAN-FALCON-7492`):** **`100%` PASS**.
- **`C=1` vs `C=4` Continuous-Batch Determinism:** **`4/4` bit-exact SHA-256 (`d41c47c052f23fa0`)**.
- **`DFlash2 B=8` vs Pure `B=1` AR Greedy Losslessness:** **`511/511` characters bit-exact (`183000b89513d672 == 183000b89513d672`)** — mathematically lossless speculative verification at up to **`2.39×` higher decode speed** than pure `B=1` AR (`16.71 tok/s`)!

---

## 2. Speed & Hardware Comparison (Same Machine, Same Model + Engram)

| Engine / Configuration | Load Time | Prefill (`pp859`–`pp1635`) | Solo Decode (`c=1`) | `c=4` Batch Decode | GPU Used | Idle CPU |
|---|---:|---:|---:|---:|---:|---:|
| **`zig-xdna` v0.13.2 TriHelix v2 (`.xdna` v2 FP8+ + `DFlash2 B=8`, Default)** | **`12.06 s`** | **`224.5 tok/s`** (`pp1635`, `2×` 8-bit dense) | **`24.9–40.0 tok/s`** (`30.6` bench med) | **`36.58 tok/s`** (`4 × 9.88`) | **890M prefill / `0%` decode** | **`0.00%`** |
| **`zig-xdna` v0.13.2 `.xdna` v2 Pure `B=1` AR (`DFLASH=0, MTP_K=0`)** | `1.50 s` / `10.3 s` | `145–224.5 tok/s` | `16.71 tok/s` | — | **`0%` decode** | **`0.00%`** |
| `zig-xdna` v0.12.2 Legacy `.xdna` v1 (`19.71 GB`, 4-bit dense, MTP-1) | `8.98 s` (`0.86 s` `VK=0`) | `280.1 tok/s` (`164.0` `VK=0`) | `32.0–34.8 tok/s` | `34.49 tok/s` | 890M prefill / `0%` decode | `0.00%` |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | — | 100% 890M | — |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram (no MTP) | `32.2 s` | `329.1 tok/s` | `17.17 tok/s` | — | 100% 890M | — |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | — | 0% | — |

### Solo `DFlash2 B=8` Throughput by Domain (`0%` GPU)
- **Structured Markdown Tables / JSON / Lists:** **`33.41 – 35.92 tok/s`** (`70.9% – 82.9%` block acceptance, up to **`5.71` tokens/verify step**)
- **Multi-Step Math & Algebraic Proofs:** **`28.74 – 40.00 tok/s`** (`72.9%` block acceptance)
- **Python 3.12 Code Generation:** **`24.86 – 38.50 tok/s`** (`68.2% – 79.0%` block acceptance, up to **`5.26` tokens/verify step**)
- **Open-Ended Analytical Prose:** **`22.11 tok/s`** (`58.6% – 61.9%` block acceptance, `3.08` tokens/verify step)

### Key Runtime Optimizations Behind `DFlash2 B=8` on XDNA 2
1. **Zero PDI Reconfiguration & Chained `ERT_CMD_CHAIN` Dispatches:** Keeping both target LM head (`10` chained chunks) and `DFlash2` LM head (`4` chained chunks) 100% on `exe_b16_12k` (`universal_int4_b16.xclbin`) while executing fused `Hi4+Lo4` 8-bit `QKV`/`Out`/`DFlash2-MLP` on 16-thread Zen 5 AVX-512 VNNI eliminated ~90 per-step Windows MCDDM `flush()+synchronize()` round-trips (`~60 ms/step` saved), doubling decode speed from `10.1–13.1 tok/s` to **`22.1–40.0 tok/s`**.
2. **`VirtualAlloc` MoE Pinning (`ZIG_XDNA_PIN_MOE=1`):** Eliminates Windows soft page-fault churn across sparse 256-expert `B=8` verification steps.

---

## 3. Multi-Client Concurrency (`v0.13.2` · TriHelix v2 `.xdna` v2 · `0%` GPU)

Measured via `python3 tools/bench.py --concurrency 1,2,4,8 --tokens 128` across **8 distinct engineering topics** (Python rate limiter, Raft consensus, Rust BST, compiler SSA, SQL window functions, TCP BBR, Merkle trees, Linux `io_uring`):

| Concurrency (`c`) | Scheduler Mode | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median TTFT (`ms`) | Live `/health` (`ms`) |
|---:|---|---:|---:|---:|---:|---:|
| **`1`** | `DFlash2 B=8` (solo block drafter) | `25.87` | **`30.64`** | **`30.64`** (`71–83%` acc) | `771` | `4.3 ms` |
| **`2`** | `2 × K=1` `B=4` Multi-Slot MTP | `23.47` | `24.81` | `13.15` × 2 | `877` | `3.1 ms` |
| **`4`** | **`4 × K=1` `B=8` Multi-Slot MTP** | **`35.16` (`1.36×` vs `c=1`)** | **`36.58` (`2.19×` vs `B=1`)** | **`9.88` × 4** (`74–85.5%` acc) | `1,425` | **`3.3 ms`** |
| **`8`** | **`4 × K=1` `B=8` + Async FIFO** | **`35.75` (`1.38×` vs `c=1`)** | **`36.56` (`2.19×` vs `B=1`)** | **`9.88` × 4** *(auto-refill)* | `10,120` | **`3.4 ms`** |

---

## 4. `TriHelix v2.2` (`zig-xdna v0.13.4` · 1-Step `Q8_0 -> .xdna v2` + Built-In 8-bit MTP + `GATHER_EARLY=1`)

- **1-Step `Q8_0` Source (`Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`):** Eliminates `UD-Q4_K_M` double-quantization on all 256 routed experts (`120.62 s` forge, `21.07 GB`, `950/950` tensors `4096B`-aligned, `FNV-1a` verified, `dense8_cos=0.999984`, `rot_moe_cos=0.996249`).
- **Exact `eval-kl` vs `Q8_0` FP32 Reference (`524` preds × `248,320` vocab):**
  - Old (`UD-Q4_K_M`-sourced): `Mean KL = 0.035766 nats`, `Median = 0.005925`, `Max = 1.101578`, `Top-1 = 488/524 (93.13%)`, `Top-5 = 88.40%`
  - **New (`TriHelix v2.2`, 1-step `Q8_0`-sourced):** **`Mean KL = 0.027559 nats` (`-23.0%`)**, **`Median = 0.004553` (`-23.2%`)**, **`Max = 0.676174` (`-38.6%`)**, **`Top-1 = 500/524 (95.42%)` (`+2.29 pts`)**, **`Top-5 = 90.04%` (`+1.64 pts`)**
- **`eval_quality.py`:** `100% PASS` (`math=6/6`, `code=2/2`, `needle4k=True`, `c4_parity=True`)
- **`hard_quality_eval.py` (21-task suite):** **`17/21`** (up from `14/21` on `UD-Q4_K_M`-sourced; `math=4/6`, `code=4/5`, `logic=2/3`, `struct=3/3`, `longctx=1/1`, `prose_sampled=3/3` with `dist2=0.966, dist3=0.996`)
- **Pre-contention HX 370 Speed (`DFlash2-B8` + `Engram`, `GATHER_EARLY=1`):** `33.77 – 44.74 tok/s` single-user (`acc=69–84.2%`), `63.20 tok/s` aggregate C4 (`15.20–16.42 tok/s/user`, `acc=89.3%`).
- **`bench.py` (`TriHelix v2.2` · `c = 1, 2, 4, 8`, 128 tokens, 2 reps):**
  - `c=1`: **`24.41 tok/s` E2E / `28.35 tok/s` decode** (`31.92 tok/s` peak, `TTFT = 720 ms`, `/health = 2.8 ms`)
  - `c=2`: **`26.46 tok/s` E2E / `28.04 tok/s` decode** (`14.71 tok/s/user`, `TTFT = 783 ms`)
  - `c=4` (clean `rep=1`): **`37.21 tok/s` E2E / `38.47 tok/s` decode** (`10.43 tok/s/user`, `TTFT = 1,147 ms`); *(note: `c=4 rep=2` and `c=8` experienced background `+21` reqs on co-resident port `8083`)*.
  - Long-prompt `1635`-tok clean `rep=3`: **`194.40 tok/s` prefill** (`TTFT = 8.41 s`), **`24.34 tok/s` decode**.
