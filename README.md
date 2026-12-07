<h1 align="center">Qwen4-35B-A3B on AMD Ryzen AI 9 HX 370 (TriHelix v2)</h1>

<p align="center">
  <sub>Full 8-Bit / FP8+ Dense & LM Head (<code>0.0319</code> nats KL = <code>2.61×</code> lower) · <code>RadixArk DFlash2 B=8</code> XDNA 2 NPU Decode (<code>25–40 tok/s</code> solo · <code>36.6 tok/s</code> <code>c=4</code>) · <code>0%</code> GPU Decode</sub>
</p>

Ready-to-run Windows 11 / WSL2 OpenAI serving recipe for [**Qwen/Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) + [**RadixArk/Qwen4-35B-A3B-Dflash2**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`B=8` block drafter) + live `21.76 GB` Engram on an **AMD Ryzen AI 9 HX 370** (`32-core XDNA 2 NPU` + `16-CU Radeon 890M` + `12c Zen 5` + `96 GB DDR5-5600`), powered by [`zig-xdna`](https://github.com/Mikehutu/zig-xdna) (`v0.13.2`) and [`xdna-forge`](https://github.com/Mikehutu/xdna-forge).

---

### Why TriHelix v2 (`.xdna` v2 + `DFlash2 B=8`) Leads in BOTH Quality AND Speed

- **Full 8-Bit / FP8+ Grade Quality (`2.61×` Lower KL-Divergence):** `.xdna` v2 (`q8_dense_wht128_v2`, `21.05 GB`) keeps **all 40L Dense `QKV` & `Out` in Two-Term Residual 8-Bit IRON (`Hi4 + Lo4`, `cos = 0.999984` > FP8 E4M3)**, **all 40L MoE Routers in exact `F32`**, **all Shared Experts, `HC` Mixers & the full `248,320`-vocab LM Head in lossless `Planar Q8_BF16`** (exact `Q8_BF16 × FP32` Top-64 rescoring), and **all 256 Routed Experts/layer in orthonormal `WHT-128` + Rademacher `±1` signs + Group-32 MSE `IRON INT4`** (`4×` finer group scales than per-128 `I4R128`).
- **Bit-Exact Lossless `DFlash2 B=8` Speculative Decode at `0%` GPU:** Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (`411 MB` `.xdna`, 5 GQA layers, causal `B=8` block, `hc_mixed` @ `{20,24,28,32,36}`, Dinkelbach adaptive width `1..7`) on the **32-core XDNA 2 NPU (`universal_int4_b16.xclbin`) + Zen 5 VNNI** at **`25–40 tok/s` solo** (up to **`5.71` tokens/verify step**, **`511/511` bit-exact SHA-256 greedy parity** vs pure `B=1` AR) while leaving the Radeon 890M **`100%` free**.
- **`36.58 tok/s` 4-User Continuous Batching (`4 × K=1` `B=8` MTP):** Multi-slot speculative continuous batching streams 4–8 simultaneous users at **`36.58 tok/s` aggregate decode (`35.75 tok/s` E2E)** at **`0%` GPU** — beating even 4-bit `.xdna` v1 (`34.49 tok/s`) at full 8-bit dense/head fidelity.

---

## Verified Quality Gates (`temperature=0`, Same Machine & `21.76 GB` Engram)

### 1. Exact Teacher-Forced Logit KL-Divergence (`zig-xdna eval-kl`, `524 × 248,320 = 130.12M` Logits)

| Checkpoint & Path | Perplexity (`PPL`) | `ΔPPL` vs GGUF FP32 | Mean `KL(P\|\|Q)` (nats) | Median `KL` (nats) | P95 `KL` | Top-1 Agree | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Untouched `UD-Q4_K_M` GGUF (`FP32` Reference)** | **`3.927152`** | `0.000%` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| Legacy `.xdna` v1 (`19.71 GB`, 4-bit Dense/MoE/LM) | `3.948574` | `+0.545%` | `0.083256` | `0.014693` | `0.424559` | `89.50%` | `83.24%` |
| **TriHelix v2 `.xdna` v2 (`21.05 GB`, Decode/Verify `B=4..8`)** | **`3.916272`** | **`-0.277%` (better)** | **`0.033912` (`2.46×` lower)** | **`0.004662` (`3.15×` lower)** | **`0.145151`** | **`92.75%`** (`99.62%` exact shortlist) | **`88.93%` (`+5.69 pp`)** |
| **TriHelix v2 `.xdna` v2 (`21.05 GB`, Tri-Engine Prefill)** | **`3.898635`** | **`-0.726%` (better)** | **`0.031865` (`2.61×` lower)** | **`0.004413` (`3.33×` lower)** | **`0.164976`** | **`93.51%`** | **`89.08%` (`+5.84 pp`)** |

### 2. Reasoning, Live Python Execution & Speculative Losslessness (`tools/eval_quality.py`)
- **Multi-Step Math (`6/6 = 100%` PASS):** `warehouse` (`31008`), `mod_pow` (`13`), `trains` (`11:05`), `combinatorics` (`126`), `linear_sys` (`229`), `probability` (`47/66`) at **`28.7–40.0 tok/s`**.
- **Live-Executed Python (`2/2 = 100%` PASS):** `TTLLRUCache` (`29.8 tok/s`) & `merge_and_subtract` (`38.5 tok/s`).
- **`4K` Needle (`OBSIDIAN-FALCON-7492`):** **`100%` PASS** · **`C=1` vs `C=4` Batch Determinism:** **`4/4` bit-exact SHA-256** · **`DFlash2 B=8` vs `B=1` AR Greedy Parity:** **`511/511` chars bit-exact (`100%` lossless)**.

---

## Verified Speed & Concurrency Benchmarks (`0%` GPU Decode)

| Configuration | Startup Time | Prefill (`pp859`–`pp1635`) | Solo Decode (`c=1`) | GPU Used |
|---|---:|---:|---:|---:|
| **TriHelix v2 — `.xdna` v2 + `DFlash2 B=8` (`VK_PREFILL=1`, `21.05 + 0.41 GB`)** | **`12.06 s`** | **`224.5 tok/s`** (`2×` 8-bit dense) | **`24.9–40.0 tok/s`** (code/math/tables; `22.1` prose) | **890M prefill / `0%` decode** |
| **TriHelix v2 — `.xdna` v2 Pure `B=1` AR (`DFLASH=0, MTP_K=0`)** | `1.50 s` / `10.3 s` | `145–224.5 tok/s` | `16.71 tok/s` (8-bit reference) | **0% decode** |
| Legacy `.xdna` v1 + `blk.40` MTP-1 (`19.71 GB`, 4-bit dense) | **`8.93 s`** (`0.86 s` `VK=0`) | **`280.1 tok/s`** (`164.0` `VK=0`) | `32.0–34.8 tok/s` (`91.2%` acc) | 890M prefill / `0%` decode |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | 100% 890M |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram | `32.2 s` | `329.1 tok/s` | `17.17 tok/s` | 100% 890M |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% |

### Multi-Client Concurrency (`c = 1, 2, 4, 8` Diverse Prompts · TriHelix v2 `.xdna` v2 · `0%` GPU)

| Concurrent Clients (`c`) | Scheduler Mode | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median TTFT (`ms`) | Live `/health` |
|---:|---|---:|---:|---:|---:|---:|
| **`1`** | `DFlash2 B=8` (`0%` GPU) | `25.87` | **`30.64`** (`38–40` peak) | **`30.64`** (`71–83%` block acc) | `771` | `4.3 ms` |
| **`2`** | `2 × K=1` `B=4` MTP | `23.47` | `24.81` | `13.15` × 2 | `877` | `3.1 ms` |
| **`4`** | **`4 × K=1` `B=8` MTP** | **`35.16` (`1.36×` vs `c=1`)** | **`36.58` (`2.19×` vs `B=1`)** | **`9.88` × 4** (`74–85.5%` acc) | `1,425` | **`3.3 ms`** |
| **`8`** | **`4 × K=1` `B=8` + Async FIFO** | **`35.75` (`1.38×` vs `c=1`)** | **`36.56` (`2.19×` vs `B=1`)** | **`9.88` × 4** *(auto-refill)* | `10,120` | **`3.4 ms`** |

Full hardware test bench, quality KL tables, and per-stage latency breakdowns: **[`docs/measurements.md`](docs/measurements.md)**.

---

## Quick Start

1. **Option A (Pre-built `.xdna v2`, private beta):**
   ```bash
   hf download hutubros-lab/Qwen4-35B-A3B-XDNA2 --local-dir ./models/qwen4-35b-a3b
   ```
2. **Option B (1-step local forge from `Q8_0` GGUF — zero `Q4_K_M` double-quantization):**
   Build [`zig-xdna`](https://github.com/Mikehutu/zig-xdna) (`v0.13.4+`) and [`xdna-forge`](https://github.com/Mikehutu/xdna-forge), then convert `unsloth/Qwen4-35B-A3B-GGUF` (`Q8_0` shard 1) and `RadixArk/Qwen4-35B-A3B-Dflash2` once:
   ```powershell
   xdna-forge.exe quantize Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Qwen4-35B-A3B-v2.xdna
   xdna-forge.exe quantize-dflash C:\path\to\Qwen4-35B-A3B-Dflash2 Qwen4-DFlash2.xdna
   ```
   (`Qwen4-35B-A3B-v2.xdna` includes built-in 8-bit `Dual8` `blk.40` MTP, and `ZIG_XDNA_GATHER_EARLY=1` is enabled by default for async Engram prefetch.)
3. Copy [`recipe.conf.example`](recipe.conf.example) to `recipe.conf` and set your local paths.
3. Launch, verify quality, or benchmark anytime (WSL2 or PowerShell):

```bash
./start.sh       # Background start + waits for /health (or .\start.ps1 on PowerShell)
./status.sh      # Health + recent logs
./stop.sh        # Clean stop — releases 100% of RAM & CPU (or .\stop.ps1)

# Objective quality, live Python execution, 4K needle & C4 determinism gate:
python3 tools/eval_quality.py --url http://127.0.0.1:8080

# Multi-client concurrency benchmark (c = 1, 2, 4, 8 + live /health probe):
python3 tools/bench.py --concurrency 1,2,4,8 --tokens 128 --reps 2
```

## License & Credits

Recipe scripts and docs are MIT — see [LICENSE](LICENSE). Base model weights (`Qwen/Qwen4-35B-A3B`) and drafter weights (`RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.

---

## Format & Converter FAQ (`xdna-forge` & Engram)

- **Why is the Engram file still `.gguf_file`?**
  The `20.27 GB` `Qwen4-35B-A3B-engram-Q8_0.gguf_file` is a host-RAM `mmap` dictionary, not an NPU matrix weight. For each token, `zig-xdna` hashes the last 2–3 tokens and gathers 16 rows (`~2.2 KB` total) via `ZIG_XDNA_GATHER_EARLY=1` async `PrefetchVirtualMemory`. Keeping it in `Q8_0` GGUF avoids duplicating 20 GB and lets users reuse the upstream file untouched.
- **How does `xdna-forge` convert weights?**
  `xdna-forge` streams one layer at a time (`~1 GB` peak RAM) into a `4096B`-aligned `.xdna v2` file with embedded tokenizer and `FNV-1a` checksum: VIP Dense QKV/Out & `blk.40` MTP become 8-bit `Dual8` (`Hi4+Lo4`), the Router stays `F32`, Shared Expert & 248K LM Head stay `Planar Q8`, and the 256 routed experts are `WHT-128` rotated + MSE-optimal 4-bit IRON packed.
- **Supported input formats:**
  - `xdna-forge quantize`: GGUF (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`). We use 1-step `Q8_0` GGUF (`35.6 GB` shard 1) because `Q8_0` has higher mantissa precision than FP8 E4M3 and half the download size of `BF16`.
  - `xdna-forge quantize-dflash`: HF `BF16` `.safetensors` directory.
  - `xdna-forge quantize-hgn-drafter`: `HGN1` v2 `.hgn` drafter.
