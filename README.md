<h1 align="center">Qwen4-35B-A3B on AMD Ryzen AI 9 HX 370 (TriHelix v1.0.0)</h1>

<p align="center">
  <sub>1-Step <code>Q8_0 -> .xdna v2</code> (<code>0.0276</code> nats KL vs <code>Q8_0</code> · <code>95.42%</code> Top-1 · <code>17/21</code> Hard Eval) · <code>RadixArk DFlash2 B=8</code> XDNA 2 NPU Decode (<code>28–44 tok/s</code> solo · <code>37–63 tok/s</code> <code>c=4</code>) · <code>0%</code> GPU Decode</sub>
</p>

Run [**Qwen/Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) + [**RadixArk/Qwen4-35B-A3B-Dflash2**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) + `20.27 GB` `Q8_0` Engram locally on an **AMD Ryzen AI 9 HX 370** (`32-core XDNA 2 NPU` + `16-CU Radeon 890M` + `12c Zen 5` + `64–96 GB DDR5-5600`), powered by [**TriHelix v1.0.0**](https://github.com/Mikehutu/trihelix).

---

## Quick Start (2 Commands, Zero Python)

1. Clone this recipe and start the server:
   ```powershell
   git clone https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370.git
   cd Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370
   .\start.ps1              # or ./start.sh in WSL2
   ```
   The script checks the VC++ Redistributable, downloads `trihelix-win-x64.zip` + XDNA 2 kernels, pulls `.xdna v2` weights from `hutubros-lab/Qwen4-35B-A3B-XDNA2` and `Qwen4-35B-A3B-engram-Q8_0.gguf_file` from `unsloth/Qwen4-35B-A3B-GGUF`, and opens `http://127.0.0.1:8080/v1`.

2. Test the live endpoint (or point Open WebUI / Cursor / Continue at `http://127.0.0.1:8080/v1`):
   ```bash
   curl -s http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
   ```

3. Stop the server cleanly anytime:
   ```powershell
   .\stop.ps1               # clean stop — 0% residual RAM/CPU (or ./stop.sh)
   ```

*(Copy [`recipe.conf.example`](recipe.conf.example) to `recipe.conf` only if you want persistent custom local paths.)*

---

## How It Works (Plain English + Technicals)

- **1-Step `Q8_0 -> .xdna v2` (Halves Size, Keeps Quality):** A `Q8_0` Qwen4-35B-A3B model is `~37 GB` (excluding Engram). TriHelix shrinks it to **`21.07 GB`** in one step with **`Mean KL = 0.027559 nats`** and **`95.42%` Top-1 agreement** — no double-quantization from 4-bit GGUF. Think of it like packing a fragile shipment: you only shrink the bulky parts and keep the delicate parts padded.
  - **Sensitive dense layers (`40L` `QKV`, `Out`, and `blk.40` MTP):** Stored in 8-bit `Dual8` (`Hi4+Lo4`, cosine similarity `0.999984`). Each weight is split into two 4-bit halves so the NPU computes 8-bit accuracy on 4-bit hardware.
  - **MoE routers (`40L`):** Kept in exact `F32` so expert routing decisions do not drift.
  - **Shared experts & `248K` LM Head:** Kept in `Planar Q8_BF16` for sharp token probabilities.
  - **256 Routed Experts/layer (the bulk of the model):** Rotated with an orthonormal `WHT-128` (Walsh-Hadamard Transform) to spread out outlier spikes before Group-32 MSE-calibrated `IRON INT4` quantization.
- **`DFlash2 B=8` Lossless Drafting (`0%` GPU Decode):** A tiny `411 MB` helper drafts up to 8 tokens ahead on the **32-core XDNA 2 NPU (`universal_int4_b16.xclbin`)**, and the main model verifies them in one glance (`511/511` bit-exact SHA-256 greedy parity). Your Radeon 890M stays **`100%` free** during token generation.
- **Vulkan Flash-Attention + Hybrid Prefill (`890M` + `Zen 5`):** During long prompts, Radeon 890M runs packed `f16vec4` causal flash-attention (`ZIG_XDNA_VK_ATTN_PCT=80`) while Zen 5 AVX-512 computes the remaining 20% of tokens in parallel.
- **Engram in System RAM (`TRIHELIX_GATHER_EARLY=1`):** The `20.27 GB` `Q8_0` Engram file works like a fast lookup dictionary in RAM. TriHelix prefetches only the 16 needed rows (`~2.2 KB`) per token before Layer 0 via async Win32 `PrefetchVirtualMemory`.

---

## Verified Quality & Speed Benchmarks

### 1. Exact Teacher-Forced Logit KL-Divergence (`trihelix eval-kl`, `524 × 248,320 = 130.12M` Logits)

| Checkpoint & Source | Perplexity (`PPL`) | `ΔPPL` vs `Q8_0` FP32 | Mean `KL(P\|\|Q)` (nats) | Median `KL` (nats) | Max `KL` | Top-1 Agree | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact `Q8_0` GGUF (`FP32` Reference)** | **`3.989157`** | `0.000%` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| Old `UD-Q4_K_M`-sourced `.xdna v2` (`21.05 GB`) | `3.954561` | `-0.867%` | `0.035766` | `0.005925` | `1.101578` | `488/524 (93.13%)` | `88.40%` |
| **TriHelix v1.0.0 1-Step `Q8_0`-sourced (`.xdna v2`, `21.07 GB`)** | **`3.933607`** | **`-1.393%`** | **`0.027559` (`-23.0%`)** | **`0.004553` (`-23.2%`)** | **`0.676174` (`-38.6%`)** | **`500/524 (95.42%)`** | **`90.04%`** |

- **`tools/eval_quality.py --base-url http://127.0.0.1:8080`:** **`100% PASS`** (`math=6/6`, `code=2/2`, `needle4k=True`, `c4_parity=True`).
- **`tools/hard_quality_eval.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b`:** **`17/21`** (`math=4/6`, `code=4/5`, `logic=2/3`, `struct=3/3`, `longctx=1/1`, `prose_sampled=3/3`).

### 2. Speed & Multi-Client Concurrency (`0%` GPU Decode)

| Configuration | Startup | Prefill (`pp1635`) | Solo Decode (`c=1`) | GPU Used |
|---|---:|---:|---:|---:|
| **TriHelix v1.0.0 — `.xdna v2` + `DFlash2 B=8` (`VK_PREFILL=1`, `21.07 + 0.41 GB`)** | **`12–14.7 s`** | **`194.4–224.5 tok/s`** | **`28.35 tok/s` med (`31.92` bench / `44.74` peak)** | **890M prefill / `0%` decode** |
| **TriHelix v1.0.0 — Pure `B=1` AR (`DFLASH=0, MTP_K=0`)** | `1.5–10.3 s` | `145–224.5 tok/s` | `16.71 tok/s` (8-bit reference) | **0% decode** |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | 100% 890M |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% |

**Why TriHelix wins on Ryzen AI 9 HX 370 (Real Numbers):**
- **2.46× faster decode** than `llama.cpp` CPU (`28.35` vs `11.54 tok/s`, peak `44.74 tok/s`).
- **+19% faster solo decode** than `llama.cpp` Radeon 890M Vulkan + MTP (`28.35` vs `23.81 tok/s`) while using **`0%` GPU** instead of **`100%` GPU**.
- **2.6–3.2× faster startup** (`12–14.7 s` vs `35.8–38.1 s`) via zero-repack `.xdna v2`.
- **Who this recipe is for:** Developers and researchers on **AMD Ryzen AI 9 HX 370** laptops or mini-PCs (`64–96 GB` DDR5, Windows 11) running local coding agents (Cursor, Continue, Open WebUI, Pi) who want fast 35B MoE inference without locking up their GPU.

| Concurrent Clients (`c`) | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median TTFT (`ms`) | Live `/health` |
|---:|---:|---:|---:|---:|---:|
| **`1`** (`DFlash2 B=8`) | **`24.41`** | **`28.35`** (`31.92` peak) | `28.35` | `720` | `2.8 ms` |
| **`2`** (`2 × K=1` `B=4` MTP) | **`26.46`** | **`28.04`** | `14.71` × 2 | `783` | `3.2 ms` |
| **`4`** (`4 × K=1` `B=8` MTP, clean `rep=1`) | **`37.21`** | **`38.47`** (`63.20` burst) | `10.43` × 4 | `1,147` | `2.9 ms` |

### 3. Deep-Context Prefill Scaling (Vulkan Flash-Attention + Hybrid `80/20` GPU/CPU Split)

| Prompt Length | Attention Path | `GDN+Attn` Time | Total Prefill Time | Prefill Throughput | Gain vs CPU |
|---:|---|---:|---:|---:|---:|
| `15,816` tok (`16K`) | CPU Flash-Attn (`ZIG_XDNA_VK_ATTN=0`) | `84.38 s` | `136.02 s` | `116.3 tok/s` | baseline |
| `15,816` tok (`16K`) | GPU 100% Vulkan Flash-Attn (`v1`) | `26.60 s` | `82.64 s` | `191.4 tok/s` | `+64.6%` (`3.17×` GDN+Attn) |
| **`15,816` tok (`16K`)** | **GPU `v4` (`f16vec4`) + Hybrid `80/20` CPU Split** | **`25.22 s`** | **`75.83 s`** | **`208.6 tok/s`** | **`+79.4%` (`3.35×` GDN+Attn)** |
| **`24,516` tok (`24.5K`)** | **GPU Vulkan Flash-Attn** | **`67.79 s`** | **`203.95 s`** | **`120.2 tok/s`** | **`2–3×` vs `~40–60 tok/s` CPU** |

Full hardware test bench, KL tables, and per-stage breakdowns: **[`docs/measurements.md`](docs/measurements.md)**.

---

## Prerequisites & Environment Variables

Requires **Windows 11**, **AMD NPU (MCDM) driver**, and **Microsoft Visual C++ 2015–2022 Redistributable (x64)**.

| Variable | Default | Purpose |
|---|---|---|
| `PORT` / `HOST` | `8080` / `0.0.0.0` | OpenAI HTTP/SSE bind port and host |
| `MODEL_DIR` | `./models/qwen4-35b-a3b` | Local directory for `.xdna` and Engram files |
| `HF_REPO` | `hutubros-lab/Qwen4-35B-A3B-XDNA2` | Hugging Face repo for `.xdna` weights |
| `ENGRAM_HF_REPO` | `unsloth/Qwen4-35B-A3B-GGUF` | Upstream Hugging Face repo for `Q8_0` Engram |
| `AUTO_DOWNLOAD` | `1` | Auto-download TriHelix + weights (`0` to disable) |
| `ENGRAM` / `DFLASH` | `1` / `1` | Enable `Q8_0` Engram (`1`/`0`) and `DFlash2 B=8` (`1`/`0`) |
| `VK_PREFILL` | `1` | Radeon 890M Vulkan prefill (`0` for strict `0%` GPU always) |
| `ZIG_XDNA_VK_ATTN` / `ZIG_XDNA_VK_ATTN_PCT` | `1` / `80` | Vulkan flash-attention mode (`0`=off, `1`=auto) and GPU token share (`%`, remainder overlaps on Zen 5) |
| `GATHER_EARLY` | `1` | Async Win32 `PrefetchVirtualMemory` Engram prefetch before Layer 0 |
| `THINK` / `CTX` / `THREADS` | `0` / `65536` / `16` | Thinking mode, context length, and Zen 5 thread count |

---

## Format & Converter FAQ (`trihelix-forge` & Engram)

- **Why is the Engram file still `.gguf_file`?**
  It is a host-RAM `mmap` dictionary, not an NPU matrix weight. Keeping it in `Q8_0` GGUF avoids duplicating `20.27 GB` and lets you reuse the upstream file untouched.
- **How does `trihelix-forge` convert weights?**
  `trihelix-forge` streams one layer at a time (`~1 GB` peak RAM) into a `4096B`-aligned `.xdna v2` file with embedded tokenizer and `FNV-1a` checksum.
- **Supported input formats:** `trihelix-forge quantize` (GGUF `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) and `trihelix-forge quantize-dflash` (HF `BF16` `.safetensors`).

## License & Credits

Recipe scripts and docs are MIT — see [LICENSE](LICENSE). Powered by [**TriHelix v1.0.0**](https://github.com/Mikehutu/trihelix) (MIT). Base model weights (`Qwen/Qwen4-35B-A3B`) and drafter weights (`RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
