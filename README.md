<h1 align="center">Qwen4-35B-A3B on AMD Ryzen AI 9 HX 370 (TriHelix v1.0.0)</h1>

<p align="center">
  <sub>1-Step <code>Q8_0 -> .xdna v2</code> (<code>0.0276</code> nats KL vs <code>Q8_0</code> · <code>95.42%</code> Top-1 · <code>17/21</code> Hard Eval) · <code>RadixArk DFlash2 B=8</code> XDNA 2 NPU Decode (<code>28–44 tok/s</code> solo · <code>37–63 tok/s</code> <code>c=4</code>) · <code>0%</code> GPU Decode</sub>
</p>

Ready-to-run Windows 11 / WSL2 OpenAI-compatible serving recipe for [**Qwen/Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) + [**RadixArk/Qwen4-35B-A3B-Dflash2**](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`411 MB` `B=8` block drafter) + live `20.27 GB` `Q8_0` Engram on an **AMD Ryzen AI 9 HX 370** (`32-core XDNA 2 NPU` + `16-CU Radeon 890M` + `12c Zen 5` + `64–96 GB DDR5-5600`), powered by [**TriHelix**](https://github.com/Mikehutu/trihelix) (`trihelix.exe` + `trihelix-forge.exe`). Requires Windows 11, AMD NPU driver, and Microsoft Visual C++ 2015–2022 Redistributable (x64).

---

### Why TriHelix v2.2 (`.xdna v2` + `DFlash2 B=8` + `GATHER_EARLY=1`) Leads in BOTH Quality AND Speed

- **1-Step `Q8_0 -> .xdna v2` Quality (`0.0276 nats` KL, `95.42%` Top-1):** Forged directly from `Q8_0` GGUF (`Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`, zero `Q4_K_M` double-quantization). Keeps **all 40L Dense `QKV` & `Out` + built-in `blk.40` MTP in Two-Term Residual 8-Bit IRON (`Hi4 + Lo4`, `cos = 0.999984` > FP8 E4M3)**, **all 40L MoE Routers in exact `F32`**, **all Shared Experts, `HC` Mixers & the full `248,320`-vocab LM Head in lossless `Planar Q8_BF16`**, and **all 256 Routed Experts/layer in orthonormal `WHT-128` + Group-32 MSE `IRON INT4`**.
- **Bit-Exact Lossless `DFlash2 B=8` Speculative Decode at `0%` GPU:** Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (`411 MB` `.xdna`, `69–84.2%` acceptance) on the **32-core XDNA 2 NPU (`universal_int4_b16.xclbin`) + Zen 5 VNNI** at **`28.35–44.74 tok/s` solo** (`511/511` bit-exact SHA-256 greedy parity vs `B=1` AR) while leaving the Radeon 890M **`100%` free** during decode.
- **`ZIG_XDNA_GATHER_EARLY=1` + 4-Slot Continuous Batching:** Async Win32 `PrefetchVirtualMemory` pre-fetches Engram `Q8_0` rows before Layer 0; 4-slot `BATCH-MTP` streams **`37.21–63.20 tok/s`** aggregate decode at `0%` GPU.

---

## Verified Quality Gates (`temperature=0`, Exact `Q8_0` FP32 Reference)

### 1. Exact Teacher-Forced Logit KL-Divergence (`zig-xdna eval-kl`, `524 × 248,320 = 130.12M` Logits)

| Checkpoint & Source | Perplexity (`PPL`) | `ΔPPL` vs `Q8_0` FP32 | Mean `KL(P\|\|Q)` (nats) | Median `KL` (nats) | Max `KL` | Top-1 Agree | Top-5 Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exact `Q8_0` GGUF (`FP32` Reference)** | **`3.989157`** | `0.000%` | `0.000000` | `0.000000` | `0.000000` | `100.00%` | `100.00%` |
| Old `UD-Q4_K_M`-sourced `.xdna v2` (`21.05 GB`) | `3.954561` | `-0.867%` | `0.035766` | `0.005925` | `1.101578` | `488/524 (93.13%)` | `88.40%` |
| **TriHelix v2.2 1-Step `Q8_0`-sourced (`.xdna v2`, `21.07 GB`)** | **`3.933607`** | **`-1.393%`** | **`0.027559` (`-23.0%`)** | **`0.004553` (`-23.2%`)** | **`0.676174` (`-38.6%`)** | **`500/524 (95.42%)`** | **`90.04%`** |

### 2. Reasoning, Live Python Execution & 21-Task Hard Eval
- **`tools/eval_quality.py --base-url http://127.0.0.1:8080`:** **`100% PASS`** (`math=6/6`, `code=2/2`, `needle4k=True`, `c4_parity=True`).
- **`tools/hard_quality_eval.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b`:** **`17/21`** (up from `14/21` on `UD-Q4_K_M`-sourced; `math=4/6`, `code=4/5`, `logic=2/3`, `struct=3/3`, `longctx=1/1`, `prose_sampled=3/3` with `dist2=0.966, dist3=0.996`).

---

## Verified Speed & Concurrency Benchmarks (`TriHelix v2.2`, `0%` GPU Decode)

| Configuration | Startup | Prefill (`pp1635`) | Solo Decode (`c=1`) | GPU Used |
|---|---:|---:|---:|---:|
| **TriHelix v2.2 — `.xdna v2` + `DFlash2 B=8` (`VK_PREFILL=1`, `21.07 + 0.41 GB`)** | **`12–14.7 s`** | **`194.4–224.5 tok/s`** | **`28.35 tok/s` med (`31.92` bench / `44.74` peak)** | **890M prefill / `0%` decode** |
| **TriHelix v2.2 — Pure `B=1` AR (`DFLASH=0, MTP_K=0`)** | `1.5–10.3 s` | `145–224.5 tok/s` | `16.71 tok/s` (8-bit reference) | **0% decode** |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | 100% 890M |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% |

### Multi-Client Concurrency (`bench.py --concurrency 1,2,4 --tokens 128`)

| Concurrent Clients (`c`) | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median TTFT (`ms`) | Live `/health` |
|---:|---:|---:|---:|---:|---:|
| **`1`** (`DFlash2 B=8`) | **`24.41`** | **`28.35`** (`31.92` peak) | `28.35` | `720` | `2.8 ms` |
| **`2`** (`2 × K=1` `B=4` MTP) | **`26.46`** | **`28.04`** | `14.71` × 2 | `783` | `3.2 ms` |
| **`4`** (`4 × K=1` `B=8` MTP, clean `rep=1`) | **`37.21`** | **`38.47`** (`63.20` burst) | `10.43` × 4 | `1,147` | `2.9 ms` |

Full hardware test bench, KL tables, and per-stage breakdowns: **[`docs/measurements.md`](docs/measurements.md)**.

---

## Quick Start (2 Commands, Zero Python)

`.\start.ps1` (Windows PowerShell) or `./start.sh` (WSL2) automatically downloads the `trihelix-win-x64.zip` runtime + XDNA 2 kernels, checks the VC++ Redistributable, downloads `.xdna v2` weights from `hutubros-lab/Qwen4-35B-A3B-XDNA2` (and `Qwen4-35B-A3B-engram-Q8_0.gguf_file` directly from `unsloth/Qwen4-35B-A3B-GGUF`), and exposes an OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`:

```powershell
git clone https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370.git
cd Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370
.\start.ps1              # or ./start.sh in WSL2
```

Test the live endpoint:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'

.\stop.ps1               # clean stop — 0% residual RAM/CPU (or ./stop.sh)
```

*(Note: `hutubros-lab/Qwen4-35B-A3B-XDNA2` is currently in pre-release staging; copy [`recipe.conf.example`](recipe.conf.example) to `recipe.conf` only if you want persistent custom local paths.)*

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` / `HOST` | `8080` / `0.0.0.0` | OpenAI HTTP/SSE bind port and host |
| `MODEL_DIR` | `./models/qwen4-35b-a3b` | Local directory for `.xdna` and Engram files |
| `HF_REPO` | `hutubros-lab/Qwen4-35B-A3B-XDNA2` | Hugging Face repo for `.xdna` weights |
| `ENGRAM_HF_REPO` | `unsloth/Qwen4-35B-A3B-GGUF` | Upstream Hugging Face repo for `Q8_0` Engram |
| `AUTO_DOWNLOAD` | `1` | Auto-download missing weights (`0` to disable) |
| `ENGRAM` / `DFLASH` | `1` / `1` | Enable `Q8_0` Engram (`1`/`0`) and `DFlash2 B=8` (`1`/`0`) |
| `VK_PREFILL` | `1` | Tri-Engine Radeon 890M Vulkan prefill (`0` for strict `0%` GPU always) |
| `GATHER_EARLY` | `1` | Async Win32 `PrefetchVirtualMemory` Engram prefetch before Layer 0 |
| `THINK` / `CTX` / `THREADS` | `0` / `65536` / `16` | Thinking mode, context length, and Zen 5 thread count |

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

## License & Credits

Recipe scripts and docs are MIT — see [LICENSE](LICENSE). Base model weights (`Qwen/Qwen4-35B-A3B`) and drafter weights (`RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
