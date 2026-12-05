<h1 align="center">Qwen4-35B-A3B on AMD Ryzen AI 9 HX 370 (XDNA 2 NPU + Zen 5 VNNI)</h1>

<p align="center">
  <sub>Reproducible <code>0%</code>-GPU Windows 11 / WSL2 serving recipe powered by <a href="https://github.com/Mikehutu/zig-xdna"><code>zig-xdna</code></a> (34.8 tok/s decode · 164 tok/s prefill · 5.8 s warm load · 0.00% idle CPU)</sub>
</p>

Serve [**Qwen/Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0, `45.4 GB` total including the `21.76 GB` `Q8_0` CPU-RAM Engram) on a single **AMD Ryzen AI 9 HX 370** (32-core **XDNA 2 AIE2P NPU** + 12c Zen 5 AVX-512 VNNI + 96 GB DDR5-5600) through an OpenAI-compatible HTTP/1.1 + SSE API while keeping the **Radeon 890M iGPU 100% free**:

- **`34.85 tok/s` live decode (`34.99` peak)** — **2.03× faster** than Radeon 890M Vulkan (`17.17 tok/s`), **+46% faster** than Vulkan + MTP (`23.81 tok/s`), and **3.02× faster** than `llama.cpp` CPU (`11.54 tok/s`).
- **`164.0 tok/s` `pp897` prefill (`5.47 s` TTFT, `0%` GPU)** — concurrent XDNA 2 NPU `B=16` `mmul<4,16,8>` (`QKV` 55/45 + `Out` 35/65) + Zen 5 AVX-512 VNNI Planar `Q8_BF16` + fused L1/L2 MoE + Chunkwise-32 GEMM GDN.
- **`5.8 s` warm boot** via zero-copy `MapViewOfFile` MoE pack cache (vs `32–38 s` in `llama.cpp`) and **`0.00%` idle CPU** between requests.
- **Up to `256K` context** (`65536` default in `recipe.conf.example`) with F16 Flash-Attention, 16-slot zero-copy prefix cache, and native Qwen `<tool_call>` ↔ OpenAI `tool_calls` streaming (tested with FreeHand & Pi CLI).

> **Architecture:** This repo is a **hardware-named model recipe** (inspired by [MiaAI-Lab](https://github.com/MiaAI-Lab)).
> - **Inference Engine:** [`Mikehutu/zig-xdna`](https://github.com/Mikehutu/zig-xdna) (pure-Zig XDNA 2 NPU engine + Universal Single-PDI INT4 kernels)
> - **Training & Quantization Lab:** [`Mikehutu/xdna-forge`](https://github.com/Mikehutu/xdna-forge)
> - **Radeon 890M Vulkan Sibling Recipe:** [`Mikehutu/Qwen4-35B-A3B-Vulkan-Ryzen-AI-HX370-890M`](https://github.com/Mikehutu/Qwen4-35B-A3B-Vulkan-Ryzen-AI-HX370-890M)

---

## Verified Performance (Minisforum AI X1 Pro — Ryzen AI 9 HX 370, 96 GB DDR5-5600)

Measured on Windows 11 (`power_mode: performance`, identical GGUF + Engram files, `temperature=0`):

| Configuration | Warm / Cold Load | Prefill (`pp859`/`pp897`) | Live Decode | GPU Used |
|---|---:|---:|---:|---:|
| **This Recipe w/ Native `.xdna` v1 (`VK_PREFILL=1`, `19.71 GB`)** | **`8.98 s`** | **`280.1 tok/s`** (`268.1` `pp1722`) | **`32.0–34.8 tok/s`** (`91.2%` acc) | **890M prefill / `0%` decode** |
| **This Recipe w/ Native `.xdna` v1 (`VK_PREFILL=0`, Strict `0%`-GPU)** | **`0.86 s`** (**23×** vs cold GGUF!) | **`164.0 tok/s`** | **`28.4–34.8 tok/s`** | **0% (890M always free!)** |
| **This Recipe w/ GGUF (`VK_PREFILL=1`, Default)** | `9.3–12.6 s` | **`279.0 tok/s`** (`3.17 s` `pp883`) | **`34.85 tok/s`** (`30.9` @ 81% acc) | **890M prefill / `0%` decode** |
| **This Recipe w/ GGUF (`VK_PREFILL=0`, Strict `0%`-GPU)** | `5.5 s` / `19.8 s` | **`164.0 tok/s`** | **`34.85 tok/s`** | **0% (890M always free!)** |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | 100% 890M |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram | `32.2 s` | **`329.1 tok/s`** | `17.17 tok/s` | 100% 890M |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% |

Full stage-by-stage `pp897` and decode latency breakdowns are in [docs/measurements.md](docs/measurements.md).

---

## Prerequisites

1. **Hardware:** AMD Ryzen AI 9 HX 370 (or Strix Point / Strix Halo XDNA 2 AIE2P NPU) with **64–96 GB unified DDR5 RAM** (`45.4 GB` model + Engram + KV cache + OS headroom).
2. **Engine & Kernels:** Build [`zig-xdna`](https://github.com/Mikehutu/zig-xdna) (`v0.9.1+`) and compile `build-univ-b4` + `build-univ-b16` once using FastFlow-SDK (`hrx.dll`).
3. **Model Weights:** Download `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and `Qwen4-35B-A3B-engram-Q8_0.gguf_file` from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and verify against [`model/SHA256SUMS.txt`](model/SHA256SUMS.txt). *(Recommended: convert once to native `Qwen4-35B-A3B-mse.xdna` (`19.71 GB`) via `xdna-forge quantize` to save `21.3 GB` SSD, gain MSE-calibrated scales, and cut load time to `0.86 s` / `8.98 s`!)*

---

## Quick Start

### WSL2 (Driving Native Windows `zig-xdna.exe`)
```bash
cp recipe.conf.example recipe.conf
# Edit recipe.conf with your Windows paths for zig-xdna.exe, hrx.dll, kernels, and GGUF files

./start.sh          # Starts in background, waits for /health (~5.8s warm with pack cache)
./status.sh         # Shows /health telemetry + recent logs
./stop.sh           # Cleanly stops zig-xdna.exe (0% RAM/CPU left behind)
```

### Windows 11 PowerShell
```powershell
Copy-Item recipe.conf.example recipe.conf
# Edit recipe.conf with your local paths

.\start.ps1         # Background start + waits for /health
.\stop.ps1          # Clean stop
```

### Reproduce Benchmarks
With the server running on `http://127.0.0.1:8080`:
```bash
python3 tools/bench.py --url http://127.0.0.1:8080 --reps 3 --tokens 128
```

### Connect OpenAI Clients (FreeHand, Pi CLI, OpenWebUI, `curl`)
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Explain XDNA 2 + Engram in two sentences."}],"temperature":0,"max_tokens":128}'
```

---

## Pinned Optimal Knobs (`recipe.conf.example`)

| Knob | Value | Why |
|---|---:|---|
| `ZIG_XDNA_THREADS` | `16` | Peak Zen 5 VNNI throughput without 24-thread SMT preemption |
| `ZIG_XDNA_MTP_K` | `1` | Built-in `blk.40` draft (`85–91%` acc → `34.85 tok/s`) |
| `ZIG_XDNA_MTP_LM_CHUNKS` | `8` | Fast draft shortlist w/ 100% lossless full-248K verify (`21` for zero shortlist → `32.6 tok/s`) |
| `ZIG_XDNA_LM_NPU_CHUNKS` | `10` | Concurrent 10/21 XDNA 2 NPU + 11/21 Zen 5 VNNI LM Head (`58 GB/s`) |
| `ZIG_XDNA_QKV_MODE` | `2` | Peak hybrid decode (`0` moves 50% of decode QKV to NPU → `28.0 tok/s`) |
| `ZIG_XDNA_HC_INT4` | `0` | Full `Q8_0` Planar `Q8_BF16` Hyper-Connections quality (`1` saves `171 MB`) |
| `ZIG_XDNA_PF_NPU_PCT` | `55` | 55% XDNA 2 `B=16` NPU + 45% Zen 5 VNNI prefill QKV (`985 tok/s`) |
| `ZIG_XDNA_PF_OUT_NPU_PCT` | `35` | 35% XDNA 2 `B=16` NPU + 65% Zen 5 VNNI prefill Out (`2,458 tok/s`) |

## License

MIT — see [LICENSE](LICENSE). Model weights are Apache-2.0 ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
