<h1 align="center">Qwen4-35B-A3B on AMD Ryzen AI 9 HX 370</h1>

<p align="center">
  <sub>Tri-Engine Prefill (<code>280.1 tok/s</code>) + <code>0%</code>-GPU XDNA 2 NPU Decode (<code>32–35 tok/s</code>) · <code>0.86 s</code> Native <code>.xdna</code> Startup · <code>0.00%</code> Idle CPU</sub>
</p>

Ready-to-run Windows 11 / WSL2 OpenAI serving recipe for [**Qwen/Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) + live `21.76 GB` Engram on an **AMD Ryzen AI 9 HX 370** (`32-core XDNA 2 NPU` + `16-CU Radeon 890M` + `12c Zen 5` + `96 GB DDR5-5600`), powered by [`zig-xdna`](https://github.com/Mikehutu/zig-xdna) and [`xdna-forge`](https://github.com/Mikehutu/xdna-forge).

---

### Why This Recipe Beats Standard Setups

- **Faster on BOTH Prefill AND Decode:** Uses the Radeon 890M + Zen 5 together to read prompts at **`280.1 tok/s`** (`5×` faster than pure-NPU prefill and ahead of `llama.cpp` Vulkan+MTP's `276.6 tok/s`), then switches to **XDNA 2 NPU + Zen 5 at `0%` GPU** to generate answers at **`32.0–34.85 tok/s`** (up to **2.03× faster** than Radeon 890M Vulkan `17.17 tok/s`).
- **Half the Disk Space & Sub-Second `0%`-GPU Boot:** Converting once to native **`Qwen4-35B-A3B-mse.xdna` (`19.71 GB`)** replaces `41.0 GB` of GGUF + MoE cache (`-21.3 GB` SSD saved), adds MSE-calibrated INT4 scales (`91.2%` MTP acceptance), and boots in **`0.86 s`** (`0%` GPU mode) or **`8.98 s`** (Tri-Engine mode) vs `32–38 s` in `llama.cpp`.
- **Production OpenAI Server (`0.00%` Idle CPU + 4-Slot Continuous Batching):** Up to `256K` context (`65536` default), **4-slot continuous iteration-level batching** (`34.5 tok/s` aggregate decode across 4 simultaneous users at `0%` GPU, `2.2 ms` live `/health`), 16-slot zero-copy multi-turn prefix cache, Qwen `<tool_call>` ↔ OpenAI `tool_calls` streaming, and clean `start` / `stop` / `status` scripts.

---

## Verified Benchmarks (Same Machine, Same Model + Engram, `temperature=0`)

| Configuration | Startup Time | Prefill (`pp859`/`pp897`) | Live Decode | GPU Used |
|---|---:|---:|---:|---:|
| **This Recipe — Native `.xdna` (`VK_PREFILL=1`, `19.71 GB`, Default)** | **`8.93 s`** | **`280.1 tok/s`** (`261–268` @ `pp1722`) | **`32.0–34.8 tok/s`** (`91.2%` acc) | **890M prefill / `0%` decode** |
| **This Recipe — Native `.xdna` (`VK_PREFILL=0`, Strict `0%`-GPU)** | **`0.86 s`** (**23×** vs cold GGUF) | **`164.0 tok/s`** | **`28.4–34.8 tok/s`** | **0% (890M always free)** |
| **This Recipe — GGUF (`VK_PREFILL=1` / `0`)** | `9.3 s` / `5.5 s` *(cache)* | `279.0` / `164.0 tok/s` | **`34.85 tok/s`** | 890M prefill / `0%` decode |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram + MTP | `38.1 s` | `276.6 tok/s` | `23.81 tok/s` | 100% 890M |
| `llama.cpp b12977` Radeon 890M Vulkan + CPU Engram | `32.2 s` | `329.1 tok/s` | `17.17 tok/s` | 100% 890M |
| `llama.cpp b12977` Pure CPU (`-ngl 0`, 12c Zen 5 AVX-512) | `35.8 s` | `182.0 tok/s` | `11.54 tok/s` | 0% |

### Multi-Client Concurrency (`c = 1, 2, 4, 8` Diverse Prompts · `0%` GPU)

| Concurrent Clients (`c`) | Aggregate E2E (`tok/s`) | Aggregate Decode (`tok/s`) | Per-User Stream (`tok/s`) | Median / p95 TTFT (`ms`) | Live `/health` Latency |
|---:|---:|---:|---:|---:|---:|
| **`1`** *(MTP-1 + Rare-Tail)* | `25.25` | `28.82` | **`28.82`** (`92.6%` acc) | `610 / 610` | `3.3 ms` |
| **`2`** *(`2 × K=1` `B=4` MTP)* | **`28.00`** | **`30.16–32.48` (`1.84×` vs `K=0`)** | **`16.39`** × 2 (`86.8–93.9%` acc) | `941 / 1,229` | **`2.6 ms`** |
| **`4`** *(4-slot lockstep)* | **`33.38` (`+32%`)** | **`34.49` (`2.10×` vs `B=1`)** | **`9.07`** × 4 | **`1,207 / 1,908`** | **`2.2 ms`** |
| **`8`** *(4-slot + async queue)* | **`33.34` (`+32%`)** | **`33.91` (`2.07×` vs `B=1`)** | **`9.07`** × 4 *(auto-refill)* | `8,812 / 17,138` | **`3.3 ms`** |

Full hardware test bench and per-stage latency breakdowns: **[`docs/measurements.md`](docs/measurements.md)**.

---

## Quick Start

1. Build [`zig-xdna`](https://github.com/Mikehutu/zig-xdna) (`v0.11.0+`) and (recommended) convert the GGUF once to `Qwen4-35B-A3B-mse.xdna` (`19.71 GB`) with [`xdna-forge quantize`](https://github.com/Mikehutu/xdna-forge) (checksums for source weights in [`model/SHA256SUMS.txt`](model/SHA256SUMS.txt)).
2. Copy [`recipe.conf.example`](recipe.conf.example) to `recipe.conf` and set your local paths.
3. Launch or stop anytime (WSL2 or PowerShell):

```bash
./start.sh       # Background start + waits for /health (or .\start.ps1 on PowerShell)
./status.sh      # Health + recent logs
./stop.sh        # Clean stop — releases 100% of RAM & CPU (or .\stop.ps1)

# Optional 3-rep OpenAI SSE prefill + decode benchmark:
python3 tools/bench.py --reps 3 --tokens 128

# Optional multi-client concurrency benchmark (c = 1, 2, 4, 8 + live /health probe):
python3 tools/bench.py --concurrency 1,2,4,8 --tokens 128 --reps 2
```

## License & Credits

Recipe scripts and docs are MIT — see [LICENSE](LICENSE). Base model weights are Apache-2.0 ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
