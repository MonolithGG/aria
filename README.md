<p align="center">
  <img src="docs/art/cover.svg" alt="Aria / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Aria v0.1.0">
  <img src="docs/art/model.svg" alt="Multi-Model">
  <img src="docs/art/api.svg" alt="Duna SPIR-V">
  <img src="docs/art/os.svg" alt="Windows x64">
</p>

<p align="center">
  <strong>Multi-model LLM inference engine on AMD Polaris built exclusively on <a href="https://github.com/MonolithGG/duna">Duna</a>'s public API.</strong><br>
  Supports <strong>Gemma 3 270M</strong> and <strong>Qwen3.5-2B</strong> (hybrid Gated DeltaNet + Full Attention) with GPU-resident state/KV cache, BF16 &amp; quantized decoding, and GPU-native sampling — no PyTorch, llama.cpp, or ROCm at inference time.
</p>

---

## Overview

**Aria** is a standalone multi-model text-generation runtime built on top of the **[Duna](https://github.com/MonolithGG/duna)** compute library. A single C++20 binary ([`engine/main.cpp`](engine/main.cpp)) dispatches per-architecture engines using only Duna's public API to allocate VRAM buffers, load custom SPIR-V compute shaders ([`shaders/`](shaders/)), and chain the full forward pass + sampling on Vulkan. The Python driver ([`aria.py`](aria.py)) auto-detects the model family from `config.json` and handles weight packing, tokenization, and streaming output.

### Supported architectures

| Family | Model | Layers | Context (default/max) | VRAM (Q4 / Mixed / BF16) |
| --- | --- | --- | ---: | --- |
| `qwen3_5` | **Qwen3.5-2B** *(text backbone)* | 18× Gated DeltaNet + 6× Full Attention (GQA + output gate, partial RoPE) | `16,384` | `2.3 / 2.9 / 3.9 GiB` |
| `gemma3` | **Gemma 3 270M** | 15× local sliding-window (512) + 3× global attention | `32,768` | `0.7 / 0.8 / 0.8 GiB` |

Context is passable with `--context <int>` (see flags below): smaller values pack a smaller RoPE table and allocate a smaller KV/state cache; VRAM figures above are at the default (maximum) context.

---

## Performance & fidelity on RX 580 2048SP

Measured on **AMD Radeon RX 580 2048SP 8 GiB** (32 CUs, Vulkan driver `26.12.1`, `187.3 GB/s` effective VRAM bandwidth). Greedy 129-token benchmarks (median decode speed across the 128 tokens following the first, including batch readback and C++ IPC).

### Qwen3.5-2B (`"The capital of France is"`, 129 tokens)

| Mode | Body / Vocab | Load time | Time to first token | Decode speed | % of VRAM ceiling |
| --- | --- | ---: | ---: | ---: | ---: |
| **`q4`** | Q4 / Q4 + BF16 rerank (3,880 cand.) | `4.48 s` | `38.54 ms` | **`101.51 tok/s`** | 57.5% |
| **`mixed`** *(default)* | Q8 / Q4 + BF16 rerank (3,880 cand.) | `7.71 s` | `57.63 ms` | **`73.68 tok/s`** | 65.9% |
| **`q8`** | Q8 / Q8 + BF16 rerank (3,880 cand.) | `6.69 s` | `59.87 ms` | **`67.02 tok/s`** | 69.0% |
| **`bf16`** | BF16 / BF16 | `9.98 s` | `103.18 ms` | **`41.54 tok/s`** | **78.6%** |

- **Numerical validation (`bf16` vs. CPU FP32 reference)**: across all `248,320` logits after 24 hybrid layers, exact top-1 match (`11751`), max absolute error **`0.000009`**, mean error `0.000001`, cosine similarity **`1.00000000`** ([`tests/qwen3_5_validate.py`](tests/qwen3_5_validate.py)).

### Gemma 3 270M (`"A cidade de São Paulo é"`, 129 tokens)

| Mode | Body / Vocab | Load time | Time to first token | Decode speed | Exact prefixes* |
| --- | --- | ---: | ---: | ---: | ---: |
| **`q4`** *(experimental)* | Q4 / Q4 + BF16 rerank (4,096 cand.) | `1.20 s` | `10.83 ms` | **`467.07 tok/s`** | 15 / 51 |
| **`q8`** | Q8 / Q8 + BF16 rerank (4,096 cand.) | `1.45 s` | `12.23 ms` | **`373.26 tok/s`** | **46 / 51** |
| **`mixed`** *(default)* | Q8 / Q4 + BF16 rerank (4,096 cand.) | `1.27 s` | `12.01 ms` | **`434.69 tok/s`** | **46 / 51** |
| **`bf16`** | BF16 / BF16 | `1.31 s` | `16.53 ms` | **`252.37 tok/s`** | **51 / 51** |

<sub>* Validated against Transformers 4.55.4 (FP32 CPU) across 5 prompts up to 552 tokens (`1,310,720` BF16 logits; max absolute error `0.000044`, cosine `1.000000`). Full v0.1 reports in [`reports/v01/`](reports/v01/).</sub>

---

## Quick start

### 1. Set up environment

On Windows x64 with `uv` or Python 3.12 installed:

```powershell
.\preparar.cmd
```

To download Qwen3.5-2B weights (`Qwen/Qwen3.5-2B`, text backbone packed automatically without vision encoder):

```powershell
.\.venv\Scripts\python.exe pack.py --model qwen3.5-2b download
```

### 2. Generate text

Pass `--model` with an alias (`qwen3.5-2b`, `gemma3`) or a local Hugging Face folder path:

```powershell
.\Aria.cmd --model qwen3.5-2b --mode mixed "Explain quantum computing in simple terms" --tokens 128
.\Aria.cmd --model qwen3.5-2b --mode q4 "A história do Brasil" --tokens 256
.\Aria.cmd --model gemma3 --mode mixed "The capital of France is" --tokens 64
.\Aria.cmd --model gemma3 --mode bf16 "The capital of France is" --tokens 32 --greedy
.\Aria.cmd --model gemma3 --mode mixed --context 4096 --max-output-tokens 128 "The capital of France is"
```

### Sampling & decoding flags

Aria runs **O(1) GPU-resident repetition penalty** and **min-p Gumbel-Max sampling** inside `final.spv` with zero CPU roundtrips between tokens:

- `--temp <float>` — sampling temperature (default `0.7`; `0` = greedy)
- `--rep-penalty <float>` — repetition penalty over the recent window (default `1.15`; `1.0` = off)
- `--rep-window <int>` — recent token window up to `64` (default `64`)
- `--min-p <float>` — min-p logit cutoff (default `0.05`)
- `--seed <int>` — deterministic GPU RNG seed
- `--greedy` — force exact `argmax` decoding (also default for `--bench`)
- `--no-rerank` — disable BF16 rerank (default: on for `q8`/`mixed`/`q4`; `bf16` is unaffected)
- `--context <int>` — context length in tokens (default: model maximum; smaller values pack a smaller KV cache/RoPE table)
- `--max-output-tokens <int>` — default generation length (overrides `--tokens` for CLI/`--bench`; for `--serve` it is the default when a request omits `max_tokens`/`max_completion_tokens`/`max_output_tokens`)
- `--pack-file <path.aria>` — load a ready-made `.aria` pack instead of packing from safetensors (`--mode` and `--context` must match the pack; smaller `--context` values also work)

---

## OpenAI-compatible API server (`--serve`)

Start a local OpenAI-compatible HTTP server (zero extra dependencies) with `--serve`:

```powershell
.\Aria.cmd --model qwen3.5-2b --mode q4 --serve
.\Aria.cmd --model qwen3.5-2b --mode mixed --serve --host 0.0.0.0 --port 8080 --no-think
.\Aria.cmd --model gemma3 --mode mixed --serve --port 8000 --api-key my-secret
```

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | Multi-turn chat completions (`system`/`user`/`assistant`), SSE `stream: true`, `max_tokens`/`max_completion_tokens`/`max_output_tokens`, `stop`, `temperature`, `repetition_penalty`, `min_p`, `seed`, `enable_thinking`, `usage`, and `timings`. |
| `POST /v1/completions` | Text completions (sync and SSE streaming). |
| `GET /v1/models` | Lists the loaded model and context length. |
| `GET /health` | Health check with model, family, precision mode, context length, and GPU info. |

Example request:

```powershell
curl http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen3.5-2b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":true}'
```

---

## Engine architecture & optimizations

- **Multi-bank VRAM weights**: large models (Qwen3.5-2B) are packed into 3 aligned banks (`embedBuf`, `layerBuf[0]`, `layerBuf[1]`), keeping every buffer under `1.5 GiB` so full BF16 (`3.51 GiB`) runs cleanly within Vulkan `maxStorageBufferRange` on 8 GiB cards.
- **Fused Gated DeltaNet (`deltanet.glsl`)**: fuses causal depthwise `conv1d + SiLU`, `L2Norm`, 4×-unrolled Gated Delta recurrence (`1 MiB` FP32 state per linear layer), and `Qwen3_5RMSNormGated` into a single dispatch per layer — eliminating 18 dispatches and 18 full GPU barriers per token.
- **2D wave64-per-row `lm_head` & 8-wide Q4 loads**: Qwen3.5-2B `mv.glsl` unpacks 8 Q4 weights per `uint32` load (halving weight & scale fetches) and dispatches `lm_head` in 2D (`3880 × 64`) for 100% coalesced 256-byte wave64 transactions across all `248,320` vocab rows.
- **Chunked causal prefill & batched decode**: 8-token parallel weight-shared prefill across all layers and GPU-chained `decBatch` (`8–16` tokens per submission) with zero CPU sync between tokens.
- **BF16 rerank by default**: every quantized mode (`q8`/`mixed`/`q4`) first scores the vocabulary with the quantized `lm_head`, then re-scores each group's approximate winner with the exact BF16 embedding (`4,096` candidates on Gemma 3, `3,880` on Qwen3.5) before sampling. `--no-rerank` disables it; `bf16` needs no rerank because its head is already BF16.
- **Passable context & output length**: `--context` sizes the packed RoPE table and the GPU KV/state allocation (default: the model maximum above), and `--max-output-tokens` sets the default generation length for the CLI and `--serve` (per-request `max_tokens` still wins).

---

## Repository layout

```text
├── aria.py                  # Unified CLI, interactive session, and Python API
├── server.py                # OpenAI-compatible HTTP API server (/v1/chat/completions)
├── pack.py                  # Unified model downloader/packer entry point
├── models_spec/             # Model family registry & packers (gemma3.py, qwen3_5.py)
├── engine/                  # Multi-model C++20 runtime (main.cpp, common.hpp, gemma3.hpp, qwen3_5.hpp)
├── shaders/
│   ├── gemma3/              # 120 Gemma 3 SPIR-V compute pipelines
│   └── qwen3_5/             # 123 Qwen3.5-2B SPIR-V compute pipelines
├── tools/                   # Shader compiler (shaders.py) and benchmark/tuning utilities
├── tests/                   # CPU FP32 reference validators (reference.py, evaluate.py, qwen3_5_validate.py)
├── reports/                 # Benchmark and validation logs
└── docs/art/                # Monolith SVG artwork and badges
```

---

## Testing & building from source

### Validation & benchmarks

```powershell
.\preparar.cmd --tests
.\.venv\Scripts\python.exe tests\evaluate.py --check-only      # Gemma 3 270M validation
.\.venv\Scripts\python.exe tests\qwen3_5_validate.py           # Qwen3.5-2B BF16 validation
.\benchmark-aria.cmd                                           # Gemma 3 4-mode benchmark
```

### Building

Requires **[Duna](https://github.com/MonolithGG/duna)** (`include/` and `out/duna.lib` alongside this repo), Visual Studio 2022 C++ x64 build tools, and `glslangValidator.exe`:

```powershell
.\build.cmd
```

Compiles all `243` SPIR-V pipelines (`120` gemma3 + `123` qwen3_5) via [`tools/shaders.py`](tools/shaders.py), links `bin/aria.exe` against `duna.lib`, and runs a quick smoke benchmark.
