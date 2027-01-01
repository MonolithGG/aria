<p align="center">
  <img src="docs/art/cover.svg" alt="Aria / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Aria v0.1.0">
  <img src="docs/art/model.svg" alt="Multi-Model">
  <img src="docs/art/api.svg" alt="Duna SPIR-V">
  <img src="docs/art/os.svg" alt="Windows and Linux x64">
</p>

<p align="center">
  <strong>Multi-model LLM inference engine on AMD Polaris built exclusively on <a href="https://github.com/MonolithGG/duna">Duna</a>'s public API.</strong><br>
  Text generation for <strong>Gemma 3</strong> and <strong>Qwen3.5</strong> (dense and MoE) with GPU-resident state/KV cache, BF16 &amp; quantized decoding, and GPU-native sampling — no PyTorch, llama.cpp, or ROCm at inference time.
</p>

---

## Overview

**Aria** is a standalone multi-model text-generation runtime built on top of the **[Duna](https://github.com/MonolithGG/duna)** compute library. A single C++20 banked v2 executor ([`engine/main.cpp`](engine/main.cpp), [`engine/banked.hpp`](engine/banked.hpp)) uses only Duna's public API to allocate VRAM buffers, load shared SPIR-V compute shaders ([`models_spec/shared/shaders`](models_spec/shared/shaders)), and chain the full forward pass + sampling on Vulkan. The Python driver ([`aria.py`](aria.py)) reads the architecture, precision, context limit and tokenizer from a local .aria file. The standalone packer handles conversion.

### Family support

| Family | Tested with local weights | Experimental banked profiles |
| --- | --- | --- |
| [Gemma 3](models_spec/gemma3/) | 270M | 1B, 4B, 12B, 27B |
| [Qwen3.5](models_spec/qwen3_5/) | 2B | 0.8B, 4B, 9B, 27B |
| [Qwen3.5 MoE](models_spec/qwen3_5/family.py) | — | 35B-A3B, 122B-A10B, 397B-A17B |

Aria processes **text only**. The packer reads local BF16 checkpoints, including sharded safetensors. Vision, audio, MTP heads, FP8 checkpoints, GGUF, GPTQ, AWQ, Gemma 3n and hosted-only models are outside the supported format. Use a compatible tokenizer and chat template. Support for a shape does not guarantee identical generation across quantizations.

~~~powershell
python aria.py profiles -q q4 -c 4096
python aria.py pack models/Qwen3.5-4B -q q4 -c 4096 -o qwen4.aria
python aria.py info qwen4.aria
python aria.py run qwen4.aria "The capital of France is" --greedy
~~~

**Memory planning.** The profiles command builds the same dispatch layout using shape-only views. Its VRAM estimates cover the v2 weight banks, scratch buffers and cache. Leave room for driver allocations and other processes. At 4,096 positions Q4, the 4B estimates are 3.67 GiB for Gemma and 3.69 GiB for Qwen. Qwen 9B needs at least 8.25 GiB. All experts must fit in VRAM even though each token activates only a subset. There is no CPU offload. The loader checks physical GPU capacity before uploading the banks.

**Execution.** The [v2 packer](models_spec/shared/graph.py) resolves tensor shapes and encodes a reusable sequence of Duna dispatches. It splits large projections across 512 MiB banks and fuses QKV, gate+up+activation, in_proj, conv+DeltaNet, embedding+RMSNorm and residual+norm chains. The [C++ executor](engine/banked.hpp) keeps the weights and state on one wave64 Vulkan device. Prefill chains groups of eight sequential positions. Decoding batches control readback. The quantized head rechecks one winner per 64 rows with BF16 weights by default. Q4 uses 64-column scales in the body and per-row scales (with channel scaling) in the output head; Q8 uses per-row scales; mixed combines a Q8 body with a Q4 output head. Legacy v1 packs and dedicated engines were removed; repack from local weights with `python aria.py pack`.

**Context.** Pack with -c to size the resident cache. Defaults are 8,192 tokens or 4,096 for 27B. The runtime can impose a smaller input limit on an existing pack, but only repacking changes the reserved storage. The current state buffer must fit in 2 GiB and within the driver storage-buffer limit. The CLI limits Gemma to 32,768 positions and Qwen to 16,384. The banked executor keeps a prefix KV/recurrent-state checkpoint for multi-turn prompt extension.

[Validation scope and measured results](reports/families/README.md)

---

## Reference measurements on RX 580 2048SP (historical v1 runs)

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

### Run a single file

On Windows or Linux x86-64, install Python 3.12 or Python 3.10+ with uv. Use python3 instead of python on systems without a python alias. Clone Duna alongside Aria and install the [build prerequisites](#building). The launcher automatically uses the local virtual environment. Model files are always local.

~~~powershell
python prepare.py
python build.py
python aria.py run "models/my-model.aria" "The capital of France is" --greedy
python aria.py serve "models/my-model.aria" --port 8000
python aria.py bench "models/my-model.aria" --tokens 129 --bench 7
~~~

Run **python aria.py FILE.aria** to start interactive mode. Open the launcher without arguments to pick a file from models/ or cache/. Use **list** to print the catalog and **info FILE.aria** to inspect one pack without starting the GPU. A direct path works from any directory.

### Convert local weights

Use a local folder with config.json, tokenizer.json and BF16 safetensors. Keep all shards next to model.safetensors.index.json. The packer selects the profile by dimensions and layer schedule.

~~~powershell
python aria.py pack models/gemma-3-270m -q mixed -o gemma.aria
python aria.py pack models/qwen3.5-2b -q q4 -c 4096 -o qwen.aria
python aria.py qwen.aria "Write a haiku" --tokens 64
~~~

The packer also runs as **python pack.py**. Choose bf16, q8, mixed (default), or q4. Omitting -o writes to models/. Existing outputs require --force. Each portable file includes the tokenizer, so the original folder can stay on the conversion machine. The runtime never downloads weights or creates packs.

### Pack format

Aria uses only the portable banked v2 format. The first 512 little-endian uint32 words describe the pack; words 12-14 store format version (`2`), maximum context and tokenizer byte count. Then come the weight banks, a directory of dispatch records and the trailing tokenizer.json. Only the weight banks are uploaded to VRAM. Legacy v1 files are rejected with an explicit error; repack them from their original local weights folder. Use trusted packs from the same model family and tokenizer revision.

### Sampling & decoding flags

Aria runs **O(1) GPU-resident repetition penalty** and **min-p Gumbel-Max sampling** inside `final.spv` with zero CPU roundtrips between tokens:

- `--temp <float>` — sampling temperature (default `0.7`; `0` = greedy)
- `--rep-penalty <float>` — repetition penalty over the recent window (default `1.15`; `1.0` = off)
- `--rep-window <int>` — recent token window up to `64` (default `64`)
- `--min-p <float>` — min-p logit cutoff (default `0.05`)
- `--seed <int>` — deterministic GPU RNG seed
- `--greedy` — force exact `argmax` decoding (also default for `--bench`)
- `--no-rerank` — disable BF16 rerank (default: on for `q8`/`mixed`/`q4`; `bf16` is unaffected)
- `--context <int>` — context length in tokens (up to the packed maximum, smaller values reduce KV allocation)
- `--max-output-tokens <int>` — default generation length (overrides `--tokens` for CLI/`--bench`; for `--serve` it is the default when a request omits `max_tokens`/`max_completion_tokens`/`max_output_tokens`)
- `--pack-file <path.aria>` — alias for -m FILE.aria. Precision and context are inferred. Mismatched precision is rejected.

---

## OpenAI-compatible API server (`--serve`)

Start a local OpenAI-compatible HTTP server (zero extra dependencies) with `--serve`:

```powershell
python aria.py serve qwen.aria
python aria.py serve qwen.aria --port 8080 --no-think
python aria.py serve gemma.aria --port 8000 --api-key my-secret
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

## Banked v2 kernel optimizations

- **Fused projections**: Q/K/V and Qwen in_proj in one multi-destination `split`; interleaved gate+up with SiLU/GELU epilogue in `up`; BF16 embedding + first RMSNorm in `embednorm`; residual add + RMSNorm in `norm`/`norm_chain`.
- **Fused Gated DeltaNet (`delta.glsl`)**: causal depthwise conv1d + SiLU + L2Norm + 4x-unrolled Gated Delta recurrence + gated RMSNorm in one dispatch, keeping q/k/v in registers and reading the contiguous `[qkv,z,b,a]` in_proj layout.
- **Wave64 matrix-vector kernels**: compile-time WIDTH/LANES/ELEMS variants (8 elements/lane for 1024/2048, 4 for 640, partial-unroll for 6144), FP32 scales, Q4 per-row head scales, full unroll for small widths.
- **Precomputed RoPE tables** shared per weight bank; specialized attention/merge kernels by head dimension and architecture.
- **8-token batched prefill and batched decode** chained on one Vulkan queue with a ring-safe KV layout (`win+8`).
- **GPU-resident sampling and BF16 rerank**: O(1) repetition penalty and min-p Gumbel-Max in `final.spv`; one candidate per 64 rows re-scored with BF16 embeddings and inverse channel scales before sampling.
- **Multi-turn prefix cache**: recurrent/conv state checkpoints copied between requests when the new prompt extends the previous tokens.

## Repository layout

```text
├── aria.py                  # Unified CLI, interactive session, and Python API
├── server.py                # OpenAI-compatible HTTP API server (/v1/chat/completions)
├── pack.py                  # Offline packer for local weights
├── models_spec/
│   ├── gemma3/              # Gemma metadata and graph layer definition
│   ├── qwen3_5/             # Dense and MoE metadata and graph layer definitions
│   ├── shared/              # Bank layout, common shaders and dispatch compiler
│   └── profiles.py          # Family selection and memory estimates
├── engine/                  # Protocol and banked v2 executor
├── tools/                   # Shader compiler (shaders.py) and benchmark/tuning utilities
├── tests/                   # CPU FP32 reference validators (reference.py, evaluate.py, qwen3_5_validate.py)
├── reports/                 # Benchmark and validation logs
└── docs/art/                # Monolith SVG artwork and badges
```

---

## Testing & building from source

### Validation & benchmarks

Prepare all four local Gemma packs before the full benchmark. CPU validation additionally needs original weights. Generate the Gemma reference first with tests/reference.py.

```powershell
python prepare.py --tests
# Activate .venv with .venv/Scripts/Activate.ps1 or source .venv/bin/activate
python tests/reference.py
python tests/evaluate.py --check-only      # Gemma 3 270M validation
python tests/qwen3_5_validate.py           # Qwen3.5-2B BF16 validation
python benchmark.py                                           # Gemma 3 4-mode benchmark
```

### Building

Clone **[Duna](https://github.com/MonolithGG/duna)** as a sibling directory named duna or set DUNA_ROOT to its absolute path. Aria builds the library if missing. Rebuild Duna after changing its sources.

- Both systems need glslangValidator and a wave64 Vulkan driver for inference.
- Windows x64 uses Visual Studio C++ x64 build tools.
- Linux x86-64 uses a C++20 compiler, ar, Vulkan development libraries and glslang-tools. Linux verification so far covers cross-compilation, with GPU measurements on Windows.

```powershell
python build.py
```

Compiles 261 SPIR-V pipelines (120 Gemma, 123 Qwen, 18 shared) via [`tools/shaders.py`](tools/shaders.py), links the native runtime against Duna, and runs a quick smoke benchmark when a pack is present.
