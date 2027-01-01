<p align="center">
  <img src="docs/art/cover.svg" alt="Aria / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Aria v0.1.0">
  <img src="docs/art/model.svg" alt="Gemma 3 270M">
  <img src="docs/art/api.svg" alt="Duna SPIR-V">
  <img src="docs/art/os.svg" alt="Windows x64">
</p>

<p align="center">
  <strong>Gemma 3 270M inference engine on AMD Polaris built on <a href="https://github.com/MonolithGG/duna">Duna</a>'s public API.</strong><br>
  GPU-resident KV cache, BF16 and quantized decoding (Q8 / Mixed / Q4) via custom SPIR-V shaders — no PyTorch, llama.cpp, or ROCm at inference time.
</p>

---

## Overview

**Aria** is a standalone text-generation engine built on top of the **[Duna](https://github.com/MonolithGG/duna)** compute library. The C++ runtime ([`engine.cpp`](engine.cpp)) uses exclusively Duna's public API to allocate VRAM buffers, load 11 custom SPIR-V compute shaders ([`shaders/`](shaders/)), and chain the full forward pass on Vulkan. The Python driver ([`aria.py`](aria.py)) handles weight packing, tokenization, and terminal output.

On the reference GPU (**AMD Radeon RX 580 2048SP 8 GiB**, Vulkan driver `26.12.1`), the default `mixed` mode reaches **399.4 tok/s** during decoding with **46/51** exact prefix matches against a CPU FP32 Transformers reference; `bf16` achieves **51/51** with a max absolute logit error of **`4.4 × 10⁻⁵`**.

---

## Performance & fidelity on RX 580 2048SP (v0.1)

Greedy decoding of 129 tokens in a single sequence (median decode speed across the 128 tokens following the first, including batch readback and C++ IPC). Full logs in [`reports/v01/aria-performance.csv`](reports/v01/aria-performance.csv), [`aria-correctness.csv`](reports/v01/aria-correctness.csv), and [`aria-validation.txt`](reports/v01/aria-validation.txt).

| Mode | Body / Vocab | Decode (PT-BR) | Time to first token | Decode (122-tok prompt) | End-to-end | Exact prefixes* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`mixed`** *(default)* | Q8 / Q4 + BF16 rerank | **399.4 tok/s** | `12.72 ms` | 371.5 tok/s | 384.7 tok/s | **46 / 51** |
| **`bf16`** | BF16 / BF16 | 252.8 tok/s | `16.58 ms` | 241.3 tok/s | 246.3 tok/s | **51 / 51** |
| **`q8`** | Q8 / Q8 | 379.8 tok/s | `12.43 ms` | 340.3 tok/s | 368.5 tok/s | 29 / 51 |
| **`fast`** | Q8 / Q4 direct | 421.9 tok/s | `12.52 ms` | 389.0 tok/s | 407.7 tok/s | 3 / 51 |
| **`q4`** *(experimental)* | Q4 / Q4 | **464.7 tok/s** | `11.46 ms` | 431.9 tok/s | 448.7 tok/s | 5 / 51 |

<sub>* Sum of matching tokens before the first divergence against Transformers 4.55.4 (FP32 CPU) across 5 validation prompts, including a 552-token prompt (`1,310,720` logits compared in BF16; max absolute error `0.000044`, cosine similarity `1.000000`). Cold engine load with cached weights takes ~2 s.</sub>

---

## Quick start

### 1. Set up environment and weights

On Windows x64 with `uv` or Python 3.12 installed, run:

```powershell
.\preparar.cmd
```

This creates `.venv/`, installs `numpy` and `tokenizers`, downloads the public Gemma 3 270M weights (if not present), and packs the `mixed` weight cache. The first run in any other precision creates its corresponding cache; subsequent runs work fully offline.

### 2. Generate text

Launch `.\Aria.cmd` for interactive mode (keeps the model resident on the GPU, starts each continuation with a fresh context, and exits on an empty line) or pass a prompt on the command line:

```powershell
.\Aria.cmd "The capital of France is" --tokens 64
.\Aria.cmd "The capital of France is" --mode bf16 --tokens 32
.\Aria.cmd --mode mixed --bench 7 --tokens 129
.\Aria.cmd --mode q4 --bench 7 --tokens 129
```

> **Note:** Gemma 3 270M here is the **base model** (pretrained for text continuation, not instruction-tuned for chat).

---

## Inference modes

| Mode | Weight precision | Selection strategy | Best for |
| --- | --- | --- | --- |
| `mixed` | Q8 body · Q4 + BF16 vocab | Selects 4,096 interleaved candidates and reranks them with BF16 weights | **Default** — best balance of speed and fidelity |
| `bf16` | BF16 body · BF16 vocab | Original weights accumulated in FP32 | Maximum numerical fidelity (51/51 exact match) |
| `q8` | Q8 body · Q8 vocab | Per-row symmetric quantization | High throughput without two-stage reranking |
| `fast` | Q8 body · Q4 vocab | Direct argmax over approximate logits | Lowest latency when strict BF16 parity isn't needed |
| `q4` | Q4 body (64-weight blocks) · Q4 vocab | Experimental; highest throughput on short runs | Bandwidth exploration (higher text divergence) |

Across all modes, the input embedding table remains in BF16 and the engine compensates for per-column scale differences in the output projection.

---

## Engine architecture

- **Pure Duna / Vulkan execution**: targets Vulkan device index `0`, requiring `wave64` with arithmetic and shuffle subgroup operations.
- **Chunked causal prefill**: processes prompts in parallel 8-token causal blocks (cutting BF16 TTFT from `259.8 ms` to `66.4 ms` on the 122-token prompt) and handles tail tokens individually.
- **Batched autoregressive decode**: greedy single-sequence decoding with batched token ID readback to CPU, stopping at the first `EOS` token.
- **VRAM-resident KV cache (32,768-token context)**:
  - **15 local sliding-window layers**: stored in 520-entry ring buffers to preserve the 512-token window during parallel reads.
  - **3 global layers**: retain the full context window.
- **FP32 activations**: attention, RMSNorm, and RoPE run in FP32 for numerical stability.

---

## Model weights

The target model is [`google/gemma-3-270m`](https://huggingface.co/google/gemma-3-270m). Because direct download requires authentication, the default setup fetches the public mirror [`unsloth/gemma-3-270m`](https://huggingface.co/unsloth/gemma-3-270m/tree/edcf1fe394ee1168e7c5538afd104cfb1f7947e6) (`268,098,176` BF16 parameters; tested SHA-256: `abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5`).

To use an authorized local Hugging Face copy (`model.safetensors`, `tokenizer.json`, `config.json`), pass `--model`:

```powershell
.\Aria.cmd "The capital of France is" --model "C:\path\to\gemma-3-270m"
```

Model usage is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

---

## Repository layout

```text
├── engine.cpp            # C++20 inference runtime built on Duna's public API
├── aria.py               # CLI, interactive session, and C++ process bridge
├── pack.py               # Weight downloader and packer (BF16, Q8, Q4, mixed)
├── shaders/              # 11 GLSL -> SPIR-V compute shaders (prefill, attention, mv, rope, norm, rerank...)
├── tools/                # Shader compiler and benchmark/tuning utilities (bench, sweep, tune)
├── tests/                # Independent validation against CPU Transformers (reference.py, evaluate.py)
├── reports/              # v0.1 measurements and optimization history
└── docs/art/             # Monolith SVG artwork and badges
```

---

## Testing, benchmarks & building

### Validation & benchmarks

Install optional test dependencies (PyTorch and Transformers, used solely for reference verification) and run the suite:

```powershell
.\preparar.cmd --tests
.\.venv\Scripts\python.exe tests\reference.py
.\.venv\Scripts\python.exe tests\evaluate.py
```

To re-run only the 5-mode speed benchmark (129 forced tokens even past `EOS`, writing `reports/aria-performance.csv`):

```powershell
.\benchmark-aria.cmd
```

The reference suite compares `262,144` logits per prompt, generated token IDs, matching prefix length, max absolute error, and cosine similarity against Transformers `4.55.4` in FP32 on CPU. The `bf16` check fails if any token diverges or if the max absolute error reaches `0.005`.

### Building from source

Building requires the headers and static library `duna.lib` produced by **[Duna](https://github.com/MonolithGG/duna)** (placed alongside this repo with `include/` and `out/duna.lib` in the parent directory), Visual Studio 2022 C++ x64 build tools, and `glslangValidator.exe`:

```powershell
.\build.cmd
```

The script compiles the shaders in [`shaders/`](shaders/) via [`tools/shaders.py`](tools/shaders.py), links `bin/aria.exe` against `duna.lib`, and runs a quick smoke benchmark if the Python environment and model weights are present.
