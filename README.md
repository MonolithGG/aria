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
  Text generation for <strong>Gemma 3</strong>, <strong>Qwen3.5</strong> (dense and MoE) and <strong>Pascal Mini</strong> (recurrent MoE) with GPU-resident state/KV cache, BF16 &amp; quantized decoding, and GPU-native sampling — no PyTorch, llama.cpp, or ROCm at inference time.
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
| [Pascal Mini](models_spec/pascal/) | mini-base (1.1B stored, 2 recurrent passes) | — |

Aria processes **text only**. The packer reads local BF16 checkpoints, including sharded safetensors. Vision, audio, MTP heads, FP8 checkpoints, GGUF, GPTQ, AWQ, Gemma 3n and hosted-only models are outside the supported format. Use a compatible tokenizer and chat template. Support for a shape does not guarantee identical generation across quantizations.

~~~powershell
python aria.py profiles -q q4 -c 4096
python aria.py pack models/Qwen3.5-4B -q q4 -c 4096 -o qwen4.aria
python aria.py pack models/pascal-mini-base -q q4 -c 8192 -o pascal4.aria
python aria.py info qwen4.aria
python aria.py run qwen4.aria "The capital of France is" --greedy
~~~

**Memory planning.** The profiles command builds the same dispatch layout using shape-only views. Its VRAM estimates cover the v2 weight banks, scratch buffers and cache. Leave room for driver allocations and other processes. At 4,096 positions Q4, the 4B estimates are 3.66 GiB for Gemma and 3.66 GiB for Qwen; Pascal Mini needs 0.84 GiB. Qwen 9B needs at least 8.20 GiB. All experts must fit in VRAM even though each token activates only a subset. There is no CPU offload. The loader checks physical GPU capacity before uploading the banks.

**Execution.** The [v2 packer](models_spec/shared/graph.py) resolves tensor shapes and encodes a reusable sequence of Duna dispatches. It splits large projections across 512 MiB banks and fuses QKV, gate+up+activation, in_proj, conv+DeltaNet, embedding+RMSNorm and residual+norm chains. Pascal Mini shares attention/norm/expert weights across its two recurrent passes, fuses routed-expert gate+up+SiLU and down+mix, fuses recurrence reinjection with RMSNorm, and runs 8-token batched prefill including batched routing and MoE. The [C++ executor](engine/banked.hpp) keeps the weights and state on one wave64 Vulkan device. Prefill chains groups of eight sequential positions. Decoding batches control readback. The quantized head rechecks one winner per 64 rows with BF16 weights by default. Q4 uses 64-column scales in the body and per-row scales (with channel scaling) in the output head; Q8 uses per-row scales; mixed combines a Q8 body with a Q4 output head. Legacy v1 packs and dedicated engines were removed; repack from local weights with `python aria.py pack`.

**Context.** Pack with -c to size the resident cache. Defaults are 8,192 tokens or 4,096 for 27B. The runtime can impose a smaller input limit on an existing pack, but only repacking changes the reserved storage. The current state buffer must fit in 2 GiB and within the driver storage-buffer limit. The CLI limits Gemma and Pascal to 32,768 positions and Qwen to 16,384. The banked executor keeps a prefix KV/recurrent-state checkpoint for multi-turn prompt extension.

[Validation scope and measured results](reports/families/README.md)

---

## Performance on RX 580 2048SP (banked v2)

Measured on **AMD Radeon RX 580 2048SP 8 GiB** (32 CUs, wave64, Vulkan driver `26.12.1 (AMD proprietary shader compiler)`). Greedy decoding; decode speed is the median tokens/s across the generated tokens after the first, including batch readback and C++ IPC (load and tokenization excluded). Reports: [`reports/aria-performance.csv`](reports/aria-performance.csv), [`reports/aria-correctness.csv`](reports/aria-correctness.csv); older v1 reports are kept in [`reports/v01/`](reports/v01/).

### Gemma 3 270M (`129` generated tokens, prompts of 6 / 7 / 122 tokens)

| Mode | Body / Vocab | Load | TTFT 6 / 7 / 122 tok | Decode tok/s (6 / 7 / 122) | Exact prefixes* |
| --- | --- | ---: | ---: | ---: | ---: |
| **`q4`** | Q4 / Q4 + BF16 rerank | `0.97 s` | `9.84 / 12.19 / 95.47 ms` | **`457.9 / 458.3 / 426.5`** | 13 / 51 |
| **`q8`** | Q8 / Q8 + BF16 rerank | `1.20 s` | `11.52 / 13.01 / 98.04 ms` | **`368.6 / 367.1 / 341.3`** | 46 / 51 |
| **`mixed`** *(default)* | Q8 / Q4 + BF16 rerank | `1.06 s` | `10.78 / 12.81 / 98.70 ms` | **`439.9 / 436.9 / 395.1`** | 31 / 51 |
| **`bf16`** | BF16 / BF16 | `1.10 s` | `14.92 / 16.56 / 106.66 ms` | **`259.4 / 260.4 / 246.1`** | **51 / 51** |

<sub>* Against the Transformers FP32 CPU reference across 5 prompts up to 552 tokens (`1,310,720` BF16 logits; BF16 max abs error `4.2e-5`, mean `1.3e-5`, cosine `1.000000`). Quantized modes keep the BF16 rerank on by default; q8/mixed/q4 cosine against the reference stays at `>=0.9994 / >=0.9870 / >=0.9428` with exact top-1 on every case.</sub>

### Pascal Mini Base (`129` generated tokens, ctx 8192)

Short prompt = `"The capital of France is"` (5 tokens); long prompt = repeated sentence (121 tokens). Decode medians include batch readback + C++ IPC; TTFT uses the 8-token batched prefill for the long prompt.

| Mode | Body / Vocab | Decode tok/s (short / long) | TTFT (short / long) | Notes |
| --- | --- | ---: | ---: | --- |
| **`q4`** | Q4 / Q4 + BF16 rerank | **`393.9 / 371.2`** | `12.46 / 184.90 ms` | 16-token decode batch |
| **`mixed`** *(default)* | Q8 / Q4 + BF16 rerank | **`345.5 / 335.0`** | `14.31 / 207.01 ms` | 16-token decode batch |
| **`q8`** | Q8 / Q8 + BF16 rerank | **`329.2 / 318.8`** | `14.46 / 206.66 ms` | 16-token decode batch |
| **`bf16`** | BF16 / BF16 | **`209.4 / 202.2`** | `21.14 / 283.38 ms` | 16-token decode batch |

- **Numerical validation**: [`tests/pascal_validate.py`](tests/pascal_validate.py) compares the BF16 GPU pack against [`tests/pascal_reference.py`](tests/pascal_reference.py) on a 22-token prompt: FP32 reference top-1 `338` matches, max abs error `0.089`, cosine `0.9999969`; against the BF16-truncated reference max abs error `0.0566`, cosine `0.9999980`. All four packs load, decode deterministically and produce the same first tokens `[449, 378, 8878, 373, 676]` for `"A diversidade linguística do Brasil"`. The FP32 checkpoint is not kept in `models/` (the four packs are standalone); re-download it to repack or rerun the CPU validator.
- **Architecture**: 2 dense prelude layers, 4 sparse core layers executed twice with pass-specific routers and additive `alpha*h0 + e_r` reinjection, 34 routed experts top-2 plus 1 shared expert per layer, 2 dense coda layers, GQA 12/4 heads x 128, RoPE theta 500000, sliding window 2048 on logical layers 0/2/3/4/6/7/8/10 and global on 1/5/9/11.

### Qwen3.5-2B (`"The capital of France is"`, 129 tokens, ctx 1024)

| Mode | Body / Vocab | Decode tok/s | Notes |
| --- | --- | ---: | --- |
| **`q4`** | Q4 / Q4 + BF16 rerank (3,880 cand.) | **`97.5`** | 5-run median, incl. readback + IPC; 65-token runs: 97-101 tok/s |
| **`bf16`** | BF16 / BF16 | **`43.6`** | 5-run median; 65-token runs: ~44 tok/s |

- **Numerical validation**: BF16 v2 matches the CPU FP32 reference (exact top-1 `11751`, max abs error `~9e-6`, cosine `1.00000000`; [`tests/qwen3_5_validate.py`](tests/qwen3_5_validate.py)). Quantized v2 logits match the previous engine with cosine `1.000000` after channel scaling and BF16 rerank.
- **Prefix cache (ctx 512, single extension measurement)**: reusing the resident prefix cuts TTFT from `153.0 -> 20.3 ms` (Qwen q4), `30.2 -> 5.9 ms` (Gemma mixed) and `34.4 -> 7.8 ms` (Gemma bf16).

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

Aria uses only the portable banked v2 format. The first 512 little-endian uint32 words describe the pack; words 12-15 store format version (`2`), maximum context, tokenizer byte count and chat capability (`1` = completion-only base model, `2` = chat-capable; legacy `0` is inferred from the filename). The packer sets this automatically from `tokenizer_config.json` `chat_template`; `--chat`/`--no-chat` override it. Then come the weight banks, a directory of dispatch records and the trailing tokenizer.json. Only the weight banks are uploaded to VRAM. Legacy v1 files are rejected with an explicit error; repack them from their original local weights folder. Use trusted packs from the same model family and tokenizer revision.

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
python aria.py serve qwen.aria --port 8080 --thinking low
python aria.py serve qwen.aria --port 8080 --no-think
python aria.py serve models/pascal-mini-base-bf16-ctx8192.aria --port 8000
python aria.py serve gemma.aria --port 8000 --api-key my-secret
```

The server is **capability-aware**:

- **Completion-only / base models** (Pascal Mini Base, Gemma 3 base) expose only `POST /v1/completions`; `POST /v1/chat/completions` returns HTTP 400 explaining to use `/v1/completions`.
- **Chat-capable packs** (Qwen3.5 instruct, Gemma 3 IT) expose both `/v1/chat/completions` and `/v1/completions`.
- `GET /health` and `GET /v1/models` report `chat`, `model_kind` (`chat`/`completion`), `capabilities`, `endpoints` and `thinking`.
- Capability comes from the pack header (detected from the source tokenizer chat template at pack time); `--chat` / `--no-chat` override it at launch.

### Thinking / reasoning modes

Models advertise thinking controls through their chat template (`tokenizer_config.json` → `chat_template`, or a sibling `chat_template.jinja`):

- `enable_thinking` — boolean toggle; some templates reject `false` (e.g. Qwen3.8 MoE raises "Disabling thinking is not supported").
- `reasoning_effort` — native effort levels, e.g. Qwen3.8 supports `low`/`medium`/`xhigh` (default `xhigh`).
- `preserve_thinking` — whether historical assistant reasoning is kept in prompts; Qwen3.8 defaults to true, Qwen3.6 defaults to false.

At pack time Aria inspects the template statically and (when Jinja2 is installed) renders it with candidate settings to record the exact levels, default, off support, preserve default and reasoning instructions in the pack header (word 28 flags + word 29/offset 128 capability JSON). Legacy packs without metadata fall back to the family default: Qwen3.5 gets Aria's standard `off`/`low`/`medium`/`high` effort levels (toggle-only templates receive reasoning-effort instructions), while Gemma 3 and Pascal expose no thinking modes.

`GET /health`, `GET /v1/models` and the chat `/api/models` include a `thinking` object:

```json
{"supported": true, "modes": ["off", "low", "medium", "high"], "default": "off",
 "efforts": ["low", "medium", "high"], "preserve": false, "preserve_default": false}
```

`POST /v1/chat/completions` accepts `reasoning_effort` (`none`/`off`/`low`/`medium`/`high`/`xhigh`/`max`; unsupported levels are mapped to the nearest supported level or rejected), `enable_thinking` (boolean), `thinking`, `preserve_thinking`, or the same keys inside `chat_template_kwargs`. Requests for thinking on a model that does not support it return HTTP 400. Responses include `thinking` (`mode`, `enabled`, `effort`, `preserve`); streaming routes reasoning into `delta.reasoning_content` and the final answer into `delta.content`. CLI defaults: `--thinking MODE`, `--reasoning-effort LEVEL`, `--preserve-thinking` / `--no-preserve-thinking`, `--no-think`.

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | Chat-capable packs only. Multi-turn chat completions (`system`/`user`/`assistant`), SSE `stream: true`, `max_tokens`/`max_completion_tokens`/`max_output_tokens`, `stop`, `temperature`, `repetition_penalty`, `min_p`, `seed`, `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `chat_template_kwargs`, `usage`, `timings` and `thinking`. |
| `POST /v1/completions` | Text completions for every model (sync and SSE streaming). |
| `GET /v1/models` | Lists the loaded model, context length and capabilities. |
| `GET /health` | Health check with model, family, precision mode, context length, capabilities and GPU info. |

Example requests:

```powershell
# chat-capable model
curl http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen3.5-2b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":true}'

# completion-only base model
curl http://127.0.0.1:8000/v1/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"pascal-mini-base-bf16-ctx8192.aria","prompt":"A diversidade linguística do Brasil","max_tokens":64,"temperature":0}'
```

---

## Web chat UI (integrated)

The browser chat is part of Aria itself: the React/Vite frontend source lives in [`web/`](web/) and its built bundle in `web/dist/`. [`chat_server.py`](chat_server.py) serves that SPA, persists conversations and settings in a local **SQLite** database (`data/aria-chat.db`), lists and switches `.aria` packs by managing an Aria OpenAI API child process, and proxies streaming inference. No extra Python packages are required.

The chat server starts with the `--web` flag or the `ARIA_WEB=1` environment variable:

~~~powershell
# Standalone web chat server (all packs in models/ can be switched live)
python aria.py web --host 127.0.0.1 --port 8080 --aria-port 8010

# Or attach the web UI to a model loaded via serve
python aria.py serve qwen3.5-2b-q4-ctx8192.aria --web
$env:ARIA_WEB = "1"; python aria.py serve qwen3.5-2b-q4-ctx8192.aria
# open http://127.0.0.1:8080/
~~~

The prebuilt frontend is committed in `web/dist`; to rebuild after editing `web/src`, run `bun install && bun run build` inside `web/` (and `bun run dev` for a Vite dev server proxying `/api` and `/v1` to `127.0.0.1:8080`). `--model` chooses the initial pack; the model picker in the UI switches between every pack found in `models/` (chat-capable packs use `/v1/chat/completions`; base packs use `/v1/completions` continuation mode). `--web-dir` overrides the UI folder and `ARIA_WEB_DIR` does the same via environment. The same port also proxies the capability-aware OpenAI endpoints under `/v1/*`.

| Endpoint | Description |
| --- | --- |
| `GET /`, `GET /chat` | Built Aria chat SPA (`web/dist`) |
| `GET /api/status`, `GET /api/models`, `POST /api/models/select` | Aria state, available `.aria` packs with capabilities, and live model switching |
| `GET/POST/PATCH/DELETE /api/chats`, `.../messages` | SQLite chat history, rename, pin, delete, regenerate |
| `GET/PUT /api/settings` | UI and generation settings persisted in SQLite |
| `POST /api/infer/chat`, `POST /api/infer/completion` | Streaming proxy to the active Aria pack |
| `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` | Proxied OpenAI-compatible API for the active pack |

The chat UI includes persistent chats, context monitor, model selector, a capability-aware thinking selector (off/low/medium/high or the model's native effort levels such as low/medium/xhigh; hidden when the model has no thinking modes), settings (language PT-BR/EN, generation, thinking mode, preserve reasoning when supported, context warning, data export/clear), streaming with timings, reasoning blocks, Markdown/code blocks, rename/pin/delete/regenerate and completion-only base model mode.

---

## Banked v2 kernel optimizations

- **Fused projections**: Q/K/V and Qwen in_proj in one multi-destination `split`; interleaved gate+up with SiLU/GELU epilogue in `up`; BF16 embedding + first RMSNorm in `embednorm`; residual add + RMSNorm in `norm`/`norm_chain`. Pascal adds fused routed-expert gate+up+SiLU (`moeup`), fused routed down+mix (`moedown`), fused recurrence reinjection + RMSNorm (`reinject`) and batched variants.
- **Fused Gated DeltaNet (`delta.glsl`)**: causal depthwise conv1d + SiLU + L2Norm + 4x-unrolled Gated Delta recurrence + gated RMSNorm in one dispatch, keeping q/k/v in registers and reading the contiguous `[qkv,z,b,a]` in_proj layout.
- **Wave64 matrix-vector kernels**: compile-time WIDTH/LANES/ELEMS variants (8 elements/lane for 1024/2048/1536/4096/768/1408, 4 for 640, partial-unroll for 6144), FP32 scales, Q4 per-row head scales, multi-row head caching for Pascal, full unroll for small widths.
- **Precomputed RoPE tables** shared per weight bank; specialized attention/merge kernels by head dimension and architecture.
- **8-token batched prefill and batched decode** chained on one Vulkan queue with a ring-safe KV layout (`win+8`).
- **GPU-resident sampling and BF16 rerank**: O(1) repetition penalty and min-p Gumbel-Max in `final.spv`; one candidate per 64 rows re-scored with BF16 embeddings and inverse channel scales before sampling.
- **Multi-turn prefix cache**: recurrent/conv state checkpoints copied between requests when the new prompt extends the previous tokens.

## Repository layout

```text
├── aria.py                  # Unified CLI, interactive session, and Python API
├── server.py                # Capability-aware OpenAI-compatible API server (/v1/completions, chat only for chat packs)
├── chat_server.py           # Web chat backend: SPA serving, SQLite chats, model switching, inference proxy
├── pack.py                  # Offline packer for local weights
├── models_spec/
│   ├── gemma3/              # Gemma metadata and graph layer definition
│   ├── qwen3_5/             # Dense and MoE metadata and graph layer definitions
│   ├── pascal/              # Pascal Mini (recurrent MoE) metadata and graph layer
│   ├── shared/              # Bank layout, common shaders and dispatch compiler
│   └── profiles.py          # Family selection and memory estimates
├── engine/                  # Protocol and banked v2 executor
├── tools/                   # Shader compiler (shaders.py) and benchmark/tuning utilities
├── tests/                   # CPU FP32 reference validators (reference.py, evaluate.py, qwen3_5_validate.py, pascal_validate.py)
├── reports/                 # Benchmark and validation logs
└── docs/art/                # Monolith SVG artwork and badges
```

---

## Testing & building from source

### Validation & benchmarks

Packs for Gemma 3 270M, Qwen3.5-2B and Pascal Mini Base are generated into `models/` (`bf16`, `q8`, `mixed`, `q4`, ctx 8192). CPU validation additionally needs the original weights; generate the Gemma reference first with `tests/reference.py` and download Pascal Mini for `tests/pascal_validate.py`.

```powershell
python prepare.py --tests
# Activate .venv with .venv/Scripts/Activate.ps1 or source .venv/bin/activate
python tests/reference.py
python tests/evaluate.py --check-only      # Gemma 3 270M validation (4 modes)
python tests/qwen3_5_validate.py           # Qwen3.5-2B BF16 validation
python tests/pascal_validate.py            # Pascal Mini Base BF16 + pack validation
python tests/operators.py                  # v2 kernel operators (GQA/DeltaNet/MoE)
python tests/layouts.py                    # 14 profiles x 4 precisions
python tests/shards.py                     # sharded checkpoint conversion
python tests/large_smoke.py                # 4B synthetic Q4 graph smoke
python benchmark.py                        # Gemma 3 4-mode benchmark
```

### Building

Clone **[Duna](https://github.com/MonolithGG/duna)** as a sibling directory named duna or set DUNA_ROOT to its absolute path. Aria builds the library if missing. Rebuild Duna after changing its sources.

- Both systems need glslangValidator and a wave64 Vulkan driver for inference.
- Windows x64 uses Visual Studio C++ x64 build tools.
- Linux x86-64 uses a C++20 compiler, ar, Vulkan development libraries and glslang-tools. Linux verification so far covers cross-compilation, with GPU measurements on Windows.

```powershell
python build.py
```

Compiles 695 shared SPIR-V pipelines via [`tools/shaders.py`](tools/shaders.py), links the banked v2 runtime against Duna, and runs a quick smoke benchmark when a pack is present.
