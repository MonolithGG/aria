# Aria · Family validation (banked v2)

AMD Radeon RX 580 2048SP, 8 GiB, wave64, Vulkan 26.12.1. Aria runs **only the banked v2 executor**: dedicated v1 engines, packers and shaders were removed, and legacy v1 packs are rejected with a repack message.

## Measured results

Gemma 3 270M, 129 greedy tokens, prompts of 6 / 7 / 122 tokens, medians including batch readback and C++ IPC ([`aria-performance.csv`](aria-performance.csv)):

| Mode | Decode tok/s (6 / 7 / 122) | Exact prefixes (5 prompts, up to 552 tokens) | Min cosine vs FP32 CPU |
| --- | ---: | ---: | ---: |
| BF16 | 259.4 / 260.4 / 246.1 | 51 / 51 (max abs error `4.2e-5`) | 1.000000 |
| Q8 | 368.6 / 367.1 / 341.3 | 46 / 51 | 0.9994 |
| Mixed (default) | 439.9 / 436.9 / 395.1 | 31 / 51 | 0.9870 |
| Q4 | 457.9 / 458.3 / 426.5 | 13 / 51 | 0.9428 |

Qwen3.5-2B, 129 tokens, ctx 1024, 5-run medians: **Q4 97.5 tok/s**, **BF16 43.6 tok/s** (65-token runs: Q4 97-101, BF16 ~44). BF16 matches the CPU FP32 reference (top-1 `11751`, max abs error `~9e-6`, cosine `1.00000000`).

Pascal Mini Base (`aspas_rlm_v11`), 129 greedy tokens, ctx 8192, 16-token decode batch; short prompt 5 tokens, long prompt 121 tokens; medians including readback + C++ IPC. The long prompt uses 8-token batched prefill:

| Mode | Decode tok/s (short / long) | TTFT short / long | Numerical check |
| --- | ---: | ---: | --- |
| Q4 | **393.9 / 371.2** | 12.46 / 184.90 ms | deterministic, same first tokens as BF16 |
| Mixed (default) | **345.5 / 335.0** | 14.31 / 207.01 ms | deterministic, same first tokens as BF16 |
| Q8 | **329.2 / 318.8** | 14.46 / 206.66 ms | deterministic, same first tokens as BF16 |
| BF16 | **209.4 / 202.2** | 21.14 / 283.38 ms | CPU FP32 ref: top-1 338, max abs 0.089, cos 0.9999969; BF16-truncated ref: max abs 0.0566, cos 0.9999980 |

All four Pascal packs give first tokens `[449, 378, 8878, 373, 676]` for `"A diversidade linguística do Brasil"` and decode deterministically. Pascal Mini uses shared core attention/norm/expert weights across two passes, pass-specific routers, 34 routed experts top-2 + 1 shared expert, fused `moeup`/`moedown`/`reinject` kernels, multi-row head caching and batched prefill for attention, MoE, router and reinjection.

Per-op profile on the same card (sum of GPU dispatch medians): Gemma mixed 2112 µs vs 2091 µs for the removed v1 engine (~1% gap); Qwen Q4 9057 µs vs 8642 µs (~5%). End-to-end decode gaps in the same protocol are ~2-6% (Gemma) and ~4-7% (Qwen), within the card P10-P90 run-to-run spread.

## Validation scope

- [`tests/operators.py`](../../tests/operators.py): GPU operators against independent NumPy math - GQA with 128/256 head dims, wrapping sliding ring, DeltaNet with 16/32/48/64 value heads and top-8 routing over 256 synthetic experts; max abs error `< 1.7e-6`.
- [`tests/layouts.py`](../../tests/layouts.py): 14 profiles x 4 precisions, bank limits and dispatch bounds.
- [`tests/shards.py`](../../tests/shards.py): two-shard synthetic checkpoints at Gemma 1B and Qwen 0.8B sizes.
- [`tests/large_smoke.py`](../../tests/large_smoke.py): 4B Q4 synthetic graphs (Gemma and Qwen) at 4096 context.
- [`tests/families.py`](../../tests/families.py): pack + generate + deterministic greedy decode for local weights.
- [`tests/evaluate.py`](../../tests/evaluate.py), [`tests/qwen3_5_validate.py`](../../tests/qwen3_5_validate.py) and [`tests/pascal_validate.py`](../../tests/pascal_validate.py): numerical validation against independent FP32 CPU references.

Gemma 3 270M, Qwen3.5-2B and Pascal Mini Base have trained local weights. Pascal Mini Base FP32 weights are not kept in `models/` after packing; the four standalone packs include the tokenizer and weights. Other banked profiles (Gemma 1B/4B/12B/27B, Qwen 0.8B/4B/9B/27B and MoE) have layout/operator/synthetic coverage but no measured language quality or throughput. All weight banks must fit in one GPU (no CPU offload).

## Reproduction

Run from the Aria repository after `python prepare.py --tests` and activating `.venv`:

~~~powershell
python build.py
python tests/layouts.py
python tests/operators.py
python tests/shards.py
python tests/large_smoke.py
python tests/families.py gemma3 bf16
python tests/families.py qwen3_5 q4
python tests/families.py pascal q4
python tests/reference.py
python tests/evaluate.py --check-only
python tests/qwen3_5_validate.py
python tests/pascal_validate.py
python benchmark.py
~~~

Historical v0.1/v1 reports are preserved under [`../v01/`](../v01/). Duna quick suite passes 181 Vulkan and 76 GCN kernel/shape cases with transfer, sequence, API and PyTorch tests.
