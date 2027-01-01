# Aria · Family validation (banked v2)

AMD Radeon RX 580 2048SP, 8 GiB, wave64, Vulkan 26.12.1. Aria now runs **only the banked v2 executor**: dedicated v1 engines, packers and shaders were removed, and legacy v1 packs are rejected with a repack message.

## Measured results

Gemma 3 270M, 129 greedy tokens, prompts of 6 / 7 / 122 tokens, medians including batch readback and C++ IPC ([`aria-performance.csv`](aria-performance.csv)):

| Mode | Decode tok/s (6 / 7 / 122) | Exact prefixes (5 prompts, up to 552 tokens) | Min cosine vs FP32 CPU |
| --- | --- | ---: | ---: |
| BF16 | 261.0 / 260.1 / 247.7 | 51 / 51 (max abs error `4.2e-5`) | 1.000000 |
| Q8 | 371.5 / 369.9 / 333.5 | 46 / 51 | 0.9994 |
| Mixed (default) | 436.9 / 435.7 / 400.3 | 31 / 51 | 0.9870 |
| Q4 | 463.7 / 464.2 / 423.6 | 13 / 51 | 0.9428 |

Qwen3.5-2B, 129 tokens, ctx 1024, 5-run medians: **Q4 96.2 tok/s**, **BF16 43.6 tok/s** (65-token runs: Q4 97-101, BF16 ~44). BF16 matches the CPU FP32 reference (top-1 `11751`, max abs error `~9e-6`, cosine `1.00000000`).

Per-op profile on the same card (sum of GPU dispatch medians): Gemma mixed 2112 µs vs 2091 µs for the removed v1 engine (~1% gap); Qwen Q4 9057 µs vs 8642 µs (~5%). End-to-end decode gaps in the same protocol are ~2-6% (Gemma) and ~4-7% (Qwen), within the card's P10-P90 run-to-run spread.

## Validation scope

- [`tests/operators.py`](../../tests/operators.py): GPU operators against independent NumPy math - GQA with 128/256 head dims, wrapping sliding ring, DeltaNet with 16/32/48/64 value heads and top-8 routing over 256 synthetic experts; max abs error `< 1.7e-6`.
- [`tests/layouts.py`](../../tests/layouts.py): 13 profiles x 4 precisions, bank limits and dispatch bounds.
- [`tests/shards.py`](../../tests/shards.py): two-shard synthetic checkpoints at Gemma 1B and Qwen 0.8B sizes.
- [`tests/large_smoke.py`](../../tests/large_smoke.py): 4B Q4 synthetic graphs (Gemma and Qwen) at 4096 context.
- [`tests/families.py`](../../tests/families.py): pack + generate + deterministic greedy decode for local weights.
- [`tests/evaluate.py`](../../tests/evaluate.py) and [`tests/qwen3_5_validate.py`](../../tests/qwen3_5_validate.py): numerical validation against Transformers/PyTorch FP32 CPU references.

Only Gemma 3 270M and Qwen3.5-2B have trained local weights; other banked profiles (1B/4B/12B/27B, Qwen 0.8B/4B/9B/27B and MoE) have layout/operator/synthetic coverage but no measured language quality or throughput. All weight banks must fit in one GPU (no CPU offload).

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
python tests/reference.py
python tests/evaluate.py --check-only
python tests/qwen3_5_validate.py
python benchmark.py
~~~

Historical v0.1/v1 reports are preserved under [`../v01/`](../v01/). Duna's quick suite passes 181 Vulkan and 76 GCN kernel/shape cases with transfer, sequence, API and PyTorch tests.
