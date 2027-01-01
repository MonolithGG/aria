# Aria · Family validation

AMD Radeon RX 580 2048SP, 8 GiB, wave64, Vulkan 26.12.1. All 243 original SPIR-V files retained their previous SHA-256 values. The two original checkpoints still select their dedicated engines.

| Local weights | Mode | Prompt tokens | Runs | Before, tok/s | After, tok/s | First token after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 270M | mixed | 7 | 7 | 417.36 | 440.91 | 11.35 ms |
| Gemma 3 270M | Q4 | 7 | 7 | 450.49 | 476.95 | 10.90 ms |
| Qwen3.5-2B | Q4 | 5 | 5 | 99.33 | 107.12 | 37.49 ms |

Warmup used 17 tokens. Each repetition generated 129 greedy tokens with EOS stopping disabled. Gemma used “A cidade de São Paulo é” and Qwen used “The capital of France is”. Median throughput counts the last 128 tokens including GPU readback and C++ IPC. It excludes model load, input tokenization and first-token latency. All repetitions in each group emitted identical IDs.

See [before](family-before.txt) and [after](family-after.txt). A [separate sweep](aria-performance.csv) measured 446.22 tok/s mixed and 450.61 tok/s Q4 on the same Gemma prompt. Variation between rounds precludes attributing a speedup to the reorganization.

The [Gemma tests](aria-correctness.csv) matched 51/51 BF16 reference IDs across five prompts including 552 input tokens. The largest absolute error against CPU FP32 was below 0.000045. The [Qwen test](families-qwen.log) matched the CPU top token with maximum absolute error 0.000009. Q4 can still diverge considerably from BF16.

## Banked executor

With 1,024 context positions and “The capital of France is”, the [v2 comparison](../../tests/families.py) matched all 17 greedy BF16 IDs from the optimized paths. The maximum absolute differences in first-token logits were 0.00000954 for Gemma and 0.00000573 for Qwen. Qwen Q4 had cosine similarity 0.98017 against the dedicated Q4 engine. Quantization and candidate selection differ.

In a diagnostic with 65 tokens and three repetitions, v2 measured 192.5 tok/s for Gemma BF16, 39.9 tok/s for Qwen BF16 and 81.3 tok/s for Qwen Q4. Those numbers describe the small checkpoints only.

- [Layout checks](../../tests/layouts.py) construct 13 dispatch layouts at 4,096 positions in all four modes. They check bank sizes, dispatch limits and attention and routing schedules.
- [Operator checks](../../tests/operators.py) compare GPU results with independent NumPy calculations. GQA with 128 and 256 dimensions, a wrapping sliding ring, DeltaNet with 32, 48 and 64 value heads and top-8 routing over 256 synthetic experts had maximum absolute error below 0.0000017.
- [Sharded fixtures](../../tests/shards.py) exercise conversion, tokenizer packaging, loading and a known output token using two synthetic shards at Gemma 1B and Qwen 0.8B sizes.
- [Large synthetic graphs](../../tests/large_smoke.py) exercise both 4B memory layouts with a controlled output token. These fixtures have no linguistic content.

Only Gemma 3 270M and Qwen3.5-2B had trained weights available. The other profiles have no measured language quality or throughput. All weight banks must fit on one GPU.

### Reproduction

Run from the Aria repository after preparing the test environment. The weight comparisons require the original local folders and their corresponding optimized packs. The synthetic shard and large-layout tests create temporary multi-GiB files.

~~~powershell
.\build.cmd
.\.venv\Scripts\python.exe tests\layouts.py
.\.venv\Scripts\python.exe tests\operators.py
.\.venv\Scripts\python.exe tests\shards.py
.\.venv\Scripts\python.exe tests\large_smoke.py
.\.venv\Scripts\python.exe tests\families.py gemma3 bf16
.\.venv\Scripts\python.exe tests\families.py qwen3_5 bf16
.\.venv\Scripts\python.exe tests\families.py qwen3_5 q4
.\.venv\Scripts\python.exe tests\reference.py
.\.venv\Scripts\python.exe tests\evaluate.py --check-only
.\.venv\Scripts\python.exe tests\qwen3_5_validate.py
.\benchmark-aria.cmd
~~~

## Machine interruption

The [4B synthetic runs](large-smoke.txt) passed on both architectures, and the [two-shard tests](shards.txt) passed on the smaller synthetic fixtures. No synthetic runs are included in the performance table.

Duna's quick suite passed 181 Vulkan and 76 GCN kernel/shape cases. A separate full Duna run was interrupted by a Windows reboot after 144 of 151 benchmark records. Its last logged stage was GCN SGEMM 2048. The cause was not established. The previous complete profile was restored, and the partial run was excluded from the results above.
