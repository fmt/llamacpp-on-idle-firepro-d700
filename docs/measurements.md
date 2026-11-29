# Measurements

All numbers come from one Mac Pro 6,1 (2 x FirePro D700, 6 GB each, 64 GB RAM, macOS 15.7.7 through OpenCore Legacy Patcher 2.5.1), llama.cpp build b12407 (commit `e574a17b0`), Qwen2.5-Coder-7B-Instruct. They were pasted back from runs by the author. Nothing here was re-run for this document.

## Device facts

From the Metal log and a small probe:

| Item | Value |
|---|---|
| `threadExecutionWidth` | 64 |
| `maxTotalThreadsPerThreadgroup` | 1024 |
| simdgroup reduction | false |
| simdgroup matrix mul. | false |
| has unified memory | false |
| `recommendedMaxWorkingSetSize` | 6442.45 MB |

## Standalone Metal microbenchmarks

The author's own code, not llama.cpp.

| Test | Result |
|---|---|
| Read from a private VRAM buffer | 214 GB/s |
| Read from host memory wrapped as a no-copy shared buffer | 3.6 GB/s |
| Per-dispatch overhead | about 4 microseconds |
| 600 dispatches reading 8 MiB each | about 25 ms, with or without barriers |

## ggml matvec kernel speed

ggml's own kernels at m=4096, k=14336, in weight bytes per second.

| Type | GB/s |
|---|---|
| F16 | 105 |
| F32 | 92 |
| Q4_0 | 36.7 |
| Q4_1 | 38.5 |
| Q5_0 | 37.0 |
| Q5_1 | 39.9 |
| Q8_0 | 31.6 |
| Q6_K | 29.1 |
| Q4_K | 22.5 |
| Q5_K | 19.1 |

Standalone Q4_0 matvec kernel at the same shape: native 18-byte blocks 36.4 GB/s, repacked layout 109.0 GB/s (120.6 GB/s at 18944 x 3584 against 37.2 native). Max abs error 0.0000 against a CPU reference on random data.

## MUL_MAT test results

`test-backend-ops test -o MUL_MAT`, counts of OK, FAIL and unsupported.

| Build | OK | FAIL | Unsupported |
|---|---|---|---|
| stock | 27 | 0 | 6393 |
| reduction forced, nothing else | 853 | 1528 | 4040 |
| plus N_SG=1 and the 32-thread cap | 1796 | 585 | 4040 |
| plus F32/F16 `nsg = 1` | 2137 | 244 | not recorded |

The 244 remaining failures are all IQ types (iq2_xxs, iq2_xs, iq3_xxs, iq3_s), which Q4_0 and Q4_K_M models do not use. With the final build, RMS_NORM, SOFT_MAX, ROPE, MUL, SCALE, UNARY, GLU, GET_ROWS, CPY, CONT and SET_ROWS had 0 failures. ADD had 6 failures, all iq3 types.

## Speed

Tokens per second. `-ub 32` for the patched GPU rows.

| Setup | Model | Prompt | Decode |
|---|---|---|---|
| CPU only, `-ngl 0 -t 6` | Q4_K_M | 16.0 (pp512) | 6.6 (tg128); 7.7 (tg32) in a later run |
| CPU only, `-t 12` | Q4_K_M | 13.5 | 3.0 |
| CPU only | Q4_0 | 7.0 (1685 token prompt) | 6.2 (tg32); 6.6 in the long prompt run |
| Stock build, `-ngl 99`, default mmap | Q4_K_M | 11.9 to 15.9 (pp512, ub 128 to 512) | 3.0 to 3.2 |
| Stock build with only reduction forced | Q4_K_M | 2.7 (pp32); GPU timeout at ub 512 | 2.2 (tg16) |
| Patched build (32-thread fixes), default mmap | Q4_0 | 1.25 (pp32) | 1.05 |
| Patched build, `-lm none`, repack off | Q4_0 | 9.8 | 7.9 |
| plus repack on | Q4_0 | 28.5 | 15.5 |
| plus output layer as Q4_0 | Q4_0-out4 | 28.8 | 19.1 |

Not measured: the stock build with `-lm none`. The 7.9 figure includes the 32-thread fixes, so `-lm none` alone is not credited with the jump from 1.05 to 7.9.

Long prompt (1685 tokens, `-c 4096`, Q4_0 file with the Q6_K output layer): GPU with repack 24.4 prompt and 12.3 decode; CPU 7.0 prompt and 6.6 decode. Both gave the same one-sentence answer. At short context the same build decodes at 15.5, so decode slows at longer context.

Time per token at 19.1 t/s is about 52 ms. Weight reads at the standalone kernel speed account for about 35 ms (estimate). The remaining roughly 17 ms is unmeasured: attention, norms, dispatch overhead.

An old llama.cpp build from January 2024 (commit 9b75cb2b3) produced garbage and 1.2 t/s with the simdgroup flag forced. After 32-thread fixes the output was correct but 1.0 t/s, because that code wraps the model in a no-copy host buffer.

## Correctness

Greedy decoding (`--temp 0 -s 1`), repack on against CPU: 3 of 4 short prompts (24 to 80 tokens) matched token for token, and the 1685 token prompt matched. The fourth (a Portuguese translation) differs by one word, and the same word flips with repack off, so the drift is not specific to the repack kernel. SUSPECTED reason: the CPU quantizes activations to Q8_0 for Q4_0 dot products and the GPU kernels use F32. Not verified. A 12 token check with repack off also matched.

Output layer change (Q6_K to Q4_0): file 134 MiB smaller, decode 15.5 to 19.1. Greedy output on 3 prompts: 2 matched the old file on the CPU and 1 differed from line 4 on (same opening, different later sentence, both sensible).

Perplexity on 6 chunks of 512 tokens of llama.cpp C++ source, GPU path: 2.2837 +/- 0.107 with the Q6_K output layer, 2.2822 +/- 0.107 with Q4_0. No difference outside the noise, on one text type and about 3k tokens.

## Tensor facts

For the Q4_0 file: 196 `blk.*` matrices in Q4_0, `output.weight` Q6_K (426 MiB), `token_embd.weight` Q4_0. The repack log showed #1 `blk.0.ffn_gate.weight`, #192 `blk.25.attn_v.weight`, and `output.weight [3584 x 152064]` with the requantized file. `scripts/tensors.py` prints this kind of listing.

## Commands

Throughput, with `B` pointing at the build's `bin` directory and `M` at the model:

```bash
GGML_METAL_GPU_INDEX=1 GGML_METAL_Q4REPACK=1 $B/llama-bench -m $M -ngl 99 -lm none -ub 32 -fa 0 -p 64 -n 64 -r 2
```

Operator correctness and speed:

```bash
$B/test-backend-ops test -o MUL_MAT
$B/test-backend-ops perf -o MUL_MAT
```

Perplexity:

```bash
GGML_METAL_GPU_INDEX=1 GGML_METAL_Q4REPACK=1 $B/llama-perplexity -m $M -f <text file> \
  --chunks 6 -c 512 -b 32 -ub 32 -ngl 99 -lm none -fa off
```

The text file was llama.cpp C++ source. The exact file is not recorded here. The exact flags of the CPU-only runs and of the stock-build runs are also not recorded here.
