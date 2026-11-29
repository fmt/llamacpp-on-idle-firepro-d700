# llama.cpp on one FirePro D700 of a Mac Pro 6,1

How to run a local LLM with [llama.cpp](https://github.com/ggml-org/llama.cpp) on a single AMD FirePro D700 of an Intel Mac Pro 6,1 (late 2013), keeping the other card free for the display. Includes two patches for the Metal backend (one selects the GPU by index, one fixes the slow path on this GPU), and, in a separate section at the end, a record of the Vulkan route (MoltenVK) that was tried first and did not work.

## Status

Updated 2026-11-29. This was tested on one machine, at one point in time. It may not apply or work later, because llama.cpp changes quickly and the patches edit specific parts of the Metal backend. No support is promised. Reports from other machines are welcome (see [Contributing](#contributing)).

**Patch 0002 is for GCN Intel Macs only. It is not gated: it changes behavior on every Metal device, Apple silicon included. Do not use it on Apple silicon.** Runtime gating was not added because it is untested work.

Only `llama-bench` and `llama-completion` were run during testing. The `chat` and `serve` modes of `scripts/launch.sh` use the same flags and were not run.

## Tested configuration

| | |
|---|---|
| Machine | Mac Pro 6,1 (late 2013), 64 GB RAM |
| GPUs | 2 x AMD FirePro D700, 6 GB VRAM each (one used) |
| macOS | 15.7.7 (build 24G720), installed with OpenCore Legacy Patcher 2.5.1 (the Mac Pro 6,1 is not officially supported on this version) |
| llama.cpp | build b12407, commit `e574a17b062be51b98e239ccd3d3743e3d902333` |
| Backend | Metal, with patches 0001 and 0002 from this repo |
| Model (original test) | Qwen2.5 7B Instruct, Q4_K_M (about 4.7 GB) |
| Model (fast path) | Qwen2.5-Coder-7B-Instruct, Q4_0 (official GGUF) |
| Model (fast path, optional) | Same file with the output layer requantized from Q6_K to Q4_0 (128 MiB smaller) |
| Patch 0002 | GCN SIMD64 workarounds and Q4_0 repack, enabled with `GGML_METAL_Q4REPACK=1` |
| Homebrew status | Intel Mac, unsupported (no bottles, formulas build from source) |

Full details are in [TESTED_ON.md](TESTED_ON.md) and [docs/measurements.md](docs/measurements.md).

## Summary

- The original setup (patch 0001 only) ran, but measured 1 to 3 tokens per second decode on Qwen2.5-Coder-7B Q4_K_M. That is slower than the CPU alone (6.6 to 7.7 tokens per second). Activity Monitor still showed the process on the idle card, which is why it looked like it was working.
- Three causes were found (see [Findings](#findings)): the model stays in host memory, the Metal kernels assume 32-lane SIMD groups while the D700 has 64, and ggml's Q4_0 block layout reads slowly on this GPU.
- With patch 0002, a Q4_0 model and `-lm none`, one D700 reached 19.1 tokens per second decode and 28.8 prompt, against 6.2 decode on the CPU for the same file.
- Upstream, the Metal backend always uses the macOS default GPU, which on this machine is the card that also runs WindowServer. Patch 0001 adds `GGML_METAL_GPU_INDEX` to select a GPU by index. With it, the model ran on the idle card (shown as "Slot 1" in Activity Monitor) while WindowServer stayed on the other.
- Vulkan (MoltenVK) was tried first and did not work. See [Tried Vulkan (MoltenVK), did not work](#tried-vulkan-moltenvk-did-not-work).

## Findings

Observed means seen in a run on the machine. Suspected means a reasoned explanation that was not verified.

### 1. The model stays in host memory

- **Observed:** a small standalone Metal test reads a private VRAM buffer at 214 GB/s and host memory wrapped as a no-copy shared buffer at 3.6 GB/s.
- **Observed:** on the patched build, Q4_0 decode was 1.05 t/s with the default mmap loading and 7.9 t/s with `-lm none`. The 7.9 figure includes the 32-thread changes from patch 0002 in both cases, so `-lm none` alone is not credited with the whole jump.
- **Suspected:** llama.cpp wraps the memory-mapped model file as a no-copy shared buffer, so every token reads the weights over PCIe. The exact code path was not traced.
- **Not measured:** `-lm none` on a stock build.

### 2. The Metal kernels assume 32-lane SIMD groups, the D700 has 64

- **Observed:** `threadExecutionWidth = 64`. The Metal log says `simdgroup reduction = false` and `simdgroup matrix mul. = false`.
- **Observed:** `test-backend-ops test -o MUL_MAT` on the stock build gave 27 OK, 0 FAIL and 6393 unsupported. Forcing the reduction flag alone gave 853 OK and 1528 FAIL. Adding `N_SG = 1` and the 32-thread cap gave 1796 OK and 585 FAIL. Adding `nsg = 1` for F32/F16 gave 2137 OK and 244 FAIL. The 244 remaining failures are all IQ types (iq2_xxs, iq2_xs, iq3_xxs, iq3_s), which Q4_0 and Q4_K_M models do not use.
- **Observed:** with only the reduction flag forced, a 512 token batch hit a GPU timeout. An old build from January 2024 (commit 9b75cb2b3) with the flag forced produced garbage text.
- **Suspected:** the 32-lane assumption explains all of this. It was not proven kernel by kernel.

### 3. ggml's Q4_0 block layout reads slowly on this GPU

- **Observed:** a standalone Q4_0 matvec kernel at 4096 x 14336 reads 36.4 GB/s on ggml's native 18-byte blocks and 109.0 GB/s on a repacked layout (120.6 GB/s at 18944 x 3584 against 37.2 native). Max abs error was 0.0000 against a CPU reference on random data.
- **Observed:** ggml's own Q4_0 matvec kernel reads 36.7 GB/s at the same shape. The K-quant kernels read 19.1 to 29.1 GB/s, so a Q4_K_M model cannot beat the CPU with the existing kernels.
- **Suspected:** the unaligned 18-byte blocks. Not tested directly.

## What patch 0002 changes

All changes are in `ggml/src/ggml-metal/`. Points 1 to 4 are **not gated and change behavior on every Metal device**.

1. `ggml-metal-device.m`: sets `has_simdgroup_reduction = true` unconditionally (marked `EXPERIMENT`).
2. `ggml-metal-impl.h`: every `N_SG_*` is set to 1.
3. `ggml-metal-device.cpp`: the F32/F16/BF16 matvec uses `nsg = 1`.
4. `ggml-metal-device.m`: the pipeline thread limit is capped at 32 (marked `CAP32`).
5. Opt-in Q4_0 repack, enabled by `GGML_METAL_Q4REPACK=1`. A Q4_0 tensor is repacked on upload when it is 2D, has no view source, `ne[0] % 32 == 0`, `ne[1] % 4 == 0`, and is named `blk.*` or `output.weight`. It asserts if the upload is not a whole tensor, and reading a repacked tensor back asserts. A counter prints `q4r repacked #N name [ne0 x ne1]` to stderr.
6. `ggml-metal-ops.cpp` and `kernels/mul_mv.metal`: a new kernel `kernel_mul_mv_q4_0_r_f32` that runs 64 threads per group and computes 4 rows per group, used for repacked tensors with an F32 second operand.

## Quick start

### 1. Prerequisites

```bash
xcode-select --install   # skip if already installed
brew install cmake
```

Nothing else is needed.

### 2. Clone and check out the tested commit

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
git checkout e574a17b062be51b98e239ccd3d3743e3d902333
```

Using a newer commit may work (see the note on newer versions below), but this is the one the guide was verified on.

### 3. Apply the patches

From the `llama.cpp` directory, with this repository cloned next to it or the patch files copied over. Apply 0001 first, then 0002:

```bash
git apply --check /path/to/this-repo/patches/0001-metal-select-gpu-by-index.patch
git apply /path/to/this-repo/patches/0001-metal-select-gpu-by-index.patch
git apply --check /path/to/this-repo/patches/0002-gcn-simd64-and-q4_0-repack.patch
git apply /path/to/this-repo/patches/0002-gcn-simd64-and-q4_0-repack.patch
```

If `--check` fails, llama.cpp has moved on. Patch 0001 replaces one line, `dev->mtl_device = MTLCreateSystemDefaultDevice();` in `ggml/src/ggml-metal/ggml-metal-device.m`. Patch 0002 touches five files in `ggml/src/ggml-metal/`. Make the same changes by hand.

### 4. Build with Metal

```bash
cmake -B build-metal -DGGML_METAL=ON -DGGML_VULKAN=OFF
cmake --build build-metal --config Release -j
./build-metal/bin/llama-cli --list-devices
```

The device list shows one entry, for example `MTL0: AMD Radeon HD - FirePro D700 (6144 MiB, ...)`. That is the default GPU only. The patch prints every GPU it finds at model load, as lines like `GPU index 0: AMD Radeon HD - FirePro D700`.

### 5. Download the model

The fast path needs a Q4_0 model. K-quants such as Q4_K_M still use ggml's slow kernels on this GPU.

```bash
mkdir -p ~/ai_models && cd ~/ai_models
curl -L -O "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_0.gguf"
```

Optional: requantize the output layer from Q6_K to Q4_0. This made the file 128 MiB smaller and decode went from 15.5 to 19.1 t/s. Perplexity on 6 chunks of 512 tokens of llama.cpp C++ source was 2.2837 +/- 0.107 with the Q6_K output layer and 2.2822 +/- 0.107 with Q4_0, no difference outside the noise (one text type, about 3k tokens).

```bash
scripts/quantize.sh ~/ai_models/qwen2.5-coder-7b-instruct-q4_0.gguf \
                    ~/ai_models/qwen2.5-coder-7b-instruct-q4_0-out4.gguf
```

`scripts/tensors.py` lists the tensor types in a GGUF file and prints a rough weight-read time estimate. The estimate is not a measurement.

### 6. Run on a chosen GPU

Both cards have the same name, so find the right index by trying each and watching Activity Monitor (GPU tab, or Window > GPU History). The index that puts the process under the card that is not running WindowServer is the one to keep. On the tested machine this was index 1, shown as "Slot 1".

With the launcher:

```bash
scripts/launch.sh bench      # llama-bench, -p 64 -n 64 -r 2
scripts/launch.sh chat       # llama-cli
scripts/launch.sh serve      # llama-server on port 8080
```

The launcher reads `B` (binary directory, default `~/llama.cpp/build-metal/bin`), `M` (model path, default the Q4_0 file with the requantized output layer), `GGML_METAL_GPU_INDEX` (default 1) and `CTX` (default 4096). The context default is 4096 because 4096 was tested with a 1685 token prompt. 8192 was only estimated to fit.

The raw command behind `chat`:

```bash
GGML_METAL_GPU_INDEX=1 GGML_METAL_Q4REPACK=1 ~/llama.cpp/build-metal/bin/llama-cli \
  -m ~/ai_models/qwen2.5-coder-7b-instruct-q4_0-out4.gguf \
  -ngl 99 -t 6 -c 4096 -ub 32 -b 32 -fa off -lm none
```

For the browser UI, replace `llama-cli` with `llama-server` and add `--port 8080`, then open `http://localhost:8080`.

To make the GPU choice permanent:

```bash
echo 'export GGML_METAL_GPU_INDEX=1' >> ~/.zshrc
source ~/.zshrc
echo $GGML_METAL_GPU_INDEX
```

If the variable is unset or out of range, patch 0001 falls back to the default GPU. Without `GGML_METAL_Q4REPACK=1` the repack is off, but points 1 to 4 of patch 0002 stay active.

## Flags

| Flag | Meaning |
|---|---|
| `-ngl 99` | Offload all layers to the GPU |
| `-lm none` | Required. Disables mmap loading so the weights are copied into VRAM. With the default loading the patched build decoded at 1.05 t/s instead of 7.9 t/s (see Finding 1) |
| `-ub 32 -b 32` | The batch sizes that were tested. Larger values were not tested with the patch, and a stock build with only the reduction flag forced hit a GPU timeout at `-ub 512` |
| `-fa off` | Flash attention was not validated with the patch |
| `-t 6` | CPU threads used in all the measurements. On the CPU-only Q4_K_M run `-t 12` was slower than `-t 6` (3.0 against 6.6 decode) |
| `-c 4096` | Context size. Tested with a 1685 token prompt |

Recent builds start in chat mode by default and reject `-cnv`.

## Results

Qwen2.5-Coder-7B-Instruct on one D700. Tokens per second. `-ub 32` for the patched GPU rows.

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

Long prompt (1685 tokens, `-c 4096`, Q4_0 file with the Q6_K output layer): GPU with repack 24.4 prompt and 12.3 decode; CPU 7.0 prompt and 6.6 decode. Both gave the same one-sentence answer. At short context the same build decodes at 15.5, so decode slows at longer context.

At 19.1 t/s a token takes about 52 ms. Weight reads at the standalone kernel speed account for about 35 ms (estimate). The remaining roughly 17 ms is unmeasured: attention, norms, dispatch overhead.

More tables and the commands used are in [docs/measurements.md](docs/measurements.md).

## Newer llama.cpp versions

Patch 0001 passed `git apply --check` against master as of 2026-11-15 (commit `de32b268c4ad55d45f3b7b16c029f4e077f4ba74`), but it was only built and run on the pinned commit above. Patch 0002 was only checked against the pinned commit. To update an existing checkout:

```bash
cd ~/llama.cpp
git checkout ggml/src/ggml-metal
git pull
git apply /path/to/this-repo/patches/0001-metal-select-gpu-by-index.patch
git apply /path/to/this-repo/patches/0002-gcn-simd64-and-q4_0-repack.patch
cmake --build build-metal --config Release -j
```

## Observed versus suspected

### Observed (seen on the tested machine)

- The Metal backend builds, lists one device (`MTL0`) and runs the model. Without patch 0001, Activity Monitor shows the process on the same card as WindowServer.
- Reading the source at the tested commit: `GGML_METAL_DEVICES` only sets how many devices are created, and device initialisation always calls `MTLCreateSystemDefaultDevice()`.
- With patch 0001 and `GGML_METAL_GPU_INDEX=1`, Activity Monitor shows `llama-cli` under the other card ("Slot 1").
- The speeds, device facts and test counts in [Findings](#findings) and [Results](#results).
- Correctness, greedy decoding (`--temp 0 -s 1`), repack on against CPU: 3 of 4 short prompts (24 to 80 tokens) matched token for token, and the 1685 token prompt matched. The fourth (a Portuguese translation) differs by one word, and the same word flips with repack off, so the drift is not specific to the repack kernel. A 12 token check with repack off also matched.
- Output layer change (Q6_K to Q4_0), greedy output on 3 prompts: 2 matched the old file on the CPU and 1 differed from line 4 on (same opening, different later sentence, both sensible).
- Repack log on the Q4_0 file: #1 `blk.0.ffn_gate.weight`, #192 `blk.25.attn_v.weight`, and `output.weight [3584 x 152064]` with the requantized file. The file has 196 `blk.*` matrices in Q4_0 and `token_embd.weight` in Q4_0.
- An old llama.cpp build from January 2024 wraps the model in a no-copy host buffer and ran at 1.0 t/s even after the 32-thread fixes.

### Suspected (not verified)

- **Index order.** Whether the GPU index order is the same across machines, reboots and display setups is unknown. Always check with Activity Monitor.
- **Other GPUs.** Whether D300 and D500 cards, or other AMD GPUs on Intel Macs, behave the same way is unknown.
- **Host memory.** The mmap no-copy buffer explanation in Finding 1.
- **32-lane assumption.** The explanation in Finding 2.
- **Block layout.** The unaligned 18-byte block explanation in Finding 3.
- **CPU and GPU drift.** The CPU quantizes activations to Q8_0 for Q4_0 dot products and the GPU kernels use F32. This may explain the one-word difference in the Portuguese prompt. Not verified.

### Not tested

- Flash attention.
- Batch sizes above 32.
- Other quantizations. K-quants still use ggml's slow kernels on this GPU.
- Other models.
- Other GCN cards.
- Using both D700s.
- Apple silicon. Do not use patch 0002 there.
- The launcher's `chat` and `serve` modes.
- Context above 4096.
- `-lm none` on the stock build.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Process still shows under the display card | Try the other index (0 or 1) and recheck Activity Monitor |
| 1 to 3 t/s decode | Check that `-lm none` is set |
| `GPU Timeout Error` | Lower `-ub` (32 was tested) |
| Assert about whole-tensor uploads | The loader sent a tensor in pieces. Unset `GGML_METAL_Q4REPACK` |
| Assert about reading back a repacked tensor | Repacked tensors cannot be read back. Unset `GGML_METAL_Q4REPACK` |
| Garbled text | Rerun with `GGML_METAL_Q4REPACK=0` to separate the repack kernel from the 32-thread changes. Also try `-fa off` and `-c 2048` |
| GPU in a bad state after hangs | Reboot |
| Out of memory | Use a smaller quant or a 3B model |
| Patch does not apply | llama.cpp has changed; make the changes by hand (see step 3) |
| Patched build fails to compile | Revert with `git checkout ggml/src/ggml-metal` and use the default GPU |
| Metal fails to start | Build CPU-only to isolate the cause: `cmake -B build-cpu -DGGML_METAL=OFF -DGGML_VULKAN=OFF` |

## Tried Vulkan (MoltenVK), did not work

This section is a record only. Nothing in the Metal guide above depends on it.

### Why Vulkan was tried first

Vulkan lets you choose a GPU natively (`--device Vulkan1`), while upstream Metal has no way to pick a card. That made Vulkan the obvious first attempt for running on the card that is not driving the display, and it needs no patch to llama.cpp.

### Observed (seen on the tested machine)

- With MoltenVK 1.4.2 and vulkan-loader 1.4.363.0 from Homebrew, llama.cpp compiles and `--list-devices` shows `Vulkan0` and `Vulkan1`, 6144 MiB each.
- Loading the model then aborts with:

  ```
  ggml_vulkan: compute pipeline creation failed for rms_norm_mul_f32_512:
  vk::Device::createComputePipeline: ErrorInitializationFailed
  ```

- With `GGML_VK_DISABLE_FUSION=1 GGML_VK_DISABLE_F16=1` set, the failure moved from the fused kernel to the plain one, which every model uses, so there was nothing left to switch off:

  ```
  ggml_vulkan: compute pipeline creation failed for rms_norm_f32_512:
  vk::Device::createComputePipeline: ErrorInitializationFailed
  ```

  The move to the plain kernel is consistent with fusion being disabled. Whether the second variable name is honoured by that build was not verified.

### Suspected (not verified)

- **Cause of the failure.** On macOS, Vulkan is not native. llama.cpp's Vulkan backend ships its shaders as SPIR-V, and MoltenVK translates them to Metal shaders and hands them to the Metal compiler. The error appears at pipeline creation, which is where that last step happens. The likely cause is that the Metal compiler for the old AMD (GCN) driver rejects the translated shaders. The underlying compiler message was not captured, so the exact construct is unknown. If you capture it, please open an issue. MoltenVK has logging controls (`MVK_CONFIG_LOG_LEVEL`, name from memory) that may help.
- **Why Metal works.** It uses kernels written directly for Metal, compiled by the same Metal compiler, with no translation layer. This is a reasoned explanation, not something that was tested.
- **Effect of OpenCore Legacy Patcher.** The tested macOS version is not officially supported on this hardware, so the GPU driver stack is restored by OCLP root patches. Whether the MoltenVK failure comes from that patched stack, or would also happen on a macOS version Apple supports on this Mac, was not tested.

### Trade-off

| | Vulkan (MoltenVK) | Metal |
|---|---|---|
| Runs on the D700 | No (pipeline creation fails) | Yes |
| Pick a specific GPU | Yes (`--device Vulkan1`) | Not upstream; needs the patch in this repo |
| Extra packages | MoltenVK, loader, shader tools, headers | None beyond cmake |

### Problems met while setting up Vulkan

| Problem | Cause and fix |
|---|---|
| `vulkan/vulkan_core.h` not found | Headers were not installed; cloning `KhronosGroup/Vulkan-Headers` and setting `CPATH` fixed it |
| `vulkan-loader` and `molten-vk` missing | Installed with `brew install molten-vk vulkan-loader` |
| `vulkaninfo: command not found` | `vulkan-tools` needs a full Xcode install to build on Intel; skipped |
| Homebrew warns about Intel support | Bottles are no longer built for Intel Macs, so formulas compile from source |

## Contributing

Results from other machines are the most useful contribution. Open an issue with the "Test report" template, or add a row to [TESTED_ON.md](TESTED_ON.md) in a pull request. Include the output of `sw_vers`, whether you use OpenCore Legacy Patcher (and which version), the llama.cpp commit, the GPU model and what happened.

The patches are a local workaround. A proper upstream change (a documented device index, or listing every Metal GPU in `--list-devices`) would make this repository unnecessary.

## License

The text and patch in this repository are under the MIT License (see [LICENSE](LICENSE)). The patch applies to llama.cpp, which is also MIT licensed.
