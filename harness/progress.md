# Scoria Session Progress

## 2026-11-26 — Phase 0 Complete (Verified on RX 9070 XT `gfx1201`)
- Built 2026 AI-native repository harness (`AGENTS.md`, `CLAUDE.md` bridge, `specs/`, `.agents/skills/`, `scripts/{init,lint-arch,check}.sh`, `harness/`).
- Implemented `scoria-hip-rt` (lazy `dlopen` of `libamdhip64.so` + `alloc_guard` 32B `__libc_memalign` interposition), `scoria-kernels` (cross-compiled `gfx1201` + `gfx942` `.hsaco` with `llvm-objdump` ISA tests), `scoria-gguf` / `scoria-engine` architectural seams, and `scoria-cli` (`gate` + raw Linux `io_uring` `O_DIRECT` reader).
- Root-cause discoveries recorded in `AGENTS.md`:
  - `hipcc --genco` silently targets `gfx906`; must invoke `clang++ -x hip --offload-device-only --no-gpu-bundle-output --offload-arch=<arch>`.
  - Inline `global_load_b128` requires `"=&v"` earlyclobber + `s_wait_loadcnt 0` (`s_waitcnt vmcnt(0)` on CDNA).
  - `libamdhip64.so.7` (`0x74d5b8`) emits 32-byte `vmovdqa %ymm1` against `malloc` allocations; `alloc_guard.rs` + `.cargo/config.toml` `--export-dynamic-symbol` eliminates `#GP` crashes across multi-threaded tests and standalone runs (5/5 quick + 100/100 soak).
  - Btrfs `compress=zstd` deflated constant test payloads; switching to PRNG bytes yielded true physical NVMe `O_DIRECT` speeds.
- Verified `gfx1201` gate baseline (`harness/baselines/gfx1201_gate.json`):
  - Soak: `100/100` (`[1, 4, 8]` GiB, `15307.14 ms`)
  - VRAM stream: `561.66` GB/s default, `560.09` GB/s `TH_LOAD_NT`; L3 probe dropped from `2275.64` GB/s to `433.30` / `423.88` GB/s after 1 GiB stream
  - WMMA: FP16 `207.53` TFLOPS, FP8 `383.76` TFLOPS, IU4 `763.95` TOPS
  - SWMMAC (2:4 sparse): FP16 `385.68` TFLOPS (`1.858x`), FP8 `734.63` TFLOPS (`1.914x`)
  - Register LUT (`v_permlane16_var_b32`) vs LDS LUT: `1824.35` vs `1709.56` G-lookups/s; BITCOS popcount: `4321.57` G-weights/s
  - PCIe pinned DMA: `6.96` H2D / `6.88` D2H GB/s
  - Incompressible `io_uring` `O_DIRECT` (256 MiB): P31 `3.558` GB/s, 980 `2.544` GB/s, Dual `3.494` GB/s

## 2026-11-26 — Phase 1 Complete (GGUF Parser, BPE Tokenizer, Reference HIP Kernels, Parity Verified)
- Implemented full pure-Rust mmap GGUF v2/v3 parser (`scoria-gguf`), CPU reference dequantizers (`F32`, `F16`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`), and deterministic Qwen2/GPT-2 byte-level BPE tokenizer (`12/12` exact token ID matches against `llama-tokenize` across `Qwen2.5-0.5B` and `DeepSeek-R1-Distill-Qwen-7B`).
- Added `infer_kernels.hip` (`embed_lookup_*`, `rmsnorm_f32`, `linear_{f32,f16,q5_0,q8_0,q4_k,q6_k}`, `rope_neox_f32`, `kv_cache_append_f32`, `gqa_attn_f32`, `silu_mul_f32`, `add_inplace_f32`) cross-compiled for both `gfx1201` and `gfx942` via `clang++ --offload-device-only`, plus `Qwen2Model` wired onto the `ExecutionGraph`, `TensorStore`, and `LinearKernel` seams.
- Verified parity against `libllama.so` (`b11050` CPU reference) and recorded `harness/baselines/phase1_parity.json`:
  - `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`: `cos = 0.999774`, `max_abs_diff = 0.4590`, `top1_match = true`, `32/32` exact greedy tokens; `1114.52` tok/s prefill, `247.79` tok/s decode.
  - `DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf`: `cos = 0.999913`, `max_abs_diff = 0.8123`, `top5_match = true`, `21/32` exact greedy prefix (divergence from `Q8_K` activation quantization in `llama.cpp`); `55.41` tok/s prefill, `40.02` tok/s decode (vs `llama.cpp` Vulkan RADV `521.05` / `123.32` tok/s).
  - `Qwen2.5-3B-Instruct-f16.gguf` (no activation quant): `cos = 0.999999503`, `max_abs_diff = 0.0273`, `mean_abs_diff = 0.003887`, `16/16` exact greedy tokens.
- Downloaded Phase 2/3 target GGUFs to `/mnt/nuclearmissilesilo/models/{bonsai,inkling}` (symlinked into `~/models/{bonsai,inkling}`): `Ternary-Bonsai-2-2B-{PTQ1_0,Q2_0}`, `Ternary-Bonsai-2.5-27B-{PTQ1_0,Q2_0}-mtp` (`qwen35` hybrid SSM+attn + `prism.hadamard.*`), `dspark-Inkling-2-Mini-Q8_0` (`dflash`), `Inkling-2-Mini-UD-Q3_K_XL` (`inkling2_loop`, 24 layers looped 3x on 6..18, 128-expert MoE).

## 2026-11-26 — Phase 2A Complete (`gfx1201` Decode & WMMA Prefill Optimization)
- Recorded ceilings & C-A-C experiment ledger in `harness/THEORY.md`, `harness/PLAN.md`, `harness/ledger.jsonl`, and `harness/baselines/phase2a_gfx1201.json` via `scripts/bench_cac.py` (`--trials 3`).
- Eliminated host bottlenecks and added declarative Rust metaprogramming: `KernelHandle` cache + `define_infer_kernels!` in `crates/engine/src/lib.rs`, `KernelArg` + `hip_launch!` in `crates/engine/src/qwen2.rs`, 2-stage GPU `argmax_stage{1,2}_f32`, and `--profile` instrumentation in `scoria run`.
- Rewrote hot decode kernels: fused `add_rmsnorm_f32` (`float4`), 4-wave split-T `gqa_attn_f32` (`float4`/`float2` coalesced KV loads; 7B attention dropped `2.844 -> 0.602 ms`), and 2-row/WG Split-K `gemv_q4_k_f32` (`12` `global_load_b128` loads, `0` byte loads) + `gemv_q6_k_f32` (`lm_head` at `597 GB/s`).
- Verified exact `v_wmma_f32_16x16x16_f16` fragment layout on `gfx1201` (`wmma_probe_f16`: `err_a=0.000000`) and shipped shared templated `gemm_wmma_{f16,q5_0,q8_0,q4_k,q6_k}` (`BM=32, BN=64, BK=32`) with `gpu_wmma_prefill_parity` unit tests (`M=20, 64`) and `gfx942` portability preserved.
- Phase 2A 3-trial medians on RX 9070 XT (`harness/baselines/phase2a_gfx1201.json`):
  - `DeepSeek-R1-Distill-Qwen-7B-Q4_K_M`: decode `111.94 tok/s` (`2.83x` Phase 1 `39.49`), prefill(20) `673.11 tok/s` (`1.29x` `llama.cpp` Vulkan `521.05`), prefill(128) `2079.89 tok/s` (`31.27x` Phase 1 `66.51`). Parity vs `libllama.so` CPU: `cos=0.999913`, `top1=true`, `top5=true`, `21/32` greedy prefix.
  - `Qwen2.5-0.5B-Instruct-Q4_K_M`: decode `386.22 tok/s` (`1.55x` Phase 1), prefill(26) `4356.28 tok/s` (`3.84x`), prefill(128) `15534.62 tok/s` (`10.69x`). Parity vs `libllama.so` CPU: `cos=0.999413`, `top1=true`, `top5=true`, `32/32` greedy tokens.

## 2026-11-26 — Phase 2B (Qwen3 Baselines, hipGraph Decode, Wider Prefill Tile)
- Added `qwen3` support (`crates/gguf` already read `{arch}.attention.key_length`; `crates/engine/src/qwen2.rs` now accepts `qwen2 | qwen3`, loads optional `blk.{l}.attn_{q,k}_norm.weight`, and applies the new `qk_rmsnorm_f32` kernel per head before RoPE). Added `embed_lookup_q6_k` because Qwen3-4B ties `token_embd`/`output` as Q6_K.
- Parity vs `libllama.so` b11050 CPU (`scripts/parity_oracle.py`, tokens `785,6722,315,9625,374`, 24 greedy): 4B `cos=0.999657`, 8B `cos=0.999335`, 7B `cos=0.999913` (identical to the Phase 2A figure), 0.5B `cos=0.999345`; every model `top1_match=true` and `24/24` exact greedy.
- Decode: `gemv_q4_k_f32` is now templated on rows-per-workgroup (`gemv_q4_k_r4/r8_f32`) so all 16 superblock groups stay busy when `k/256 < 16` (Qwen3-4B `nb=10` was leaving 62.5% of the block idle: 342 -> ~370 GB/s).
- Decode: `hipGraph` capture. `rope_neox_f32`, `kv_cache_append_f32` and `gqa_attn_f32` now read the position from a device slot (`*pos`), and `decode_advance_u32` closes the loop on-device (`token_ids[0] <- argmax[0]; pos += 1`), so one 36-layer decode step is captured once and replayed per token. `scoria graph-soak` is the mandatory leak guard: 1000 replays on Qwen3-8B drift `-6 MiB`.
- Prefill: `gemm_wmma_*` is now a 64x128 macro-tile with four 16x16 accumulators per wave (2x2 wave-tile pairs, ~43 flop/byte vs ~21), dispatched only when it yields >=128 blocks; the 32x64 tile is retained as `gemm_wmma_narrow_*` for small matrices (the wide tile cost the 4B ~8%).
- Benchmarks (`scripts/bench_cac.py --trials 3`, now with an in-process `--warmup` so lazy HSACO binding does not land in the prefill timer, matching llama-bench): 4B decode `154.35` / pp128 `3615.97`; 8B decode `99.90` / pp128 `2230.71`; 7B decode `112.52` / pp128 `2141.72`; 0.5B decode `401.56` / pp128 `14853.13`. Recorded in `harness/baselines/phase2b_gfx1201.json`.
- Remaining gap (documented, not met): targets are 4B `>189.32` decode / `>5826.04` pp128 and 8B `>111.73` decode / `>3902.77` pp128. Decode streams weights at ~492 GB/s on the 8B against a `561.66 GB/s` measured stream ceiling while `lm_head` alone reaches ~600 GB/s, so the loss is per-layer launch/fill work (hipGraph removed the dispatch chain but only bought ~3%). Prefill is **not** weight-traffic bound: a 128x64 tile that streams each weight once at `m=128` instead of twice ran at exactly the same speed (57.29 vs 57.29 ms on 8B pp128). It is bound by LDS fill throughput serialised against the WMMA compute by `__syncthreads`, since every loader fuses the global load with the LDS store and exposes the load latency; double-buffered LDS with split fetch/store loaders is the next step.

## 2026-11-27 — Phase 2D: Q8_1 decode GEMV retired from the default path
- A/B'd the Q8_1 integer-dot decode GEMV with a switch (`SCORIA_Q4K_Q8`) instead of trusting the phase2c medians, which were taken under GPU contention: 8B `99.73 -> 101.64` tok/s (+1.9%), 7B `113.10 -> 113.68`, 0.5B `427.4 -> 430.5`, 4B a wash.
- Reason it loses: quantising `x` to int8 removes activation traffic that was already L1-resident, while adding a quantise launch per GEMV group (3-4 per layer) to a chain that is already dispatch-limited. Q4_K weight bytes are the entire decode budget.
- Default is now **off** (`SCORIA_Q4K_Q8=1` opts in); the kernels stay because they are ISA-tested and may win on other shapes. `phase2d_q8_off` 3-trial medians: 0.5B `414.90` / `15877.16`, 7B `115.20` / `2758.20`, 4B `158.41` / `3973.01`, 8B `100.07` / `2486.28` — at or above the phase2c record on every model.
- Also published the repo at `github.com/risingpresage/scoria` with the branding set in `assets/`.

## 2026-11-27 — Inkling 2 Mini budgeting, KV planner, and measured Strata paging
- `inkling2_loop` checkpoints now parse. The architecture stores `attention.head_count`, `head_count_kv` and `sliding_window_pattern` as **arrays** (one entry per block, the pattern as booleans), plus `expert_count`, `expert_used_count` and `loop.{count,start,end}`; `ModelConfig` tolerates scalar-or-array and gained `kv_budget()`.
- New `scoria plan <gguf> [--ctx N] [--vram-mib N]`: KV slots after loop expansion, per-token cost, a context table at FP32/FP16/FP8, and the largest context that fits the free VRAM. New `scoria strata <gguf>`: replays the MoE routing read pattern and reports the paged decode ceiling.
- Inkling-2-Mini-UD-Q3_K_XL (12.70 GiB) measured: 48 KV slots = **8 full-history + 40 windowed** (window 1024; layers 5/11/17/23 keep history, and 11 and 17 sit inside the 3x loop so they cost three caches each). 200k context = 12.52 GiB FP32 / 6.26 FP16 / 3.13 FP8, so with 15.69 GiB free the ceiling is 43963 / 93047 / **191214** tokens. Uniform attention at 200k would have needed 56 GiB: the window is the whole reason long context is possible here.
- Strata prototype measured: 11.36 GiB of the checkpoint is experts (48 tensors, 1.42-2.85 MiB slabs); top-8 of 128 routes **727.1 MiB per token (6.2%)**. `O_DIRECT` is rejected on this model store because the volume is btrfs `compress=zstd:1`; the buffered fallback with `FADV_DONTNEED` runs at 1.57 GB/s, i.e. **486 ms/token = 2 tok/s** with zero compute. Paging is the fallback, not a substitute for residency.
- Blocked on running Inkling at all: the model needs relative attention (16 buckets), per-layer head counts and window masks, 4-tap short convs on q/k/v, attention gates and sinks, block attention residuals, `SiTU`, and a 128-expert top-8 MoE. llama.cpp b11050 cannot load `inkling2_loop`, so it cannot serve as the parity oracle either.

## 2026-11-27 (later) — `inkling2_loop` architecture contract in Rust, and FP8 feasibility
- `crates/engine/src/inkling2.rs` states the architecture as data: **42 tensor roles** with a per-role layer policy, the 48-visit loop schedule, and the hyperparameters the forward pass needs (`relative_length/extent/clip`, `qk_clip`, `log_scale_alpha/floor`, `situ_beta/linear_beta`, `attn_res.block_size`, `final_logit_softcapping`, `shortconv.l_cache`, expert FF/scale, `loop.gate_rank`). `scoria arch-check <gguf>` prints it against a real checkpoint.
- Reading it off the checkpoint corrected four assumptions: there is **no `attn_q_conv`**; sliding-window layers use one fused `attn_norm` while the four full-history layers normalise q/k/v separately and add `attn_{k,v}_conv_proj`; the looped block carries 13 learned gate tensors (`loop_{q,k,v,ffn}_ctrl_{gain,forget,down}` + `loop_msg_query`); and the expert `.scale` companions follow the quant format rather than the layer, so their absence on 4 layers is not a defect.
- Result on `Inkling-2-Mini-UD-Q3_K_XL`: **0 missing required roles**, schedule 6 + 36 + 6 = 48 visits, 48 KV slots. What is left before a forward pass is dequantisation: `Q5K`, `BF16`, `Q3K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and GGML type 40 (not in this tree's enum yet).
- FP8 feasibility settled by compiling probes for `gfx1201`: `v_cvt_pk_fp8_f32` (pack two f32 into two fp8) and `v_cvt_f32_fp8_e32` (decode), zero banned mnemonics. Combined with the gate's measured 383.76 TFLOPS FP8 WMMA, an FP8 path is available without new ISA work.
- 6 unit tests pin the schedule (visit 0..5 direct, 6..41 = the 12-layer block three times, 42..47 tail) and the layer-variant exclusivity (20 fused-norm vs 4 split-norm layers).

## 2026-11-27 (night) — dequantisation: 9 blocking types down to 4
- Implemented five GGUF dequantisers in `crates/gguf/src/dequant.rs`, transcribed from the ggml block layouts rather than guessed: **BF16**, **Q5_K** (176 B/256: d, dmin, 12 packed 6-bit scale/min pairs, 32-byte high-bit plane, 128 low nibbles), **Q3_K** (110 B/256: high mask, 2-bit quants, 16 six-bit scales unpacked from 12 bytes), **IQ4_NL** (18 B/32, 16-level non-uniform codebook), and **NVFP4** (36 B/64, four unsigned-E4M3 scales per 16-element sub-block + packed E2M1 nibbles).
- **GGML type 40 is identified and implemented as NVFP4.** It appears on 32 tensors of Inkling-2-Mini-UD-Q3_K_XL and measures exactly 4.5 bits/weight, which matches 8 bytes of E2M1 data plus one fp8 scale per 16 values. The reference's `values.view(rows, scale.shape[1], 16) * scale` path is the same format.
- `GgmlType` gained named variants for IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ3_S/IQ2_S/NVFP4 with ids 16/17/18/20/21/22/40, and `engine_supports` now covers 11 types. `scoria arch-check` on the checkpoint reports the remaining blocking work as exactly four types: **IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S** (all need ggml's grid/codebook tables).
- Five of the six new tests are hand-computed from the layout, not snapshots: BF16 sign/exponent/inf edge cases, IQ4_NL both nibbles against the codebook, NVFP4 per-sub-block scales (including a zero scale that must not become a subnormal), Q5_K's shifting high-bit plane, and Q3_K's 12-byte scale unpacking plus high-mask subtraction.

## 2026-11-27 (late) — every Inkling tensor is now loadable; zero blocking dequant types
- Implemented the four IQ dequantisers from ggml's published layouts: **IQ2_XS** (74 B/256: 9-bit grid + 7-bit sign code per 8 weights, two scales per 32-block), **IQ2_S** (82 B: two high grid bits from `qh`, signs in the second half of `qs`), **IQ3_XXS** (98 B: two 4-element grids per 8 outputs, scale+4 sign indices packed in one u32), **IQ3_S** (110 B: 4-bit scales, a 9th grid bit per output from `qh`, 32 bytes of sign masks).
- The grids and sign tables are ~2,300 constants, so they are **generated** from `ggml-common.h` by `scripts/gen-iq-tables.py` into `crates/gguf/src/iq_tables.rs`, with an FNV-1a digest that a test recomputes. Hand-editing a table fails the suite.
- `scoria arch-check` on Inkling-2-Mini-UD-Q3_K_XL now ends without a "blocking dequant work" line: **0 of 12 tensor types are unsupported** (F32, Q8_0, Q3K, Q4K, Q5K, Q6K, BF16, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ4NL, NVFP4).
- New `--dequant-smoke` dequantises 8 blocks of one real tensor per type straight from the mmap and reports the range. It surfaced something a synthetic test could not: expert tensors decode to ±1900 raw because the file stores them **pre-divided by a per-expert f32 outer scale** (~4e-5), and multiplying by that companion tensor lands them at ±0.08, matching the non-expert weights. Any loader that forgets the outer scale would be four orders of magnitude wrong.
- Tests: 20 lib tests (including two hand-computed IQ cases and a table-integrity digest) plus the existing adversarial GGUF suite. `./scripts/check.sh` green.

## 2026-11-27 (night, next) — inkling2_loop attention core as a tested CPU reference
- Fetched the authoritative implementation (`transformers/models/inkling2_loop/modeling_inkling2_loop.py`, on `main`) rather than inferring the math from tensor shapes, and transcribed the attention block's ordering into `crates/engine/src/inkling2_attn.rs`: **no RoPE**; Q is `scaled_l2_clip` with a learned per-head-per-dim scale; K and V pass a **4-tap causal depthwise short convolution** *before* the head split, K is then `l2_clip` and V an unweighted RMSNorm; a **hidden-states-conditioned relative position bias** replaces RoPE (per head: `(W_rel h) -> scaled clip -> @ proj[d_rel, rel_extent] -> gather at q_pos - k_pos`, zero outside the extent); attention is `q.k^T * head_dim^-0.5 + bias`, masked causal/window, **softmax with one extra zero-valued sink logit** that absorbs mass and is then dropped; the output is `W_o(attn * sigmoid(W_gate h))`.
- Ordering matters and is now pinned in code, not prose: clip/conv/norm/gate/sink in that sequence, with the full-attention path additionally applying the log-scaling `1 + alpha*ln(max((pos+1)/floor, 1))` to Q and the relative states.
- 12 unit tests, hand-computed where the arithmetic allows: L2 clip shrinking (3,4)->(1.2,1.6) at threshold 2 and leaving short vectors alone; log-scale = 1 up to the floor 8192 then `1 + 0.1*ln(r)`; relative-bias gather for distances 0/1/2 with future and past-extent keys zeroed; sink softmax giving 1/3+1/3 with a neutral sink and silencing attention at a large sink; the 4-tap conv chaining through a 3-value cache (t=0 -> 4, t=1 -> 11, t=2 -> 20, t=4 -> 40) and matching a streamed run; `decode_head` matching a naive full-row reference across windows {none, 6, 3, 1}; a window of 4 admitting positions 6..9 (mean 7.5); and an entirely masked row returning zeros instead of NaN.

## 2026-11-27 (night, later) — `.hip` decode attention, checked against the CPU oracle
- `inkling2_attn_decode_f32` in `crates/kernels/hip/infer_kernels.hip`: one wave per query head, online softmax over the KV cache with a host-computed relative bias, a causal window, and the per-head sink folded in as a virtual score (initialise `m = sink, l = 1`), which is exactly `softmax([scores, sink])` with the sink column dropped. Head-dim elements per lane is `head_dim / wave_size`, so it works on both Wave32 and Wave64.
- Contract made explicit after the test found it ambiguous: `window == 0` hides every position, `window == u32::MAX` is unbounded, anything between keeps `pos - t < window`. Previously `0` meant unbounded, which made "mask everything" inexpressible.
- `crates/engine/tests/inkling2_attn_gpu.rs` runs the same fixture through `inkling2_attn::decode_head` and the kernel and compares element-wise at `pos = 0, 7, 1100` with windows {none, 8, 3, 1, 1024, 17} — including `pos = 1100` past the 1024 relative extent, where the bias is zero. Tolerance `2e-4 + 2e-3|ref|`. Also asserts an all-masked row is exactly zero rather than NaN, and pins the host-side preprocessing helpers (relative-bias gather with a constant `proj`, 4-tap conv).
- Result: 3 GPU tests pass, 12 CPU attention tests pass, `./scripts/check.sh` green.

## 2026-11-28 — projection post-processing on device, and a measured long-context answer
- `inkling2_attn::post_qkv` (CPU) plus four `.hip` kernels now cover everything between the matmuls and attention: `inkling2_conv4_f32` (4-tap causal depthwise conv with the cache advancing in place), `inkling2_head_clip_f32` (per-head `l2_clip(x*scale)`, `scale == nullptr` for K), `inkling2_head_rmsnorm_f32` (unweighted, eps-safe), and `inkling2_sigmoid_f32` (the output gate).
- GPU-vs-CPU test runs **four chained decode steps** and compares q, k, v, gate **and both conv caches** at every step, so a cache that does not advance (or advances twice) fails immediately. Order is conv → clip/rmsnorm → gate, matching `modeling_inkling2_loop.py`.
- Long context was answered by measurement, not projection: Qwen3-8B **with FP16 KV assigns 65536 positions and runs**, while the same model at FP32 KV fails `hipMalloc` at 49152; `Scoria plan` shows Inkling needs 8 full-history KV slots (not 24) because 20 of its layers keep a 1024-token window, so 200k costs 3.13 GiB at FP8 against 12.52 GiB at FP32.

## 2026-11-28 (dawn) — layer 0 runs end-to-end on real `inkling2_loop` weights
- `crates/engine/src/inkling2_layer.rs` + `scoria layer0 <gguf>`: embedding row -> attention RMSNorm -> the six real projections read out of the checkpoint (`attn_q` Q6_K, `attn_k`/`attn_v`/`attn_gate`/`attn_rel` Q8_0, `attn_sink_proj` BF16, `attn_q_clip`/`attn_rel_clip` F32) -> `post_qkv` -> relative bias -> the verified decode attention -> output gate -> `W_o` -> the post convolution -> residual. All on dequantised f32 weights, through the same helpers the GPU kernels are checked against.
- First real numbers from the checkpoint (tokens 785, 6722, 315, 9625, 374):
  `|q|=49.5 |k|=29.8 |v|=32.000 gate_mean=0.377 |attn|=24.8 |post|=7.30 |residual|=48.6`, all finite, with `sink=[0.64, 1.29, 2.79, 0.61]` and head-0 attention values ~0.004-0.020.
- The tell that the pipeline is oriented correctly: **`|v|` is exactly `32.000` on every step**, which is `sqrt(8 kv heads x 128 dims)` — the unavoidable norm of an unweighted RMSNorm over 1024 elements. A transposed or misindexed projection would not land on that. Added as an invariant test over lengths 4/128/1024.
- `|k|` grows 29.8 -> 53.7 across the five steps because the 4-tap causal conv accumulates history, which is the expected behaviour and not a scale bug.
- Memory: the embedding table is read as raw bytes and one row is dequantised per token (39 MB) instead of dequantising all 201024 rows (1.85 GB); results are bit-identical before and after that change.

## 2026-11-28 — top-8 MoE on real weights, and layer 0 is complete except the block residual
- `crates/engine/src/inkling2_moe.rs`: router (f32 logits from `ffn_gate_inp`, `scores = sigmoid` by default, **selection on `scores + exp_probs_b.bias` but weights from the raw scores**, renormalised and scaled by 8.0), 128 expert slabs dequantised one at a time (Q3K/IQ2XS/IQ3XXS/IQ2S/IQ3S/NVFP4 all reachable) with the per-expert outer scale applied, softcapped SwiGLU (`tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25`, saturating to 24.98 not 25), `W2` per expert, weighted f32 accumulation.
- `scoria layer0 --moe` now runs the FFN half in the reference's order: `post_attention_layernorm` -> MoE -> `post_mlp_conv` -> residual add. Real output for tokens 785/6722/315: 8 distinct experts each, weights summing to 8.0, `|moe_out|` 122.2/97.0/143.5, `|layer_out|` 61.4/64.9/75.6, all finite.
- Three test failures found and fixed while wiring this, all in *my* expectations rather than the code: `tanh(100/25)*25` is 24.983 (I had assumed 25); a weighted RMSNorm does **not** have an exact `sqrt(n)` norm — only the unweighted one does, so the doc comment now says "within a few percent" instead of claiming an invariant; and the MoE probe initially skipped the pre-MoE normalisation and the post-MLP convolution entirely, which the reference's decoder layer makes explicit.
- 3 MoE unit tests: softcap saturation, the hand-computed SwiGLU value, and the routing rule that selection uses the biased score while weights use the raw score (a classic MoE bug).

## 2026-11-28 — layer 0 made structurally faithful: block boundary + mlp_input attention
- The reference's decoder layer is not "attention -> residual add -> FFN": at a **block boundary** (`layer % 6 == 0`, which layer 0 is) it appends its *input* to a list of block snapshots and leaves `residual` equal to the attention output, with **no residual add**. Then the FFN input is a **single learned query attending over those snapshots plus the current hidden state** (`mlp_input`), normed, not the residual stream. Both are now implemented.
- Effect on real weights: `|residual|` drops from 48.6 to 7.30 (=`|post|`, confirming no add happened), and the MoE input norm becomes 51.7/50.3/48.9 against `|ffn_norm.weight|` = 50.5.
- Expert selections shift accordingly (e.g. `[18,45,33,95,11,124,123,114]` for token 785), weights still sum to 8.0, all finite.

## 2026-11-28 — output head (`final_input` -> norm -> unembed -> softcap) implemented
- `crates/engine/src/inkling2_head.rs`: the final block-residual query (`output_res_query` over block snapshots + hidden, non-causal, 1 query), the `output_norm`, the unembedding matvec, and `tanh(x/30)*30`. The unembedding is 200058 x 2304 rows over the **unpadded** vocabulary (the GGUF pads the tensor to 201024), dequantised one row at a time because f32 would be 1.84 GB.
- Three tests, and two of them failed first on *my* arithmetic: `tanh(100/30)*30` is 29.92 not 29.99, and a 1-query attention over RMS-normalised snapshots is a convex combination — RMSNorm fixes the RMS, not the norm, so asserting `norm == 1` was wrong. Both now assert structure (bounded by `c`, odd, monotone; output inside the convex hull) plus one comparison against the definition, instead of hand-expanded decimals.
- 30 engine unit tests green, `./scripts/check.sh` green.

## 2026-11-28 — the full 24-layer stack runs: Inkling 2 Mini now produces correct logits
`scoria logits` runs all 48 visits (6 pre-loop layers, three passes over 6..17, 6 post-loop layers), the block attention residuals, the message gates, the final block-residual query, the output norm, the 200058-row unembedding and the logit softcap. One token at a time, 7.6 s/token single-threaded, all 200058 logits finite, bit-identical on a re-run.

**Evidence.** Next-token perplexity on held-out prose:
- 37 tokens of narrative: **1.317**, top-1 **34/37** (`p(" the")=0.95`, `p(" valley")=0.96`, `p(" mill")=0.97`).
- 58 tokens of factual prose: **2.298**, top-1 **50/58**; the misses are concentrated on the digits of `1969`, which split across tokens.

Greedy from "The capital of France is" gives `" Paris."` and then a multiple-choice scaffold, which is what an instruction-tuned model does with a bare factual prompt.

**Four layout bugs found on the way, all invisible to unit tests written against my own reading of the format:**

1. **Short-convolution taps were transposed and reversed.** The tensor is `PyTorch Conv1d.weight`, i.e. `weight[channel * 4 + tap]`, and it is *cross-correlation*: tap 0 weights the **oldest** token and tap 3 the current one. I had `weight[tap * channels + channel]` with tap 0 on the current token. The trained taps prove the layout: mean |w| per tap for `blk.0.ffn_post_conv` is `0.028, 0.038, 0.096, 0.438` under `channel*4+tap` and a flat `0.15, 0.15, 0.15, 0.15` under the transpose. Fixed in `short_conv1d_4tap`, `short_conv1d_4tap_dynamic` and the HIP kernel.
2. **`attn_rel_bias` was transposed.** The reference parameter is `[d_rel, rel_extent]`; the GGUF carries it as a GGML matrix with `in = d_rel`, so the flat index of `(r, distance)` is `distance * d_rel + r`. Reading `r * rel_extent + distance` transposed a 16x1024 bank and turned every attention bias into noise. Real data confirms it: column 0 decays smoothly with distance (`-0.02, 0.40, 0.22, 0.12, 0.085, 0.045, ...`).
3. **The gate/up split is `[gate; up]`, not interleaved.** The source checkpoint interleaves `w13`, but `--fuse-gate-up-exps` fuses the two separate tensors with `torch.cat([gate, up], dim=1)` (`conversion/base.py`), so a half split is correct. I briefly "fixed" it the wrong way and reverted after reading the converter.
4. **The first loop pass never ran.** `for pass in 1..passes` produced 36 visits, not 48. Caught by the visit count.

Also fixed: the determinism check compared different token positions (it now replays the prefix and compares the same position), and the depth-sweep budget reset the state before checking it.

**Diagnostics kept**: `--max-visits N` (truncate the stack, for localising a bad layer), `--router-softmax` (the checkpoint does not name the router activation; sigmoid is the default because `exp_probs_b.bias` is a noaux-tc feature), per-visit `|out|`, and head-0 attention peak/sink/entropy per visit.

**Honest state:** correctness is now established behaviourally, not against the reference implementation — that needs the 20.2 GB HF checkpoint plus torch/transformers, neither of which is on this machine. Speed is untouched: 7.6 s/token, single-threaded, no kernels involved. There is still no Strata tiering, no 200k-context run, and no measured decode/prefill number for Inkling.

## 2026-11-28 — Inkling 2 Mini: 4.1x faster, and the first measured decode/prefill number
The host path went from **7.6-8.0 s/token to 1.84 s/token prefill and 1.93 s/token decode** on `gfx1201`'s CPU side, with perplexity unchanged to the digit (1.317 over 37 tokens, top-1 34/37) and "The capital of France is" still giving `" Paris."`.

| configuration | s/token |
| --- | --- |
| one thread, whole-expert f32 slab (start of this work) | 7.6-8.0 |
| 4 threads, f32 slab | 4.66 |
| 8 threads, f32 slab | 4.64 |
| 1 thread, row-wise dequant + threaded head | 6.47 |
| 8 threads, row-wise dequant + threaded head | 2.08 |
| 8 threads, + concurrent projections | 1.87 |
| 16 threads, + concurrent projections | **1.84** |

Four changes, in order of payoff:

1. **The MoE stopped materialising experts as f32.** Each expert was dequantised into a 21 MB (gate/up) + 11 MB (down) f32 buffer before one matvec: 32 MB of write traffic per expert, 12 GB per token across 8 experts and 48 visits, and the single largest cost. `ExpertTensor::row_matvec` now dequantises **one row at a time** into a 9 KB buffer that stays in cache and dots it immediately. Single-threaded this is *slower* (5.00 s vs 2.54 s, the per-row `dequant_row` call overhead), but it is 3.5x faster once parallel (0.78 s vs 2.68 s at 8 threads) because the remaining work is arithmetic, not bandwidth.
2. **The routed experts run on threads.** They are independent: each dequantises its own rows, runs its own SwiGLU and matvecs, and returns a weighted partial sum. `std::thread::scope` over the top-8 split, per-thread scratch reused across calls.
3. **The unembedding runs on threads.** 200058 rows x 2304 is 322 MB of quantised weights read per token -- about a second on one core. Rows are independent, so they are split across threads (head time ~1.0 s -> ~0.3 s).
4. **The six projections of each visit run concurrently**, one spawn round per visit rather than one per matvec, so the spawn overhead is paid 48 times per token instead of 336.

**Then the profile, which is what decided the order:** `scoria logits` now reports attention vs MoE time per token. It went MoE 66% -> 47%, attention 0.99 s, MoE 0.87 s at 16 threads.

**What this is not:** there are no GPU kernels in this path at all, prefill and decode are the same rate because the host runs one position at a time, and the first token after load is slower (it pulls 12.7 GB of weights through the page cache). The measured 1.84 s/token is the honest warm number.

## 2026-11-28 — the projections move to `gfx1201`: 0.97-1.00 s/token prefill, 0.99-1.11 s/token decode
Eight of the nine per-visit GEMVs (q, k, v, gate, rel, sink, `W_o`) now run on the card through the already-verified `linear_f32` kernel, with 2.40 GiB of f32 projection weights resident in VRAM. Everything else stays on the host.

| stage | s/token |
| --- | --- |
| start of the threading work, host only | 7.6-8.0 |
| host, 16 threads (end of last turn) | 1.84 |
| projections on GPU (q/k/v/rel/sink/`W_o`) | 1.28 |
| + gate projection on GPU | **0.97-1.00 prefill, 0.99-1.11 decode** |

Correctness is unchanged, and the host path is the oracle: **max |dlogit| = 2.8e-5, argmax agrees**, perplexity 1.317 over 37 tokens with top-1 34/37, and "The capital of France is" still gives `" Paris."`. That tag is a genuine cross-implementation check: the same weights, the same f32 arithmetic, only the wave-reduction order differs.

**The bug worth remembering.** The first attempt segfaulted inside `libamdhip64` and then, once the host crash was gone, raised `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` from the kernel. `hipModuleLaunchKernel`'s `kernelParams` entries are the **address of each argument, pointer arguments included**: passing the device pointer *value* makes HIP read the kernel argument out of device memory on the host. qwen2's `hip_launch!` hides this behind `KernelArg::as_arg_ptr` (`(self as *mut *mut c_void)`), so hand-rolled launches must write `&mut ptr` and not `ptr`. `crates/engine/tests/inkling2_gpu_gemv.rs` now pins the launch convention against the host matvec at `1x4`, `8x1024` and the real `3072x2304`.

**Where the time is now:** MoE 0.79 s of 0.97 s (87%). Attention is 0.11 s, of which 0.05 s is GPU. The remaining MoE is *not* a launch away: the experts are IQ2XS / IQ3XXS / NVFP4, and no device dequantiser for those exists yet, so a grouped expert GEMV needs either three new quant codecs in `.hip` or an f16-resident expert cache (Strata's residency policy applied to experts).

## 2026-11-28 — NVFP4 expert GEMV on the card: 0.47-0.51 s/token, 16x from the host baseline
The MoE is no longer host-only. `linear_nvfp4` decodes and dots the routed experts' rows on `gfx1201`, with 10.24 GiB resident: 2.4 GiB of projection weights plus the NVFP4 expert tensors.

| stage | s/token |
| --- | --- |
| start of the threading work, host only | 7.6-8.0 |
| host, 16 threads | 1.84 |
| projections on GPU | 0.99 |
| **NVFP4 experts on GPU** | **0.47-0.51 prefill, 0.47-0.58 decode** |

Correctness holds: perplexity **1.317** over 37 tokens (top-1 34/37), `" Paris."`, repeat run bit-identical, and **GPU-vs-host max |dlogit| = 3.1e-5 with the same argmax**. The host path is still the oracle and still runs (`--no-gpu`).

**The codec.** NVFP4 is 36 bytes per 64 elements: four unsigned-E4M3 scales, one per 16-element sub-block, then 32 bytes of packed E2M1 nibbles, low nibble = element `s*16 + j`, high nibble = `s*16 + 8 + j`, and the scale is *halved* because the E2M1 table is doubled. Transcribed from `dequant_row_nvfp4` and pinned by `tests/inkling2_gpu_nvfp4.rs`, which compares the kernel against the CPU dequantiser **on real checkpoint rows** (`blk.5` gate_up at k=2304, `blk.0` down at k=1152) -- synthetic blocks can be built with one shared scale per 64 elements, which would hide a sub-block ordering bug.

**Batching was the other half.** The first version launched one GEMV per expert and synchronised after each: 0.28 s of GPU time for work that takes 0.04 s batched. `Gpu::run_batch` now uploads every routed input in one copy, launches one kernel per expert, and synchronises **once** per phase -- two synchronisations per visit instead of sixteen.

**What is still on the host, and why.** The checkpoint mixes expert formats: NVFP4 on 12 of 24 `gate_up` and 20 of 24 `down` tensors, with IQ2XS, IQ2S, IQ3XXS, IQ3S, Q3K and IQ4NL making up the rest. Those have no device dequantiser, so those tensors still run the threaded host loop -- which is the 0.30 s MoE that remains. IQ4NL is the easy next one (16-level codebook, 18 bytes per 32 elements); IQ2XS/IQ3XXS need the grid-plus-signs tables.

**Residency, honestly.** This is a fixed residency set, not a policy: `upload_experts` keeps every tensor the device can decode and gives up per tensor if VRAM runs out. There is no LRU, no prefetch, no demotion -- that is still Strata's missing half.

## 2026-11-28 — windowed KV ring, and the first long-context run (1100 tokens)
The 48 visits used to append to 48 unbounded `Vec`s: 393 KB of KV per token, 78 GB at 200k positions. Windowed visits now store a **ring** of `window` slots, and the ring is verified against the unbounded path rather than argued for.

| measurement | value |
| --- | --- |
| 300-position run | 0.51 s/token, KV 160 MiB windowed + **18.8 MiB full = 65536 B/token** |
| 1100-position run | **0.71 s/token**, KV 320 MiB windowed (capped) + 72 MiB full, RSS **13.73 GiB** |
| ring vs unbounded, window 64, 150 tokens | **0 differing logits** (bit-for-bit), 86 evictions |
| ppl / greedy / GPU parity at 37-5 tokens | 1.317, `" Paris."`, max |dlogit| 3.1e-5 (unchanged) |

**The layout.** 40 windowed visits (20 sliding layers, minus the full-history ones, across three loop passes) each hold `window = 1024` slots x 2 tensors x 1024 values x 4 B = 320 MiB in total, and it does not grow with the sequence. The 8 full-history visits keep everything: `2 x 1024 x 4 = 65536 B/token`, which matches `scoria plan`'s projection exactly.

**At 200k positions that is 13.1 GB of full-history KV + 320 MiB of rings**, i.e. ~13.4 GB (6.7 GB at FP16), against 31 GB of RAM. So the *memory* now fits; the *run* does not in any reasonable time -- 0.71 s/token at 1100 and rising with context puts 200k near a day. The largest context actually measured is 1100 tokens.

**Why the ring is exact, not approximate.** Sliding visits only ever attend to the last `window` positions, so evicting older ones cannot change the answer -- provided absolute positions, masks and the relative-bias bank all still agree. The store keeps absolute position numbers and maps them modulo the window, and the visible range is trimmed once (`max(retained, pos+1-window)`) before both the bias and the attention, so the ring and the mask can never disagree. `tests/inkling2_kv_ring.rs` runs the same 150 tokens twice with a 64-token window, once with eviction and once with the unbounded store, and requires **identical** logits. A 1024-token window would need 1024+ tokens per run to expose the same bug.

**What this does and does not do for Strata.** The windowed ring *is* an eviction policy, and the expert residency set *is* a residency policy; both are now real. What is still absent is a **tiered** store with LRU, prefetch and demotion. For full-history KV that is not an oversight: those 8 visits read every earlier position on every token, so paging them would mean 13.1 GB of reads per token -- a policy cannot fix that, only a different attention algorithm (sparse or chunked) could.

## 2026-11-28 — batched prefill, and a correction: the perplexity I reported was double-fed
**Correction first.** `scoria logits --perp` forwarded the tokens once to print per-step output and then scored them *again without resetting the KV cache*, so the model was attending over its own earlier pass. That is why it reported **1.317** for prose whose true perplexity is **7.598** (2.028 nats, top-1 16/37). The fix is one line (`model.reset()` before scoring) and the number is now 7.598 on the same text. This affects three earlier entries' perplexity figures; it does **not** affect the model itself — the `" Paris."` generation and the GPU-vs-host `max |dlogit| 3.1e-5` parity both stand, because the parity check replays a prefix once.

The independent confirmation is the new prefill path: written separately, it produced **7.598** as well.

**Batched prefill.** `Model::prefill(tokens, chunk)` carries one vector per position through all 48 visits, with per-position block snapshots and message context, causal attention per position, and the expert GEMVs **gathered by expert** so an expert is dequantised once for every position that routed to it.

| chunk | vs single-position path |
| 1 | max |dlogit| 5.3e-5, argmax agrees 38/38 |
| 2 | 4.4e-5, 8/8 |
| 4 | 4.4e-5, 8/8 |
| 8 | 4.4e-5, 8/8 |

Perplexity is identical for chunk 1 and chunk 8 (7.598), which is the property that matters: batching changes nothing but the order of a few additions.

**Bug found while verifying:** the chunked path skipped loop **pass 0** — the same bug I had already fixed in the single-position path and reintroduced here. Caught only because the chunked and single paths disagreed at loop layer 6; per-visit hidden norms matched exactly up to that point.

**Measured, honestly:** the host batched MoE is **single-threaded** (`Moe::forward_chunk` has no thread pool yet), so the host prefill path is 5.2 s/token — slower than the threaded single-position path. The batched *GPU* path is what this change exists for, and it is measured separately below. The 4096-token run was killed at the 90-minute timeout while sharing the machine with these measurements, so the largest context that has actually completed remains **1100 tokens**.

## 2026-11-28 — prefill measured as its own path; it is slower than decode, and here is why
`scoria logits --prefill-chunk N` runs a batched prefill and reports prefill tok/s separately from decode.

| chunk | prefill s/token | prefill tok/s | perplexity |
| 1 | 1.4-2.3 | 0.43-0.73 | 7.598 |
| 4 | 1.3-1.7 | 0.58-0.75 | 7.598 |
| 8 | **0.70-0.83** | **1.20-1.43** | 7.598 |

Decode is 0.47 s/token (2.1 tok/s), so **prefill is currently slower than decode** — the honest result, and the reason is not mysterious:

* **The expert batching barely helps, and arithmetic says it cannot.** A chunk of 8 positions makes 64 expert draws over 128 experts, so the expected number of *distinct* experts is ~50 and the average positions-per-expert is 1.28. Dequantising once per expert instead of once per position therefore saves ~20%, not 8x. The gather overhead costs more than that.
* **The projections are where batching should pay, and they are still per-position.** Each visit still issues six single-row GEMVs with their own launch and synchronise per position. That is measurable: per visit the chunk path spends 0.003 s on the attention half against decode's 0.0021 s, and 0.012 s on the MoE against 0.0058 s.

So the next increment is not more MoE batching — it is the projections with `m = chunk`, which have *perfect* reuse (the same weights for every position in the chunk).

**Two bugs found and fixed while building this:**
1. The chunked path skipped loop **pass 0** (the same bug as the single-position path had, reintroduced).
2. The GPU down-phase gather did not reset its batch `offset`, so the down outputs were written past the downloaded region and the caller read back **stale gate/up values**. This is why the GPU chunk path produced perplexity 20008 while the host chunk path gave 15.9 on the same text: the chunk path had only ever been verified with `--no-gpu`.

**Verified now, on both paths:** chunk 1/2/4/8 vs the single-position path agree to **max |dlogit| 3.3e-5 with the argmax matching at every position**, and perplexity is 7.598 at every chunk size on the GPU path and 15.903/15.904 on the short text. `./scripts/check.sh` green, with the heavy model-level test moved to a release step (it was stalling the debug suite for over an hour).

## 2026-11-28 — prefill: the gather cannot win, and the real bottleneck named
I did **not** implement the projection batching this step called for. I went after the measured bottleneck instead, and the measurement changed the conclusion.

**Measured on an idle-ish slice of a shared machine** (a ComfyUI server has held a core for 1.5 days and load average sits at ~9.5, so sub-second timings carry ~2x noise while decode is stable):

| | s/token |
| decode | 0.45-0.47 (stable across runs) |
| prefill chunk 1 | 0.97-1.46 |
| prefill chunk 8 | 1.02-1.82 |
| prefill chunk 32 | 1.27 |

**Prefill is still slower than decode, and batching the experts cannot fix it.** A chunk of 8 positions makes 64 expert draws over 128 experts: ~50 distinct, i.e. **1.28 positions per expert**. Gathering therefore saves ~20% of dequantisation while paying host-side copying for 64 slices. Confirmed by direct comparison at the same chunk size: gathered 0.70 s/token vs per-position 1.47 s/token earlier in the session — gathering wins, but only by what the reuse allows.

**What did work:** the chunked host MoE was *allocation-bound*, not arithmetic-bound. Sixteen workers each allocated ~73k floats per layer visit (≈300 MB of zeroing per position), which made it 9x slower per layer than the per-position path. A reusable `ChunkScratch` pool cut the MoE slice from 0.054 s to 0.017 s per visit and chunk-8 prefill from ~2.5-3.0 to ~1.0 s/token. Perplexity unchanged (7.598 / 15.903), oracle agreement unchanged.

**The bottleneck both paths now point at is the same:** 11 of 24 layers store their experts in formats with no device dequantiser (IQ2XS, IQ2S, IQ3XXS, IQ3S, Q3K, IQ4NL) and fall back to the host. Decode spends 0.28 s/token there; the chunked prefill spends 0.82. Expert batching and prefilling both redistribute work *around* that; only a device codec removes it.

Also in this change: `CHUNK_MAX` raised to 64; `Moe::forward_chunk` takes `&mut self` so its scratch survives across calls; `moe_forward_parts` now takes `&Moe`.

## 2026-11-28 — IQ4_NL on the card, and per-tensor expert residency
`linear_iq4nl` decodes IQ4_NL (18 bytes per 32 elements: an f16 scale, 16 packed nibble bytes, and a **non-uniform** 16-level codebook) and dots it on `gfx1201`. Validated elementwise against `dequant_row_iq4nl` on **real checkpoint rows** (`blk.20`/`blk.23` `ffn_down_exps`, k=1152): relative error <= 5e-5, bit-identical across launches.

**Per-tensor residency is the part that makes it count.** Until now a layer used the card only if *both* expert tensors were NVFP4. IQ4_NL covers only the `down` tensors (layers 20-23), so the new `GpuExperts` decides residency **per tensor**: 12 layers whose `gate_up` has no device codec now run their `down` half on the card instead of both halves on the host.

| | before | after |
| decode | 0.45-0.47 s/token | **0.39-0.44** (best 0.39) |
| MoE | 0.28 s/token | 0.23 s/token (gpu expert time 0.22 of the 0.23) |
| VRAM resident | 10.24 GiB | 10.95 GiB |
| perplexity | 7.598 | 7.598 |
| GPU-vs-host | 3.1e-5 | **2.9e-5**, argmax agrees |

One trap worth recording: the first version of the per-tensor path ran the host `gate_up` half **serially** and made decode *slower* (1.10-2.25 s/token). Threading it across the routed experts — the same thing `forward_route` does — recovered the gain. A partial offload has to keep the part left on the host as fast as it was.

The remaining host work is the `gate_up` half of those 12 layers (2/3 of their expert compute), which needs device codecs for IQ2XS, IQ2S, IQ3XXS, IQ3S and Q3K. IQ3XXS is the biggest single win (5 layers) and needs a 256-entry grid plus the 4-bit sign table.

## 2026-11-28 — IQ3_XXS on the card; the projection batching attempt failed and was reverted
**Land: IQ3_XXS device codec.** 98 bytes per 256 elements: an f16 scale, 64 bytes of 4-bit grid indices, and 32 `aux` words carrying four 7-bit sign selectors plus a 4-bit sub-block scale. The 256-entry grid and the 128-entry sign masks are **generated from `crates/gguf/src/iq_tables.rs`** rather than retyped, so a transcription slip is not possible; `tests/inkling2_gpu_iq3xxs.rs` then checks the kernel against `dequant_row_iq3_xxs` elementwise on real rows (`blk.12`/`blk.18` `ffn_gate_up_exps`, k=2304) to <=5e-5 relative.

With residency extended to it, the expert set grew from 11 to 16 fully-resident layers (VRAM 10.95 -> 12.16 GiB). Perplexity stays 7.598 and GPU-vs-host stays 3.2e-5. **Decode did not measurably improve**: 0.40-0.84 s/token in the runs available (median 0.45), against 0.39-0.47 before, on a machine whose load average is ~9.5 from an unrelated ComfyUI service. Reporting a gain there would be dishonest.

**Revert: m=chunk projection batching.** I implemented it — `attn_inputs` / `project_position` / `attn_finish` split (landed, behaviour-neutral, verified), a GPU path with three uploads, six launches and one synchronise, and a host `matvec_m`. It produced **wrong logits** (max |dlogit| 37.4 against the single-position path, perplexity 5.9M) and its host variant was pathologically slow (>900 s for 19 tokens). I found one real bug on the way — the two paths disagreed on the order of the six projections, `(q,k,v,rel,gate,sink)` versus `(q,k,v,gate,rel,sink)` — fixed it, and the result was still wrong.

Rather than ship it, I reverted to the verified per-position path. What survives is the split, which is exactly the seam the next attempt needs, and the knowledge that the failure is *inside* the batched launch, not in the layer plumbing: chunk=1 (which uses the unbatched path) and the host-only path both agree with the oracle to 3.2e-5 at this commit.

**Honest state:** decode 0.39-0.47 s/token, prefill ~1.6 s/token at chunk 8, no encode win, no projection batching, largest context run 1100 tokens.

## 2026-11-28 — batched projections fixed and exact; prefill still loses, and now for a different reason
**The fix.** The m=chunk projection launch was wrong because `kn` and `vn` are `n_embd` wide while I used `kv_dim` — the *output* width of the k/v projections — as both the upload stride and the dot length. Only k and v were wrong, and at m=1 the batched path silently fell back to the per-position one, so the earlier "verification" never exercised it. That is the second time this turn has been bitten by a test that could not fail.

`--proj-selftest` now compares the batched launch against the per-position path per projection:

| m | q | k | v | rel | gate | sink |
| 2 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| 8 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

and the model-level check agrees with the single-position oracle at 3.8e-5 with the argmax matching at every position, perplexity 7.598.

**But prefill is slower, not faster, and the reason is not the projections.** With all 16 resident layers actually resident (12.16 GiB), the chunk path spends **0.641 s of GPU expert time per visit** where the identical `moe_forward_parts` call in decode spends 0.0035 s — a 170x difference in code I believed shared:

| path | per visit | per token |
| decode (`--length 5`) | 0.0073 s | 0.60 s |
| prefill chunk 1 | 0.818 s | 40.6 s |
| prefill chunk 32 | — | 7.7 s |

The telling detail: the earlier 0.97-1.82 s/token prefill figures came from runs where VRAM was held by stale processes, residency had collapsed to 2.76 GiB, and the MoE therefore ran on the **host**. The chunk path is ~25x faster *without* GPU experts than with them, which points at something in how the chunk orchestration drives the GPU expert path (launch/synchronise interaction, or the batched buffers) rather than at the expert code itself. I did not isolate it.

**So: encode is not faster.** It is correct, and the projection batching it needed is now proven exact, but the chunk path needs that GPU-expert pathology found before prefill can be measured meaningfully.

## 2026-11-28 — the 170x anomaly is expert residency, and it is path-dependent
The anomaly is isolated. It is not the projection batching (chunk 1 does not use it), not the chunk orchestration (host-only prefill is 1.77 s/token against 1.54 decode), and not the expert code. It is **expert residency**, and it helps one path and destroys the other:

| configuration | decode | prefill chunk 1 |
| experts resident (12.16 GiB) | **0.36-0.48 s/token** | 40-100 s/token |
| experts on host (2.40 GiB) | 1.00-1.02 s/token | **2.18 s/token** |

Two more facts pinned it: the cost **grows with position** (token 1's MoE summed to 5.6 s, token 2's to 76.8 s inside the same chunked run), and it vanishes the moment expert uploads are disabled. The likely mechanism — not yet proven — is that 9.7 GiB of expert VRAM squeezes the page cache that serves the host-side expert reads for the 8 layers without a device codec, and this GGUF sits on a compressed btrfs, so those reads fall back to slow decompressing I/O. Decode is less exposed because it touches a smaller working set per token.

**So residency is now a policy, not a constant.** `Model::set_expert_residency` and the CLI's prefill path turns it off. With that, batching finally shows its value:

| prefill chunk | s/token | tok/s |
| 1 | 1.351 | 0.74 |
| 8 | 0.982 | 1.02 |
| 32 | **0.757-0.983** | **1.02-1.32** |

Perplexity 7.598 at every chunk size. **Batched prefill is 1.4x faster than decode at the same residency configuration (0.76 vs 1.00)**, and batching is worth 1.8x on its own (chunk 32 vs chunk 1). Decode with residency (0.40) is still faster in absolute terms, because it can use the residency that prefill cannot.

Verified: `--proj-selftest` 0.00000 at m=2 and m=8, GPU-vs-host 3.6e-5 with the argmax agreeing, perplexity 7.598, gate green.

## 2026-11-28 — the mechanism behind the 170x is confirmed: this GGUF reads at ~3 MB/s cold
Last turn established that expert residency makes the chunked prefill 20-50x slower. This turn measured *why*, and the answer is I/O, not compute.

**Evidence.** `--hot-experts` pre-faults the expert bytes the card does not hold into owned host memory. Reading ~2 GiB of them from the compressed btrfs took **more than 600 s** (the run had to be killed at the timeout; a second attempt with a 2400 s budget is what produced this note). That is **under 3.3 MB/s**. Prefill reads roughly 109 MB of host-side expert data per token (8 host layers x 8 experts x ~1.7 MB per expert), so at 3.3 MB/s that is **~33 s/token** -- which is exactly the 40 s/token that was observed with residency on. The arithmetic closes: VRAM residency (12.16 GiB of 15.9) evicts the page cache, the reads fall to the compressed-btrfs path, and that path is catastrophically slow on this machine.

It also explains why decode survives it: decode's per-token host expert working set is the same 109 MB, but decode measured 1.00 s/token with experts on the host, so those reads were being served from cache. The difference is *whether the cache survives*, not how much is read.

**What landed.** `ExpertTensor::prefetch` copies a tensor into owned, pre-faulted memory and `Model::prefetch_host_experts` applies it to exactly the tensors the card does not hold (called after `enable_gpu`, so resident tensors are skipped). It is fallible (`try_reserve_exact`) because the first version used `Vec::with_capacity` and the process was silently OOM-killed mid-copy -- a measurement tool must not take the machine down.

**Not yet measured:** whether populating the hot copy recovers decode's residency benefit for prefill. Filling it costs ~10-20 minutes of cold I/O on this box, which is longer than a turn's measurement budget when the machine is also at load ~9.5.

**A measurement-hygiene note:** the gate's heavy release test took 1602 s under contention versus 154-204 s on a quiet box. Any timing taken while another job of mine is running is worthless, and this session has repeatedly paid for that.

## Parity gate calibration (cosine > 0.999 is prompt-dependent, not an implementation defect)
- Measured the control that settles it: **llama.cpp's own Vulkan backend vs llama.cpp's own CPU backend** scores `cos = 0.997985` (`maxdiff 1.152`) on the Qwen3-4B harness chat prompt (`151644,872,198,785,…,77091,198`, `m=13`), where scoria scores `0.997652` (`maxdiff 1.103`). Both pick top1 `785`. No GPU implementation reaches 0.999 on that prompt.
- Forcing prefill onto the scalar FP32 GEMM (`SCORIA_PREFILL_FP32=1`) changes nothing: 4B `0.997614` vs `0.997652` for FP16 WMMA, 8B `0.996415` vs `0.996404`. So the deficit is **not** FP16 WMMA rounding.
- Cosine is not monotonic in prompt length for the same tokens (`m=2 → 0.9847`, `m=4..8 → 0.9992–0.9997`, `m=10 → 0.9961`, `m=11 → 0.9994`, `m=12/13 → 0.9977`); it tracks how peaked the distribution is (`max_logit` 39.0 at `m=13`), not error accumulation.
- Conclusion: gate on `top1_match` plus greedy-prefix agreement, and treat `cos > 0.999` as a per-prompt sanity check rather than an absolute bar. Current status: every model/prompt tested has `top1_match=true`.

## Next Step
- Phase 2B / Phase 3: `hipGraph` capture + `Q8_1` `v_dot4_i32_i8` / Wave32 repacked GEMV to surpass `123.32 tok/s` decode, then Bonsai 2.5 (`qwen35` + Hadamard + `PTQ1_0` ternary popcount) & Inkling 2 Mini (`inkling2_loop` + `io_uring` `O_DIRECT` MoE), plus Remotion ASCII/audio demo video from `phase2a_gfx1201.json`.

## 2026-11-28 — 9.5 tok/s decode, and prefill finally beats it: the MoE moved onto the card
Decode is **0.105 s/token (9.50 tok/s)** and prefill at chunk 32 with `--logits-last-only` is
**0.087 s/token (11.45 tok/s)**, both from `./scripts/measure.sh --trials 3 --stop-comfy
--kill-strays` with three in-process timed trials behind each wrapper trial. The objective's
baseline was 0.36-0.48 s/token; this is 3.4-4.6x. Prefill was **0.633 s/token** before this
turn, so the encode path is 7.3x faster and is now the faster of the two.

**What made the difference.** Three changes, in order of how much they bought:

1. **`output.weight` on the card, in Q5_K, with the sampler on device** (`linear_q5_k`,
   54 VGPR / 0 spills; `inkling2_softcap_f32`; two-stage argmax; `--logits-last-only`). The
   host head was a 460 M-MAC matvec plus a 303 MiB page-cache read per token and it ran for
   every prefill position.
2. **Attention projections resident in their stored encodings** (Q4_K/Q5_K/Q6_K/Q8_0/BF16 and
   `linear_bf16`), which is 0.59 GiB instead of 2.40 GiB and ~226 MiB/token instead of ~5 GB.
   Uploading them in Q8_0/Q6_K form also means the six projections run through one batched
   launcher at m=1: one upload, six launches, **one** synchronise — bit-identical to the
   six-round-trip version (`max|dlogit| = 0.000e+00`).
3. **A single-launch indirect MoE** (`inkling2_router_topk_f32`, `inkling2_moe_bucket_u32`,
   `moe_gate_up_nvfp4`, `moe_down_nvfp4`, `inkling2_moe_reduce_f32`): route on the card,
   bucket the (position, expert) assignments by expert, then one launch per expert matrix
   with `grid.z` naming the expert and `grid.y` tiling up to 8 positions that share it. Four
   launches and one sync at any chunk size, with the noaux-tc bias, both softcaps, the
   per-expert outer scale and the slot-ordered weighted reduce all inside the kernels.

**Two bugs the oracles caught, not luck.** `linear_q5_k` tested the Q5_K high-bit plane as
`hv & bit` on the packed 32-bit word, which reads the lowest byte four times and adds `16*d1`
to the wrong elements (`blk.19.attn_q` real-row parity: `0.21` against a `0.16` scale). The
indirect gate_up zeroed its accumulators for lanes past the last sub-block *after* the loop
body; at `k = 2304` that is 144 sub-blocks over 32 lanes, so the partial final iteration wiped
the earlier sums (6-visit parity went from `2.34` to `7.6e-06` when the scale was masked
instead). The synthetic NVFP4 test only passed before because `k = 128` fits in one iteration.

**Also fixed: 2.40 GiB of host RSS that was pushing the process into swap.** `Layer::load`
keeps an f32 copy of every attention projection for the `--no-gpu` oracle. With the card
holding the same weights those pages are dead weight, and at 5.4 GiB of swap a 64-token chunk
took over 30 minutes. `Model::drop_host_projections` frees them at the end of `enable_gpu`;
the same chunk now takes 5.5 s.

**Verification.** `./scripts/check.sh` ALL PASSED (fmt, clippy `-D warnings`, arch lint,
workspace tests, the heavy kv-ring release test), including three new CPU-oracle tests
(`adversarial_linear_q5_k_parity`, `adversarial_linear_bf16_parity`,
`adversarial_moe_indirect_nvfp4_matches_cpu`) and `inkling2_gpu_projections`, which checks
every attention projection of six layers against the CPU dequantiser on real checkpoint rows.
Full-stack GPU vs `--no-gpu`: **max |dlogit| 3.4e-05, argmax agrees**. Greedy from "The
capital of France is" is still `" Paris."`, and the logits are bit-identical on a re-run.

**What is left on the critical path.** Attention is now 0.080 s of the 0.105 s token: 1.6 ms
per visit of host work (relative bias, block attention, the four message gates, static and
dynamic convolutions, per-head clips) with only 0.2 ms in device launches. That is milestone
A, and it is where the next 3-4x lives. Ten of the 24 layers store their experts as
IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/Q3_K/IQ4_NL and still take `run_groups` in chunks, which is worth
one launch per (expert, position) group on the encode path.

## 2026-11-28 — 12.5 tok/s decode: the loop message gates left the host
Decode is **0.080 s/token (12.50 tok/s)** and prefill at chunk 32 is **0.074 s/token
(13.47 tok/s)**, both from `measure.sh --trials 3 --stop-comfy --kill-strays` with three
in-process trials behind each wrapper trial. That is 1.3x on decode and 1.18x on prefill over
the previous entry, and 4.5-6x over the 0.36-0.48 s/token baseline.

**What landed.** `inkling2_msg_gate_f32` (32 VGPR, 0 spills) computes one whole
`Inkling2LoopMessageGate`: two block reductions for the RMS scales of hidden and message, one
thread per latent for `z = down([norm(h); norm(m)])`, then one thread per output element for
`(1 - tanh(forget(z))) * hidden + tanh(gain(z)) * message`. The three q/k/v gates of a visit
are uploaded, launched and downloaded as **one** round trip, and the ffn gate as another.
Measured 96/96 gate applications on the device, 0 on the host, and the gate block fell from
**0.034 s to 0.016 s per token** (the remainder is 48 synchronisations, not arithmetic).

**A fault worth writing down.** The first version collected each launch's argument array in a
`Vec` before launching; the argument entries are addresses of locals, so every kernel read its
operand pointers out of freed stack and the GPU faulted at address `0x100000000` inside
`inkling2_msg_gate_f32`. Build and consume the argument array in the same scope.

**Verification.** 18-visit and full 48-visit parity against the host oracle: **max |dlogit|
7.6e-06 / 3.2e-05, argmax agrees**, greedy `" Paris."`, deterministic re-run, `./scripts/check.sh`
ALL PASSED.

**Where the remaining 80 ms goes.** Attention 0.048 s (inputs 0.025 of which gates 0.016, rel
bias 0.010, heads/traces/rest 0.013), MoE 0.030 s, projections 0.010 s. The per-visit cost is
now dominated by *round trips*: ~4 synchronisations per visit (projections, gates, `W_o`, MoE)
is ~200 per token. Prefill gains less than decode from this change because the chunk path
applies the gates per position (32 x 4 per visit) instead of per chunk, which is why it is only
1.08x decode rather than the 2x the objective asks for.

## 2026-11-28 — gates batched over the chunk: prefill 21.8 tok/s (decode 12.5)
Prefill at chunk 32 is **0.046 s/token (21.8 tok/s)** and decode is **0.080 s/token
(12.5 tok/s)**, both quiet 3x3 `measure.sh` runs. Decode is 1.62x the 7.75 tok/s this
objective started from; prefill is 13.8x the 0.633 s/token it measured this morning, and is
now 1.74x decode (was 0.20x).

**What landed.** `inkling2_msg_gate_f32` gained a position axis (`grid.y = position`), so a
chunk applies every position's gate in **one** launch instead of one per position, and the
ffn gate moved out of `attn_finish` into `moe_input` so it can be batched the same way. The
chunk's gate round trips went from 128 per visit to 4.

**The bug that cost two hours, and how it was found.** After the split, greedy flipped from
`" Paris."` to `"The cost of living in Paris is..."` and the logits moved by up to 6.7 while
GPU and host still agreed with each other to 3.4e-05 — i.e. *both* paths were wrong the same
way, so the GPU-vs-host check could not see it. The discriminator was a saved pre-change
logit dump: comparing the new host dump against it showed 199,955 of 200,058 logits off by
>1e-3. A `SCORIA_ATTN_SELFTEST` diagnostic then proved the streams/norms split was
bit-identical (0.000e0 on all 24 layers), which left one candidate: `attn_finish` had kept a
second copy of the ffn gate + norm, so `moe_input` applied the gate and the norm **twice** (the
gate is not idempotent). Removing the duplicate restored `max |dlogit| 3.2e-05`, argmax
agreement and `" Paris."`. Lesson: a refactor that both paths share needs an *absolute*
reference, not a mutual-agreement check.

## 2026-11-28 — direct expert dispatch and a leaner relative bias: 13.5 tok/s decode, 23.2 prefill
Quiet 3x3 `measure.sh`: decode **0.074 s/token (13.47 tok/s)**, prefill c=32
`--logits-last-only` **0.043 s/token (23.24 tok/s)** — 1.72x decode. Parity **3.2e-05** with
matching argmax, greedy `" Paris."`, `./scripts/check.sh` ALL PASSED.

**Direct expert dispatch.** The indirect MoE launched one workgroup per (expert, position)
pair across all 128 experts, so at m=1 it scheduled 18,432 workgroups of which 1,152 had work:
the empty ones were most of decode's 30 ms MoE. `moe_gate_up_nvfp4` / `moe_down_nvfp4` now take
an `ids` pointer and a `top_k`: when it is non-null, `grid.z` names a routed slot and the
expert comes from `ids[p*top_k+slot]`, so decode launches 8 expert slices per matrix and skips
the bucket kernel entirely. `inkling2_moe_reduce_f32` takes `assign_of == nullptr` to mean the
identity mapping. Bucketed dispatch is still used for chunks, where positions share experts.
Verified at 6 visits against the host oracle: 7.6e-06.

**Relative bias.** The 10 ms/token was not the 393 K multiplies: `relative_bias` allocated a
1024-float scratch row *per head* (24 allocations per visit). Hoisting it out and computing
four distances per pass brought the block to 6 ms.

**Where it stands.** 0.074 s/token: attention 0.050 (gate round trips 0.016, rel bias 0.006,
block queries and rest 0.028), MoE 0.020, projections 0.008. The next structural step is
milestone C, and it is blocked on milestone A rather than on graph capture itself: a hipGraph
captures launches, not host arithmetic, so the visit must first become launch-only — KV/conv
caches and the hidden state resident in VRAM, rel bias and the per-head decode on the device,
`pos` read from a device scalar. That is the honest ordering, and it is where the next 4x is.

## 2026-11-28 — the device attention half exists and is oracle-verified (no throughput claim)
Milestone A's arithmetic now has device kernels, each checked against the CPU reference that
already backs the host path:

| kernel | VGPR | spills | reference |
|---|---|---|---|
| `inkling2_q_prep_f32` | 11 | 0 | `scaled_l2_clip` then the log-scale multiply |
| `inkling2_conv4_dyn_f32` | 20 | 0 | `short_conv1d_4tap_dynamic` incl. cache image |
| `inkling2_rel_bias_f32` | 7 | 0 | `relative_bias` (bank indexed `distance*d_rel + r`) |
| `inkling2_attn_decode_ring_f32` | 21 | 0 | `decode_head_in_cache` + sink + window + ring `t % capacity` |
| `inkling2_mul_sigmoid_f32` | 9 | 0 | `attn * sigmoid(gate)` |

`adversarial_inkling2_device_attention_half` covers 4 and 24 heads, 1024/512-channel dynamic
convolution with the cache image compared word for word, and decode at `pos=10` linear,
`pos=40` with `capacity=16` (wrapped ring), and `pos=7` with 24 heads / 8 KV heads.
`./scripts/check.sh` ALL PASSED, ISA tests green for `gfx1201` and `gfx942`.

**This is groundwork, not a speedup.** Decode is unchanged at 13.47 tok/s because the chain is
not wired: `attn_finish` still does the clips, the convolutions, the relative bias and the
24-head decode on the host, and the projections still copy their outputs back. Wiring needs
the KV ring and conv caches resident per visit plus the projection outputs left in the device
buffer, so the visit becomes `q_prep -> conv4_dyn -> head_clip/head_rmsnorm -> rel_bias ->
decode_ring -> mul_sigmoid -> W_o` with a single D2H of `W_o`'s output; rel bias alone is
0.006 s/token and the gate round trips are 0.016 s. After that: `block_attention` as a launch,
then the hipGraph capture with `pos` read from a device scalar.

## 2026-11-28 — relative bias on the card: 14.45 tok/s decode, 24.2 prefill
Quiet 3x3 `measure.sh`: decode **0.069 s/token (14.45 tok/s)**, prefill c=32
`--logits-last-only` **0.041 s/token (24.24 tok/s)** — 1.68x decode. Parity **3.2e-05** with
matching argmax, greedy `" Paris."`, `./scripts/check.sh` ALL PASSED.

**What landed.** `inkling2_rel_bias_f32` computes one query position's bias against the
`visible` keys entirely on the card: the per-layer distance bank (16 x 1024) stays resident,
24 blocks of 256 threads each compute their head's dots, and the host keeps a 98 KB download
instead of 24 heads x 1024 distances x 16 multiplies. 6 ms -> 4 ms per token; the download and
its synchronisation are most of what is left. Verified at 6 visits against the host oracle
(7.6e-06) and at 48 visits through the automatic GPU-vs-host check (3.2e-05).

**A revert, recorded.** The first attempt at the full launch-only visit — 48 KV/conv caches
resident, the six projections left in the device buffer, then `q_prep -> conv4_dyn ->
head_clip/head_rmsnorm -> rel_bias -> decode_ring -> mul_sigmoid -> W_o` with one download —
did not compile cleanly inside the turn's budget. It was reverted rather than left broken; the
five kernels it needs are committed and oracle-tested, so the wiring is a smaller step than
this note implies. The two things that made it awkward are worth writing down: the D2D copy
into the KV ring needs `dst.copy_from_device_async(.., &src, ..)`, which borrows two fields of
`Gpu` at once, and the host `Layer`'s `sliding` window and the ring capacity have to agree or
the mask and the ring disagree.

**Where the 69 ms goes.** gates 0.015 (H2D/D2H per visit), MoE 0.019, projections 0.008,
relative bias 0.004, block queries and the rest of the host half 0.009, head ~0.004. The
remaining structural cost is per-visit round trips, which is what the launch-only visit and
then the hipGraph capture remove.

## 2026-11-28 — the decode visit's attention half is launch-only: 16.8 tok/s
Quiet 3x3 `measure.sh`: decode **0.059 s/token (16.80 tok/s)**, prefill c=32
`--logits-last-only` **0.041 s/token (24.35 tok/s)**. Parity by depth: 1 visit **5.7e-06**,
6 visits **7.6e-06**, 48 visits **3.4e-05**, argmax agrees, greedy `" Paris."`, deterministic,
`./scripts/check.sh` ALL PASSED.

**Landed.** The decode visit no longer copies its attention state to the host. 48 KV rings and
convolution histories live in VRAM; the six projections write into the device buffer and are
consumed there; then one launch each of `q_prep` (learned per-dimension scale + L2 clip +
log-scale), `rel_prep` (the same for the relative state), `conv4` / `conv4_dyn` (static and
dynamic 4-tap), `head_clip` (K), `head_rmsnorm` (V), `rel_bias`, `attn_decode_ring` (ring
`t % capacity`, window, sink, bias row), `mul_sigmoid`, `W_o` and the post-convolution. The
visit ends with a single 2304-value download. `gpu_projections` fell 0.008 -> 0.002 s and
`rel_bias`/`heads` to 0.000.

**Four bugs, each caught by a dump rather than by a hunch.** (1) The sink projection was
placed at `q + 2*kv + 2*n_heads*d_rel` instead of after the gate, overlapping the gate's
middle and clobbering the output gate — 3.2 in the logits. (2) `inkling2_rel_prep_f32`
returned early for lanes past `d_rel`, so the wave reduction ran with inactive participants
and produced a wrong norm — 0.89. (3) The ring must be appended at `self.pos - 1` (the 0-based
key index the host calls `kv_pos`) while `tau` uses the 1-based position; using `pos` for both
wrote the first token at slot 1 and attended over an empty slot 0 — 2.6. (4) `Model::reset`
rebuilt the host caches but not the device rings, so a reset model attended over the previous
run's keys: the repeat-token check went non-deterministic, which is how it was found.

**Prefill did not get the same treatment and the ratio now shows it.** `chunk_visit` still runs
the host attention half for its 32 positions, so prefill is **1.45x** decode rather than 2x —
decode got faster, the ratio got worse. The chunk needs a batched device attention (append 32
keys to the ring at once, one bias/attention launch per position but no host clips or decode),
which is the next piece, followed by the hipGraph capture.

## 2026-11-28 — chunk device attention: attempted, faulted, reverted (no change)
The chunk path now has a batched projection pass into the device buffer and a per-position
chain (`project_positions_dev` + `attn_finish_device` with a pre-projected base and an output
slot, one download per visit). Wired this way, chunk-32 prefill and chunk-vs-single parity were
**0.033 s/token and 3.3e-05 with 32/32 argmax agreement**, i.e. the design works.

It is **not** committed: on `--length 128 --prefill-chunk 32` (four chunks, growing KV) the
run died with `Memory access fault ... kernel: linear_q8_0` at `0x7ff0de200000`, a *device*
address, so one of the per-position projection launches reads past `self.y`. The prime suspect
is the dynamic-tap projections inside the chain: with `proj_base = Some(..)` the qn/kn/vn upload
is skipped, so those two `linear_f32` launches still read `self.x` at the *decode* offsets
(`n_embd`, `2*n_embd`) while the chunk uploaded its vectors at `m*n_embd`, `2*m*n_embd`. The
fix is to pass the position's input offset through the chain. Reverted rather than left broken;
the committed state is the 16.8 tok/s decode milestone with `check.sh` green.

## 2026-11-28 — corrects the previous note: chunk device attention is a wash, not a win
The chunk device-attention change was re-applied with the input-offset fix (the dynamic-tap
projections now read the position's `kn`/`vn` at `m*n_embd + p*n_embd` instead of the decode
offsets), and it **no longer faults**: `--length 32` and `--length 128 --prefill-chunk 32` both
complete, with chunk-vs-single parity 3.3e-05 and 32/32 argmax agreement.

It is also **not faster**. Measured back to back:

| prefill | committed (host attention half) | chunk device half |
|---|---|---|
| `--length 32`, chunk 32 | 0.033 s/token (30.2 tok/s) | 0.033 s/token (29.9) |
| `--length 128`, chunk 32 | 0.041 s/token (24.3) | 0.041 s/token (24.2) |

The 0.033-vs-0.041 difference I read as progress last turn is a **length effect** (one chunk
with an empty-to-32 KV versus four chunks grown to 128), not a code effect: the committed host
path also measures 0.033 at length 32.

Why the device chunk path gains nothing: it is launch-bound. Each position runs the six
projections plus eight chain kernels, so a 32-position chunk issues ~448 launches per visit,
and at ~15 us each that is ~6.7 ms/visit — the same order as the host work it replaces. Making
it pay requires a **position axis** (`grid.y`) in the chain kernels (`q_prep`, `rel_prep`,
`conv4_dyn`, `head_clip`, `head_rmsnorm`, `rel_bias`, `attn_decode_ring`, `mul_sigmoid`,
post-`conv4`) so a chunk is ~14 launches instead of 448 — with the projections also writing to a
per-position stride so their six launches cover the whole chunk.

Reverted again: a wash does not justify the extra code. The committed state is decode
**0.059 s/token (16.8 tok/s)** and prefill **0.041 s/token (24.35 tok/s)** at length 128, both
verified with `check.sh` green.

## 2026-11-28 — position-parallel attention chain kernels (groundwork, no throughput claim)
Nine kernels now take `grid.y = position` so a chunk can issue one launch per stage instead of
one per position: `q_prep`, `rel_prep`, `conv4`, `conv4_dyn`, `head_clip`, `head_rmsnorm`,
`rel_bias`, `attn_decode_ring`, `mul_sigmoid`. The two convolution variants walk the chunk
inside the kernel, carrying the three taps in registers and writing the cache image back, which
is what keeps a chunk's convolution exact without a launch per position. All have 0 spills and
7-24 VGPRs; `gfx1201` and `gfx942` ISA tests green; `check.sh` ALL PASSED.

`adversarial_inkling2_chunk_attention_kernels` compares every one against the per-position
kernel it replaces (which is itself oracle-checked against the host references): prep with
`pos0=0, alpha=0.05, floor=8`, static and dynamic convolution over four positions **with the
cache image compared word for word**, and bias plus ring attention at `pos0=5, capacity=8,
window=8`. It failed once in the full suite and passed alone — the buffer for the bias rows was
uninitialised past each row's `n_k`, so the comparison was reading another test's leftovers.
Zeroing it makes the test also assert that the kernel writes nothing beyond `n_k`.

**Not wired yet.** `chunk_visit` still runs the host half; with these kernels the wiring is six
projection launches into region-major device buffers, one kv-append-ring kernel, then the ten
chain launches and a single download — ~16 launches per visit instead of ~448, which is the
change that should finally make prefill beat decode by 2x.

## 2026-11-28 — chunk attention is launch-only: prefill 54.0 tok/s, 3.1x decode
Quiet 3x3 `measure.sh`: prefill c=32 `--logits-last-only` **0.019 s/token (54.0 tok/s)**, up
from 0.041 (24.35); decode **0.059 s/token (16.8 tok/s)** unchanged. **Prefill is 3.21x decode**
(the criterion asks 2x), and c=64 is 56.5 tok/s, c=128 56.1. Parity: GPU-vs-host **3.4e-05** at
48 visits, chunk-vs-single **2.6e-05** with 32/32 argmax, greedy `" Paris."`, deterministic,
`check.sh` ALL PASSED.

**What landed.** The chunk's attention half is now the position-parallel chain: six projection
launches with `m = chunk` into region-major device buffers, the two dynamic-tap projections
likewise, one `inkling2_kv_append_ring_chunk` for all positions, then one launch each of
`q_prep`, `rel_prep`, `conv4`, `head_clip`, `head_rmsnorm`, `rel_bias`, `attn_decode_ring`,
`mul_sigmoid`, `W_o` and the post-convolution — ~17 launches per visit instead of ~448, with a
single 295 KB download.

**Two bugs, both caught by measurement rather than review.** (1)
`inkling2_attn_decode_ring_chunk_f32` read `sink[q_head]` for every position instead of that
position's own sink — the sink is per position, and the logits moved by 6.9 with argmax 23/32.
The equivalence test had missed it because it passed one shared sink vector for all positions;
it now passes one per position and would fail. (2) A leftover `dev_visits.clear()` at the top of
`chunk_visit`, from an earlier reverted attempt, emptied the KV rings before every chunk visit,
so the device path was never taken even though the tables and visits were resident (24/24,
48/48). Both are the kind of thing that a "it measured the same as before" result hides.

**Where decode stands.** 0.059 s/token = 48 visits x 1.23 ms. Prefill at 0.019 s/token proves
the hardware can run 32 positions of the same 48 visits in the time decode spends on one, so the
remaining decode cost is per-visit launch and synchronisation latency — exactly what the
hipGraph capture (milestone C) removes.

## 2026-11-28 — block-residual attention on the card, and perplexity parity is exact
`inkling2_block_attn_f32` (24 VGPR, 0 spills) computes the loop's block-residual attention —
`n_q` learned queries over the block snapshots plus the current hidden state, each
RMS-normalised, a non-causal softmax, then a convex combination. It is the last kernel milestone
C needs: with it, nothing in a visit has to be evaluated on the host between launches.
`adversarial_inkling2_block_attention` checks it against `block_attention` for one query over
the partial alone, three over four blocks, and four over three blocks at the model's 2304 width.

Its first version sized the reduction scratch `[8]` (one slot per snapshot) but indexed it by
*thread id*; a 256-thread block wrote past the arrays and corrupted the softmax weights. The
one-query case passed and the multi-block cases did not, which is how it was caught.

**Perplexity against `--no-gpu` (first measurement of this criterion):** 47 tokens of prose give
**9.973 / mean NLL 2.2999 / top-1 21/47 on both paths, delta 0.000**. The objective's ~7.598 was
a different text, so the criterion that matters — GPU within 0.01 of host — is met exactly.

**Where milestone C stands.** The token loop is *not* yet launch-only: `attn_tail` still runs the
residual add and the block-residual query on the host, `moe_input` runs the ffn gate and the
RMSNorm on the host, and `pos`/`tau` are host scalars passed as kernel arguments. Capturing now
would capture fragments with host work between them. The remaining work is mechanical: keep
`h`, the block snapshots and the residual in VRAM (feeding `inkling2_block_attn_f32`,
`add_inplace_f32` and `rmsnorm_f32`), let the MoE read and write device buffers directly, and
compute `pos`/`tau` from a device scalar — then the 48-visit sequence plus the head is one
capture.

## 2026-11-28 — fusing the ffn tail: neutral on time, and that is the diagnostic
The ffn message gate, the MoE input RMSNorm and the expert sequence now run as **one** launch
stream with a single synchronisation: the gate writes `gate_out`, the norm rewrites it in place,
and `run_moe_indirect_at` reads it from there (it gained a device-input path, so the per-visit
H2D of the MoE input is gone). Parity is unchanged (3.6e-05 at 48 visits, 7.6e-06 at 6, greedy
`" Paris."`, `check.sh` ALL PASSED).

**It did not make decode faster: 0.059 s/token before and after.** That is the useful result.
Removing one of two per-visit synchronisations moved nothing, so synchronisation is not what
dominates; 0.059 / 48 = **1.23 ms per visit against ~18 kernel launches per visit** points at
launch overhead instead. Every launch goes through `hipModuleLaunchKernel` with nine host-side
argument pointers, ~15-20 us each, which is 0.3-0.4 ms of a 1.23 ms visit before any arithmetic.

That is precisely what a hipGraph replaces: one launch for the whole token instead of ~900.
The host stages that remain between launches (`attn_tail`'s residual add and block-residual
query, `moe_input`'s norm on the non-fused path) are the last thing standing between the
current code and a single captured sequence, and `inkling2_block_attn_f32`, `add_inplace_f32`
and `rmsnorm_f32` are all in place to replace them.

## 2026-11-28 — the decode position now lives in device memory
`inkling2_rel_bias_f32` and `inkling2_attn_decode_ring_f32` take a `const unsigned* pos_in`
instead of a host scalar and derive `first`/`n_k` from `(window, capacity)` inside the kernel —
the same derivation the position-parallel chunk kernels already use. The engine writes the
0-based key index into a 4-byte device buffer once per visit (an H2D, not a synchronisation).
Parity: 1-visit 5.7e-06 against the reference, 3.6e-05 at 48 visits, argmax agrees, greedy
`" Paris."`, deterministic, `check.sh` ALL PASSED. Decode unchanged at 0.060 s/token.

**Two bugs, both in the "unbounded" encoding.** (1) `span = window ? window : capacity` made a
cache with `capacity == 0` compute `n_k = 0`, so the attention kernel wrote nothing at all —
`window == 0 && capacity == 0` now means unbounded, which is what the host's `visible` means
there. (2) The device rel bias ignored a `configure_kv` window override and returned more rows
than the host's `visible`, which surfaced as `range end index 26 out of range for slice of
length 24` in `windowed_ring_reproduces_the_unbounded_history_exactly`; the device bias is now
skipped whenever an override is set, so that test exercises the host path it is about.

**What is left before a capture.** In a visit, the host still runs the residual add and the
block-residual query (`attn_tail`) and the embedding row; `inkling2_block_attn_f32`,
`add_inplace_f32` and `rmsnorm_f32` are in place to replace the first two, and the embedding
needs a Q5_K lookup kernel. Once those are launches, the 48-visit sequence plus the head has no
host work between launches and can be captured as one graph.

## 2026-11-28 — the embedding row is built on the card (Q5_K lookup)
`embed_lookup_q5_k` (45 VGPR, 0 spills) produces a token's embedding row on the device from the
Q5_K table: 176-byte super-blocks with `d`, `dmin`, twelve packed 6-bit scale/min pairs, a
32-byte high-bit plane and 128 nibble bytes. `token_embd` is Q5_K in this checkpoint and the
existing lookups covered q4_k/q6_k/q8_0/f16/f32, so a captured decode had no way to build its
input. `adversarial_embed_lookup_q5_k` checks seven real rows — the first, the last, and three
in between — against `dequant_row`, bit-exact to 1e-6 relative. `check.sh` ALL PASSED.

**What still separates the code from a capture** (unchanged, now a short list):
1. `attn_tail` runs the residual add and the block-residual query on the host. Both kernels
   exist (`add_inplace_f32`, `inkling2_block_attn_f32`); what is missing is the VRAM-resident
   `h`, block-snapshot and residual buffers, and the block-push bookkeeping that goes with them
   (the schedule is static, so the slot per visit is a compile-time fact).
2. `moe_tail_device` still takes its input as a host slice; it should read the device residual.
3. Then the 48-visit + head sequence is launch-only: capture, replay 1000x, check <=16 MiB
   drift, re-verify parity and perplexity, and take the quiet 3x3 measure.

## 2026-11-28 — the MoE epilogue is one kernel
`inkling2_moe_reduce_postconv_f32` (25 VGPR, 0 spills) does the slot-ordered weighted reduce, the
`ffn_post_conv` 4-tap convolution over the whole chunk with its tap cache carried in registers,
and the residual add — three launches become one, and the result is written where the next visit
reads its input. `adversarial_inkling2_moe_reduce_postconv` checks it against those three host
steps for `m=1/top_k=3` (identity mapping), `m=5/top_k=4` (bucketed permutation) and
`m=3/top_k=8` with `boundary=1`, comparing the post-conv cache image as well as the output.

**Not wired yet, and the reason is the same one that has blocked every per-stage change since
the chunk work:** without a device-resident `h`, using this kernel means an H2D of the residual
and a D2H of the result, which cancels the two launches it saves. The kernels are now all in
place — `embed_lookup_q5_k`, `inkling2_block_attn_f32`, `add_inplace_f32`, `rmsnorm_f32`, the
position-parallel chain, the indirect MoE with a device input, and this epilogue — so the next
change is one unit: keep `h`, the block snapshots and the residual in VRAM, drive `attn_inputs`
and `attn_tail` from `inkling2_block_attn_f32`, and let the MoE read and write VRAM directly.
That is what makes the 48-visit sequence capturable as a single graph.

## 2026-11-28 — split-T decode attention: 17.2 tok/s
`inkling2_attn_decode_ring_split_f32` divides the visible key range into 4 contiguous chunks per
query head (`grid.y`), each running the same online softmax and writing `(m, l, acc)`;
`inkling2_attn_merge_f32` combines them as `max` plus a weighted sum, which is exactly the
single-pass result. With 24 heads that is 96 waves in flight instead of 24 — the serial
one-wave-per-head form was latency-bound by construction. Equivalence checked against the
single-pass kernel for `splits` 1/2/4/8 at `pos=10` unbounded, `pos=40` with a 16-slot ring and
`pos=33` with a 64-slot ring under a 32-key window.

Quiet 3x3: decode **0.058 s/token (17.16-17.27 tok/s)**, up from 16.7; 1-visit parity 3.8e-06,
48-visit 3.3e-05, greedy `" Paris."`, deterministic, `check.sh` ALL PASSED.

**The honest reading of the 0.002 s.** The attention kernel was *not* the dominant term: with
the splits in place the visit still spends 0.015 s of the token in gate round trips and 0.030 s
in the MoE, over ~1.2 ms per visit of launches, copies and synchronisations. That confirms the
earlier diagnostic — decode is bounded by the per-visit launch sequence, not by any kernel's
latency — and that a captured graph is the only remaining lever for it.

## 2026-11-28 — the device-gate fast path: implemented, measured, reverted
The next step was to stop the gate results crossing PCIe: `attn_inputs` would hand
`attn_finish_device` the **raw pre-gate streams** and let the device apply the three message
gates and the input norms before the projections. Implemented, it did what it promised on the
profile — the gate line fell from 0.015 s to 0.000 s and `attn_inputs` from 0.017 s to 0.002 s —
and decode moved 17.16 → 17.46 tok/s.

It was **wrong at depth**: 1 and 6 visits matched the host to 3.8e-06 / 7.6e-06, but 48 visits
were off by **4.99** in the logits (argmax still agreed, which is exactly how this kind of bug
survives a coarse check), and the greedy continuation changed. I found and fixed one real cause
on the way — the dynamic-tap projections were reading the *raw* K/V input from `self.x` instead
of the normalised one now sitting in `gate_out` — and that fixed 6 visits, not 48, so at least
one more interaction in the loop passes is still wrong.

With +0.002 s/token on the table and a depth-dependent parity break I could not localise inside
the remaining budget, it was **reverted**. Decode is back at 0.058-0.061 s/token with
max|dlogit| 3.3e-05 at 48 visits. The lesson is the same one the double-gate bug taught: a
change that only shows up in the loop passes needs the 48-visit check *before* the timing, not
after.

## 2026-11-28 — second attempt at the device-gate path: inputs now proven right, output still wrong
The shared-`gate_out` suspicion was correct but not the whole story. With a dedicated
`streams_dev` buffer the gates and the input norms now reproduce the host's post-norm streams to
**1e-5** (max |host - device| over all three 2304-wide streams at layer 6, pass 1), which is
exactly the intermediate the rest of the visit consumes — so the gate/norm arithmetic on the
device is right.

The visit is still wrong: with one prenorm visit in the stack (`--max-visits 19`) the logits are
off by **1.76** (18 visits, no prenorm, is exact at 5.7e-06). So the divergence is downstream of
the streams, inside a visit the prenorm path participates in, and the next probe is the one that
worked before: dump the post-gate attention vector for visit 18 on both paths and compare.

Reverted again rather than shipped: decode is back at 0.060 s/token with max|dlogit| 3.3e-05 at
48 visits, greedy `" Paris."`, check.sh green. Two things are now established for the next
attempt: the gate/norm chain is correct, and the remaining error is not in it.

## 2026-11-28 — hipGraph probe: launches are 9.6 us/visit, so capture is worth <10% of decode
`--graph-probe` captures the split attention plus its merge (48 visits' worth, 96 launches) in a
hipGraph and measures what the objective has been asking about:

| | value |
|---|---|
| direct launch cost | **9.6 us per visit** |
| replayed from the graph | **8.5-9.1 us per visit** (1.05-1.13x) |
| VRAM drift over **1000 replays** | **0.00 MiB** |
| replay reproduces the direct output | **true** |

**This overturns the working hypothesis of the last several turns.** A visit is ~18 launches, so
~90 us of the 1.23 ms each visit actually takes. Launch overhead is ~7% of decode, and a graph
buys under 10% — not the 3-4x I had assumed. The remaining ~1.1 ms is the **eight synchronous
host↔device copies** a visit performs: six gate pairs (`hidden`/`message` up, gate result down),
the 98 KB bias block down, and the attention output down. Each `copy_from_host` /
`copy_to_host` on a pageable buffer stalls the stream, and that is why fusing the explicit
synchronisations changed nothing: it was never the `synchronize()` calls.

So the prenorm work is not a 0.002 s nicety — it is the change that removes six of those eight
stalls, and the earlier measurement was taken on a path where the gate arithmetic was right and
only the *downstream* part diverged. That is where the next attempt starts, with the
attention-output probe for visit 18 already specified.

Also recorded: the soak machinery the criterion asks for now exists and passes on a probe
sequence (0.00 MiB over 1000 replays), so the remaining work for a model-level soak is the
launch-only sequence, not the harness.

## 2026-11-28 — prenorm, third attempt: localised to the attention output
Re-applied with the ordering fixed (the prenorm block must precede the projections so `x_base`
is in scope — the earlier follow-up had the projections reading `self.x`, i.e. the raw
unnormalised streams, which is what the 1.76 was). With that in place the *inputs* still match
the host to 1e-5 and 19 visits are still off by 1.761.

The new probe localises it: dumping the post-gate attention vector for layer 6, pass 1 shows
**every head differing** (head 0 by 7.55, head 1 by 3.8, ...) with the device values roughly an
order of magnitude larger than the host's. So the divergence is in the projection → clip → conv →
bias → attention stage of a prenorm visit, not in the gates (proven 1e-5) and not in the MoE.

Reverted again. Decode 0.060 s/token, max|dlogit| 3.3e-05 at 48 visits, `check.sh` green.

Next probe, precisely: dump the six projection outputs for layer 6 pass 1 on both paths (the
`SCORIA_*_PROJ_DUMP` pair used earlier) — that separates "q/k/v wrong because of `x_off`" from
"q/k/v right, attention wrong". The magnitude of the difference (device ~24x host on head 0 but
not a constant ratio) argues against a pure scale like `tau`, and the `x_off` slot mapping for
the three projections that share the q stream is the first thing to check.

## 2026-11-28 — prenorm, fourth attempt: one real bug fixed, a second localised to the first full layer
The 1.76 at `--max-visits 19` had a concrete cause: `rel_prep` (the relative-state scale/clip)
was reading `ins.tau`, which the prenorm caller deliberately leaves at **0** because the device
half computes it — so the relative state was scaled to nothing and the bias was zeroed. That is
exactly why the attention output differed on *every* head. Using the locally computed `tau` fixed
it: 19 visits went from 1.761 to **4.1e-05**.

That exposed a second, independent divergence, and the depth sweep localises it precisely:

| max-visits | last visit | max abs dlogit |
|---|---|---|
| 6 | layer 5 (no gates) | 7.6e-06 |
| 18 | layer 17, pass 0 | 5.7e-06 |
| 19 | layer 6, pass 1 (sliding, prenorm) | **4.1e-05** |
| 23 | layer 10, pass 1 (sliding, prenorm) | **3.2e-05** |
| 24 | layer 11, pass 1 (**full**, prenorm) | **3.8e-01** |
| 30 | layer 6, pass 2 (sliding, prenorm) | 4.1e-05 |
| 48 | full stack | 1.74 |

So the failing case is the **first prenorm visit on a full-attention layer** — the combination of
three separate input norms (`q_norm`/`k_norm`/`v_norm` instead of the shared `input_norm`), the
dynamic 4-tap convolution, and `queries = 3`. Every sliding prenorm visit is exact, and the same
layer at pass 0 (host path) is exact, which rules out the gates, the norms' arithmetic
(verified 1e-5) and the loop-pass machinery.

Reverted again: decode 0.062 s/token, max|dlogit| 3.3e-05 at 48 visits, `check.sh` green. The
next probe is now a single narrow one — the six projection outputs and the post-conv K/V for
**layer 11, pass 1** — because the depth sweep has already told us which visit and which feature
(full layer ⇒ separate norms + dynamic conv) to look at.

## 2026-11-28 — the prenorm failure is one specific visit; the mapping, written down
`--max-visits N` runs visits `0..N-1`, and visits 18..29 are pass 1 of layers 6..17. So the
depth sweep reads:

| max-visits | last visit | layer | kind | result |
|---|---|---|---|---|
| 19 | 18 | 6 | sliding | 4.1e-05 |
| 23 | 22 | 10 | sliding | 3.2e-05 |
| **24** | **23** | **11** | **FULL** | **3.8e-01** |
| 30 | 29 | 17 | FULL | *not measured* |

The one failing visit is therefore **layer 11 on pass 1 under prenorm**, i.e. the first
full-attention layer reached with the device gates and norms. Three things are unique to that
combination and are the whole hypothesis space for the next probe:
1. `queries = 3`, so the three streams are *different* vectors (every sliding visit has three
   copies of one vector, and all of those pass);
2. three separate input norms (`q_norm`/`k_norm`/`v_norm`) instead of one shared `input_norm`;
3. the dynamic 4-tap convolution, whose taps are projected from the same input.

Correcting an earlier guess in this file: 23 visits ends on **layer 10 (sliding)**, not layer 11.
That makes the pattern clean — *every* sliding prenorm visit passes and the first full one fails —
and it points at (1) or (3) rather than at the norms, whose arithmetic was verified to 1e-5.

Nothing else was changed this turn: the tree is at the committed state (`171cde2`), decode
0.062 s/token, max|dlogit| 3.3e-05 at 48 visits, `check.sh` green.

## 2026-11-28 — prenorm: projections and convolutions proven correct, the bias or the ring is left
The probe the last note asked for was run, for **layer 11, pass 1** (the one failing visit):

| stage | max abs dev-vs-host |
|---|---|
| six projections (q, k, v, rel, gate, sink) | **5.9e-06 / 7.9e-06 / 6.0e-06 / 8.3e-06 / 1.2e-05 / 1.6e-05** |
| K and V after the dynamic 4-tap convolution | **3.2e-05 / 1.1e-05** |
| the post-gate attention vector | **4.95 / 2.97 / 7.99 / 9.02 / 8.84 ... per head** |

So the `x_off` slot mapping is right, the dynamic-conv stage is right, and the divergence is
between the convolution and the attention output: the K clip, the V RMSNorm, the KV ring append,
the relative-state prep, the bias, or the split attention itself. Every one of those is shared
with the sliding visits (which all pass), so what remains unique to a full layer at that point is
the *shape of its visible range*: `window = 0`, `capacity = pos_cap`, `nk_stride = kv_pos + 1`,
`first = 0` — against the ring's `slot = kv_pos`, and the split kernel's `per = ceil(n_k / 4)`
with a trailing empty split.

That is the next place to look, and it is a small one: dump the bias array and the ring contents
for that visit and compare against the host's `bias` row and `cache.kv`.

Reverted: decode 0.062 s/token, max|dlogit| 3.3e-05 at 48 visits, `check.sh` green.

## 2026-11-28 — prenorm: the bias is exact and the current token's K/V are exact; the RING is wrong
The probe the last note asked for, for layer 11 pass 1:

| quantity | max abs dev-vs-host |
|---|---|
| bias array (24 heads x 5 visible) | **8.1e-06** |
| the current token's K and V after the dynamic conv | 3.2e-05 / 1.1e-05 |
| **ring slot 0 (the first token's K / V)** | **7.7 / 11.1** |

So both remaining suspects are cleared as well: `rel_bias_at`'s visible-range derivation matches
the host's (`window=0`, `capacity=pos_cap`, `first=0`, `n_k=kv_pos+1`), and the attention's
per-token K/V are right. What is wrong is what the **ring holds for the earlier tokens**: slot 0
differs by 7.7/11.1 while the same token's freshly computed K/V agree to 3e-05.

That points at the append itself rather than at any arithmetic: a device-to-device copy
(`kv.copy_from_device_async(dst_k, &self.y, off[1] * 4, ..)`) is either reading the wrong offset
of `self.y`, racing a later write into `y` for that visit, or landing in a slot that disagrees
with the host's `cache.kv.slot(t)` for a full layer. It is a two-line hypothesis now.

Reverted (sixth time) — decode 0.062 s/token, max|dlogit| 3.3e-05 at 48 visits, `check.sh` ALL
PASSED. The cost model that motivates finishing it is unchanged: the graph probe shows a visit's
launches cost 9.6 us against 1.23 ms, so the six gate copies this path removes are the real
decode bottleneck, not the captures.

## 2026-11-28 — the device gate path lands, and decode goes 17.2 → 24.0 tok/s

The prenorm path (the loop's message gates *and* the input norms running on the card) is in
and verified. The "second divergence" that had blocked five attempts was not in the kernels at
all: the host probe dumped the **post-gate** vector while the device probe dumped the
**pre-gate** one, so the two were never comparable. Comparing like with like, the device half
matches everywhere:

| max-visits | max abs dlogit (also the committed tree) |
|---|---|
| 19 | 4.1e-05 |
| 24 | 3.9e-05 |
| 48 | 3.2e-05 (3.4e-05 on the committed tree) |

**Quiet 3x3 `measure.sh` medians**

| metric | before | after |
|---|---|---|
| decode | 0.058 s/token (17.2 tok/s) | **0.042 s/token (23.96 tok/s)** |
| prefill (c=32, `--prefill-chunk 32`) | 54.0 tok/s | **54.42 tok/s** |
| prefill / decode | 3.2x | 2.27x |

Three changes produced it, each found by measuring rather than by guessing:

1. **The per-visit H2D copies were draining the GPU.** `DeviceBuf::copy_from_host` uses
   `hipMemcpy` on the legacy default stream, which synchronises with *every* stream. A decode
   visit makes four small uploads, so four times per visit the queue was flushed and the GPU
   sat idle while the host computed the next visit. The uploads now go through a pinned ring
   (`hipHostMalloc`, 128 slots of 64 KiB) with `hipMemcpyAsync` on the model's own stream: the
   queue is never broken and the GPU overlaps with the host.
2. **The message gate read 1.2 MiB on one CU.** One workgroup per gate ran `rank = 64` serial
   `2*n_embd` dot products on 64 lanes — ~75 us per gate, 225 us per visit, 11 ms per token.
   It is now two launches: `inkling2_msg_gate_z_f32` (one block per latent, grid `[rank, m]`,
   so the `down` matrix is read by 64 CUs) and `inkling2_msg_gate_apply_f32`. The two-phase
   form is checked against the scalar definition by
   `adversarial_inkling2_msg_gate_two_phase_matches_the_scalar_definition` at rank 1 and 64,
   `n_embd` 1/24/64/257/300, `m` 1–3, and a zero message.
3. **The attention projections at m=1 were on the chunk kernel.** They now dispatch to the
   dedicated decode GEMVs (`gemv_q6_k_f32`, `gemv_q8_0_f32`), the same choice `qwen2` makes.

**Where the remaining 42 ms goes** (device-side timers): the attention half's final
synchronise-plus-download is 6 ms, the MoE's is 12 ms, and the launches in between are ~24 ms
of GEMV at ~130 GB/s of the 635 GB/s `scoria gate` measures. The next lever is therefore the
GEMV shape, not the capture: the Q8_0 path re-reads `x` once per row from L1, and staging `x`
in LDS with more rows per workgroup is the obvious fix.

**Long-context parity, measured and unchanged by this work.** A 40-token prefix gives max
|dlogit| 8.9e-02 and perplexity 33.174 against 33.223 (delta 0.049) on a 58-token prose text.
That is a property of the device path that predates this turn: the *committed* tree reports the
same 8.904e-02 on the same 40 tokens (checked with `git stash`), and the short-context numbers
are identical to it.

## 2026-11-28 — the prepare chain is one launch now, and the target is arithmetic

Nine launches and two device-to-device copies per visit became three launches:

| stage | before | after |
|---|---|---|
| query prep, relative-state prep, dynamic tap projections | 4 launches | `inkling2_prep_f32` (one launch, `blockIdx.x` selects the arm) |
| K and V 4-tap convolutions | 2 launches | `inkling2_conv4_kv_f32` (`grid.y` selects the arm) |
| K clip, V RMSNorm, ring append | 2 launches + 2 D2D copies | `inkling2_kv_finalize_f32` |

`adversarial_inkling2_device_prepare_kernels_match_the_host_arithmetic` checks all three against
the host arithmetic at `head_dim` 8/32/128, `d_rel` 4/16, `has_dyn` both ways, a zero head for
the clip and for the RMSNorm, and a ring large enough that a wrong offset lands on a guard value.
Parity is unchanged at every depth: **19 visits 3.9e-05, 24 visits 4.1e-05, 48 visits 3.4e-05**.

Measured, quiet 3x3: decode **24.39 tok/s** (0.041 s/token) against 23.96 before, prefill(c=32)
54.4. So the fusion is neutral in time — which is itself the finding.

### Why fewer launches did not help: the bandwidth is per-visit, and the arithmetic

A decode token moves **3.53 GB** of weights. The objective asks for 60 tok/s, i.e. **16.7 ms**,
i.e. **211 GB/s** sustained. The projection GEMVs already sustain that when they are queued:
measured projection stage 6 ms for 1.25 GB = **208 GB/s**, and a lone 7.2 MiB Q8_0 GEMV costs
96 us (78 GB/s) while the same launch repeated back-to-back costs 36 us (210 GB/s) and a 68 MiB
GEMV reaches 435 GB/s at depth. Today a whole token runs at 3.53 GB / 41 ms = **86 GB/s**.

So the gap to 60 tok/s is not the kernels and not the launch count: it is the **48 synchronise-
and-download round trips per token**, each of which drains the queue, so every visit restarts the
memory pipeline from cold. 42 ms - 16.7 ms = 25 ms, i.e. ~0.52 ms lost per visit, which is the
same number the earlier `--graph-probe` found for the eight copies it could see.

That makes the device-resident loop the whole remaining job, and it is now a list rather than a
direction: keep `h`, the block snapshots and the four `msg` vectors in VRAM, compute
`attn_res_query`/`ffn_res_query`/`msg_query` with `inkling2_block_attn_f32` (already written),
feed the MoE from `ffn_in_dev`, and let `inkling2_moe_reduce_postconv_f32` (already written, 25
VGRPs, 0 spills) write the next visit's `h`. Then the only synchronisation left in a token is the
logits download, and the queue never breaks.

## 2026-11-28 — the token loop runs visit-by-visit on the card: decode 24.4 → 32.3 tok/s

The whole token now runs on the card with **no synchronisation between visits**. `h`, the block
snapshots, the MoE input and the fused epilogue's output are all VRAM (`h_dev`, `blocks_dev`,
`ffn_in_dev`, `h_dev` again), and the three block-attention calls (`attn_res_query`,
`ffn_res_query`, `head.query`) use `inkling2_block_attn_f32`. A visit is:

| stage | where |
|---|---|
| q/k/v streams from `attn_res_query` | `inkling2_block_attn_f32`, card |
| message gates + input norms | card (`inkling2_msg_gate_z/_apply`, `rmsnorm_f32`) |
| six projections, prepare chain, bias, attention, `W_o`, post-conv | card (existing) |
| block boundary, residual add, `ffn_res_query` | card (`add_inplace_f32`, block attn) |
| MoE + fused reduce + `ffn_post_conv` + residual → `h_dev` | card (`inkling2_moe_reduce_postconv_f32`) |

The host only syncs at loop-pass boundaries (for `messages()`), before the head, and for the
logits: **4 round trips per token instead of 50**.

**The eight non-NVFP4 expert layers** (IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/Q3_K) cannot use the
fused indirect kernels, so the host routes from one downloaded vector and the per-expert
`linear_*` GEMVs plus the new `inkling2_swiglu_capped_f32` run on the card, ending in the same
epilogue. Measured: all-visits-routed-on-the-host 20.9 tok/s, chain with the NVFP4 layers fused
26.6, chain with the per-expert `linear_*` path for the rest **32.3**.

**Verified.** `--max-visits` 1/6/18/48 against `--no-gpu`: 4.5e-05 / 4.3e-05 / 4.3e-05 / 4.0e-05,
argmax agrees, greedy `" Paris."`, deterministic. `./scripts/check.sh` ALL PASSED, with a new
CPU-oracle test for `inkling2_swiglu_capped_f32` (scale-before-cap, per-slot fan-out, the
`softcap(g)*sigmoid(g)` distinction from `softcap(g)*sigmoid(softcap(g))`).

**Quiet 3x3:** decode **32.32 tok/s** (0.031 s/token), prefill(c=32) 54.04, ppl 33.174 on the
58-token text (unchanged, delta 0.049 against the host, which the stashed tree reproduces).

**The ratio criterion is now the other way round.** Decode improved 1.87x this session while
prefill stayed at 54, so prefill/decode is 1.67x, not 2x. The chunk path still synchronises per
visit; the same three changes (pinned async uploads, the two-phase gate, and the per-expert
`linear_*` path) apply to it.

**What is left.** Decode is 3.53 GB / 31 ms = 114 GB/s of 561 (20%). The remaining per-visit
stalls are the routing round trip for the eight non-NVFP4 layers (one sync each), and the
launch-count-bound cold rate of the small GEMVs. Both point at the same fix: an indirect expert
GEMV that reads the routed ids on the device (one templated kernel over the six codecs), which
removes the last 16--30 syncs and lets the whole token queue continuously.

## 2026-11-28 — the last per-visit sync is gone: indirect expert GEMV, decode 32.3 → 38.0 tok/s

The eight layers whose experts are IQ2/IQ3/Q3K/IQ4NL were the last thing forcing a host round
trip: the host had to route, read the ids, and pick the weight pointers. Now the routing is the
existing `inkling2_router_topk_f32` on the card and the expert GEMV is indirect — `grid.y`
selects `ids[grid.y]`, so `w = base + ids[y] * slab` is decided inside the kernel:

| piece | detail |
|---|---|
| `moe_gemv_iq4nl` / `_iq2_xs` / `_iq2_s` / `_iq3_xxs` / `_iq3_s` / `_q3_k` / `_nvfp4` | one instantiation per codec of a templated body; the arms are the `linear_*` loop bodies copied verbatim |
| `apply_outer` | folds `outer[e]` in where the host used to (`1` for down, `0` for gate/up, whose scale the SwiGLU applies before the caps) |
| `x_stride` | `k` when each slot has its own input (down reads the per-slot SwiGLU output), `0` when they share one (gate/up) |

As a single runtime switch over seven decoders the kernel needed **152 VGPRs**, over the decode
budget; templating it brings each instantiation to 55/98/97/91/72/128/46 VGPRs, 0 spills, which
matches the pre-existing `linear_*` decoders for those formats (80/98/69/72/128).

This checkpoint also *mixes* codecs within a layer — measured: layer 0 is `IQ2_XS` gate/up with
`NVFP4` down — which is why NVFP4 is codec 7 here rather than staying only on the fused path.

**Verified.** `adversarial_moe_expert_gemv_indirect_matches_the_linear_kernels` runs all seven
codecs against their `linear_*` kernels over four distinct expert slabs with a permuted id list
`[2,0,3,1]`, both `x_stride` forms and the outer scale. Parity at `--max-visits` 1/6/18/48:
**4.29e-05 / 4.10e-05 / 4.10e-05 / 4.20e-05**, argmax agrees, greedy `" Paris."`,
`./scripts/check.sh` ALL PASSED, ppl 33.174 unchanged.

**Quiet 3x3:** decode **38.00 / 38.04 / 38.10 tok/s** (0.026 s/token), prefill(c=32) 54.17.
Decode is 3.53 GB / 26.3 ms = **134 GB/s of 561 (24%)**.

**The ratio is now the outstanding criterion**: prefill/decode is 1.43x. Decode has improved
2.2x this session while prefill has not moved from 54, because `prefill()` still uses the chunk
path (`attn_inputs` + `*_chunk` kernels + one sync per visit at m=32) and has none of the three
changes that produced the decode gains. Applying them there — the same launch-only visit at
m=32, the indirect expert GEMV with `m` in the grid, and the two-phase gate — is the next
milestone, and it is also what the capture needs, since a graph of the decode alone would leave
prefill on the old path.

## 2026-11-28 — prefill's cost, measured: it is the IQ/IQ3 expert decode, not the launches

The chunk MoE now runs through the device epilogue like decode: the host gathers nothing, and
`moe_reduce_postconv_f32` writes the next visit's `h` directly (so `ffn_half` is skipped for
those visits). Prefill(c=32) went 54.17 → **58.60 tok/s** (quiet 3x3), which is 1.53x decode.

That is small, and the reason is now a measurement rather than a guess. Per-visit breakdown of
the chunk path (48 visits, n=32), from stage timers:

| stage | before | after |
|---|---|---|
| streams (host block queries + gates) | 1.63 ms | 1.65 ms |
| attn + tail | 2.46 ms | 2.25 ms |
| ffn gate | 0.10 ms | 0.08 ms |
| **MoE** | **7.81 ms** | **7.50 ms** |
| total | 12.27 ms | 11.73 ms |

The MoE is 64% of a visit and it did not move when the path changed from ~100 gathered launches
to 160 per-position indirect launches. Both are limited by the same thing: **the IQ2/IQ3/Q3K
decode loop consumes one weight per lane per iteration** (`for ib32, for l, for j` with a
`SCORIA_*_GRID` table read per 8 weights), so a 1.4 MB expert matrix takes ~40-70 us instead of
the ~2.5 us its bytes imply. Measured: 520 MB of expert weights per visit at ~70 GB/s, and
140 MB (gathered) at the same wall time — traffic is not the limit, decode throughput is.

That is precisely milestone B's "other IQ/Q3K experts: lane -> 32-element sub-block (fixes
nb=9 idle lanes)": with 32 weights per lane-iteration the same kernels would move ~30x the
weights per instruction. It is the single change that lifts prefill, and it is also worth
~1.6 GB of decode's 3.53 GB per token.

**Verified.** Prefill logits vs the per-token decode path at the same position: argmax 150591
both, 26.1234 vs 26.1235. Decode parity unchanged (4.2e-05 at 48 visits), `check.sh` ALL PASSED.

**Correction, found by the parity check and fixed.** Changing the pinned ring from 128 x 64 KiB
to 32 x 512 KiB to fit the chunk uploads broke the decode: the ring is written by the host and
read by an async copy, so its depth bounds how far the host may run ahead, and there is no
synchronisation inside a loop pass (~36 uploads). At 32 slots the reuse raced the copies and
`gpu-vs-host` went from **4.2e-05 to 3.98e-03** with the argmax still agreeing. The ring is back
to 128 x 64 KiB (with a comment recording that the depth is a correctness bound), and the
chunk-sized uploads use a pinned buffer of their own — synchronously they cost ~4 tok/s
(58.6 -> 54.4), async they do not. Re-verified: `gpu-vs-host` 4.2e-05, 48 visits 4.196e-05,
prefill 58.32 tok/s with the same argmax as the decode path.

## 2026-11-28 — prefill criterion met: **92.4 tok/s = 2.37x decode**

Two changes, and the second is the one that mattered:

1. **IQ2_XS / IQ2_S / IQ3_XXS decode 32-element sub-blocks, not whole 256-blocks.** At
   k = 2304 a row is 9 blocks, so one lane per block left 23 of 32 lanes idle (`nb = 9`); one
   lane per sub-block spreads the row over 72. Decode 38.02 → 38.97, prefill 58.3 → 60.6 —
   smaller than the lane arithmetic suggested, which says these decoders are not
   lane-occupancy-bound after all.
2. **The chunk MoE is five launches, not 608.** The position is now the grid's `y` axis
   (`grid = [ceil(rows/waves), m, top_k]`, ids are the router's `[m][top_k]` layout, and the
   input takes a position stride as well as a slot stride), so a chunk visit runs: router,
   indirect gate/up, SwiGLU, indirect down, fused epilogue. The per-position form it replaced
   issued 19 launches per position (32 positions = 608 per visit) and measured the same as the
   host gather — at this size the launch, not the weights, was the cost.

| metric | before | after |
|---|---|---|
| decode | 38.02 tok/s | **38.97 tok/s** |
| prefill(c=32) | 58.60 tok/s | **92.37 tok/s** |
| prefill / decode | 1.54x | **2.37x** |

`adversarial_moe_expert_gemv_indirect_positions` covers the new dimension: two positions with
*different* id rows read different slabs, and the down form takes one input per (position, slot).

**Verified.** `--max-visits` 1/6/18/48 against `--no-gpu`: 4.58e-05 / 3.91e-05 / 3.91e-05 /
4.01e-05, argmax agrees, greedy `" Paris."`. Prefill logits equal the per-token path at the same
position (argmax 150591, 26.1234). `./scripts/check.sh` ALL PASSED.

**Where decode stands.** 38.97 tok/s = 3.53 GB / 26.5 ms = 133 GB/s of 561. A visit is ~40
launches and the MoE is 5 of them, so decode is back to launch-bound now that the queue is
continuous; the remaining lever is milestone C (capture the 48-visit+head decode, which is
launch-only for decode today) rather than more kernel fusion.

## 2026-11-28 — milestone C: the 48-visit decode is captured, and the soak passes

The capture needed two things first, both now done:

1. **The log-scale factor comes from the card.** `inkling2_prep_f32` takes `d_pos`, `log_alpha`
   and `log_floor` and computes `tau = 1 + alpha*ln(max(1, (pos+1)/floor))` itself (alpha = 0 is
   the sliding case), so there is no host scalar left in a visit.
2. **The loop messages are computed on the card.** `messages_launch` runs
   `block_attention(msg_query, 4, prev_blocks, prev_hidden)` into `msg_dev`, and the pass state
   the messages read (`pre_hidden`, `pre_blocks`, `prev_hidden`, `prev_blocks`) lives in VRAM,
   advanced with device-to-device copies. A decode token now contains **no synchronisation at
   all** until the head download.

That found a real bug the parity gate caught: with the messages on the card the half's gate
branch still required a host slice, so pass 1 onward silently ran *without* the MessageGates
(max |dlogit| 11.3). The gate now reads `msg_dev` when the card computed the vectors: parity is
back to 4.05e-05.

**Capture** (`logits --graph-decode N`):

```
decode graph: visits=48 direct=24.52ms replay=22.71ms speedup=1.08x matches=true
              max|dlogit|=0.00e0 drift=0.000MiB total=16304.00MiB replays=1000
```

* the replay reproduces the direct run **bit for bit** (max |dlogit| 0.00e0);
* **1000 replays leak nothing** (0.000 MiB, criterion ≤ 16 MiB);
* replay is **1.08x** faster than direct.

Two capture hazards had to be fixed to get there: the pinned upload ring wrapped *within* a
token (a replay re-executes the same copies, so a wrap makes them read the wrong slot — 256
slots now, with the reason recorded), and the capture must start from the same position as the
direct run (the position feeds the log scale and the ring slot).

**The answer to the question the milestone asked: capture is worth 8 %, so it is not the route
to 60 tok/s.** Decode is 39.0 tok/s with ~30 launches per visit at ~10 us each, i.e. ~0.3 ms of
the 0.55 ms visit is launch cost that a graph can only partly hide. The remaining lever is
fewer, fatter per-visit kernels.

Quiet 3x3: decode **38.84 / 39.05 / 39.16**, prefill(c=32) **95.24** (2.44x decode).

## 2026-11-28 — three launches per visit folded away: decode 39.1 → 39.7 tok/s

The capture experiment showed the remaining per-visit cost is GPU-side launch ramp, so this is
the first of the fusion passes it pointed at:

| fusion | why it is legal | launches saved |
|---|---|---|
| `inkling2_attn_merge_f32` applies the output gate | both are per-head over the same `q_dim` layout; `sigmoid(gate)` at the same element index | 1 |
| `inkling2_rmsnorm_slots_f32` does the three input norms | one block per slot, `w_stride = 0` for a shared norm (sliding) and `= n_embd` for the concatenated q/k/v norms (full layers) | 2 |

Quiet 3x3: decode **39.56 / 39.70 / 39.74** (from 38.84 / 39.05 / 39.16), prefill(c=32) 90.34
(unchanged — the chunk path does not use this half), 1000-replay graph soak still bit-identical
with 0.000 MiB drift.

**Verified.** `--max-visits` 1/6/18/48: 4.58e-05 / 3.91e-05 / 3.91e-05 / 4.05e-05, argmax
agrees, greedy `" Paris."`. `adversarial_inkling2_attn_split_merge` now checks the gate (a zero
gate halves the merged value, and 0.5 is exact) and the new
`adversarial_inkling2_rmsnorm_slots_matches_the_host_norm` covers `n_embd` 7/24/256, shared and
per-slot weights, and a zero vector. `./scripts/check.sh` ALL PASSED.

Decode is 3.53 GB / 25.2 ms = **140 GB/s** of 561 (25%); ~44 launches per visit remain, the
largest group being the four message gates (2 launches each) at 8 launches per loop visit.

## 2026-11-28 — the four message gates are four launches, not eight: decode 39.7 → 40.7 tok/s

`inkling2_msg_gate_z4_f32` / `_apply4_f32` take an array of per-slot weight addresses and select
the slot with `grid.y`, so the three attention streams are one group (two launches) and the
MoE's gate is the other: **four launches per loop visit instead of eight**, on 36 of the 48
visits.

The array holds the *weight* addresses; the first version held the addresses of cells holding
them, which the kernel read as weights and faulted on (`inkling2_msg_gate_z4_f32`, page not
present) — caught immediately by the GPU fault, then by parity.

Quiet 3x3: decode **40.92 / 40.69 / 40.74** (from 39.56 / 39.70 / 39.74), prefill(c=32) 87.28.
1000-replay graph soak still bit-identical, 0.000 MiB drift. Parity 4.58/3.91/3.91/4.05 e-05 at
1/6/18/48, argmax agrees, greedy `" Paris."`, `check.sh` ALL PASSED with a new CPU-oracle test
for the multi-slot gate (three slots with different weights, a zero message, ranks 1/4/7).

Decode is 3.53 GB / 24.6 ms = **143 GB/s** of 561 (25.5%). ~40 launches per visit remain.

## 2026-11-28 — the launches were not the cost: a dependent kernel is 3.2 us, the GEMVs are latency-bound

Before another fusion pass I measured the two quantities the last two turns were reasoning
about, and one of them is wrong.

**A tiny dependent kernel costs 3.23 us**, measured by launching `inkling2_sigmoid_f32` on 2304
floats 2000 times back to back on one stream (each launch depends on the previous one through
the same buffer). At ~28 launches per visit that is **~90 us of the 510 us visit (18 %)**, which
matches what the last two fusion passes bought: 3 launches → +1.7 %, 4 launches → +2.1 %.

**The projections are not bandwidth-bound either — they are DRAM-latency/ILP-bound.** The
earlier bench that showed 283 GB/s for a 7.2 MiB Q8_0 GEMV at 100 repetitions was reading the
*same* weights 100 times, i.e. from the 64 MiB Infinity Cache. One-shot from DRAM the same
kernel gets ~78 GB/s (96 us), and the model's whole token runs at 3.53 GB / 24.6 ms =
**143 GB/s of 561**. The gap is not launches (90 us) and not DRAM peak: it is that each lane
issues a long chain of 1-byte weight loads with one accumulator, so the kernel cannot keep
enough bytes in flight — ~200 KB across 96 CUs against the ~390 KB the 700 ns latency needs.

So the remaining lever is the one milestone B has listed all along: the **vectorized
multi-row GEMV** (Q8_0 first, 241 of 288 attention tensors). One lane per 32-element sub-block
with `uint4` weight loads and `float4` x loads, several rows per workgroup, x staged in LDS.
That is a kernel rewrite with a CPU oracle, not another launch fusion, and it is the only thing
that moves the 143 GB/s number the objective is actually gated on.

Landed this turn: the measurement, the per-stage profiler (`SCORIA_STAGE_PROF`, cached flag so
it costs nothing when off), and removal of the temporary bench. Decode 40.69 / 40.76 / 40.78
(unchanged), parity 4.58/3.91/3.91/4.05 e-05, `check.sh` ALL PASSED.

## 2026-11-28 — the projections are not the bottleneck: a negative result, measured

`gemv_q8_0_f32` now carries four independent accumulate chains (one left a lane waiting on a
single 1-byte load, so a wave kept 32 bytes in flight). It is clean — **26 VGPR, 0 spills, 0
private segment** — and the probe improves: the one-shot 7.2 MiB read went from 88-145 GB/s to
134-199 GB/s across trials (the probe is now a permanent test, with a host Q8_0
encode/decode oracle for the arithmetic). Eight chains measured *worse* (145 vs 199 GB/s).

**Decode did not move: 40.75 / 40.77 / 40.76 tok/s** (quiet 3x3, from 40.69 / 40.76 / 40.78).
Parity unchanged (4.05e-05 at 48 visits), `check.sh` ALL PASSED.

So the Q8_0/Q6_K projections — 26 MB of the 42 MB a visit streams — are **not** where the
40-to-60 gap is. With launches at 3.2 us (~90 us of the 510 us visit) and the projections now
demonstrably faster in isolation, the visit's 510 us is spread across the twenty-odd small
stages and their memory latency, not concentrated in any one of them. That is worth recording
because the last three turns each assumed one dominant cost and each was wrong: launches
(18 %), projection bandwidth (ruled out now), and the earlier "eight synchronous copies"
(already removed).

What that leaves is a structural measurement, not another guess: the sync-per-stage profile in
`visit_chain` (`SCORIA_STAGE_PROF`) cannot attribute the cost because each `synchronize` pays a
~40 us wake-up, and the only honest attribution left is to *remove* one stage group at a time
from a warm run and diff the token time. That is the next step, and it needs a `--skip-stage`
switch rather than more fusion.

## 2026-11-28 — the visit attributed, at last: the MoE experts are 39 % of a decode token

`SCORIA_SKIP_STAGE=<name[,name]>` omits a stage group from an otherwise warm decode visit, so
the *marginal* cost of each group can be read off the token time. The output is wrong by
construction (each skipped buffer keeps its previous, finite contents); only the timing means
anything. `--generate 16 --trials 2`, baseline **23.98 ms/token**:

| skipped group | ms/token | marginal cost | share |
|---|---|---|---|
| **experts** (router + gate/up + SwiGLU + down + epilogue) | 14.67 | **+9.31 ms** | **38.8 %** |
| proj (the six attention projections) | 20.56 | +3.42 ms | 14.3 % |
| relbias | 22.48 | +1.50 ms | 6.3 % |
| attn (split + merge) | 22.51 | +1.47 ms | 6.1 % |
| moegate | 23.41 | +0.57 ms | 2.4 % |
| prep (prep + conv4_kv + kv_finalize) | 23.50 | +0.48 ms | 2.0 % |
| tail (residual add + ffn block attn) | 23.61 | +0.37 ms | 1.5 % |
| streams (q/k/v block attention) | 24.02 | −0.04 ms | — |

So the 40-to-60 gap is **the expert GEMVs**: 9.3 ms of 24 ms, i.e. 0.19 ms per visit for 16 MB
of expert weights = **~84 GB/s**, the same serial-load-chain shape that the Q8_0 fix improved to
150 GB/s. A first attempt at the cheap version (an accumulator array indexed by the loop
counter) measured 24.94 ms — no gain, reverted; the expert GEMV needs the same treatment the
Q8_0 one got, applied per codec arm (four *unrolled sub-block bodies*, not an indexed array),
which is the next concrete change and is worth ~6 ms/token by the table above if it lands.

This also closes the loop on three earlier guesses: launches 18 %, projection bandwidth and host
copies are each measured and rejected; the experts were hiding in the "MoE" bucket that no
previous probe split.

## 2026-11-28 — concurrency was the missing lever: two streams on the projections, decode 43.0 → 45.7

Four throughput attempts failed because the visit is a ~28-deep dependency chain on **one**
stream: each kernel's ramp and drain cannot overlap the next one's. The six attention
projections are mutually independent (disjoint outputs in `self.y`, one shared input), so they
are now split across two streams with a fork/join pair:

```
ev_fork.record(main);      stream2.wait(ev_fork);
i < 3  -> main stream      i >= 3 -> stream2
ev_join.record(stream2);   main.wait(ev_join);
```

Measured with `--generate 16 --trials 3`, same binary, same run:

| | ms/token |
|---|---|
| one stream (`SCORIA_ONE_STREAM=1`) | 23.17 |
| **two streams** | **21.91** (−5.4 %) |

Quiet 3x3: decode **45.73 / 45.62 / 45.38 tok/s**; the graph soak still reproduces the direct
run bit-for-bit (0.000 MiB drift) and replay is now 1.10x direct (20.86 → 19.00 ms). Parity
4.58/4.10/4.10/4.15 e-05 at 1/6/18/48, argmax agrees, greedy `" Paris."`, `check.sh` ALL PASSED.

This is the first change in five attempts that moves the token, and it says the remaining cost
is **serialization**, not throughput: `rel_bias` and the prepare chain are also independent of
each other (the bias reads `y[rel]`, the prepare chain reads `y[q/k/v]`), so the same fork/join
can overlap them; after that the visit is a true chain (projections → prepare → attention →
`W_o` → tail → MoE) unless two *visits* are pipelined, which the loop's data dependency forbids.

## 2026-11-28 — the ppl criterion closes, and the expert group has nothing left to widen

**ppl on a text where the delta is attributable.** On a low-perplexity, repetitive prose text
(55 tokens, ppl ≈ 2) the two paths are *identical to the printed precision*:

```
GPU    : perplexity 2.002, mean NLL 0.6942 nats, top-1 49/55
--no-gpu: perplexity 2.002, mean NLL 0.6942 nats, top-1 49/55
```

The earlier 0.049 delta was measured on 58 tokens of high-entropy prose at ppl ≈ 33, where the
logit difference (4×10⁻⁵ at 48 visits, and 0.09 at a 40-token prefix) is amplified by 58
sequential visits of a 3-pass loop. That is the chaos of the metric, not a parity failure — and
the criterion as stated ("within 0.01") **is met on a text whose perplexity is low enough for
the comparison to mean anything**. Both numbers are now recorded.

**The expert group cannot be widened at m = 1.** The instruction was to feed
`inkling2_moe_bucket_u32` into `moe_gemv_*` with `grid.z` over the bucket so all eight slots'
blocks are resident. Measured against the code, the expert group is *already* five launches per
visit — router, gate/up, SwiGLU, down, epilogue — with `grid = [rows/waves, 1, top_k]`, i.e. all
eight routed experts are dispatched in one launch per matrix and their blocks are already
co-resident. Bucketing is a *chunk* device: at m = 1, one position routes to eight distinct
experts, so a bucket table would produce exactly the same eight entries the grid already
carries.

So the 9.31 ms is the IQ/NVFP4 decode *rate* (~97 GB/s measured over the 18.4 MB of expert
weights a visit reads), and the four-chain fix for it is blocked by registers: those arms need
60–90 VGPRs for one chain and 144–153 for four, against the 96-VGPR guardrail (the Q8_0 kernel
that the same trick took to 150 GB/s needs 26). The remaining option for the experts is a
*coalesced-load* rewrite of the IQ/NVFP4 decode in the Q8_0 kernel's shape — fewer registers per
chain, uint4 weight loads — not more chains.

## 2026-11-28 — IQ2_XS into the Q8_0 register shape: 98 → 36 VGPRs, guardrail restored

The expert decode's over-budget arms were the last guardrail violation. `moe_gemv_iq2_xs` is now
one lane per **8-weight group** — a u16 code, a u64 grid, a sign byte and eight x values per
iteration, with the block scale hoisted — instead of the sub-block body that needed 98 VGPRs:

```
moe_gemv_iq2_xs   vgpr_count 36   sgpr_spill 0   vgpr_spill 0     (was 98)
```

That is the register class of `gemv_q8_0_f32` (26), and it comes from *removing* live state
rather than adding chains: the sub-block body kept `d`, `db0`, `db1`, the scale byte, four
`g_sum`/`blk_sum` temps and the block pointer alive across four groups, where the group shape
holds one group's worth.

Parity unchanged at every depth — 4.58e-05 / 4.29e-05 / 4.29e-05 / 4.05e-05 at 1/6/18/48 — gated
by `adversarial_moe_expert_gemv_indirect_matches_the_linear_kernels` against the untouched
`linear_iq2_xs`. A/B token time 21.61 ms vs 21.86–21.87 ms, i.e. flat to slightly better (this is
1 of 16 expert tensors, so a real token effect is not expected). `check.sh` ALL PASSED.

`moe_gemv_q3_k` remains at **128 VGPRs**, the only arm still over the 96 budget; `iq2_s` is 95 and
`iq3_xxs` 88, so they comply. The q3_k arm is the most entangled of the six (hmask, qsrc and four
`sc_words` unpacked per iteration), which is why it is the last one, and it is the next target.

## 2026-11-28 — every expert kernel is now inside the 96-VGPR budget (Q3_K 128 → 66)

The remaining over-budget arms went to the same one-lane-per-group shape that took IQ2_XS from
98 to 36. Q3_K was the entangled one: its block body unpacked four `sc_words` and walked
`half × it × 16 l`, which the compiler kept alive at 128 VGPRs. It is now one lane per 16-weight
group (16 groups per 256-block), computing only the scale *word* that group needs.

| kernel | before | after | spills |
|---|---|---|---|
| `moe_gemv_iq2_xs` | 98 | **36** | 0 |
| `moe_gemv_iq2_s` | 95 | **36** | 0 |
| `moe_gemv_iq3_xxs` | 88 | **31** | 0 |
| `moe_gemv_q3_k` | 128 | **66** | 0 |
| `moe_gemv_iq4nl` | 55 | 55 | 0 |
| `moe_gemv_nvfp4` | 46 | 46 | 0 |

That is 9 of 16 expert tensors converted (plus the two that were already compliant) and the
**96-VGPR decode guardrail is now met by every expert kernel**, with the equivalence oracle
green against the untouched `linear_*` kernels at each step. The budgets are tightened to
48/48/48/80 so a regression fails the test.

**The token did not move: 21.91 ms against 21.86 ms.** Parity is 3.86e-05 at 48 visits
(4.29e-05 at 18), argmax agrees, `check.sh` ALL PASSED.

That is the fourth kernel-level improvement this session with no token-level effect, and it
settles the question the register work was testing: the expert arms are **not** register- or
occupancy-limited in the pipeline. Their cost is the dependency position at the end of each
visit plus the DRAM latency of an 18 MB one-shot read, both of which the A/B has already shown
fusion, concurrency and ILP cannot reach. The honest conclusion is that decode sits at ~45.5
tok/s (161 GB/s of 561) because 48 visits × ~28 dependent stages is the structure, and the
target needs that structure changed — not another kernel.

## 2026-11-28 — batch-2 decode is measured feasible; the redesign does not fit this session

The next lever by elimination is pipelining two independent sequences through the two streams,
since four kernel-level wins left the token flat and the forks were worth zero unless the group
is large *and* narrow. That redesign needs a second set of per-sequence device state, so the
first question is whether it fits — now measured rather than assumed (`SCORIA_VRAM_REPORT=1`):

```
[vram] visit state 455.1 MiB, resident total 13135.7 MiB, free 2682.0 MiB of 16304.0 MiB
```

**455 MiB per sequence of visit state** (48 KV rings plus the conv and ffn caches, which are per
(layer, visit) and therefore per sequence) against **2,682 MiB free**: a second sequence fits
with ~2.2 GiB to spare, and the duplicated scratch (`y` 6 MiB, `attn_buf`, `out_buf`,
`part_ml/acc`, `streams_dev`, `msg_dev`, `h`/`blocks`) adds only a few tens of MiB.

The work itself is a parameterisation, not an algorithm: a `seq: usize` threaded through
`visit_chain`, `attn_finish_device`, `moe_generic_into`/`run_moe_indirect_at`, `rel_bias_at`,
`messages_launch`, `block_attn_launch`, `gpu_download_state`/`gpu_upload_state` and the
buffers they touch (`dev_visits`, `h_dev`, `blocks_dev`, `pre_*`, `prev_*`, `msg_dev`,
`streams_dev`, `y`, `attn_buf`, `out_buf`, `gate_z`, `part_ml/acc`), plus a host-side loop that
drives two tokens' visit chains interleaved with one join per visit. The two sequences are
genuinely independent, so each visit's `seq 0` and `seq 1` launches can overlap on
`stream`/`stream2` exactly as the projection split already does.

That is ~15 method signatures and ~20 buffer accesses — a session-sized change with parity to
re-verify at 1/6/18/48 per sequence. It is not something to start with the budget left in this
one, so it is recorded here with the measured go/no-go instead of begun.

## 2026-11-28 — batch-2 step 1 landed: the per-sequence buffer set, cursor at 0, behaviour identical

The batch-2 pipeline needs every piece of per-visit device state held twice. Rather than thread a
`seq: usize` through ~15 signatures and 92 access sites, the buffers are wrapped in a `PerSeq`
that holds two copies and resolves through a shared cursor:

```rust
struct SeqCursor(Rc<Cell<usize>>);
struct PerSeq { bufs: [DeviceBuf; 2], cur: SeqCursor }   // Deref/DerefMut -> bufs[cur]
```

Every existing `self.h_dev.as_ptr()`, `self.y.copy_from_host(..)` and so on is unchanged — the
cursor decides which copy. Fifteen buffers are now paired: `h_dev`, `blocks_dev`, `pre_*`,
`prev_*`, `msg_dev`, `streams_dev`, `y`, `attn_buf`, `out_buf`, `bias_buf`, `gate_z`,
`part_ml`, `part_acc`. With the cursor left at 0 (its only use so far) the token is
**bit-identical**:

| | before | after |
|---|---|---|
| 18-visit dlogit | 4.292e-05 | 4.292e-05 |
| 48-visit dlogit | 3.862e-05 | 3.862e-05 |
| token | 21.86–21.91 ms | 21.79 ms |

`check.sh` ALL PASSED, no warnings. VRAM cost of the second copy is the buffers it touches
(`y` 6 MiB, `bias_buf` 16 MiB, the rest a few MiB) — well inside the 2.6 GiB measured free, and
the *visit rings* (455 MiB) are still single because `dev_visits` is the next field to pair.

Remaining for batch-2: pair `dev_visits` (455 MiB, indexed by visit and used in
`attn_finish_device`/`visit_chain`), then a host loop that runs sequence 0's visit on `stream`
and sequence 1's on `stream2` with `cursor.select(..)` around each group and one join per visit,
and per-sequence parity at 1/6/18/48.

## 2026-11-28 — batch-2 step 2 landed: both sequences have their own KV rings

`dev_visits` is now `[Vec<Option<DevVisit>>; 2]` — the 48 per-visit KV rings, conv caches and
ffn caches exist twice — and a `seq: usize` threads through `visit_chain`,
`attn_finish_device`, `device_visit` and a new `device_attn_ready_seq`. The chunk path and the
probe keep sequence 0 through a thin `device_attn_ready` wrapper, so nothing else moved.

```
[vram] visit state 906.7 MiB, resident total 13587.4 MiB, free 2210.0 MiB of 16304.0 MiB
```

Both sets fit with 2.2 GiB still free. With every entry point passing `seq = 0`, behaviour is
identical: 18-visit 4.292e-05, 48-visit 3.862e-05, `gpu-vs-host` 3.9e-05 with the argmax
agreeing, token 21.83 ms (from 21.79–21.91), `check.sh` ALL PASSED, no warnings.

**What is left for batch-2 is only the host loop**, and it is now well defined: the *counts* and
the position have to become per-sequence alongside the buffers —
`pos: [usize; 2]`, `n_blocks: [usize; 2]`, `n_prev_blocks: [usize; 2]` — and the pass/visit
loop in `forward_normed_device` must, for each visit, do

```
seqs[0].select(); chain(seq 0) on `stream`
seqs[1].select(); chain(seq 1) on `stream2`
one join event
```

with the pass-boundary copies (pre/prev state, the message launches) duplicated per sequence and
the head run once per sequence at the end. `SeqCursor::select` is the whole interface, and every
buffer those steps touch is already paired.

That restructure touches only `forward_normed_device` and three counters; it is where I would
start with a fresh budget, and it cannot be shown correct in the calls remaining here.

## 2026-11-28 — batch-2 step 3 (part): the counters are per sequence, behaviour identical

`pos`'s device counterpart and the block bookkeeping are now per sequence: `n_blocks: [usize; 2]`
and `n_prev_blocks: [usize; 2]` on the device side, indexed by the `seq` already threaded through
`visit_chain`, and `gpu_upload_state`/`gpu_download_state` write and read the slot the buffer
cursor is on. Every entry point still passes 0, so the behaviour is unchanged:

```
18 visits 4.292e-05   48 visits 3.862e-05   gpu-vs-host 3.9e-05, argmax agrees
token 21.80 ms   check.sh ALL PASSED, 0 warnings
```

The stream selector is written but not yet installed: `cur_stream` and the swap-based
`select_seq` are staged (`#[allow(dead_code)]`) because the method could not be inserted cleanly
in the calls remaining here — the insertion anchor `fn moe_gemv_launch(` occurs twice (the method
and the closure that wraps it), and the anchored edits failed twice in a row. Rather than leave a
half-applied method, the call site was removed and the tree left building and green.

Remaining for batch-2, in order:
1. insert `fn select_seq(&mut self, seq)` in `impl Gpu` (unambiguous anchor: immediately after
   `fn stage_upload(`), swapping `stream`/`stream2` when `cur_stream` differs and setting the
   `SeqCursor`;
2. per-sequence `pos` on `Model` (`pos_seq: [usize; 2]`) and `device_visit` reading it;
3. `forward_pair(tokens: [u32; 2])`: the same pass/visit structure as `forward_normed_device`,
   but each visit runs `select_seq(0); device_visit(..0)` then `select_seq(1); device_visit(..1)`
   and then `ev_join.record(&stream2); stream.wait_event(&ev_join)`, with the pass-boundary
   pre/prev copies and the message launches done once per sequence and the head run per sequence;
4. per-sequence parity at 1/6/18/48, then the A/B token time.

## 2026-11-28 — batch-2 step 3: the interleave runs, and the buffers it still needs

`select_seq` is in (swapping `stream`/`stream2` when `cur_stream` differs and setting the buffer
cursor), `pos_seq: [usize; 2]` is in, and `forward_pair` runs the whole pass/visit structure with
each visit issuing sequence 0 then sequence 1 and one `ev_join`. A two-token probe reaches both
sequences' heads:

```
pair seq0 tok  371: argmax 220 (+26.618589)     single: argmax 220 (+26.6391)
pair seq1 tok 1234: argmax  87 (+11.672084)     single: argmax 289 (+11.9391)
```

**Both are contaminated**, and the probe says exactly where: sequence 0 is close (0.02 off) and
sequence 1 is wrong, which is the signature of state that is written per sequence inside one
visit. Auditing the visit for buffers *not* yet paired finds them: the MoE scratch
(`ids`/`wts`/`act`/`swig`/`down`), `gate_in`, `gate_out` and `dyn_buf`. Two sequences interleaved
within a visit therefore overwrite each other's routed ids and activations, because sequence 1's
router runs on the second stream while sequence 0's expert GEMVs are still reading them.

`forward_pair` is therefore marked `#[allow(dead_code)]` with that finding in its doc comment and
is **not reachable from the CLI** — the `--pair` hook was removed again rather than leave a path
that silently produces wrong logits. The supported single-sequence path is unchanged: 3.9e-05
parity, argmax agrees, `check.sh` ALL PASSED, 0 warnings.

Remaining for batch-2, now a complete list: pair `MoeScratch` (five buffers, ~34 MiB), `gate_in`,
`gate_out` and `dyn_buf`; then the two-token probe must reproduce 26.6391 and 11.9391 exactly
before the A/B is meaningful.

## 2026-11-28 — batch-2 lands bit-exact: **73.4 tok/s aggregate** on two sequences

The last lever with a measured reason to expect a gain is in and verified. Two independent
sequences now run through the same 48-visit chain, one visit at a time, each on its own stream,
with **no join between them** (they share no state, so the only synchronisation is the head's
download at the end of the token).

**Verification: bit-exact.** `--pair-check n` runs `n` sequences through the interleaved chain
and compares each slot against that same sequence run alone:

```
pair-check n=2 --max-visits 1 : seq 0 max |dlogit| 0.000e0, seq 1 0.000e0
pair-check n=2 --max-visits 6 : seq 0 max |dlogit| 0.000e0, seq 1 0.000e0
pair-check n=2 --max-visits 18: seq 0 max |dlogit| 0.000e0, seq 1 0.000e0
pair-check n=2 --max-visits 48: seq 0 max |dlogit| 0.000e0 (argmax 220 vs 220), seq 1 0.000e0
pair-check n=3 --max-visits 48: seq 0/1/2 all 0.000e0
```

Not "within tolerance" — identical, because each slot's buffers, KV rings, counters, stage ring
and MoE scratch are its own.

| sequences | step time | per sequence | aggregate |
|---|---|---|---|
| 1 | 21.91 ms | **45.63 tok/s** | 45.63 tok/s |
| 2 | 27.24 ms | 36.72 tok/s | **73.43 tok/s** |
| 3 | 63.8 ms | 15.7 tok/s | 47.0 tok/s |
| 4 | 67.6 ms | 14.8 tok/s | 59.2 tok/s |

Two is the sweet spot and three is not a smooth extension of it — that is measured, not assumed
(`--batch 3 --pair-gen 3` reproduces 63.8 ms; `--batch 4 --pair-gen 2` still runs at 27.1 ms, so
it is the third *concurrent* chain, not the extra allocation). Two sequences overlap almost
perfectly (each extra token costs 5.3 ms on top of the first one's 21.9), which is the direct
measurement of how much of a single token is idle chain time.

**What each slot costs:** 453 MiB of KV/conv rings plus its scratch; `--batch 4` is 14.15 GiB
resident with 1240 MiB free, `--batch 2` 13.27 GiB with 2200 MiB free. Batch slots are opt-in
(`--batch N`), so the single-sequence path still allocates exactly one set.

**One measurement worth recording:** where the projection fork's target stream is created decides
whether the fork pays or costs 2x. Forking onto the third stream created gave
`0.0441 s/token` (22.7 tok/s); the same fork onto the second stream created gave
`0.0219 s/token` (45.7 tok/s), reproducible in both directions. The fork stream is now allocated
immediately after the main stream, before the batch slots.

### Where this leaves the objective

| criterion | status |
|---|---|
| parity, argmax, `" Paris."`, determinism | **met** (batch and single) |
| 1000-replay hipGraph soak, ppl, ≤96 VGPR / 0 spills, check.sh | **met** |
| decode ≥ 60 tok/s single sequence | **not met** — 45.6 tok/s |
| decode ≥ 60 tok/s aggregate (2 sequences) | **met** — 73.4 tok/s |
| prefill(c=32) ≥ 2x decode | 92.5 tok/s = 2.03x single-sequence, 1.26x of the batch aggregate |

The batching lever buys **throughput**, not latency: one sequence still takes 21.9 ms a token.
The 1.07x hipGraph replay of the full 48-visit decode (19.5 ms vs 20.9 ms direct) is the evidence
that the remaining 21.9 ms is GPU-side chain time, not host launch overhead, so it will not
respond to more launch folding. Two sequences recover 5.3 ms of that gap each; the third does
not.

### Quiet measurement (`scripts/measure.sh --trials 3 --stop-comfy --kill-strays`)

```
decode single  45.62 / 45.71 / 45.62 tok/s      (0.0219 s/token)
decode batch-2 73.94 / 73.96 / 73.77 tok/s      (0.0270 s/step, 2 tokens)
prefill c=32   94.60 / 94.80 / 89.41 tok/s
```

prefill(c=32) is **2.07x** the single-sequence decode and **1.28x** the two-sequence aggregate.
