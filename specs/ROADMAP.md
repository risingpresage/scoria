# Scoria Roadmap: Parity to Beyond llama.cpp

Scoria is a native AMD inference engine in Rust and standalone `.hip` kernels targeting `gfx1201` (RDNA 4) and `gfx942` (CDNA 3). It runs dense `qwen2`/`qwen3` checkpoints, the looped 128-expert `inkling2_loop` architecture, a hermetic per-crate Nix buildsystem, and a zero-dependency OpenAI HTTP/SSE server (`scoria serve` over TCP and Unix domain sockets with a bundled web UI) alongside `scoria ask`. Rather than chasing multi-vendor, 50-architecture breadth, scoria's path beyond `llama.cpp` is winning decisively on RDNA 4 speed, long-context memory traffic, concurrent serving throughput, and AMD-native architectures that `llama.cpp` does not run.

## Verified Baseline

Measured on RX 9070 XT (`gfx1201`, 16 GiB, ROCm 7.16). Dense Qwen metrics come from `harness/ledger.jsonl` (tag `phase2d_q8_off`) and `README.md`; Inkling 2 Mini metrics come from `harness/inkling2_perf_ledger.jsonl` (tags `batch2_landed_bit_exact`, `quiet_measure_batch2`).

| Workload | Scoria Measured | Comparison (`llama.cpp b11050` Vulkan / Host) | Source |
|---|---:|---|---|
| `Qwen2.5-0.5B-Instruct` (`Q4_K_M`) | `414.9 tok/s` decode, `15877 tok/s` pp128 | 84–94% decode, 64–68% prefill (range across Qwen suite) | `README.md`, `ledger.jsonl` |
| `DeepSeek-R1-Distill-Qwen-7B` (`Q4_K_M`) | `115.2 tok/s` decode, `2758 tok/s` pp128 | 84–94% decode, 64–68% prefill | `README.md`, `ledger.jsonl` |
| `Qwen3-4B-Instruct-2507` (`Q4_K_M`) | `158.4 tok/s` decode, `3973 tok/s` pp128 | 84–94% decode, 64–68% prefill | `README.md`, `ledger.jsonl` |
| `Qwen3-8B` (`Q4_K_M`) | `100.1 tok/s` decode, `2486 tok/s` pp128 | 84–94% decode, 64–68% prefill; `467 GB/s` vs `561.7 GB/s` `scoria gate` stream | `README.md`, `ledger.jsonl` |
| `Inkling-2-Mini-UD-Q3_K_XL` (12.70 GiB) | `45.6 tok/s` batch-1, `73.4 tok/s` batch-2, `92–95 tok/s` pp32 | `llama.cpp b11050` has no `Stage::Looped`; 88x over `0.52 tok/s` 16-thread CPU | `README.md`, `inkling2_perf_ledger.jsonl` |

Current workspace footprint: `40,622 LOC` across 46 source, test, `.hip`, and frontend files.

## Milestones

### M0 — LOC Slimming & Clean Baseline Commit (`dev`)

- **Status:** Tier 1 & Tier 2 landed and verified; Tier 3 explicitly kept (user decision, no cuts).
- **Goal:** Remove ~2,000–2,600 LOC of dead/superseded kernels and the obsolete hybrid host/GPU middle tier (Tier 1 + Tier 2; Tier 3 only with explicit user approval), then commit the accumulated Nix, LOC-pass, server, and CLI changes cleanly on `dev`.
- **Scope:**
  - `crates/kernels/hip/infer_kernels.hip`, `crates/kernels/src/lib.rs`, `crates/engine/src/lib.rs`
  - `crates/engine/src/inkling2_model.rs`, `crates/engine/src/qwen2.rs`
  - `crates/engine/tests/kernel_adversarial.rs`
  - `crates/cli/src/main.rs` (only if Tier 3 is approved)
- **Concrete Targets:**
  - **Tier 1 (zero behavior loss):** Delete 9 dead or superseded Inkling2 HIP kernels (`inkling2_rel_prep_f32`, `inkling2_mul_sigmoid_f32`, `inkling2_attn_decode_f32`, `inkling2_attn_decode_ring_f32`, `inkling2_q_prep_f32`, `inkling2_head_clip_f32`, `inkling2_head_rmsnorm_f32`, `inkling2_conv4_dyn_f32`, `inkling2_sigmoid_f32`), their bindings, and their obsolete tests; deduplicate `moe_generic_into` / `moe_generic_chunk_m` and `msg_gate_launch` / `msg_gate_launch_grp`; collapse single-caller `launch_*` wrappers in `qwen2.rs`.
  - **Tier 2 (drop obsolete hybrid host-shuttling GPU middle tier in `inkling2_model.rs`):** Keep full resident GPU decode (`forward_visits_device` / `forward_batch`), GPU prefill (`attn_chunk_device`, `moe_nvfp4_chunk_epilogue`, `moe_generic_chunk_m`), and the pure CPU `--no-gpu` oracle. Delete `attn_half_device`, `moe_tail_device`, `apply_gates`, `rel_bias_device`, `run_groups`, `run_batch`, `run_kernel`, `run_proj`, the hybrid GPU branches in `moe_forward_parts` / `moe_chunk_parts`, and `inkling2_msg_gate_f32`. Keep the GPU projection branch in `project_position` / `project_chunk` (`run_projections_chunk`): `enable_gpu` frees the host f32 projections, so the host fallback for `--no-expert-residency` and >2048 full-history decode needs the resident projections.
  - **Tier 3 (user approval required):** Unused prototypes/probes (`gated_delta_net_step_f32`, `embed_lookup_q5_k`, `wmma_probe_f16`, `wmma_probe_fp8`), unfused `--tap-layer` fallback in `qwen2.rs`, and bring-up CLI subcommands (`cmd_arch_check`, `dequant_smoke`, `cmd_plan`, `cmd_layer0`, `report_routing`, dead flags in `cmd_logits`).
- **Landed (Tier 1 + 2):**
  - Ten superseded Inkling2 kernels removed (the nine above plus `inkling2_msg_gate_f32`), along with their bindings, ISA/VGPR rows, and the tests that only exercised them. The chunk/split forms are the surviving device paths and are checked against the CPU references.
  - `moe_generic_into` / `moe_generic_chunk_m` now share one `moe_generic_launch`; the single-slot `msg_gate_launch` folded into `msg_gate_launch_grp`; five single-caller `launch_*` wrappers inlined in `qwen2.rs`.
  - Measured: 40,622 -> 38,613 LOC across 46 files (-2,009). The eight edited source files alone are -1,812 (the remaining ~197 is rustfmt on previously unformatted Pass 1 code).
- **Verified:** `nix flake check -L`, `nix build -L`, `nix run .#check-gpu -L` green (ISA/VGPR 0 spills on `gfx1201`+`gfx942`, 34 adversarial tests, all integration suites), plus `scoria ask` and `scoria serve` TCP+UDS health/UI/SSE with clean SIGTERM unlink on `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`.
- **Done Gate:**
  - `nix flake check -L` green (ISA/VGPR 0 spills on `gfx1201`+`gfx942`, unit/adversarial tests, `fmt`, `clippy`, `lint-arch`).
  - `nix build -L` and `nix run .#check-gpu -L` green.
  - E2E `scoria ask` and `scoria serve` (TCP + Unix domain socket SSE + clean shutdown unlink) pass on `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`.
  - Clean commit on `dev`.

### M1 — Beat llama.cpp on Dense Qwen3-8B (`>100%` Decode & `>100%` Prefill on RX 9070 XT)

- **Status:** Next up.
- **Goal:** Cross `llama.cpp b11050` Vulkan RADV on both prefill (`pp128`) and decode on `Qwen3-8B-Q4_K_M` on RX 9070 XT.
  - **Prefill (close 32–36% gap):** Split the `v_wmma` GEMM tile loaders into separate register-fetch and LDS-store phases using double-buffered LDS (`README.md`, `harness/PLAN.md` established the `BM=64` vs `BM=128` tile is LDS-fill bound against `__syncthreads`, not weight-bandwidth bound).
  - **Decode (close 6–16% gap):** Close the remaining bandwidth/dispatch gap on `gemv_q4_k_*` / `gemv_q6_k_f32` and `hipGraph` dispatch chain.
- **Scope:** `crates/kernels/hip/infer_kernels.hip`, `crates/engine/src/qwen2.rs`, `harness/ledger.jsonl`.
- **Done Gate:**
  - `scripts/bench_cac.py` 3-trial median beats `llama.cpp b11050` Vulkan on both decode and `pp128` for `Qwen3-8B-Q4_K_M`.
  - 0 VGPR spills on `gfx1201` and `gfx942`; cos / top-1 / greedy parity vs host oracle green; `nix flake check -L` green.

### M2 — Long-Context Attention & Dense Ecosystem Coverage

- **Status:** Planned (`specs/ATTENTION.md` design written; FP16/FP8 KV kernels already exist in `infer_kernels.hip`).
- **Goal:**
  1. Wire quantized KV caches (`F16` / `FP8`) by default, grouped split-K flash decoding, and WMMA FlashAttention-2 per `specs/ATTENTION.md`.
  2. Add RoPE scaling (linear / YaRN) for beyond-training-length context.
  3. Add SentencePiece tokenizer support and wire existing `IQ*` / `Q3_K` / `Q5_K` GEMVs into the dense loader so Llama, Gemma, and Mistral checkpoints run on `qwen2`-class infrastructure.
- **Scope:** `crates/kernels/hip/infer_kernels.hip`, `crates/engine/src/qwen2.rs`, `crates/gguf/src/tokenizer.rs`, `specs/ATTENTION.md`.
- **Done Gate:**
  - 8k–32k context parity and C-A-C throughput ledger against `llama.cpp` Vulkan showing preserved decode scaling.
  - SentencePiece adversarial tests green (against CPU/GGUF golden references); `nix flake check -L` and `nix run .#check-gpu -L` green.

### M3 — Continuous Batching & Prefix KV Cache in `scoria-serve`

- **Status:** Planned (`scoria-serve` runs serialized single-worker OpenAI HTTP/SSE over TCP + UDS today; Inkling 2 Mini proved batch-2 gains +61% aggregate tok/s).
- **Goal:** Upgrade `crates/serve/` and `crates/engine/src/session.rs` from serialized one-request-at-a-time execution to continuous batching across sequences, prompt-prefix KV cache reuse, and structured output (grammar / JSON schema constraints), turning UDS/TCP serving into a throughput advantage over `llama-server` for concurrent agent and tool-use workloads.
- **Scope:** `crates/serve/src/`, `crates/engine/src/session.rs`, `crates/engine/src/qwen2.rs`, `crates/engine/src/inkling2_model.rs`.
- **Done Gate:**
  - Concurrent TCP + UDS benchmark reaches `>=1.5x` aggregate tok/s over serialized serving at `c>=2` with bit-exact or stated-tolerance parity and clean socket unlink on shutdown.

### M4 — RDNA 4 Flagships Beyond llama.cpp (Inkling 2 Mini >=60 tok/s Single-Seq + Strata NVMe Streaming)

- **Status:** Blocked on user approval to stop ComfyUI (`PID 2538682`, holding ~11.1 GiB VRAM) for heavy verification; baseline batch-1/batch-2 already measured.
- **Goal:**
  1. Complete deferred quiet verification on full 12.70 GiB Inkling 2 Mini (`nix run .#check-gpu -- --heavy`, `--max-visits 1/6/18/48 --no-gpu` parity, `scripts/measure.sh --trials 3 --stop-comfy --kill-strays`).
  2. Push single-sequence Inkling 2 Mini decode from `45.6 tok/s` to `>=60 tok/s` (e.g., speculative two-token decode pipelined across the 48-visit chain or deeper stage fusion) without losing `--no-gpu` parity.
  3. Wire `crates/engine/src/strata.rs` and `io_uring` weight streaming (`specs/STRATA.md`) into inference execution so models larger than 16 GiB VRAM stream from NVMe on an RX 9070 XT.
- **Scope:** `crates/engine/src/inkling2_model.rs`, `crates/engine/src/strata.rs`, `crates/cli/src/uring.rs`, `crates/kernels/hip/infer_kernels.hip`, `harness/inkling2_perf_ledger.jsonl`.
- **Done Gate:**
  - Inkling 2 Mini `>=60 tok/s` single-sequence decode with `--max-visits 1/6/18/48` `--no-gpu` parity green and quiet 3-trial `scripts/measure.sh` logged.
  - End-to-end Strata NVMe-backed inference benchmark recorded for a `>16 GiB` model on RX 9070 XT.

## Agent Execution Rules

- **Branch & Build:** Work on `dev` only. Prefer `nix flake check -L`, `nix build -L`, and `nix run .#check-gpu -L` alongside `./scripts/check.sh`. Never use `hipcc --genco`; obey all `gfx1201`/`gfx942` VGPR and zero-spill rules in `AGENTS.md`.
- **Shared GPU Discipline:** Do not kill long-running VRAM processes (such as ComfyUI) without explicit user approval; defer heavy `>12 GiB` GPU tests until cleared.
- **Anti-Stalling & Verification:** Build complete milestone units before running full quiet benchmarks. Every numeric claim must come from observed command output in the current session, and closing a milestone requires updating **Status** here and the matrix in `harness/PARITY.md`.
