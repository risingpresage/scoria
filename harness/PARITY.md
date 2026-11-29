# Capability parity

Where scoria stands against llama.cpp `b11050` on the same card, and the order to
close the difference. Scoria's column is read from the code, so it is authoritative.
The llama.cpp column is the local build's `--help` plus its documented feature set,
kept qualitative where a count would rot.

## What scoria already does that matters

- Native Q4_K / Q6_K GEMV and `v_wmma` prefill written for `gfx1201`, not ported
  from a CUDA kernel: split-K GEMV with `global_load_b128`, integer-dot Q4_K,
  double-buffered WMMA tiles.
- `hipGraph` decode capture with a device-resident position and an on-device
  argmax-to-token epilogue, so a decode step is one graph replay.
- A parity harness against llama.cpp's CPU path with per-model cos / top-1 / greedy
  agreement, a hardware gate that measures the card's real ceilings, and a
  C-A-C ledger that every optimisation has to beat.
- Zero C++ host code: the host and runtime are Rust, device code is standalone
  `.hip` compiled for both `gfx1201` and `gfx942`.

## Matrix

| Capability | scoria | llama.cpp b11050 | Blocks |
|---|---|---|---|
| Architectures | `qwen2`, `qwen3`, `inkling2_loop` (128-expert looped MoE) | dozens (llama, gemma, mistral, phi, deepseek2/3, qwen2/3, …) | llama/gemma/mistral/deepseek GGUFs cannot load |
| Tensor types | Dense: `F32`, `F16`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K`; Inkling2 adds `BF16`, `Q3_K`, `Q5_K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `NVFP4` | K-quants, i-quants (IQ1-IQ4), `TQ1_0`/`TQ2_0`, `MXFP4`, … | dense path needs `IQ*`/`Q3_K`/`Q5_K` wired |
| Tokenizer | GPT-2-style byte BPE | BPE or SentencePiece | llama/gemma checkpoints cannot load |
| Attention | full causal GQA (`qwen2`/`qwen3`), block+ring (`inkling2_loop`) | full causal, `--flash-attn`, KV quant | long context lacks FlashAttention-2 / split-K flash decode |
| KV cache | `F32`, `F16`, `FP8` KV kernels (dense defaults `F32`; ring KV on Inkling2) | FP16/quantised, defrag, context shift, checkpoints | missing defrag, context shift, prefix KV reuse |
| RoPE | NeoX only | NeoX + linear/YaRN scaling | cannot exceed trained context sanely |
| MoE | Resident GPU indirect/grouped MoE on Inkling2 (`NVFP4` + `IQ*`/`Q3_K`) | yes | not yet wired for DeepSeek/dense-MoE |
| Looped layers | Resident GPU `Stage::Looped` on Inkling2 (45.6 tok/s batch-1, 73.4 batch-2, 92–95 pp32) | no | **ahead of llama.cpp b11050** |
| Sliding window / MLA / sparse | none | MLA for DeepSeek-V2/V3; sliding window | attention family, see `specs/ATTENTION.md` |
| Sampling | greedy, `temperature`, `top_p` (`session.rs`, `ask`, `serve`) | top-k, top-p, min-p, typical, XTC, DRY, penalties, temp | missing top-k, min-p, DRY/repetition penalties |
| Structured output | none | GBNF grammar, JSON schema | |
| Batching / server | `scoria serve` OpenAI HTTP/SSE over TCP + UDS + bundled web UI; Inkling2 batch-2 decode | continuous batching, `llama-server` HTTP + metrics | continuous serving batching + prefix KV cache |
| Speculative decoding | none | `--draft*`, draft-model and n-gram | |
| Multimodal | none | image input | |
| LoRA / control vectors | none | adapters | |
| Backends | ROCm only (`gfx1201`, `gfx942`), hermetic Nix build | CUDA, Metal, Vulkan, CPU, … | |

## Order to close it

Ordered in [specs/ROADMAP.md](../specs/ROADMAP.md) (`M0`–`M4`) to reach parity and move beyond `llama.cpp` on `gfx1201`:

1. **M0 — LOC slimming & clean commit (`dev`):** Strip dead/superseded kernels and the hybrid host/GPU middle tier before scaling further.
2. **M1 — Beat llama.cpp on dense Qwen3-8B (`>100%` decode & `>100%` pp128):** Split register-fetch vs LDS-store double-buffered loaders in `v_wmma` prefill GEMM and close the remaining decode dispatch/BW gap.
3. **M2 — Long-context attention & dense ecosystem coverage:** Default `F16`/`FP8` KV, grouped split-K flash decode, WMMA FlashAttention-2 (`specs/ATTENTION.md`), RoPE YaRN scaling, SentencePiece tokenizer, and dense `IQ*`/`Q3_K`/`Q5_K`.
4. **M3 — Continuous batching & prefix KV cache in `scoria-serve`:** Extend batch-2/N execution and prompt-prefix KV reuse into concurrent HTTP/UDS serving plus structured output.
5. **M4 — RDNA 4 flagships beyond llama.cpp:** Inkling 2 Mini single-sequence decode `>=60 tok/s` (with quiet `--no-gpu` parity + `scripts/measure.sh`) and end-to-end Strata `io_uring` NVMe streaming (`specs/STRATA.md`) for `>16 GiB` models on 16 GiB VRAM.

Status of each lives in `specs/ROADMAP.md` and `harness/features.json`. This file tracks capability parity; `harness/ledger.jsonl` and `harness/inkling2_perf_ledger.jsonl` hold the evidence.
