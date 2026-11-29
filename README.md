<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-on-dark.svg">
    <img src="assets/logo.svg" alt="scoria" width="360">
  </picture>
</div>

An inference engine for AMD GPUs, built for speed on real weights. The host and
runtime are Rust; all device code is standalone HIP kernels cross-compiled for
`gfx1201` (RDNA 4) and `gfx942` (CDNA 3). It runs dense Qwen2/Qwen3 checkpoints
and the looped, 128-expert Inkling 2 Mini, with tiled `v_wmma` GEMMs, split-K
GEMV, a captured `hipGraph` decode loop, and an OpenAI-compatible server.

Every performance number in this README comes from a run on the RX 9070 XT
described under Results. Each optimisation was measured against a control run
and logged in `harness/ledger.jsonl` and `harness/inkling2_perf_ledger.jsonl`.
`./scripts/check.sh` runs formatting, lint, ISA checks, and the test suite.

## Quick start

```bash
./scripts/init.sh                 # toolchain, ROCm, target GPU
cargo build --release

./target/release/scoria gate      # hardware ceilings: stream BW, WMMA, L2, PCIe, NVMe
./target/release/scoria inspect ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

./target/release/scoria ask ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf "The capital of France is"
./target/release/scoria serve ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf   # http://127.0.0.1:8080
```

`ask` streams generated text and supports temperature and top-p sampling,
multi-turn chat, and stdin prompts. `serve` exposes `/v1/models`,
`/v1/chat/completions` and `/v1/completions` with SSE streaming over TCP or a
Unix socket, plus a bundled web UI.

For benchmarking and diagnostics, `run` reports prefill and decode separately,
and prints the decoded text:

```bash
./target/release/scoria run ~/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "The capital of France is" --max-tokens 64
```

`--profile` adds a per-kernel breakdown of one decode step. `--warmup N` runs N
untimed forwards first: the first forward in a fresh process pays lazy HSACO
binding and clock ramp, which would otherwise be counted in the prefill timing.

Supported models: `qwen2`, `qwen3`, and `inkling2_loop`. The dense path loads
`F32`, `F16`, `Q5_0`, `Q8_0`, `Q4_K` and `Q6_K`. Inkling 2 Mini loads every
tensor type in its checkpoint, including `BF16`, `Q3_K`-`Q8_0`, `IQ2_XS`,
`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` and `NVFP4`. Both families go through the
same `ask` and `serve` entry points; `run` is the dense benchmarking path, and
`logits` is the Inkling 2 Mini parity, perplexity and throughput harness.

## Results

### Qwen

RX 9070 XT (16 GiB, 64 CUs, Wave32), Q4_K_M weights, 64 decode tokens after a
short prompt, 128-token prefill, warmed up, median of 3 runs. Source:
`harness/ledger.jsonl` tag `phase2d_q8_off`.

| Model | Decode tok/s | Prefill tok/s (128-token prompt) |
|---|---:|---:|
| Qwen2.5-0.5B-Instruct | 414.9 | 15877 |
| DeepSeek-R1-Distill-Qwen-7B | 115.2 | 2758 |
| Qwen3-4B-Instruct-2507 | 158.4 | 3973 |
| Qwen3-8B | 100.1 | 2486 |

Decode reads every weight once per token. The 8B moves about 4.67 GB per step,
which at 100 tok/s is 467 GB/s against the 561.7 GB/s that `scoria gate` measures
for a plain DRAM stream on this card (a hand-tuned read pattern has been measured
higher, so treat that as a floor rather than the peak). The 4B is lower, 394 GB/s,
because its matrices are small enough that kernel dispatch rather than bandwidth
dominates.

Against llama.cpp `b11050` (Vulkan, RADV, `-ngl 99`) on the same card, this is
84-94% of its decode rate and 64-68% of its prefill rate. Prefill is the open
gap.

### Inkling 2 Mini

The same card, `Inkling-2-Mini-UD-Q3_K_XL` (12.70 GiB): 24 layers, with layers
6-18 executed three times, 48 visits per token, and 128 experts with top-8
routing. The projection weights, attention tables, all 24 layers of routed
experts and the output head are resident in 12.3 GiB; a second sequence brings
the total to 13.3 GiB. Source: `harness/inkling2_perf_ledger.jsonl` tags
`batch2_landed_bit_exact` and `quiet_measure_batch2`.

| Metric | Result |
|---|---:|
| Decode, one sequence | 45.6 tok/s (21.9 ms/token) |
| Decode, two sequences | 73.4 tok/s aggregate (36.7 tok/s each) |
| Prefill, 32-token chunks | 92-95 tok/s |

The first sequence sets the latency; a second nearly fills the idle part of the
visit chain (5.3 ms marginal per token). A third degrades to 47 tok/s aggregate,
so two is the measured operating point. The CPU path for the same model runs at
1.84 s/token prefill and 1.93 s/token decode at 16 threads.

## Status

Measured on one card (RX 9070 XT, ROCm 7.16, `gfx1201`):

- Dense Qwen2/Qwen3 from 0.5B to 8B in `Q4_K_M` through `F16`, at 84-94% of
  llama.cpp Vulkan's decode rate.
- Inkling 2 Mini's full 48-visit looped MoE stack on the card: 45.6 tok/s single
  sequence, 73.4 tok/s on two, and 92-95 tok/s prefill.
- `ask` and `serve`: greedy, temperature and top-p sampling, streaming text,
  OpenAI-compatible HTTP endpoints and a web UI.
- `gfx942` compiles and passes the ISA assertions; it has not been benchmarked.

In flight:

- **Qwen prefill**, at 64-68% of llama.cpp. The tile is bound by LDS fill
  serialised against the WMMA compute, not by weight traffic: a 128x64 tile that
  halves the weight re-reads measured identical, 57.29 ms both ways on Qwen3-8B
  pp128. Double-buffered loaders landed; splitting the loaders into fetch and
  store phases is next.
- **Qwen decode** sits about 17% off the streaming floor on the 8B, and the
  residue is dispatch rather than bandwidth. `hipGraph` took the entire launch
  chain out and returned about 3%, which says the rest was already overlapped.
- **Inkling decode** is 45.6 of a 60 tok/s target. The 48 visits are a long
  dependent chain, and the routed experts are 39% of a token. Two sequences
  recover aggregate throughput; they do not shorten the latency.
- **Inkling prefill** is 2x single-sequence decode and is limited by the
  IQ/NVFP4 expert decode rate.

Next up:

- **Expert decode throughput.** The IQ/NVFP4 expert GEMVs currently consume one
  weight per lane per iteration. Moving each lane to a 32-element sub-block, in
  the shape the Q8_0 GEMV already uses, is the next measured lever for both
  Inkling prefill and decode.
- **Ternary and paged weights.** A `PTQ1_0` popcount path for the Bonsai ternary
  models, and a hot-expert LRU on top of the measured Strata NVMe read pattern,
  so checkpoints larger than 16 GiB can stream instead of having to fit.

Outside the current scope: continuous batching and a request scheduler (the
two-sequence path runs two fixed slots), speculative decoding, multimodal input,
and sampling beyond temperature and top-p.

## How it works

Six crates:

- `scoria-hip-rt`: `dlopen`'d HIP FFI, pre-resolved kernel handles, stream and
  `hipGraph` wrappers, and the 32-byte `malloc` guard for the ROCm alignment bug.
- `scoria-kernels`: the `.hip` sources, the `clang++` cross-compile in `build.rs`,
  and `llvm-objdump` assertions that fail the build on a banned mnemonic.
- `scoria-gguf`: mmap GGUF parser, CPU reference dequantisation, byte-level BPE.
- `scoria-engine`: the dense Qwen2/Qwen3 path and the looped Inkling 2 Mini path,
  tensor upload, KV cache, layer schedule, and per-codec dispatch.
- `scoria-serve`: OpenAI-compatible HTTP/SSE server over TCP and Unix sockets,
  with the web UI embedded in the binary.
- `scoria-cli`: `ask`, `serve`, `inspect`, `tokenize`, `run`, `logits`,
  `graph-soak`, `plan`, `strata`, `arch-check`, `layer0`, `gate`.

Device code is ahead-of-time compiled to HSACO for each target; there is no C++
host layer. Kernels are dispatched through resolved function handles, and the
Qwen decode loop is captured once and replayed as a `hipGraph`.

## Correctness

Parity is checked against llama.cpp `b11050`'s CPU path: cosine and max absolute
difference over the full logit vector at the last prompt position, plus the
greedy continuation.

| Model | cos | max abs diff | top 1 | greedy |
|---|---:|---:|---|---|
| Qwen3-4B-Instruct-2507 | 0.999657 | 0.85 | yes | 24/24 |
| Qwen3-8B | 0.999335 | 0.76 | yes | 24/24 |
| DeepSeek-R1-Distill-Qwen-7B | 0.999913 | 0.81 | yes | 24/24 |
| Qwen2.5-0.5B-Instruct | 0.999345 | 0.74 | yes | 24/24 |

Those are 5-token prompts (`785,6722,315,9625,374`), which take the FP32 scalar
path by choice: FP16 WMMA costs about 1.5e-3 cosine there, and the greedy tokens
match either way. Longer prompts use the FP16 WMMA prefill and land at
0.996-0.998 on sharply peaked prompts, where llama.cpp's own Vulkan backend
scores 0.9980 against its own CPU backend. The 0.999 bar is not reachable by any
GPU path on those prompts;
top-1 and greedy tokens still match. Details in
`harness/baselines/phase2b_gfx1201.json` under `parity_gate_calibration`.

llama.cpp cannot load `inkling2_loop`, so Inkling 2 Mini is checked against
scoria's own host path on the same weights: max `|Δlogit|` 3.9e-5 across all 48
visits, the same argmax, bit-identical repeat runs, and 0.000e0 between the
two-sequence and single-sequence logits. On held-out prose it scores perplexity
7.598, and `The capital of France is` continues with ` Paris.`

## Verification

```bash
./scripts/check.sh                    # fmt, clippy -D warnings, ISA lint, tests
python3 scripts/parity_oracle.py --model <gguf> --tokens <ids>
python3 scripts/bench_cac.py --tag <name> --trials 3
./scripts/measure.sh --trials 3 -- <command>
./target/release/scoria graph-soak <gguf> --replays 1000   # VRAM leak guard
```

Per-experiment history, negative results and the optimisation method are in
`harness/PLAN.md`, `harness/THEORY.md`, `harness/progress.md` and
`harness/baselines/`.

## Docs

Architecture, ISA notes, formats and the long-context plan:
[ARCHITECTURE.md](specs/ARCHITECTURE.md), [GFX1201_ISA.md](specs/GFX1201_ISA.md),
[FORMAT.md](specs/FORMAT.md), [VERIFICATION.md](specs/VERIFICATION.md),
[ATTENTION.md](specs/ATTENTION.md), [STRATA.md](specs/STRATA.md).

## License

MIT. See `LICENSE`.
