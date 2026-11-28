# Blockers — Inkling 2 Mini objective (2026-11-28)

Current state, in one line: **decode 0.36-0.48 s/token** (from 7.6-8.0 host-only), perplexity
7.598, GPU-vs-host `max |dlogit|` ~3e-5. Everything else in the objective is unmet, and the
list below says why and what to run next. Ordered by what is costing the most.

---

## B1. The machine is not quiet, so measurements are not measurements

**Evidence.** Load average 6-8 with no job of mine running; 19-22 GB of the 63 GB swap in use;
0-6 GB free RAM; a ComfyUI server has held a core for 1.5 days. The same workload has measured:

| case | quiet | loaded |
| gate release test | 154-204 s | 1602 s |
| prefill chunk 1 | 1.35 s/token | 40-100 s/token |
| pre-copy of expert bytes | (never completed) | <3.3 MB/s |

Three conclusions this session were wrong because of it: "IQ3_XXS gave no gain", "prefill is
20-50x slower with residency" (true, but caused by swap, not by the chunk path), and the 170x
anomaly itself.

**Solution, executable now.**
1. A `scripts/measure.sh` wrapper that (a) refuses to run if `load5 > 2` or free RAM is below a
   floor, (b) runs N trials and reports min/median, (c) records load, swap and RSS in the
   ledger row. `scripts/bench_cac.py` already does the trial/median half for Qwen.
2. `pkill -f 'target/release/scoria'` before any measurement, and a PID/lock file so a second
   instance fails fast instead of silently holding 12 GiB of VRAM.
3. Every number quoted in a commit or a status must come from a run whose load and swap are
   recorded alongside it.

**Needs the user:** whether ComfyUI may be stopped for measurement windows. Without that, no
sub-second timing on this box is trustworthy.

## B2. No context run beyond 1100 tokens

**Evidence.** 1100 tokens: 776 s, 0.71 s/token, RSS 13.73 GiB. A 4096-token run was killed at a
90-minute timeout; 200k exists only as arithmetic (13.4 GB f32 KV at a measured 65536 B/token,
6.7 GB at f16).

**Blockers:** wall-clock (4096 tokens at 0.4-1.0 s/token is 30-70 min; 200k is 20-50 hours) and
memory (200k needs f16 KV to leave headroom).

**Solution, executable now.**
1. `--logits-last-only`: `prefill` currently runs the 200058-row unembedding for *every*
   position. For a context measurement only the last position is needed. Removes ~0.05-0.1 s
   per position and is a 20-line change.
2. Run the 4096 measurement as a background job with a fixed budget (60 min), in a quiet
   window, and report whatever completes.
3. f16 KV storage for the 8 full-history slots (halves 13.4 GB to 6.7 GB). This is the only way
   200k becomes a run rather than arithmetic; it is a real change (store f16, convert on read)
   and should be measured against the f32 path for equal logits.

## B3. Encode is still slower than decode

**Evidence.** Best prefill 0.757-0.983 s/token (chunk 32, experts on host) vs decode 0.40
s/token. Equal-configuration comparison is 0.76 vs 1.00, which is *not* the objective.

**Root cause, measured.** The 8 layers whose expert format has no device codec read ~109 MB per
token (8 layers x 8 experts x ~1.7 MB) from the GGUF; expert VRAM residency evicts the page
cache that serves those reads, and the compressed-btrfs path is ~3 MB/s cold, which is exactly
the 40 s/token observed. The hot-copy fix (owned, pre-faulted 1.6 GiB) is implemented and
re-ordered to run *before* the 12 GiB VRAM allocation, but the measurement has not completed:
with the hot copy plus full residency the box runs out of RAM and `enable_gpu` does not return.

**Solution, executable now.**
1. Finish the measurement with **reduced residency**: keep the hot copy (1.6 GiB) and only the
   8 fully-device-decodable layers resident, leaving VRAM at ~6 GiB instead of 12.16. Both fit,
   and it tests the hypothesis rather than the memory limit.
2. Then add the remaining device codecs (IQ2XS, IQ2S, IQ3S, Q3K) so nothing is read from the
   host at all. That removes the trade-off instead of balancing it; IQ2S is the same
   grid-plus-signs shape as IQ3_XXS, and the tables can be generated from `iq_tables.rs` the
   same way.

## B4. Strata is two thirds

**Present:** expert/weight residency with a path-dependent on/off policy; a windowed-KV ring
verified bit-identical against the unbounded history.
**Missing:** tiered store, LRU, prefetch, demotion. The f32 dequantised-expert cache was
measured out (32 MB f32 vs 3-4 MB quantised is a wash).

**Solution.** The measurement above supplies the motivation a tiered store needs: cold reads at
3 MB/s with a 109 MB/token working set. A concrete tier design is hot (owned, pre-faulted 1.6
GiB, already implemented) -> warm (page cache) -> cold (mmap/disk), with demotion on a
residency budget and prefetch driven by routing history. Build it after B3, using B3's numbers
as the acceptance test.

## B5. One backend

**Evidence.** Every number is `gfx1201`. `gfx942` kernel paths exist in `kernels/src/lib.rs`
but there is no second card.

**Solutions:** (a) treat the verified host path as the second "port" and report it in every
table (it already exists and is the oracle); (b) if another machine is available, run
`scoria logits --perp` there and record it; (c) add a `--backend` column to the ledger so the
distinction is structural rather than a note.

**Needs the user:** whether a second GPU/machine exists to measure on. Without one, "across
multiple ports" cannot be evidenced beyond host-vs-gfx1201.

---

## What I would do next, in order

1. `pkill` strays, confirm a quiet window, and run prefill chunk 32 with **hot experts + reduced
   residency** (B3.1). One number decides whether encode beats decode.
2. `--logits-last-only`, then the 4096-token run in a quiet 60-minute window (B2.1/B2.2).
3. IQ2S device codec, then IQ3S/Q3K (B3.2), which is the structural fix for both B3 and B4.
