//! The whole `inkling2_loop` stack, host-side, one token position at a time.
//!
//! What this implements, transcribed from `modeling_inkling2_loop.py`:
//!
//! ```text
//! hidden = embed_norm(embed[token])              # weighted RMSNorm on the embedding row
//! block_states = []
//! for layer in 0..6:   hidden = layer(hidden, block_states)
//! pre_hidden, pre_blocks = hidden, block_states
//! for pass in 1..3:                              # the loop: layers 6..18, three times
//!     prev_hidden, prev_blocks = hidden, block_states[num_pre_blocks + 1..]
//!     hidden, block_states = pre_hidden, pre_blocks
//!     for i, layer in 6..18:
//!         messages = message_attention(prev_blocks, prev_hidden, i)   # 4 learned queries
//!         hidden = layer(hidden, block_states, messages)
//! for layer in 18..24: hidden = layer(hidden, block_states)
//! hidden = final_input(block_states, hidden)     # 1 learned query
//! logits = lm_head(norm(hidden))[..200058]; logits = tanh(logits / 30) * 30
//! ```
//!
//! Per layer, in the reference's order:
//!
//! ```text
//! block_residual = hidden
//! q/k/v inputs   = attention_input(block_states, hidden)   # 3 learned queries (full) or 1 (sliding)
//!                  then the message gates on later loop passes
//! q/k/v          = input norms (three for full layers, one shared for sliding)
//! q              = clip(scale * Wq x) [* log-scale]; k/v = conv -> clip / RMSNorm
//! attn           = per-head attention with relative bias and a sink, windowed on sliding layers
//! out            = Wo(attn * sigmoid(gate))
//! out            = post_attention_conv(out)
//! if layer % 6 == 0: block_states.push(block_residual); residual = out
//! else:              residual = block_residual + out
//! ffn_in         = mlp_input(block_states, residual), then its message gate
//! hidden         = residual + post_mlp_conv(moe(rmsnorm(ffn_in)))
//! ```
//!
//! Two things this file deliberately does *not* do: masks over a sequence (it runs one
//! position at a time, which is exact for causal attention) and any speed work. It exists
//! to produce a logit vector from real weights that can be checked against the reference.

use std::ffi::c_void;

use scoria_gguf::{GgmlType, GgufError, GgufFile, ModelConfig, TensorInfo};
use scoria_hip_rt::{DeviceBuf, HipStream};

use crate::EngineContext;

use crate::inkling2::{Inkling2Params, Visit, schedule};
use crate::inkling2_attn::{
    decode_head_in_cache, l2_clip, relative_bias, scaled_l2_clip, short_conv1d_4tap,
    short_conv1d_4tap_dynamic, unweighted_rmsnorm,
};
use crate::inkling2_head::softcap;
use crate::inkling2_moe::{Moe, RouterScore, swiglu_softcapped as swiglu_softcapped_public};

fn dequant_tensor(file: &GgufFile, name: &str) -> Result<Vec<f32>, GgufError> {
    let info = file
        .tensor(name)
        .ok_or_else(|| GgufError::MissingMetadata(format!("tensor `{name}`")))?;
    let n = info
        .n_elements()
        .ok_or_else(|| GgufError::Malformed(format!("tensor `{name}` shape overflows")))?;
    let mut out = vec![0f32; n];
    scoria_gguf::dequant::dequant_row(info.ggml_type, file.tensor_bytes(info)?, &mut out)?;
    Ok(out)
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// Weighted RMSNorm: `x * w / sqrt(mean(x^2) + eps)`.
fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for (v, w) in x.iter_mut().zip(w) {
        *v = *v * inv * w;
    }
}

/// `y[o] = sum_i x[i] * w[o][i]` with GGUF's `[in, out]` row layout.
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(x.len(), in_dim, "matvec input");
    assert_eq!(w.len(), out_dim * in_dim, "matvec weight");
    let mut y = vec![0f32; out_dim];
    for (o, slot) in y.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        *slot = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    y
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One learned query (or several) attending over the block snapshots plus the current
/// hidden state, non-causally, scaled by `hidden_size^-0.5`.
fn block_attention(
    query: &[f32],
    queries: usize,
    blocks: &[Vec<f32>],
    partial: &[f32],
    eps: f32,
) -> Vec<Vec<f32>> {
    let n = partial.len();
    assert_eq!(query.len(), queries * n);
    let mut stacked: Vec<Vec<f32>> = blocks.to_vec();
    stacked.push(partial.to_vec());
    for v in stacked.iter_mut() {
        unweighted_rmsnorm(v, eps);
    }
    let scale = (n as f32).sqrt().recip();
    let mut out = vec![vec![0f32; n]; queries];
    for (qi, slot) in out.iter_mut().enumerate() {
        let q = &query[qi * n..(qi + 1) * n];
        let mut weights: Vec<f32> = stacked
            .iter()
            .map(|v| q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        softmax_in_place(&mut weights);
        for (w, v) in weights.iter().zip(&stacked) {
            for (o, vi) in slot.iter_mut().zip(v) {
                *o += w * vi;
            }
        }
    }
    out
}

fn softmax_in_place(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// `Inkling2LoopMessageGate`: `(1 - tanh(forget(z))) * hidden + tanh(message(z)) * message`,
/// where `z = down([norm(hidden); norm(message)])`.
struct MessageGate {
    down: Vec<f32>,
    forget: Vec<f32>,
    message: Vec<f32>,
    rank: usize,
}

impl MessageGate {
    fn load(file: &GgufFile, layer: usize, which: &str) -> Result<Self, GgufError> {
        let prefix = format!("blk.{layer}.loop_{which}_ctrl");
        Ok(Self {
            down: dequant_tensor(file, &format!("{prefix}_down.weight"))?,
            forget: dequant_tensor(file, &format!("{prefix}_forget.weight"))?,
            message: dequant_tensor(file, &format!("{prefix}_gain.weight"))?,
            rank: file
                .tensor(&format!("{prefix}_down.weight"))
                .ok_or_else(|| GgufError::MissingMetadata(format!("{prefix}_down.weight")))?
                .dims[1] as usize,
        })
    }

    fn apply(&self, hidden: &[f32], message: &[f32], n_embd: usize, eps: f32) -> Vec<f32> {
        assert_eq!(hidden.len(), n_embd);
        assert_eq!(message.len(), n_embd);
        let mut h = hidden.to_vec();
        let mut m = message.to_vec();
        unweighted_rmsnorm(&mut h, eps);
        unweighted_rmsnorm(&mut m, eps);
        let mut cat = h;
        cat.extend_from_slice(&m);
        let z = matvec(&self.down, &cat, self.rank, 2 * n_embd);
        let forget = matvec(&self.forget, &z, n_embd, self.rank);
        let gain = matvec(&self.message, &z, n_embd, self.rank);
        (0..n_embd)
            .map(|i| (1.0 - forget[i].tanh()) * hidden[i] + gain[i].tanh() * message[i])
            .collect()
    }
}

/// Per-visit state: the four convolution histories and the KV cache. The reference gives
/// every loop pass its own cache layer, which `schedule` already models as own visits.
#[derive(Clone)]
/// One visit's KV history.
///
/// A sliding-window visit only ever attends to the last `window` positions, so keeping more
/// is pure waste: at 48 visits x 2 tensors x 1024 values x 4 bytes it is 393 KB per token,
/// i.e. 78 GB at 200k positions. Windowed visits therefore store a **ring** of `window`
/// slots: a position is written once and overwritten when it falls out of the window, so
/// memory is bounded by the window rather than by the sequence.
///
/// Full-history visits have no such bound -- dense attention in those 8 visits reads every
/// earlier position every token, so eviction there is not a policy question, it is a
/// correctness question. They keep everything.
///
/// The ring keeps absolute position numbers (`count`), so relative distances — and hence
/// the relative-bias bank and the mask — are computed exactly as before. That is what makes
/// the ring verifiable against the unbounded path instead of merely plausible.
struct KvStore {
    /// `usize::MAX` when the visit keeps full history.
    window: usize,
    dim: usize,
    /// Allocated slots; grows towards `window` and never shrinks.
    cap: usize,
    /// Absolute number of positions pushed.
    count: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvStore {
    fn new(window: Option<usize>, dim: usize) -> Self {
        Self {
            window: window.unwrap_or(usize::MAX),
            dim,
            cap: 0,
            count: 0,
            k: Vec::new(),
            v: Vec::new(),
        }
    }

    fn unbounded(&self) -> bool {
        self.window == usize::MAX
    }

    /// Absolute index of the oldest retained position.
    fn first(&self) -> usize {
        if self.unbounded() || self.count <= self.window {
            0
        } else {
            self.count - self.window
        }
    }

    /// Slot holding absolute position `t`.
    fn slot(&self, t: usize) -> usize {
        if self.unbounded() { t } else { t % self.window }
    }

    fn push(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.dim);
        assert_eq!(v.len(), self.dim);
        if self.unbounded() {
            self.k.extend_from_slice(k);
            self.v.extend_from_slice(v);
        } else {
            if self.cap == 0 {
                self.cap = self.window.clamp(1, 16);
                self.k.resize(self.cap * self.dim, 0.0);
                self.v.resize(self.cap * self.dim, 0.0);
            } else if self.count == self.cap && self.cap < self.window {
                // While `count <= cap < window` every slot index equals the absolute
                // position, so growing is a resize and nothing has to be repacked.
                let next = (self.cap * 2).min(self.window);
                self.cap = next;
                self.k.resize(self.cap * self.dim, 0.0);
                self.v.resize(self.cap * self.dim, 0.0);
            }
            let slot = self.slot(self.count);
            self.k[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(k);
            self.v[slot * self.dim..(slot + 1) * self.dim].copy_from_slice(v);
        }
        self.count += 1;
    }

    /// Bytes of KV **in use**. Deliberately `len` and not `capacity`: a `Vec` doubles
    /// itself, so capacity overstates the history by up to 2x and would make the per-token
    /// arithmetic disagree with the layout (`2 tensors x kv_dim x 4`).
    fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 4
    }
}

struct VisitCache {
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    kv: KvStore,
}

impl VisitCache {
    fn new(n_embd: usize, kv_dim: usize, window: Option<usize>) -> Self {
        Self {
            k_conv: vec![0.0; 3 * kv_dim],
            v_conv: vec![0.0; 3 * kv_dim],
            post_conv: vec![0.0; 3 * n_embd],
            ffn_conv: vec![0.0; 3 * n_embd],
            kv: KvStore::new(window, kv_dim),
        }
    }
}

pub struct Layer {
    pub idx: usize,
    pub sliding: bool,
    pub looped: bool,
    pub boundary: bool,
    /// Rows in `attn_res_query`: three (q, k, v) on full layers, one on sliding layers.
    pub queries: usize,
    rel_extent: usize,
    n_heads: usize,
    head_dim: usize,
    kv_heads: usize,
    kv_dim: usize,
    d_rel: usize,
    qk_clip: f32,
    rel_clip: f32,
    /// Sliding layers normalise q/k/v with one shared norm; full layers with three.
    input_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    v_norm: Vec<f32>,
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_gate: Vec<f32>,
    w_o: Vec<f32>,
    w_rel: Vec<f32>,
    w_sink: Vec<f32>,
    q_clip: Vec<f32>,
    rel_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
    /// Full layers convolve K/V with taps that depend on the token; sliding layers don't.
    conv_k_proj: Option<Vec<f32>>,
    conv_v_proj: Option<Vec<f32>>,
    post_conv: Vec<f32>,
    attn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    ffn_res_query: Vec<f32>,
    /// The four message gates and their shared query, on loop layers.
    gates: Option<[MessageGate; 4]>,
    msg_query: Vec<f32>,
}

impl Layer {
    fn load(
        file: &GgufFile,
        cfg: &ModelConfig,
        params: &Inkling2Params,
        idx: usize,
    ) -> Result<Self, GgufError> {
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim;
        let kv_heads = cfg.n_kv_heads;
        let kv_dim = kv_heads * head_dim;
        let sliding = cfg
            .sliding_window_pattern
            .as_ref()
            .and_then(|p| p.get(idx).copied())
            .is_none_or(|v| v != 0);
        let looped = matches!(
            (cfg.loop_count, cfg.loop_start, cfg.loop_end),
            (Some(p), Some(s), Some(e)) if p > 1 && idx >= s && idx < e
        );
        let t = |name: &str| format!("blk.{idx}.{name}");
        let has = |name: &str| file.has_tensor(&t(name));

        let queries = if sliding { 1 } else { 3 };
        let attn_res_query = if idx > 0 {
            dequant_tensor(file, &t("attn_res_query.weight"))?
        } else {
            Vec::new()
        };
        // A sliding layer's three message-gated streams all go through one norm; a full
        // layer has a separate norm per stream.
        let (input_norm, q_norm, k_norm, v_norm) = if sliding {
            let n = dequant_tensor(file, &t("attn_norm.weight"))?;
            (n, Vec::new(), Vec::new(), Vec::new())
        } else {
            (
                Vec::new(),
                dequant_tensor(file, &t("attn_q_inp_norm.weight"))?,
                dequant_tensor(file, &t("attn_k_inp_norm.weight"))?,
                dequant_tensor(file, &t("attn_v_inp_norm.weight"))?,
            )
        };
        let gates = if looped {
            Some([
                MessageGate::load(file, idx, "q")?,
                MessageGate::load(file, idx, "k")?,
                MessageGate::load(file, idx, "v")?,
                MessageGate::load(file, idx, "ffn")?,
            ])
        } else {
            None
        };
        Ok(Self {
            idx,
            sliding,
            looped,
            boundary: idx.is_multiple_of(params.attn_res_block.max(1)),
            queries,
            rel_extent: if sliding {
                cfg.sliding_window.unwrap_or(params.relative_extent)
            } else {
                params.relative_extent
            },
            n_heads,
            head_dim,
            kv_heads,
            kv_dim,
            d_rel: params.relative_length,
            qk_clip: params.qk_clip,
            rel_clip: params.relative_clip,
            input_norm,
            q_norm,
            k_norm,
            v_norm,
            w_q: dequant_tensor(file, &t("attn_q.weight"))?,
            w_k: dequant_tensor(file, &t("attn_k.weight"))?,
            w_v: dequant_tensor(file, &t("attn_v.weight"))?,
            w_gate: dequant_tensor(file, &t("attn_gate.weight"))?,
            w_o: dequant_tensor(file, &t("attn_output.weight"))?,
            w_rel: dequant_tensor(file, &t("attn_rel.weight"))?,
            w_sink: dequant_tensor(file, &t("attn_sink_proj.weight"))?,
            q_clip: dequant_tensor(file, &t("attn_q_clip.weight"))?,
            rel_scale: dequant_tensor(file, &t("attn_rel_clip.weight"))?,
            rel_proj: dequant_tensor(file, &t("attn_rel_bias.weight"))?,
            conv_k: dequant_tensor(file, &t("attn_k_conv.weight"))?,
            conv_v: dequant_tensor(file, &t("attn_v_conv.weight"))?,
            conv_k_proj: if has("attn_k_conv_proj.weight") {
                Some(dequant_tensor(file, &t("attn_k_conv_proj.weight"))?)
            } else {
                None
            },
            conv_v_proj: if has("attn_v_conv_proj.weight") {
                Some(dequant_tensor(file, &t("attn_v_conv_proj.weight"))?)
            } else {
                None
            },
            post_conv: dequant_tensor(file, &t("attn_post_conv.weight"))?,
            attn_res_query,
            ffn_norm: dequant_tensor(file, &t("ffn_norm.weight"))?,
            ffn_post_conv: dequant_tensor(file, &t("ffn_post_conv.weight"))?,
            ffn_res_query: dequant_tensor(file, &t("ffn_res_query.weight"))?,
            gates,
            msg_query: if looped {
                dequant_tensor(file, &t("loop_msg_query.weight"))?
            } else {
                Vec::new()
            },
        })
    }
}

/// The output head: `output_res_query` over the final block states, `output_norm`, the
/// unembedding and `final_logit_softcapping`.
pub struct Head {
    n_embd: usize,
    eps: f32,
    cap: f32,
    vocab: usize,
    query: Vec<f32>,
    norm: Vec<f32>,
    info: TensorInfo,
    row_bytes: usize,
}

impl Head {
    /// The final logit softcap (`tanh(x / cap) * cap`); 0 disables it.
    pub fn cap(&self) -> f32 {
        self.cap
    }

    fn load(
        file: &GgufFile,
        cfg: &ModelConfig,
        params: &Inkling2Params,
    ) -> Result<Self, GgufError> {
        let info = file
            .tensor("output.weight")
            .ok_or_else(|| GgufError::MissingMetadata("output.weight".into()))?
            .clone();
        let rows = info.n_elements().unwrap_or(0) / cfg.n_embd.max(1);
        let vocab_unpadded = file
            .meta_u32("inkling2_loop.vocab_size_unpadded")
            .map(|v| v as usize)
            .unwrap_or(rows);
        Ok(Self {
            n_embd: cfg.n_embd,
            eps: cfg.rms_eps,
            cap: params.final_logit_softcap,
            vocab: vocab_unpadded.min(rows),
            query: dequant_tensor(file, "output_res_query.weight")?,
            norm: dequant_tensor(file, "output_norm.weight")?,
            row_bytes: info
                .ggml_type
                .tensor_byte_len(cfg.n_embd)
                .map_err(|_| GgufError::Malformed("output row size".into()))?,
            info,
        })
    }

    /// `logits[v] = softcap(normed . W[v])` for the unpadded vocabulary.
    ///
    /// 200058 rows of 2304 values is 322 MB of quantised weights read per token, which cost
    /// about a second single-threaded. The rows are independent, so they are split across
    /// threads; each worker dequantises into its own row buffer and writes a disjoint slice
    /// of the output.
    pub fn logits(&self, file: &GgufFile, hidden: &[f32]) -> Vec<f32> {
        let bytes = file
            .tensor_bytes(&self.info)
            .expect("output tensor is in the mmap");
        let n_embd = self.n_embd;
        let row_bytes = self.row_bytes;
        let cap = self.cap;
        let ggml_type = self.info.ggml_type;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(self.vocab.div_ceil(1))
            .max(1);
        let rows_per = self.vocab.div_ceil(threads).max(1);
        let mut out = vec![0f32; self.vocab];
        std::thread::scope(|scope| {
            for (chunk, slot) in out.chunks_mut(rows_per).enumerate() {
                let base = chunk * rows_per;
                scope.spawn(move || {
                    let mut row = vec![0f32; n_embd];
                    for (i, value) in slot.iter_mut().enumerate() {
                        let start = (base + i) * row_bytes;
                        scoria_gguf::dequant::dequant_row(
                            ggml_type,
                            &bytes[start..start + row_bytes],
                            &mut row,
                        )
                        .expect("unembedding row dequantises");
                        let dot = row.iter().zip(hidden).map(|(a, b)| a * b).sum::<f32>();
                        *value = softcap(dot, cap);
                    }
                });
            }
        });
        out
    }
}

// ---------------------------------------------------------------------------------------
// GPU projections
// ---------------------------------------------------------------------------------------
//
// The six attention projections and `W_o` are the arithmetic half of a visit: 2.6 GB of
// f32 weights read per token. They are uploaded once and run through `linear_f32`, which is
// already verified against the host (`harness/ledger` gate). Everything else -- the
// per-head attention, the relative bias, the convolutions, the MoE -- stays on the host
// for now, so this is a drop-in replacement for `matvec` with an explicit oracle: the same
// token must produce the same logits whether the projections run here or on the card.
/// Raw device pointers to one layer's projection weights. Copying them out of the `Gpu`
/// first keeps the borrow checker out of the way: the pointers outlive the `&mut Gpu` call
/// that consumes them.
/// Uploads a tensor only when the device can decode its encoding.
/// Uploads a tensor when the device can decode its encoding, recording which kernel does.
fn upload_if_supported(
    file: &GgufFile,
    info: &TensorInfo,
    ctx: &EngineContext,
    expert_rows: usize,
    expert_k: usize,
    outer: Vec<f32>,
) -> Option<GpuTensor> {
    let handle = match info.ggml_type {
        GgmlType::NVFP4 => ctx.infer.linear_nvfp4,
        GgmlType::IQ4NL => ctx.infer.linear_iq4nl,
        GgmlType::IQ3XXS => ctx.infer.linear_iq3_xxs,
        GgmlType::IQ2XS => ctx.infer.linear_iq2_xs,
        GgmlType::IQ2S => ctx.infer.linear_iq2_s,
        GgmlType::IQ3S => ctx.infer.linear_iq3_s,
        GgmlType::Q3K => ctx.infer.linear_q3_k,
        _ => return None,
    };
    let bytes = file.tensor_bytes(info).ok()?;
    let slab = info
        .ggml_type
        .tensor_byte_len(expert_k)
        .ok()?
        .checked_mul(expert_rows)?;
    let mut buf = DeviceBuf::alloc(bytes.len()).ok()?;
    buf.copy_from_host(bytes).ok()?;
    let mut outer_dev = DeviceBuf::alloc(outer.len() * 4).ok()?;
    let outer_bytes =
        unsafe { std::slice::from_raw_parts(outer.as_ptr() as *const u8, outer.len() * 4) };
    outer_dev.copy_from_host(outer_bytes).ok()?;
    Some(GpuTensor {
        buf,
        handle,
        slab,
        rows: expert_rows,
        k: expert_k,
        outer,
        outer_dev,
        format: info.ggml_type,
    })
}

/// A `GpuTensor`'s launch parameters, copied out so the borrow of `gpu` can end.
#[derive(Clone)]
struct ProjSnapshot {
    ptr: *mut c_void,
    handle: scoria_hip_rt::KernelHandle,
    slab: usize,
    rows: usize,
    outer: Vec<f32>,
}

fn snapshot(t: &GpuTensor) -> ProjSnapshot {
    ProjSnapshot {
        ptr: t.buf.as_ptr(),
        handle: t.handle,
        slab: t.slab,
        rows: t.rows,
        outer: t.outer.clone(),
    }
}

/// The per-position inputs to the six projections.
struct AttnInputs {
    block_residual: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    vn: Vec<f32>,
    tau: f32,
    prenorm: bool,
    /// The q/k/v streams are already in `streams_dev` (the device visit produced them with
    /// `block_attention`), so the half must not upload `x` and must normalise in place there.
    streams_on_card: bool,
}

struct GpuPtrs {
    q: ProjRef,
    k: ProjRef,
    v: ProjRef,
    gate: ProjRef,
    rel: ProjRef,
    sink: ProjRef,
    o: ProjRef,
}

/// A device pointer plus the kernel that decodes the encoding behind it. Copied out of the
/// owning `Gpu` so a launch can hold it without borrowing the whole struct.
#[derive(Clone, Copy)]
struct ProjRef {
    ptr: *mut c_void,
    handle: scoria_hip_rt::KernelHandle,
    gemv: Option<(scoria_hip_rt::KernelHandle, u32)>,
}

/// Upper bound on the routed experts batched into one synchronisation.
const TOP_K_FOR_BATCH: usize = 8;
/// Upper bound on the positions batched into one prefill chunk.
const CHUNK_MAX: usize = 64;
/// Blocks for the first argmax stage, matching `qwen2`'s decode sampler.
const ARGMAX_STAGE1_BLOCKS: u32 = 64;
/// Key-range splits per query head in the decode attention: with 24 heads this puts ~96 waves
/// in flight instead of 24, which is what the serial single-wave form is limited by.
const SPLITS: usize = 4;

/// One projection weight, resident in the encoding the checkpoint stores it in.
///
/// Keeping the stored encoding instead of an F32 copy is the difference between 113 MiB and
/// 2.40 GiB of VRAM for the whole model, and between 226 MiB and 5 GB of weights read per
/// token (48 layer-visits re-read the looped layers' projections).
struct ProjTensor {
    buf: DeviceBuf,
    handle: scoria_hip_rt::KernelHandle,
    /// The single-row decode GEMV for this encoding, with its rows per workgroup. The
    /// generic `linear_*` kernel is shaped for chunks; at m=1 the dedicated GEMV keeps the
    /// weight stream coalesced and is what the decode path launches.
    gemv: Option<(scoria_hip_rt::KernelHandle, u32)>,
}

impl ProjTensor {
    fn r(&self) -> ProjRef {
        ProjRef {
            ptr: self.buf.as_ptr(),
            handle: self.handle,
            gemv: self.gemv,
        }
    }
}

struct GpuLayer {
    q: ProjTensor,
    k: ProjTensor,
    v: ProjTensor,
    gate: ProjTensor,
    o: ProjTensor,
    rel: ProjTensor,
    sink: ProjTensor,
}

impl GpuLayer {
    fn refs(&self) -> GpuPtrs {
        GpuPtrs {
            q: self.q.r(),
            k: self.k.r(),
            v: self.v.r(),
            gate: self.gate.r(),
            rel: self.rel.r(),
            sink: self.sink.r(),
            o: self.o.r(),
        }
    }
}

/// `output.weight` and the logit epilogue, resident.
///
/// The unembedding is 200058 x 2304 (303.7 MiB of Q5_K). On the host it is a 460 M-MAC
/// single-token GEMV plus a 303 MiB page-cache read per token; here it is one streaming
/// GEMV, a softcap, and a two-stage argmax, and the sampler never leaves the card.
struct GpuHead {
    w: ProjTensor,
    vocab: usize,
    logits: DeviceBuf,
    normed: DeviceBuf,
    argmax_vals: DeviceBuf,
    argmax_idxs: DeviceBuf,
    argmax_out: DeviceBuf,
}

/// One layer's expert tensors, when the checkpoint stores them in a format the device can
/// decode. NVFP4 only, for now: IQ2XS/IQ3XXS/IQ3S/IQ2S/Q3K/IQ4NL have no device
/// dequantiser yet, so those layers keep running on the host.
/// One expert tensor resident on the card, with the kernel that decodes *its* format.
struct GpuTensor {
    buf: DeviceBuf,
    handle: scoria_hip_rt::KernelHandle,
    slab: usize,
    rows: usize,
    k: usize,
    outer: Vec<f32>,
    /// The per-expert outer scales, resident, for the fused kernels.
    outer_dev: DeviceBuf,
    format: GgmlType,
}

struct GpuExperts {
    gate_up: Option<GpuTensor>,
    down: Option<GpuTensor>,
    /// The router and its noaux-tc bias, resident: the host router is a 295 K-MAC serial
    /// matvec per visit.
    router: Option<MoeRouter>,
}

/// A layer's routing configuration on the card.
struct MoeRouter {
    w: DeviceBuf,
    bias: DeviceBuf,
    scale: f32,
    n_experts: usize,
    top_k: usize,
    softmax: bool,
    gate_cap: f32,
    up_cap: f32,
}

/// One loop message gate, resident: `down` (rank x 2*n_embd), `forget` and `gain`
/// (n_embd x rank).
struct GpuGate {
    down: DeviceBuf,
    forget: DeviceBuf,
    gain: DeviceBuf,
    rank: usize,
}

/// One layer's attention tables, resident: everything the device half reads that is not a
/// projection.
struct DevAttnTables {
    q_clip: DeviceBuf,
    rel_scale: DeviceBuf,
    rel_proj: DeviceBuf,
    conv_k: DeviceBuf,
    conv_v: DeviceBuf,
    conv_k_proj: Option<DeviceBuf>,
    conv_v_proj: Option<DeviceBuf>,
    post_conv: DeviceBuf,
    n_heads: usize,
    head_dim: usize,
    kv_heads: usize,
    kv_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    sliding: bool,
    log_alpha: f32,
    log_floor: usize,
    ffn_norm: DeviceBuf,
    input_norm: Option<DeviceBuf>,
    /// `q_norm | k_norm | v_norm` end to end, for the one-launch slot-indexed input norm of a
    /// full-attention layer.
    qkv_norm: Option<DeviceBuf>,
    /// `attn_res_query`, always three rows: a single-query layer is replicated so the
    /// launch that produces the q/k/v streams is the same shape for every layer.
    attn_q: Option<DeviceBuf>,
    /// `ffn_res_query`, one row.
    ffn_q: Option<DeviceBuf>,
    /// `loop_msg_query`, four rows: the message vectors are computed on the card so a loop
    /// pass needs no host round trip between its first and last visit.
    msg_q: Option<DeviceBuf>,
    /// `ffn_post_conv`, applied by the fused MoE epilogue.
    ffn_post_conv: DeviceBuf,
    boundary: bool,
}

/// One visit's KV ring and convolution histories, resident.
struct DevVisit {
    /// `[capacity][kv_heads][head_dim]` keys followed by the same for values.
    kv: DeviceBuf,
    k_conv: DeviceBuf,
    v_conv: DeviceBuf,
    post_conv: DeviceBuf,
    /// `ffn_post_conv` history, consumed by the fused MoE epilogue.
    ffn_conv: DeviceBuf,
    capacity: usize,
}

/// Where the MoE result must go when the visit is staying on the card: the fused
/// reduce + `ffn_post_conv` + residual epilogue writes the next visit's hidden state, so the
/// host never sees the MoE output.
#[derive(Clone, Copy)]
struct MoeEpilogue {
    residual: *mut c_void,
    post_w: *mut c_void,
    post_cache: *mut c_void,
    out: *mut c_void,
    boundary: bool,
}

/// Scratch for the indirect MoE, sized for the largest chunk.
struct MoeScratch {
    ids: DeviceBuf,
    wts: DeviceBuf,
    count: DeviceBuf,
    pos: DeviceBuf,
    awt: DeviceBuf,
    aof: DeviceBuf,
    act: DeviceBuf,
    /// Softcapped SwiGLU output for the per-expert `linear_*` path, one `ff` per slot.
    swig: DeviceBuf,
    down: DeviceBuf,
    x: DeviceBuf,
    out: DeviceBuf,
    experts: usize,
    top_k: usize,
    emax: usize,
    ff: usize,
    n_embd: usize,
}

impl GpuExperts {
    fn complete(&self) -> bool {
        self.gate_up.is_some() && self.down.is_some()
    }
}

struct Gpu {
    ctx: EngineContext,
    stream: HipStream,
    /// A second stream for the independent projection group: the six attention projections
    /// share no output and no dependency, so two streams can overlap their ramp and drain.
    /// One stream per batch slot; the live one is in `stream`, and `streams[cur_stream]`
    /// holds a spare handle, so `select_seq` is two swaps.
    streams: Vec<HipStream>,
    /// Batch slots: the number of per-sequence buffer sets and visit rings.
    nseq: usize,
    /// The projection group's second stream: one per sequence, so the fork inside a visit never
    /// lands on the other sequence's chain.
    proj_stream: HipStream,
    /// Fork/join between the two streams, one pair per sequence.
    ev_fork: Vec<scoria_hip_rt::HipEvent>,
    ev_join: Vec<scoria_hip_rt::HipEvent>,
    /// Which sequence `stream` currently points at. The two handles are swapped by the
    /// sequence selector (landing with batch-2's host loop), so every launch site keeps using
    /// `self.stream`.
    cur_stream: usize,
    /// True while two sequences are interleaved through the visit chain. The projection
    /// fork is then disabled: with a second sequence already filling the pipeline the extra
    /// stream costs more than the 6 % it buys on a single chain (measured, see progress.md).
    pair_mode: bool,
    seq_cur: SeqCursor,
    layers: Vec<GpuLayer>,
    experts: Vec<Option<GpuExperts>>,
    head: Option<GpuHead>,
    /// Allocated on the first device MoE call, sized for `CHUNK_MAX` positions. One per
    /// sequence: the routed ids, weights and per-expert activations are live for the whole of a
    /// visit, so two interleaved sequences may not share them.
    moe: Vec<Option<MoeScratch>>,
    /// Per layer, the four loop message gates (q, k, v, ffn) when the layer has them.
    gates: Vec<Option<[GpuGate; 4]>>,
    /// Inputs and outputs for up to four gates in one round trip.
    gate_in: PerSeq,
    /// `z = down . [norm(hidden); norm(message)]` for the two-phase message gate, one row of
    /// `rank` latents per position.
    gate_z: PerSeq,
    gate_out: PerSeq,
    /// Relative-position bias on the card: the per-layer distance bank and one bias row set.
    rel_proj: Vec<Option<DeviceBuf>>,
    bias_buf: PerSeq,
    /// Device attention half: per-layer tables, per-visit KV/conv state, and its scratch.
    dev_attn: Vec<Option<DevAttnTables>>,
    /// One set of visit rings per sequence (batch-2). Each is 455 MiB, so both together are
    /// 910 MiB of the ~2.6 GiB free.
    dev_visits: Vec<Vec<Option<DevVisit>>>,
    attn_buf: PerSeq,
    out_buf: PerSeq,
    dyn_buf: PerSeq,
    /// One query position's relative state, uploaded for the bias kernel.
    rel_in: PerSeq,
    /// The 0-based key index of the position being decoded, written once per token so the
    /// position-dependent kernels read it from memory instead of from a host argument.
    d_pos: PerSeq,
    /// The gated, normalised projection inputs, produced and consumed on the card.
    streams_dev: PerSeq,
    /// A fixed query vector for the hipGraph capture probe.
    q_probe: DeviceBuf,
    /// The token's hidden state, the loop's block snapshots, the attention residual, the
    /// MoE input and the four message vectors: everything a visit needs so that no host
    /// round trip sits between two visits.
    h_dev: PerSeq,
    blocks_dev: PerSeq,
    ffn_in_dev: PerSeq,
    msg_dev: PerSeq,
    /// The loop's pass state: the pre-loop `h` and snapshots (restored at every pass start)
    /// and the previous pass's `h` and snapshots (the context the messages read).
    pre_hidden: PerSeq,
    pre_blocks: PerSeq,
    prev_hidden: PerSeq,
    prev_blocks: PerSeq,
    /// `head.query`, one row.
    head_q_dev: DeviceBuf,
    /// The chunk MoE's epilogue output, `[CHUNK_MAX][n_embd]`.
    chunk_out: DeviceBuf,
    /// A pinned staging buffer for the chunk-sized MoE uploads (`2 * CHUNK_MAX * n_embd`),
    /// which do not fit the per-visit ring. Written once per visit, read by an async copy, and
    /// not touched again until the visit's synchronisation.
    chunk_stage: scoria_hip_rt::PinnedBuf,
    /// Block snapshots currently in `blocks_dev` (mirrored on the host, which needs only
    /// the count to decide when a visit opens a new one).
    n_blocks: Vec<usize>,
    /// Snapshots in `prev_blocks`, i.e. the previous pass's block count minus the pre-loop
    /// ones and the first of its own.
    n_prev_blocks: Vec<usize>,
    /// Split-T attention partials: `(m, l)` and the accumulated value per split and head.
    part_ml: PerSeq,
    part_acc: PerSeq,
    x: PerSeq,
    y: PerSeq,
    wave_size: u32,
    /// A pinned ring for the small per-visit host-to-device uploads. Pageable
    /// `hipMemcpy` runs on the legacy default stream, which synchronises with every other
    /// stream: each such upload drained the queue and left the GPU idle while the host
    /// computed the next visit. Async copies from pinned memory keep the queue intact.
    stage: Vec<scoria_hip_rt::PinnedBuf>,
    stage_slot: Vec<usize>,
    /// Device time in the attention half's final synchronise-plus-download, drained into
    /// `Model::profile` by `attn_half_device` (the MoE's own sync drains in `layer_forward`).
    prof_dl: f64,
    /// Bytes resident in VRAM, for the log line.
    pub resident: usize,
}

fn upload(ctx: &EngineContext, data: &[f32]) -> DeviceBuf {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let mut buf = DeviceBuf::alloc(bytes.len()).expect("VRAM allocation for a projection");
    buf.copy_from_host(bytes).expect("H2D upload");
    let _ = ctx;
    buf
}

/// The kernel that decodes `ty`, or `None` when the device has no codec for it.
///
/// Every encoding this checkpoint uses for a projection has one: Q4_K/Q5_K/Q6_K for the
/// attention weights, BF16 for the sink and K/V-convolution projections, F32 for the small
/// per-head tables.
/// The single-row GEMV for `ty` and its rows per 128-thread workgroup, mirroring the
/// dispatch `qwen2::launch_linear` uses at m=1.
fn gemv_kernel(ctx: &EngineContext, ty: GgmlType) -> Option<(scoria_hip_rt::KernelHandle, u32)> {
    let rows_per_wg = 128 / ctx.wave_size.clamp(1, 128);
    Some(match ty {
        GgmlType::F16 => (ctx.infer.gemv_f16_f32, 1),
        GgmlType::Q5_0 => (ctx.infer.gemv_q5_0_f32, rows_per_wg),
        GgmlType::Q8_0 => (ctx.infer.gemv_q8_0_f32, rows_per_wg),
        GgmlType::Q4K => (ctx.infer.gemv_q4_k_r4_f32, 4),
        GgmlType::Q6K => (ctx.infer.gemv_q6_k_f32, 2),
        _ => return None,
    })
}

/// Two copies of a buffer, selected by a shared cursor. Decode state that is per sequence (the
/// hidden state, the block snapshots, the scratch a visit overwrites, the attention partials)
/// is held twice so two sequences can run through the same visit chain; the host sets the cursor
/// to the sequence it is issuing launches for, and every existing access resolves to that copy.
/// With the cursor left at 0 the behaviour is bit-identical to a single sequence.
#[derive(Clone)]
struct SeqCursor(std::rc::Rc<std::cell::Cell<usize>>);

impl SeqCursor {
    fn new() -> Self {
        Self(std::rc::Rc::new(std::cell::Cell::new(0)))
    }
    /// Point every per-sequence buffer at `seq`. Unused until the batch-2 host loop lands, but
    /// it is the whole interface that loop needs.
    #[allow(dead_code)]
    fn select(&self, seq: usize) {
        self.0.set(seq);
    }
    fn get(&self) -> usize {
        self.0.get()
    }
}

struct PerSeq {
    bufs: Vec<DeviceBuf>,
    cur: SeqCursor,
}

impl PerSeq {
    /// `nseq` copies of a buffer of `bytes`, all resolving through the shared cursor.
    fn pair(nseq: usize, cur: &SeqCursor, bytes: usize, what: &str) -> Self {
        Self {
            bufs: (0..nseq.max(1))
                .map(|_| DeviceBuf::alloc(bytes).expect(what))
                .collect(),
            cur: cur.clone(),
        }
    }
}

impl std::ops::Deref for PerSeq {
    type Target = DeviceBuf;
    fn deref(&self) -> &DeviceBuf {
        &self.bufs[self.cur.0.get()]
    }
}

impl std::ops::DerefMut for PerSeq {
    fn deref_mut(&mut self) -> &mut DeviceBuf {
        let i = self.cur.0.get();
        &mut self.bufs[i]
    }
}

/// `SCORIA_SKIP_STAGE=proj,attn,...` omits those launches from a decode visit so a warm run can
/// attribute the token time to a stage group. The output is wrong by construction; only the
/// timing is meaningful, and every skipped buffer keeps its previous (finite) contents.
fn skip_stage(name: &str) -> bool {
    static MASK: std::sync::LazyLock<Vec<String>> = std::sync::LazyLock::new(|| {
        std::env::var("SCORIA_SKIP_STAGE")
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
            .unwrap_or_default()
    });
    MASK.iter().any(|s| s == name)
}

/// The codec ids `moe_expert_gemv_indirect` decodes, for the formats with no fused MoE kernel.
fn expert_codec(ty: GgmlType) -> Option<u32> {
    Some(match ty {
        GgmlType::IQ4NL => 1,
        GgmlType::IQ2XS => 2,
        GgmlType::IQ2S => 3,
        GgmlType::IQ3XXS => 4,
        GgmlType::IQ3S => 5,
        GgmlType::Q3K => 6,
        GgmlType::NVFP4 => 7,
        _ => return None,
    })
}

fn proj_kernel(ctx: &EngineContext, ty: GgmlType) -> Option<scoria_hip_rt::KernelHandle> {
    Some(match ty {
        GgmlType::F32 => ctx.infer.linear_f32,
        GgmlType::F16 => ctx.infer.linear_f16,
        GgmlType::BF16 => ctx.infer.linear_bf16,
        GgmlType::Q5_0 => ctx.infer.linear_q5_0,
        GgmlType::Q8_0 => ctx.infer.linear_q8_0,
        GgmlType::Q4K => ctx.infer.linear_q4_k,
        GgmlType::Q5K => ctx.infer.linear_q5_k,
        GgmlType::Q6K => ctx.infer.linear_q6_k,
        GgmlType::NVFP4 => ctx.infer.linear_nvfp4,
        GgmlType::IQ4NL => ctx.infer.linear_iq4nl,
        GgmlType::IQ2XS => ctx.infer.linear_iq2_xs,
        GgmlType::IQ2S => ctx.infer.linear_iq2_s,
        GgmlType::IQ3XXS => ctx.infer.linear_iq3_xxs,
        GgmlType::IQ3S => ctx.infer.linear_iq3_s,
        GgmlType::Q3K => ctx.infer.linear_q3_k,
        _ => return None,
    })
}

/// Upload one tensor in its stored encoding, with the kernel that decodes it.
fn upload_proj(ctx: &EngineContext, file: &GgufFile, name: &str) -> Option<ProjTensor> {
    let info = file.tensor(name)?;
    let handle = proj_kernel(ctx, info.ggml_type)?;
    let bytes = file.tensor_bytes(info).ok()?;
    let mut buf = DeviceBuf::alloc(bytes.len()).ok()?;
    buf.copy_from_host(bytes).ok()?;
    let gemv = gemv_kernel(ctx, info.ggml_type);
    Some(ProjTensor { buf, handle, gemv })
}

/// The fallback when a stored encoding has no device codec: the dequantised F32 copy.
fn upload_f32(ctx: &EngineContext, data: &[f32]) -> ProjTensor {
    ProjTensor {
        buf: upload(ctx, data),
        handle: ctx.infer.linear_f32,
        gemv: None,
    }
}

/// One pinned staging slot. The widest per-visit upload is the three q/k/v streams,
/// `3 * 2304 * 4 = 27.6 KiB`, so 64 KiB covers every caller.
///
/// The ring depth is a correctness bound, not a tuning knob: the host writes a slot and the
/// async copy reads it later, so a slot must not be reused until its copy has run. There is no
/// synchronisation inside a loop pass (~36 uploads), and 32 slots was shallow enough to
/// corrupt the decode (max |dlogit| 4.0e-03 against the host); 128 is clear of it. A captured
/// token also re-executes its uploads on replay, so the ring must not wrap *within* a token
/// either: 256 slots covers a token's ~200 uploads, which is what makes the captured copies
/// reproducible.
const STAGE_BYTES: usize = 1 << 16;
/// Ring depth: the host can only run a couple of visits ahead (each visit ends in a
/// download and a synchronisation), so 128 slots is far more than the in-flight window.
const STAGE_SLOTS: usize = 256;

impl Gpu {
    /// Point the device state and the launch stream at `seq`. The two `HipStream` handles are
    /// swapped rather than threaded, so every existing `&self.stream` in the visit path targets
    /// the sequence being issued and no launch site changes.
    fn select_seq(&mut self, seq: usize) {
        self.seq_cur.select(seq);
        if self.cur_stream != seq {
            // `streams[cur_stream]` holds a spare handle, so this moves the live handle to
            // `stream` and leaves the spare in the slot we just left.
            let cur = self.cur_stream;
            std::mem::swap(&mut self.stream, &mut self.streams[seq]);
            if cur != seq {
                let (a, b) = (cur.min(seq), cur.max(seq));
                let (lo, hi) = self.streams.split_at_mut(b);
                std::mem::swap(&mut lo[a], &mut hi[0]);
            }
            self.cur_stream = seq;
        }
    }

    /// Uploads `src` on `self.stream` through the pinned ring, without a device-wide sync.
    fn stage_upload(&mut self, dev: *mut c_void, src: &[u8]) -> Option<()> {
        if src.len() > STAGE_BYTES {
            return None;
        }
        let seq = self.seq_cur.get();
        let slot = self.stage_slot[seq] % STAGE_SLOTS;
        self.stage_slot[seq] += 1;
        let base = slot * STAGE_BYTES;
        self.stage[seq].as_mut_slice()[base..base + src.len()].copy_from_slice(src);
        let src_ptr = unsafe { self.stage[seq].as_ptr().add(base) };
        unsafe { scoria_hip_rt::DeviceBuf::h2d_async(dev, src_ptr, src.len(), &self.stream) }
            .ok()?;
        Some(())
    }

    /// `out = (1 - tanh(forget . z)) * hidden + tanh(gain . z) * message`, two launches:
    /// the latent projection spread over `rank` blocks and the elementwise apply. One block
    /// per gate read the whole 1.2 MB `down` on a single CU and cost ~75 us.
    #[allow(clippy::too_many_arguments)]
    fn msg_gate_launch(
        &mut self,
        layer: usize,
        slot: usize,
        hidden: *mut c_void,
        message: *mut c_void,
        out: *mut c_void,
        n_embd: usize,
        eps: f32,
        m: usize,
    ) -> Option<()> {
        let (down, forget, gain, rank) = {
            let g = self.gates.get(layer)?.as_ref()?.get(slot)?;
            (g.down.as_ptr(), g.forget.as_ptr(), g.gain.as_ptr(), g.rank)
        };
        if rank == 0 || rank > 256 {
            return None;
        }
        let z = self.gate_z.as_ptr();
        let mut down_p = down;
        let mut hidden_p = hidden;
        let mut message_p = message;
        let mut z_p = z;
        let mut n_embd_u = n_embd as u32;
        let mut rank_u = rank as u32;
        let mut eps_f = eps;
        let mut m_u = m as u32;
        let mut args: [*mut c_void; 8] = [
            &mut down_p as *mut *mut c_void as *mut c_void,
            &mut hidden_p as *mut *mut c_void as *mut c_void,
            &mut message_p as *mut *mut c_void as *mut c_void,
            &mut z_p as *mut *mut c_void as *mut c_void,
            &mut n_embd_u as *mut u32 as *mut c_void,
            &mut rank_u as *mut u32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.msg_gate_z_f32,
                    [rank as u32, m as u32, 1],
                    [128, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        let mut forget_p = forget;
        let mut gain_p = gain;
        let mut z_p = z;
        let mut hidden_p = hidden;
        let mut message_p = message;
        let mut out_p = out;
        let mut n_embd_u = n_embd as u32;
        let mut rank_u = rank as u32;
        let mut m_u = m as u32;
        let mut args: [*mut c_void; 9] = [
            &mut forget_p as *mut *mut c_void as *mut c_void,
            &mut gain_p as *mut *mut c_void as *mut c_void,
            &mut z_p as *mut *mut c_void as *mut c_void,
            &mut hidden_p as *mut *mut c_void as *mut c_void,
            &mut message_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut n_embd_u as *mut u32 as *mut c_void,
            &mut rank_u as *mut u32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.msg_gate_apply_f32,
                    [(n_embd as u32).div_ceil(256), m as u32, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        Some(())
    }

    /// `block_attention(queries, n_blocks, blocks_dev, partial) -> out`, on the card.
    ///
    /// `blocks_dev` is the snapshot array; `partial` is the current hidden state (or, for the
    /// MoE input, the attention residual) and is appended as the last snapshot, exactly as the
    /// host `block_attention` appends `h`.
    #[allow(clippy::too_many_arguments)]
    fn block_attn_launch(
        &mut self,
        queries: *mut c_void,
        n_q: usize,
        blocks_ptr: *mut c_void,
        n_blocks: usize,
        partial: *mut c_void,
        out: *mut c_void,
        n_embd: usize,
        eps: f32,
    ) -> Option<()> {
        if n_q == 0 || n_blocks + 1 > 8 {
            return None;
        }
        let mut q = queries;
        let mut blocks = blocks_ptr;
        let mut p = partial;
        let mut o = out;
        let mut nq = n_q as u32;
        let mut nb = n_blocks as u32;
        let mut ne = n_embd as u32;
        let mut eps_f = eps;
        let mut args: [*mut c_void; 8] = [
            &mut q as *mut *mut c_void as *mut c_void,
            &mut blocks as *mut *mut c_void as *mut c_void,
            &mut p as *mut *mut c_void as *mut c_void,
            &mut o as *mut *mut c_void as *mut c_void,
            &mut nq as *mut u32 as *mut c_void,
            &mut nb as *mut u32 as *mut c_void,
            &mut ne as *mut u32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.block_attn_f32,
                    [n_q as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        Some(())
    }

    /// The four loop message vectors for one layer, computed on the card from the previous
    /// pass's snapshots and hidden state (`block_attention(msg_query, 4, prev_blocks,
    /// prev_hidden)`), so a pass needs no host round trip between its visits.
    fn messages_launch(
        &mut self,
        layer: usize,
        n_prev_blocks: usize,
        n_embd: usize,
        eps: f32,
    ) -> Option<()> {
        let q = self.dev_attn.get(layer)?.as_ref()?.msg_q.as_ref()?.as_ptr();
        let blocks = self.prev_blocks.as_ptr();
        let hidden = self.prev_hidden.as_ptr();
        let out = self.msg_dev.as_ptr();
        self.block_attn_launch(q, 4, blocks, n_prev_blocks, hidden, out, n_embd, eps)
    }

    /// One visit start to finish on the card. Nothing synchronises: `h_dev` is both the input
    /// and the output, so the whole token's 48 visits stay in one queue and the GEMVs run at
    /// their queued rate instead of paying the cold-start ramp before every stage.
    ///
    /// The stages are the host path's, in the same order: the q/k/v streams from
    /// `attn_res_query`, the loop message gates and the input norms, the six projections, the
    /// prepare chain, the relative-position bias, ring attention, the output gate, `W_o`, the
    /// attention post-convolution, the block boundary plus the `ffn_res_query` block attention,
    /// and the MoE with the fused reduce + `ffn_post_conv` + residual epilogue.
    /// The per-codec indirect expert GEMV.
    fn moe_gemv_handle(&self, codec: u32) -> Option<scoria_hip_rt::KernelHandle> {
        Some(match codec {
            1 => self.ctx.infer.moe_gemv_iq4nl,
            2 => self.ctx.infer.moe_gemv_iq2_xs,
            3 => self.ctx.infer.moe_gemv_iq2_s,
            4 => self.ctx.infer.moe_gemv_iq3_xxs,
            5 => self.ctx.infer.moe_gemv_iq3_s,
            6 => self.ctx.infer.moe_gemv_q3_k,
            7 => self.ctx.infer.moe_gemv_nvfp4,
            _ => return None,
        })
    }

    /// Whether this layer's experts can run through the generic indirect GEMV (the six
    /// codecs with no fused kernel), reading the routed ids on the card.
    fn moe_generic_ready(&self, layer: usize) -> bool {
        self.experts.get(layer).is_some_and(|e| {
            e.as_ref().is_some_and(|e| {
                let gu = e.gate_up.as_ref();
                let dn = e.down.as_ref();
                gu.is_some_and(|t| expert_codec(t.format).is_some())
                    && dn.is_some_and(|t| expert_codec(t.format).is_some())
                    && e.router.is_some()
            })
        })
    }

    /// Whether this layer's experts can run through the indirect NVFP4 kernels.
    fn moe_indirect_ready(&self, layer: usize) -> bool {
        self.experts.get(layer).is_some_and(|e| {
            e.as_ref().is_some_and(|e| {
                e.gate_up
                    .as_ref()
                    .is_some_and(|t| t.format == GgmlType::NVFP4)
                    && e.down.as_ref().is_some_and(|t| t.format == GgmlType::NVFP4)
                    && e.router.is_some()
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_chain(
        &mut self,
        layer: usize,
        visit: usize,
        pos: usize,
        n_embd: usize,
        eps: f32,
        msg: Option<&[Vec<f32>]>,
        msg_on_card: bool,
        seq: usize,
    ) -> Option<()> {
        static STAGE_PROF: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("SCORIA_STAGE_PROF").is_some());
        let stage_prof = *STAGE_PROF && visit <= 2;
        let mut t_stage = std::time::Instant::now();
        macro_rules! mark {
            ($($name:literal),* $(,)?) => {
                if stage_prof {
                    self.stream.synchronize().ok()?;
                    eprintln!("[stage] visit {visit} {}: {:.1} us", $($name),*, t_stage.elapsed().as_secs_f64() * 1e6);
                    t_stage = std::time::Instant::now();
                }
                let _ = &t_stage;
            };
        }
        let (attn_q, ffn_q, boundary, ffn_post_conv) = {
            let t = self.dev_attn.get(layer)?.as_ref()?;
            (
                t.attn_q.as_ref().map(|b| b.as_ptr()),
                t.ffn_q.as_ref().map(|b| b.as_ptr()),
                t.boundary,
                t.ffn_post_conv.as_ptr(),
            )
        };
        ffn_q?;
        // The message vectors for all four gates: either uploaded from the host or computed
        // here from the previous pass's card state.
        if msg_on_card {
            let n_prev = self.n_prev_blocks[seq];
            self.messages_launch(layer, n_prev, n_embd, eps)?;
        } else if let Some(msg) = msg {
            let mut flat = Vec::with_capacity(4 * n_embd);
            for m in msg.iter().take(4) {
                flat.extend_from_slice(m);
            }
            let bytes =
                unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
            self.stage_upload(self.msg_dev.as_ptr(), bytes)?;
        }

        // 1. The three q/k/v streams.
        match attn_q {
            _ if skip_stage("streams") => {}
            Some(q) => {
                let h = self.h_dev.as_ptr();
                let s = self.streams_dev.as_ptr();
                let blocks = self.blocks_dev.as_ptr();
                self.block_attn_launch(q, 3, blocks, self.n_blocks[seq], h, s, n_embd, eps)?;
            }
            None => {
                // Layer 0 has no residual query: every stream *is* the hidden state.
                let bytes = n_embd * 4;
                for slot in 0..3usize {
                    self.streams_dev
                        .copy_from_device_async(slot * bytes, &self.h_dev, 0, bytes, &self.stream)
                        .ok()?;
                }
            }
        }

        mark!("uploads+streams");
        // 2. Gates, norms, projections, prepare chain, bias, attention, `W_o`, post-conv.
        let ins = AttnInputs {
            block_residual: Vec::new(),
            qn: Vec::new(),
            kn: Vec::new(),
            vn: Vec::new(),
            tau: 0.0,
            prenorm: msg_on_card || msg.is_some(),
            streams_on_card: true,
        };
        let kept = self.attn_finish_device(layer, visit, &ins, pos, n_embd, eps, msg, true, seq)?;
        if !kept.is_empty() {
            return None;
        }

        mark!("attn half (gates norms proj prep attn Wo postconv)");
        // 3. The attention residual, the block boundary and the MoE input.
        let resid = if skip_stage("tail") {
            self.out_buf.as_ptr()
        } else {
            let out_ptr = self.out_buf.as_ptr();
            if boundary {
                let bytes = n_embd * 4;
                let dst = self.n_blocks[seq] * bytes;
                self.blocks_dev
                    .copy_from_device_async(dst, &self.h_dev, 0, bytes, &self.stream)
                    .ok()?;
                self.n_blocks[seq] += 1;
                out_ptr
            } else {
                let mut dst = out_ptr;
                let mut src = self.h_dev.as_ptr();
                let mut n = n_embd as u32;
                let mut args: [*mut c_void; 3] = [
                    &mut dst as *mut *mut c_void as *mut c_void,
                    &mut src as *mut *mut c_void as *mut c_void,
                    &mut n as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.add_inplace_f32,
                            [(n_embd as u32).div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
                out_ptr
            }
        };
        if !skip_stage("tail") {
            let n_blocks = self.n_blocks[seq];
            let blocks = self.blocks_dev.as_ptr();
            self.block_attn_launch(
                ffn_q?,
                1,
                blocks,
                n_blocks,
                resid,
                self.ffn_in_dev.as_ptr(),
                n_embd,
                eps,
            )?;
        }
        ffn_q?;

        // 3b. A layer whose experts are not NVFP4 cannot run the indirect kernels: hand the
        //     MoE input and the residual to the host rather than falling back for the token.
        mark!("tail (add + ffn block attn)");
        // 4. The MoE: gate (slot 3) and input norm into `gate_out`, then the experts and the
        //    fused reduce + `ffn_post_conv` + residual epilogue that writes `h_dev`.
        let ffn_norm = self.dev_attn.get(layer)?.as_ref()?.ffn_norm.as_ptr();
        let ffn_conv = self.dev_visits[seq].get(visit)?.as_ref()?.ffn_conv.as_ptr();
        let x_dev = if (msg_on_card || msg.is_some()) && !skip_stage("moegate") {
            let hidden_p = self.ffn_in_dev.as_ptr();
            let message_p =
                unsafe { (self.msg_dev.as_ptr() as *mut u8).add(3 * n_embd * 4) as *mut c_void };
            let out_p = self.gate_out.as_ptr();
            if self
                .msg_gate_launch_grp(layer, &[3], hidden_p, message_p, out_p, n_embd, eps)
                .is_none()
            {
                self.msg_gate_launch(layer, 3, hidden_p, message_p, out_p, n_embd, eps, 1)?;
            }
            out_p
        } else {
            let bytes = n_embd * 4;
            self.gate_out
                .copy_from_device_async(0, &self.ffn_in_dev, 0, bytes, &self.stream)
                .ok()?;
            self.gate_out.as_ptr()
        };
        {
            let mut x_in = x_dev;
            let mut w = ffn_norm;
            let mut x_out = x_dev;
            let mut n_tokens = 1u32;
            let mut n_embd_u = n_embd as u32;
            let mut eps_f = eps;
            let mut args: [*mut c_void; 6] = [
                &mut x_in as *mut *mut c_void as *mut c_void,
                &mut w as *mut *mut c_void as *mut c_void,
                &mut x_out as *mut *mut c_void as *mut c_void,
                &mut n_tokens as *mut u32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.rmsnorm_f32,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        if !self.moe_indirect_ready(layer) {
            // No fused NVFP4 kernel for this layer's experts: route on the card and run one
            // indirect GEMV per routed expert, so there is no routing round trip either.
            let ffn_conv = self.dev_visits[seq].get(visit)?.as_ref()?.ffn_conv.as_ptr();
            self.moe_generic_into(
                layer,
                x_dev,
                resid,
                ffn_post_conv,
                ffn_conv,
                self.h_dev.as_ptr(),
                n_embd,
                {
                    let e = self.experts.get(layer)?.as_ref()?;
                    e.gate_up.as_ref()?.rows / 2
                },
            )?;
            return Some(());
        }

        let epilogue = MoeEpilogue {
            residual: resid,
            post_w: ffn_post_conv,
            post_cache: ffn_conv,
            out: self.h_dev.as_ptr(),
            boundary: false,
        };
        mark!("moe gate+norm+experts+epilogue");
        if skip_stage("experts") {
            return Some(());
        }
        self.run_moe_indirect_at(layer, &[], Some(x_dev), 1, n_embd, Some(epilogue))?;
        mark!("nvfp4 fused moe");
        Some(())
    }

    /// The MoE for a layer whose experts have no fused kernel, entirely on the card: the
    /// router (`inkling2_router_topk_f32`), one indirect GEMV for gate/up with `grid.y`
    /// selecting `ids[grid.y]`, the softcapped SwiGLU, one indirect GEMV for down, and the
    /// fused reduce + `ffn_post_conv` + residual epilogue. No synchronisation, and no routing
    /// round trip: the weight pointers are chosen by the kernel.
    #[allow(clippy::too_many_arguments)]
    fn moe_generic_into(
        &mut self,
        layer: usize,
        x_dev: *mut c_void,
        residual: *mut c_void,
        post_w: *mut c_void,
        post_cache: *mut c_void,
        out_dev: *mut c_void,
        n_embd: usize,
        ff: usize,
    ) -> Option<()> {
        let (
            gu_ptr,
            gu_slab,
            gu_rows,
            gu_outer,
            gu_codec,
            dn_ptr,
            dn_slab,
            dn_rows,
            dn_outer,
            dn_codec,
            router_w,
            router_b,
            scale,
            n_experts,
            top_k,
            softmax,
            gate_cap,
            up_cap,
        ) = {
            let e = self.experts.get(layer)?.as_ref()?;
            let gu = e.gate_up.as_ref()?;
            let dn = e.down.as_ref()?;
            let r = e.router.as_ref()?;
            (
                gu.buf.as_ptr(),
                gu.slab,
                gu.rows,
                gu.outer_dev.as_ptr(),
                expert_codec(gu.format)?,
                dn.buf.as_ptr(),
                dn.slab,
                dn.rows,
                dn.outer_dev.as_ptr(),
                expert_codec(dn.format)?,
                r.w.as_ptr(),
                r.bias.as_ptr(),
                r.scale,
                r.n_experts,
                r.top_k,
                r.softmax,
                r.gate_cap,
                r.up_cap,
            )
        };
        if gu_rows != 2 * ff || dn_rows != n_embd {
            return None;
        }
        self.ensure_moe_scratch(1, n_experts, top_k, ff, n_embd)?;
        let (ids, wts, act, swig, down) = {
            let cur = self.seq_cur.get();
            let s = self.moe[cur].as_ref()?;
            (
                s.ids.as_ptr(),
                s.wts.as_ptr(),
                s.act.as_ptr(),
                s.swig.as_ptr(),
                s.down.as_ptr(),
            )
        };
        let waves_per_wg = 256u32 / self.wave_size.max(1);

        // The router, on the card.
        {
            let mut rw = router_w;
            let mut rb = router_b;
            let mut xp = x_dev;
            let mut idp = ids;
            let mut wp = wts;
            let mut ne = n_experts as u32;
            let mut embd = n_embd as u32;
            let mut tk = top_k as u32;
            let mut sc = scale;
            let mut sm = u32::from(softmax);
            let mut args: [*mut c_void; 10] = [
                &mut rw as *mut *mut c_void as *mut c_void,
                &mut rb as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut wp as *mut *mut c_void as *mut c_void,
                &mut ne as *mut u32 as *mut c_void,
                &mut embd as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut sc as *mut f32 as *mut c_void,
                &mut sm as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_router_topk_f32,
                        [1, 1, 1],
                        [n_experts as u32, 1, 1],
                        (n_experts * 4) as u32,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        // One indirect GEMV: `grid.y` picks the routed expert inside the kernel.
        let gu_handle = self.moe_gemv_handle(gu_codec)?;
        let dn_handle = self.moe_gemv_handle(dn_codec)?;
        let gemv = |gpu: &mut Gpu,
                    handle: scoria_hip_rt::KernelHandle,
                    weight: *mut c_void,
                    slab: usize,
                    rows: usize,
                    k: usize,
                    inp: *mut c_void,
                    outp: *mut c_void,
                    outer: *mut c_void,
                    apply_outer: u32,
                    x_stride: usize|
         -> Option<()> {
            let mut w = weight;
            let mut idp = ids;
            let mut xp = inp;
            let mut yp = outp;
            let mut op = outer;
            let mut slab_u = slab as u32;
            let mut rows_u = rows as u32;
            let mut k_u = k as u32;
            let mut tk = top_k as u32;
            let mut ao = apply_outer;
            let mut xs = x_stride as u32;
            let mut mp = 1u32;
            let mut xps = k as u32;
            let mut args: [*mut c_void; 13] = [
                &mut w as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut op as *mut *mut c_void as *mut c_void,
                &mut slab_u as *mut u32 as *mut c_void,
                &mut rows_u as *mut u32 as *mut c_void,
                &mut k_u as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut ao as *mut u32 as *mut c_void,
                &mut xs as *mut u32 as *mut c_void,
                &mut mp as *mut u32 as *mut c_void,
                &mut xps as *mut u32 as *mut c_void,
            ];
            unsafe {
                gpu.ctx
                    .infer_module
                    .launch_handle(
                        handle,
                        [(rows as u32).div_ceil(waves_per_wg), 1, top_k as u32],
                        [256, 1, 1],
                        0,
                        &gpu.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            Some(())
        };
        gemv(
            self, gu_handle, gu_ptr, gu_slab, gu_rows, n_embd, x_dev, act, gu_outer, 0, 0,
        )?;
        {
            let mut v = act;
            let mut sc = gu_outer;
            let mut idp = ids;
            let mut o = swig;
            let mut ff_u = ff as u32;
            let mut n_slots = top_k as u32;
            let mut gc = gate_cap;
            let mut uc = up_cap;
            let mut args: [*mut c_void; 8] = [
                &mut v as *mut *mut c_void as *mut c_void,
                &mut sc as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut o as *mut *mut c_void as *mut c_void,
                &mut ff_u as *mut u32 as *mut c_void,
                &mut n_slots as *mut u32 as *mut c_void,
                &mut gc as *mut f32 as *mut c_void,
                &mut uc as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.swiglu_capped_f32,
                        [(ff as u32).div_ceil(256), top_k as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        gemv(
            self, dn_handle, dn_ptr, dn_slab, dn_rows, ff, swig, down, dn_outer, 1, ff,
        )?;
        {
            let mut d = down;
            let mut w = wts;
            let mut assign: *mut c_void = std::ptr::null_mut();
            let mut res = residual;
            let mut pw = post_w;
            let mut pc = post_cache;
            let mut o = out_dev;
            let mut ne = n_embd as u32;
            let mut tk = top_k as u32;
            let mut m = 1u32;
            let mut boundary = 0u32;
            let mut args: [*mut c_void; 11] = [
                &mut d as *mut *mut c_void as *mut c_void,
                &mut w as *mut *mut c_void as *mut c_void,
                &mut assign as *mut *mut c_void as *mut c_void,
                &mut res as *mut *mut c_void as *mut c_void,
                &mut pw as *mut *mut c_void as *mut c_void,
                &mut pc as *mut *mut c_void as *mut c_void,
                &mut o as *mut *mut c_void as *mut c_void,
                &mut ne as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut m as *mut u32 as *mut c_void,
                &mut boundary as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.moe_reduce_postconv_f32,
                        [(n_embd as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        Some(())
    }

    /// The generic device MoE for `m` positions in five launches: one router over the chunk,
    /// one indirect gate/up GEMV with the position on the grid's `y` axis and the routed slot
    /// on `z`, the softcapped SwiGLU, one indirect down GEMV, and the fused
    /// reduce + `ffn_post_conv` + residual epilogue.
    ///
    /// The per-position form issued ~600 launches per visit (19 per position) and measured the
    /// same as the gathered host path: at this size the launch, not the weights, is the cost.
    #[allow(clippy::too_many_arguments)]
    fn moe_generic_chunk_m(
        &mut self,
        layer: usize,
        moe_ins: &[Vec<f32>],
        residuals: &[Vec<f32>],
        post_w: *mut c_void,
        post_cache: *mut c_void,
        n_embd: usize,
        ff: usize,
    ) -> Option<Vec<f32>> {
        let m = moe_ins.len();
        if m == 0 || m > CHUNK_MAX || residuals.len() != m {
            return None;
        }
        let (
            gu_ptr,
            gu_slab,
            gu_rows,
            gu_outer,
            gu_codec,
            dn_ptr,
            dn_slab,
            dn_rows,
            dn_outer,
            dn_codec,
            router_w,
            router_b,
            scale,
            n_experts,
            top_k,
            softmax,
            gate_cap,
            up_cap,
        ) = {
            let e = self.experts.get(layer)?.as_ref()?;
            let gu = e.gate_up.as_ref()?;
            let dn = e.down.as_ref()?;
            let r = e.router.as_ref()?;
            (
                gu.buf.as_ptr(),
                gu.slab,
                gu.rows,
                gu.outer_dev.as_ptr(),
                expert_codec(gu.format)?,
                dn.buf.as_ptr(),
                dn.slab,
                dn.rows,
                dn.outer_dev.as_ptr(),
                expert_codec(dn.format)?,
                r.w.as_ptr(),
                r.bias.as_ptr(),
                r.scale,
                r.n_experts,
                r.top_k,
                r.softmax,
                r.gate_cap,
                r.up_cap,
            )
        };
        if gu_rows != 2 * ff || dn_rows != n_embd {
            return None;
        }
        let mut x_flat = Vec::with_capacity(m * n_embd);
        let mut r_flat = Vec::with_capacity(m * n_embd);
        for i in 0..m {
            if moe_ins[i].len() != n_embd || residuals[i].len() != n_embd {
                return None;
            }
            x_flat.extend_from_slice(&moe_ins[i]);
            r_flat.extend_from_slice(&residuals[i]);
        }
        if 2 * m * n_embd * 4 > self.chunk_stage.bytes() {
            return None;
        }
        {
            let xb = unsafe {
                std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, x_flat.len() * 4)
            };
            let rb = unsafe {
                std::slice::from_raw_parts(r_flat.as_ptr() as *const u8, r_flat.len() * 4)
            };
            let stage = self.chunk_stage.as_mut_slice();
            stage[..x_flat.len() * 4].copy_from_slice(xb);
            let off = m * n_embd * 4;
            stage[off..off + r_flat.len() * 4].copy_from_slice(rb);
        }
        let x_dev = self.gate_in.as_ptr();
        let r_dev = unsafe { (x_dev as *mut u8).add(m * n_embd * 4) as *mut c_void };
        let base = self.chunk_stage.as_ptr();
        unsafe {
            scoria_hip_rt::DeviceBuf::h2d_async(x_dev, base, x_flat.len() * 4, &self.stream)
                .ok()?;
            scoria_hip_rt::DeviceBuf::h2d_async(
                r_dev,
                base.add(m * n_embd * 4),
                r_flat.len() * 4,
                &self.stream,
            )
            .ok()?;
        }
        self.ensure_moe_scratch(m, n_experts, top_k, ff, n_embd)?;
        let (ids, wts, act, swig, down) = {
            let cur = self.seq_cur.get();
            let s = self.moe[cur].as_ref()?;
            (
                s.ids.as_ptr(),
                s.wts.as_ptr(),
                s.act.as_ptr(),
                s.swig.as_ptr(),
                s.down.as_ptr(),
            )
        };
        // 1. The router, one block per position.
        {
            let mut rw = router_w;
            let mut rb = router_b;
            let mut xp = x_dev;
            let mut idp = ids;
            let mut wp = wts;
            let mut ne = n_experts as u32;
            let mut embd = n_embd as u32;
            let mut tk = top_k as u32;
            let mut sc = scale;
            let mut sm = u32::from(softmax);
            let mut args: [*mut c_void; 10] = [
                &mut rw as *mut *mut c_void as *mut c_void,
                &mut rb as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut wp as *mut *mut c_void as *mut c_void,
                &mut ne as *mut u32 as *mut c_void,
                &mut embd as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut sc as *mut f32 as *mut c_void,
                &mut sm as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_router_topk_f32,
                        [1, m as u32, 1],
                        [n_experts as u32, 1, 1],
                        (n_experts * 4) as u32,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        // 2. gate/up over every (position, slot); the input is shared across slots.
        let gu_handle = self.moe_gemv_handle(gu_codec)?;
        let dn_handle = self.moe_gemv_handle(dn_codec)?;
        {
            let waves_per_wg = 256u32 / self.wave_size.max(1);
            let mut w = gu_ptr;
            let mut idp = ids;
            let mut xp = x_dev;
            let mut yp = act;
            let mut op = gu_outer;
            let mut slab_u = gu_slab as u32;
            let mut rows_u = gu_rows as u32;
            let mut k_u = n_embd as u32;
            let mut tk = top_k as u32;
            let mut ao = 0u32;
            let mut xs = 0u32;
            let mut mp = m as u32;
            let mut xps = n_embd as u32;
            let mut args: [*mut c_void; 13] = [
                &mut w as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut op as *mut *mut c_void as *mut c_void,
                &mut slab_u as *mut u32 as *mut c_void,
                &mut rows_u as *mut u32 as *mut c_void,
                &mut k_u as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut ao as *mut u32 as *mut c_void,
                &mut xs as *mut u32 as *mut c_void,
                &mut mp as *mut u32 as *mut c_void,
                &mut xps as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        gu_handle,
                        [
                            (gu_rows as u32).div_ceil(waves_per_wg),
                            m as u32,
                            top_k as u32,
                        ],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        // 3. Softcapped SwiGLU, the expert's own outer scale applied before the caps.
        {
            let mut v = act;
            let mut sc = gu_outer;
            let mut idp = ids;
            let mut o = swig;
            let mut ff_u = ff as u32;
            let mut n_slots = (m * top_k) as u32;
            let mut gc = gate_cap;
            let mut uc = up_cap;
            let mut args: [*mut c_void; 8] = [
                &mut v as *mut *mut c_void as *mut c_void,
                &mut sc as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut o as *mut *mut c_void as *mut c_void,
                &mut ff_u as *mut u32 as *mut c_void,
                &mut n_slots as *mut u32 as *mut c_void,
                &mut gc as *mut f32 as *mut c_void,
                &mut uc as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.swiglu_capped_f32,
                        [(ff as u32).div_ceil(256), (m * top_k) as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        // 4. down, one input per (position, slot).
        {
            let waves_per_wg = 256u32 / self.wave_size.max(1);
            let mut w = dn_ptr;
            let mut idp = ids;
            let mut xp = swig;
            let mut yp = down;
            let mut op = dn_outer;
            let mut slab_u = dn_slab as u32;
            let mut rows_u = dn_rows as u32;
            let mut k_u = ff as u32;
            let mut tk = top_k as u32;
            let mut ao = 1u32;
            let mut xs = ff as u32;
            let mut mp = m as u32;
            let mut xps = (top_k * ff) as u32;
            let mut args: [*mut c_void; 13] = [
                &mut w as *mut *mut c_void as *mut c_void,
                &mut idp as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut yp as *mut *mut c_void as *mut c_void,
                &mut op as *mut *mut c_void as *mut c_void,
                &mut slab_u as *mut u32 as *mut c_void,
                &mut rows_u as *mut u32 as *mut c_void,
                &mut k_u as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut ao as *mut u32 as *mut c_void,
                &mut xs as *mut u32 as *mut c_void,
                &mut mp as *mut u32 as *mut c_void,
                &mut xps as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        dn_handle,
                        [
                            (dn_rows as u32).div_ceil(waves_per_wg),
                            m as u32,
                            top_k as u32,
                        ],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        // 5. The epilogue over every position.
        let out_dev = self.chunk_out.as_ptr();
        {
            let mut d = down;
            let mut w = wts;
            let mut assign: *mut c_void = std::ptr::null_mut();
            let mut res = r_dev;
            let mut pw = post_w;
            let mut pc = post_cache;
            let mut o = out_dev;
            let mut ne = n_embd as u32;
            let mut tk = top_k as u32;
            let mut m_u = m as u32;
            let mut boundary = 0u32;
            let mut args: [*mut c_void; 11] = [
                &mut d as *mut *mut c_void as *mut c_void,
                &mut w as *mut *mut c_void as *mut c_void,
                &mut assign as *mut *mut c_void as *mut c_void,
                &mut res as *mut *mut c_void as *mut c_void,
                &mut pw as *mut *mut c_void as *mut c_void,
                &mut pc as *mut *mut c_void as *mut c_void,
                &mut o as *mut *mut c_void as *mut c_void,
                &mut ne as *mut u32 as *mut c_void,
                &mut tk as *mut u32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut boundary as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.moe_reduce_postconv_f32,
                        [(n_embd as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        self.stream.synchronize().ok()?;
        let mut out = vec![0f32; m * n_embd];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        self.chunk_out.copy_to_host(dst).ok()?;
        Some(out)
    }

    /// The generic device MoE for `m` positions of one layer: one call per position into the
    /// same scratch, all on one stream, one download of the epilogue's output.
    ///
    /// The per-position calls run in stream order, so the `ffn_post_conv` cache advances across
    /// positions exactly as the host's `ffn_half` loop does. This replaces the gathered host
    /// path, which launched one kernel per distinct expert (~100 per visit at chunk 32).
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)]
    fn moe_generic_chunk_per_position(
        &mut self,
        layer: usize,
        moe_ins: &[Vec<f32>],
        residuals: &[Vec<f32>],
        post_w: *mut c_void,
        post_cache: *mut c_void,
        n_embd: usize,
        ff: usize,
    ) -> Option<Vec<f32>> {
        let m = moe_ins.len();
        if m == 0 || m > CHUNK_MAX || residuals.len() != m {
            return None;
        }
        let mut x_flat = Vec::with_capacity(m * n_embd);
        let mut r_flat = Vec::with_capacity(m * n_embd);
        for i in 0..m {
            if moe_ins[i].len() != n_embd || residuals[i].len() != n_embd {
                return None;
            }
            x_flat.extend_from_slice(&moe_ins[i]);
            r_flat.extend_from_slice(&residuals[i]);
        }
        // `gate_in` holds both chunk-sized vectors side by side.
        let x_dev = self.gate_in.as_ptr();
        let r_dev = unsafe { (x_dev as *mut u8).add(m * n_embd * 4) as *mut c_void };
        let xb =
            unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, x_flat.len() * 4) };
        let rb =
            unsafe { std::slice::from_raw_parts(r_flat.as_ptr() as *const u8, r_flat.len() * 4) };
        // Chunk-sized (294 KiB each), so they bypass the per-visit ring and go through a
        // pinned buffer of their own. A synchronous copy here would drain the stream; the
        // buffer is not rewritten until this visit's synchronisation.
        let need = 2 * m * n_embd * 4;
        if need > self.chunk_stage.bytes() {
            return None;
        }
        {
            let stage = self.chunk_stage.as_mut_slice();
            stage[..x_flat.len() * 4].copy_from_slice(xb);
            let off = m * n_embd * 4;
            stage[off..off + r_flat.len() * 4].copy_from_slice(rb);
        }
        let base = self.chunk_stage.as_ptr();
        unsafe {
            scoria_hip_rt::DeviceBuf::h2d_async(x_dev, base, x_flat.len() * 4, &self.stream)
                .ok()?;
            scoria_hip_rt::DeviceBuf::h2d_async(
                r_dev,
                base.add(m * n_embd * 4),
                r_flat.len() * 4,
                &self.stream,
            )
            .ok()?;
        }
        let out_dev = self.chunk_out.as_ptr();
        for i in 0..m {
            let xp = unsafe { (x_dev as *mut u8).add(i * n_embd * 4) as *mut c_void };
            let rp = unsafe { (r_dev as *mut u8).add(i * n_embd * 4) as *mut c_void };
            let op = unsafe { (out_dev as *mut u8).add(i * n_embd * 4) as *mut c_void };
            self.moe_generic_into(layer, xp, rp, post_w, post_cache, op, n_embd, ff)?;
        }
        self.stream.synchronize().ok()?;
        let mut out = vec![0f32; m * n_embd];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        self.chunk_out.copy_to_host(dst).ok()?;
        Some(out)
    }

    /// The message gate for a *group* of slots in two launches: `grid.y` is the slot and the
    /// slot's `down`/`forget`/`gain` come from a device array of pointers.
    ///
    /// The loop's four gates were eight launches per loop visit (`msg_gate_z` +
    /// `msg_gate_apply` per slot); the three attention streams are one group and the MoE gate is
    /// the other, so it is four. All four gates in this checkpoint share a rank, which the
    /// caller checks; a layer whose ranks differ keeps the per-slot launches.
    #[allow(clippy::too_many_arguments)]
    fn msg_gate_launch_grp(
        &mut self,
        layer: usize,
        slots: &[usize],
        hidden: *mut c_void,
        message: *mut c_void,
        out: *mut c_void,
        n_embd: usize,
        eps: f32,
    ) -> Option<()> {
        let n_slots = slots.len();
        if n_slots == 0 || n_slots > 4 {
            return None;
        }
        let (ranks, down_ptrs, forget_ptrs, gain_ptrs) = {
            let gs = self.gates.get(layer)?.as_ref()?;
            let mut ranks = Vec::with_capacity(n_slots);
            let mut down = Vec::with_capacity(n_slots);
            let mut forget = Vec::with_capacity(n_slots);
            let mut gain = Vec::with_capacity(n_slots);
            for &s in slots {
                let g = gs.get(s)?;
                ranks.push(g.rank as u64);
                down.push(g.down.as_ptr() as u64);
                forget.push(g.forget.as_ptr() as u64);
                gain.push(g.gain.as_ptr() as u64);
            }
            (ranks, down, forget, gain)
        };
        let rank = ranks[0] as usize;
        if ranks.iter().any(|&r| r as usize != rank) || rank == 0 || rank > 256 {
            return None;
        }
        // The device arrays of pointers live in `gate_in` (unused at this point in a visit):
        // `[down][forget][gain]`, `n_slots` u64 each, followed by the pointer arrays' own
        // addresses are what the kernel reads.
        let base = self.gate_in.as_ptr();
        let mut flat = Vec::with_capacity(3 * n_slots * 8);
        for v in down_ptrs.iter().chain(&forget_ptrs).chain(&gain_ptrs) {
            flat.extend_from_slice(&v.to_le_bytes());
        }
        let stride = n_slots * 8;
        let bytes = flat.as_slice();
        self.stage_upload(base, bytes)?;
        let d_ptr = base;
        let f_ptr = unsafe { (base as *mut u8).add(stride) as *mut c_void };
        let g_ptr = unsafe { (base as *mut u8).add(2 * stride) as *mut c_void };
        let z = self.gate_z.as_ptr();
        {
            let mut dp = d_ptr;
            let mut hidden_p = hidden;
            let mut message_p = message;
            let mut z_p = z;
            let mut n_embd_u = n_embd as u32;
            let mut rank_u = rank as u32;
            let mut eps_f = eps;
            let mut slots_u = n_slots as u32;
            let mut args: [*mut c_void; 8] = [
                &mut dp as *mut *mut c_void as *mut c_void,
                &mut hidden_p as *mut *mut c_void as *mut c_void,
                &mut message_p as *mut *mut c_void as *mut c_void,
                &mut z_p as *mut *mut c_void as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut rank_u as *mut u32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
                &mut slots_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.msg_gate_z4_f32,
                        [rank as u32, n_slots as u32, 1],
                        [128, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        {
            let mut fp = f_ptr;
            let mut gp = g_ptr;
            let mut z_p = z;
            let mut hidden_p = hidden;
            let mut message_p = message;
            let mut out_p = out;
            let mut n_embd_u = n_embd as u32;
            let mut rank_u = rank as u32;
            let mut slots_u = n_slots as u32;
            let mut args: [*mut c_void; 9] = [
                &mut fp as *mut *mut c_void as *mut c_void,
                &mut gp as *mut *mut c_void as *mut c_void,
                &mut z_p as *mut *mut c_void as *mut c_void,
                &mut hidden_p as *mut *mut c_void as *mut c_void,
                &mut message_p as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut rank_u as *mut u32 as *mut c_void,
                &mut slots_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.msg_gate_apply4_f32,
                        [(n_embd as u32).div_ceil(256), n_slots as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        Some(())
    }

    fn new(
        ctx: EngineContext,
        file: &GgufFile,
        layers: &[Layer],
        max_in: usize,
        max_out: usize,
        nseq: usize,
    ) -> Self {
        let nseq = nseq.max(1);
        let wave_size = ctx.wave_size;
        let stream = HipStream::new().expect("HIP stream");
        // The fork stream is created before the batch slots: measured, a fork whose target is
        // the third stream created runs the six projections at half speed (21.9 -> 44.0 ms a
        // token), while the same fork on the second stream created keeps 45.7 tok/s. The slots
        // are only forked onto in single-sequence mode, so this is the stream that matters.
        let proj_stream = HipStream::new().expect("HIP projection stream");
        let streams: Vec<HipStream> = (0..nseq)
            .map(|i| HipStream::new().unwrap_or_else(|e| panic!("HIP stream {i}: {e:?}")))
            .collect();
        let ev_fork: Vec<scoria_hip_rt::HipEvent> = (0..nseq)
            .map(|_| scoria_hip_rt::HipEvent::new().expect("fork event"))
            .collect();
        let ev_join: Vec<scoria_hip_rt::HipEvent> = (0..nseq)
            .map(|_| scoria_hip_rt::HipEvent::new().expect("join event"))
            .collect();
        let seq_cur = SeqCursor::new();
        let mut resident = 0;
        let mut out = Vec::with_capacity(layers.len());
        let mut gates: Vec<Option<[GpuGate; 4]>> = (0..layers.len()).map(|_| None).collect();
        let mut pending_gate_bytes = 0usize;
        let mut rel_proj: Vec<Option<DeviceBuf>> = (0..layers.len()).map(|_| None).collect();
        let mut pending_rel_bytes = 0usize;
        for lw in layers {
            let idx = lw.idx;
            let mut up = |suffix: &str, fallback: &[f32]| -> ProjTensor {
                let name = format!("blk.{idx}.{suffix}");
                let t =
                    upload_proj(&ctx, file, &name).unwrap_or_else(|| upload_f32(&ctx, fallback));
                resident += t.buf.bytes();
                t
            };
            if let Some(gs) = lw.gates.as_ref() {
                let mut gate_bytes = 0usize;
                let mut built: [Option<GpuGate>; 4] = [None, None, None, None];
                for (i, g) in gs.iter().enumerate() {
                    let up_buf = |data: &[f32]| -> Option<DeviceBuf> {
                        let bytes = unsafe {
                            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
                        };
                        let mut b = DeviceBuf::alloc(bytes.len()).ok()?;
                        b.copy_from_host(bytes).ok()?;
                        Some(b)
                    };
                    let (Some(d), Some(f), Some(m)) =
                        (up_buf(&g.down), up_buf(&g.forget), up_buf(&g.message))
                    else {
                        continue;
                    };
                    gate_bytes += d.bytes() + f.bytes() + m.bytes();
                    built[i] = Some(GpuGate {
                        down: d,
                        forget: f,
                        gain: m,
                        rank: g.rank,
                    });
                }
                gates[idx] = match built {
                    [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]),
                    _ => None,
                };
                pending_gate_bytes += gate_bytes;
            }
            {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        lw.rel_proj.as_ptr() as *const u8,
                        lw.rel_proj.len() * 4,
                    )
                };
                if let Ok(mut b) = DeviceBuf::alloc(bytes.len())
                    && b.copy_from_host(bytes).is_ok()
                {
                    pending_rel_bytes += b.bytes();
                    rel_proj[idx] = Some(b);
                }
            }
            out.push(GpuLayer {
                q: up("attn_q.weight", &lw.w_q),
                k: up("attn_k.weight", &lw.w_k),
                v: up("attn_v.weight", &lw.w_v),
                gate: up("attn_gate.weight", &lw.w_gate),
                o: up("attn_output.weight", &lw.w_o),
                rel: up("attn_rel.weight", &lw.w_rel),
                sink: up("attn_sink_proj.weight", &lw.w_sink),
            });
        }
        Self {
            experts: Vec::new(),
            head: None,
            moe: (0..nseq).map(|_| None).collect(),
            gates,
            rel_proj,
            // One bias block per (position, head): a chunk is `CHUNK_MAX` positions of up to
            // 2048 visible keys each.
            bias_buf: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * 32 * 2048 * 4,
                "VRAM bias buffer",
            ),
            rel_in: PerSeq::pair(nseq, &seq_cur, 4096 * 4, "VRAM relative-state buffer"),
            d_pos: PerSeq::pair(nseq, &seq_cur, 4, "VRAM position scalar"),
            streams_dev: PerSeq::pair(nseq, &seq_cur, 4 * max_out * 4, "VRAM stream buffer"),
            q_probe: DeviceBuf::alloc(max_out * 4).expect("VRAM probe query"),
            part_ml: PerSeq::pair(
                nseq,
                &seq_cur,
                SPLITS * 64 * 2 * 4,
                "VRAM attention partials",
            ),
            part_acc: PerSeq::pair(
                nseq,
                &seq_cur,
                SPLITS * 64 * 256 * 4,
                "VRAM attention partial values",
            ),
            dev_attn: (0..layers.len()).map(|_| None).collect(),
            dev_visits: Vec::new(),
            attn_buf: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * max_out * 4,
                "VRAM attention buffer",
            ),
            out_buf: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * max_out * 4,
                "VRAM attention output buffer",
            ),
            dyn_buf: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * 64 * 2 * 4,
                "VRAM dynamic-tap buffer",
            ),
            // Sized for a whole chunk: `apply_gate_m` uploads one (hidden, message) pair per
            // position, and a chunk has up to `CHUNK_MAX` of them.
            gate_in: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * 2 * max_in * 4,
                "VRAM gate input buffer",
            ),
            gate_z: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * 256 * 4,
                "VRAM gate latent buffer",
            ),
            gate_out: PerSeq::pair(
                nseq,
                &seq_cur,
                CHUNK_MAX * max_out * 4,
                "VRAM gate output buffer",
            ),
            // `W_o` reads `n_heads * head_dim` floats, which is wider than the model's
            // hidden size, so the input buffer is sized for the widest operand.
            // A batch carries `top_k` input vectors, so the input buffer is that much
            // wider than one projection vector.
            x: PerSeq::pair(
                nseq,
                &seq_cur,
                max_in.max(max_out) * 4 * TOP_K_FOR_BATCH * CHUNK_MAX,
                "VRAM input buffer",
            ),
            // One batch is `top_k` expert outputs, so the output buffer is wider than a
            // single projection's.
            y: PerSeq::pair(
                nseq,
                &seq_cur,
                max_out * 4 * TOP_K_FOR_BATCH * CHUNK_MAX,
                "VRAM output buffer",
            ),
            ctx,
            stream,
            proj_stream,
            ev_fork,
            ev_join,
            streams,
            nseq,
            cur_stream: 0,
            pair_mode: false,
            seq_cur: seq_cur.clone(),
            layers: out,
            wave_size,
            h_dev: PerSeq::pair(nseq, &seq_cur, max_in * 4, "VRAM hidden state"),
            blocks_dev: PerSeq::pair(nseq, &seq_cur, 8 * max_in * 4, "VRAM block snapshots"),
            ffn_in_dev: PerSeq::pair(nseq, &seq_cur, max_in * 4, "VRAM MoE input"),
            msg_dev: PerSeq::pair(nseq, &seq_cur, 4 * max_in * 4, "VRAM message vectors"),
            pre_hidden: PerSeq::pair(nseq, &seq_cur, max_in * 4, "VRAM pre-loop hidden"),
            pre_blocks: PerSeq::pair(nseq, &seq_cur, 8 * max_in * 4, "VRAM pre-loop snapshots"),
            prev_hidden: PerSeq::pair(nseq, &seq_cur, max_in * 4, "VRAM previous-pass hidden"),
            prev_blocks: PerSeq::pair(
                nseq,
                &seq_cur,
                8 * max_in * 4,
                "VRAM previous-pass snapshots",
            ),
            head_q_dev: DeviceBuf::alloc(max_in * 4).expect("VRAM head query"),
            chunk_out: DeviceBuf::alloc(CHUNK_MAX * max_in * 4).expect("VRAM chunk output"),
            chunk_stage: scoria_hip_rt::PinnedBuf::alloc(2 * CHUNK_MAX * max_in * 4)
                .expect("pinned chunk upload buffer"),
            n_blocks: vec![0; nseq],
            n_prev_blocks: vec![0; nseq],
            stage: (0..nseq)
                .map(|_| {
                    scoria_hip_rt::PinnedBuf::alloc(STAGE_BYTES * STAGE_SLOTS)
                        .expect("pinned upload ring")
                })
                .collect(),
            stage_slot: vec![0; nseq],
            prof_dl: 0.0,
            resident: resident + pending_gate_bytes + pending_rel_bytes,
        }
    }

    /// Upload `output.weight` and the sampler scratch.
    fn upload_head(&mut self, file: &GgufFile, vocab: usize, k: usize) -> bool {
        if self.head.is_some() {
            return true;
        }
        let Some(w) = upload_proj(&self.ctx, file, "output.weight") else {
            return false;
        };
        let Ok(logits) = DeviceBuf::alloc(vocab * 4) else {
            return false;
        };
        let (Ok(normed), Ok(argmax_vals), Ok(argmax_idxs), Ok(argmax_out)) = (
            DeviceBuf::alloc(k * 4),
            DeviceBuf::alloc(ARGMAX_STAGE1_BLOCKS as usize * 4),
            DeviceBuf::alloc(ARGMAX_STAGE1_BLOCKS as usize * 4),
            DeviceBuf::alloc(4),
        ) else {
            return false;
        };
        self.resident += w.buf.bytes() + logits.bytes() + normed.bytes();
        self.head = Some(GpuHead {
            w,
            vocab,
            logits,
            normed,
            argmax_vals,
            argmax_idxs,
            argmax_out,
        });
        true
    }

    /// Apply one gate to `m` positions in a single launch: `pairs[i] = (hidden, message)`.
    fn apply_gate_m(
        &mut self,
        layer: usize,
        slot: usize,
        pairs: &[(&[f32], &[f32])],
        n_embd: usize,
        eps: f32,
    ) -> Option<Vec<Vec<f32>>> {
        let m = pairs.len();
        if m == 0 {
            return Some(Vec::new());
        }
        let rank = self.gates.get(layer)?.as_ref()?.get(slot)?.rank;
        // Layout is `[m][n_embd]` hidden rows followed by `[m][n_embd]` message rows, which
        // is what the kernel's `base + blockIdx.y * n_embd` indexing expects.
        let mut flat = Vec::with_capacity(m * 2 * n_embd);
        for (h, _) in pairs {
            flat.extend_from_slice(h);
        }
        for (_, msg) in pairs {
            flat.extend_from_slice(msg);
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        self.gate_in.copy_from_host(bytes).ok()?;
        let g = self.gates.get(layer)?.as_ref()?.get(slot)?;
        let mut down_p = g.down.as_ptr();
        let mut forget_p = g.forget.as_ptr();
        let mut gain_p = g.gain.as_ptr();
        let mut hidden_p = self.gate_in.as_ptr();
        let mut message_p =
            unsafe { (self.gate_in.as_ptr() as *mut u8).add(m * n_embd * 4) as *mut c_void };
        let mut out_p = self.gate_out.as_ptr();
        let mut n_embd_u = n_embd as u32;
        let mut rank_u = rank as u32;
        let mut eps_f = eps;
        let mut m_u = m as u32;
        let mut args: [*mut c_void; 10] = [
            &mut down_p as *mut *mut c_void as *mut c_void,
            &mut forget_p as *mut *mut c_void as *mut c_void,
            &mut gain_p as *mut *mut c_void as *mut c_void,
            &mut hidden_p as *mut *mut c_void as *mut c_void,
            &mut message_p as *mut *mut c_void as *mut c_void,
            &mut out_p as *mut *mut c_void as *mut c_void,
            &mut n_embd_u as *mut u32 as *mut c_void,
            &mut rank_u as *mut u32 as *mut c_void,
            &mut eps_f as *mut f32 as *mut c_void,
            &mut m_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.inkling2_msg_gate_f32,
                    [1, m as u32, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        self.stream.synchronize().ok()?;
        let total = m * n_embd;
        let mut outs = vec![0f32; total];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(outs.as_mut_ptr() as *mut u8, total * 4) };
        self.gate_out.copy_to_host(dst).ok()?;
        Some(outs.chunks(n_embd).map(|c| c.to_vec()).collect())
    }

    /// Whether this layer's four message gates are resident.
    fn gates_resident(&self, layer: usize) -> bool {
        self.gates.get(layer).is_some_and(|g| g.is_some())
    }

    /// Apply several message gates of one layer in a single round trip: one upload of the
    /// `(hidden, message)` pairs, one launch per gate back to back, one synchronise, one
    /// download of the results. The host version allocated ~8 vectors and ran three scalar
    /// matvecs per gate; 72 gates per token measured 0.034 s.
    fn apply_gates(
        &mut self,
        layer: usize,
        slots: &[usize],
        inputs: &[(&[f32], &[f32])],
        n_embd: usize,
        eps: f32,
    ) -> Option<Vec<Vec<f32>>> {
        let ranks: Vec<usize> = {
            let gs = self.gates.get(layer)?.as_ref()?;
            slots
                .iter()
                .map(|&s| gs.get(s).map(|g| g.rank))
                .collect::<Option<Vec<usize>>>()?
        };
        debug_assert_eq!(inputs.len(), slots.len());
        let pair = 2 * n_embd * 4;
        let mut flat = Vec::with_capacity(inputs.len() * 2 * n_embd);
        for (h, m) in inputs {
            flat.extend_from_slice(h);
            flat.extend_from_slice(m);
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        self.gate_in.copy_from_host(bytes).ok()?;

        // Each launch's arguments are addresses of locals, so they must be built and
        // consumed in the same scope: collecting them first leaves dangling pointers and
        // the kernel reads its operand pointers out of freed stack (this faulted at
        // 0x100000000 the first time).
        for (i, &slot) in slots.iter().enumerate() {
            let g = self.gates.get(layer)?.as_ref()?.get(slot)?;
            let mut down_p = g.down.as_ptr();
            let mut forget_p = g.forget.as_ptr();
            let mut gain_p = g.gain.as_ptr();
            let mut hidden_p =
                unsafe { (self.gate_in.as_ptr() as *mut u8).add(i * pair) as *mut c_void };
            let mut message_p = unsafe {
                (self.gate_in.as_ptr() as *mut u8).add(i * pair + n_embd * 4) as *mut c_void
            };
            let mut out_p =
                unsafe { (self.gate_out.as_ptr() as *mut u8).add(i * n_embd * 4) as *mut c_void };
            let mut n_embd_u = n_embd as u32;
            let mut rank_u = ranks[i] as u32;
            let mut eps_f = eps;
            let mut one_u = 1u32;
            let mut args: [*mut c_void; 10] = [
                &mut down_p as *mut *mut c_void as *mut c_void,
                &mut forget_p as *mut *mut c_void as *mut c_void,
                &mut gain_p as *mut *mut c_void as *mut c_void,
                &mut hidden_p as *mut *mut c_void as *mut c_void,
                &mut message_p as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut rank_u as *mut u32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
                &mut one_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_msg_gate_f32,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        self.stream.synchronize().ok()?;
        let total = slots.len() * n_embd;
        let mut outs = vec![0f32; total];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(outs.as_mut_ptr() as *mut u8, total * 4) };
        self.gate_out.copy_to_host(dst).ok()?;
        Some(
            outs.chunks(n_embd)
                .map(|c| c.to_vec())
                .collect::<Vec<Vec<f32>>>(),
        )
    }

    /// Upload every layer's attention tables and create the per-visit KV ring and
    /// convolution histories. Called once, from `enable_gpu`.
    #[allow(clippy::too_many_arguments)]
    fn init_device_attention(
        &mut self,
        layers: &[Layer],
        visits: &[Visit],
        pos_cap: usize,
        log_alpha: f32,
        log_floor: usize,
        n_embd: usize,
        head_query: &[f32],
    ) {
        fn upload(data: &[f32]) -> Option<DeviceBuf> {
            let bytes =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
            let mut b = DeviceBuf::alloc(bytes.len()).ok()?;
            b.copy_from_host(bytes).ok()?;
            Some(b)
        }
        let mut bytes_added = 0usize;
        let log_alpha_of = if log_alpha == 0.0 { 0.0 } else { log_alpha };
        for lw in layers {
            let make = || {
                Some(DevAttnTables {
                    q_clip: upload(&lw.q_clip)?,
                    rel_scale: upload(&lw.rel_scale)?,
                    rel_proj: upload(&lw.rel_proj)?,
                    conv_k: upload(&lw.conv_k)?,
                    conv_v: upload(&lw.conv_v)?,
                    conv_k_proj: lw.conv_k_proj.as_deref().and_then(upload),
                    conv_v_proj: lw.conv_v_proj.as_deref().and_then(upload),
                    post_conv: upload(&lw.post_conv)?,
                    n_heads: lw.n_heads,
                    head_dim: lw.head_dim,
                    kv_heads: lw.kv_heads,
                    kv_dim: lw.kv_dim,
                    d_rel: lw.d_rel,
                    rel_extent: lw.rel_extent,
                    qk_clip: lw.qk_clip,
                    rel_clip: lw.rel_clip,
                    sliding: lw.sliding,
                    log_alpha: log_alpha_of,
                    log_floor,
                    ffn_norm: upload(&lw.ffn_norm)?,
                    input_norm: (!lw.input_norm.is_empty())
                        .then(|| upload(&lw.input_norm))
                        .flatten(),
                    qkv_norm: {
                        let (a, b, c) = (&lw.q_norm, &lw.k_norm, &lw.v_norm);
                        if a.is_empty() || b.is_empty() || c.is_empty() {
                            None
                        } else {
                            let mut flat = Vec::with_capacity(a.len() + b.len() + c.len());
                            flat.extend_from_slice(a);
                            flat.extend_from_slice(b);
                            flat.extend_from_slice(c);
                            upload(&flat)
                        }
                    },
                    // The attention residual query, always three rows: a layer with a single
                    // query replicates it, so the q/k/v stream launch has one shape.
                    attn_q: {
                        let qn = lw.queries.max(1);
                        if lw.attn_res_query.is_empty() {
                            None
                        } else {
                            let mut flat = Vec::with_capacity(3 * n_embd);
                            for i in 0..3usize {
                                let src = (i % qn) * n_embd;
                                flat.extend_from_slice(&lw.attn_res_query[src..src + n_embd]);
                            }
                            upload(&flat)
                        }
                    },
                    ffn_q: upload(&lw.ffn_res_query),
                    msg_q: (!lw.msg_query.is_empty())
                        .then(|| upload(&lw.msg_query))
                        .flatten(),
                    ffn_post_conv: upload(&lw.ffn_post_conv)?,
                    boundary: lw.boundary,
                })
            };
            let Some(t) = make() else { continue };
            // The dynamic-tap weights must be present exactly when the layer needs them.
            if lw.conv_k_proj.is_some() != t.conv_k_proj.is_some()
                || lw.conv_v_proj.is_some() != t.conv_v_proj.is_some()
            {
                continue;
            }
            bytes_added += t.q_clip.bytes()
                + t.rel_scale.bytes()
                + t.rel_proj.bytes()
                + t.conv_k.bytes()
                + t.conv_v.bytes()
                + t.post_conv.bytes();
            self.dev_attn[lw.idx] = Some(t);
        }
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(head_query.as_ptr() as *const u8, head_query.len() * 4)
            };
            let _ = self.head_q_dev.copy_from_host(bytes);
        }
        let mut build_visits = || -> Vec<Option<DevVisit>> {
            visits
                .iter()
                .map(|v| {
                    let lw = &layers[v.layer];
                    let capacity = if lw.sliding { lw.rel_extent } else { pos_cap };
                    let kv_dim = lw.kv_dim;
                    let n_embd = lw.kv_dim.max(2304);
                    let mut kv = DeviceBuf::alloc(capacity * kv_dim * 2 * 4).ok()?;
                    kv.zero_async(&self.stream).ok()?;
                    let mut k_conv = DeviceBuf::alloc(3 * kv_dim * 4).ok()?;
                    k_conv.zero_async(&self.stream).ok()?;
                    let mut v_conv = DeviceBuf::alloc(3 * kv_dim * 4).ok()?;
                    v_conv.zero_async(&self.stream).ok()?;
                    let mut post_conv = DeviceBuf::alloc(3 * n_embd * 4).ok()?;
                    post_conv.zero_async(&self.stream).ok()?;
                    let mut ffn_conv = DeviceBuf::alloc(3 * n_embd * 4).ok()?;
                    ffn_conv.zero_async(&self.stream).ok()?;
                    bytes_added += kv.bytes()
                        + k_conv.bytes()
                        + v_conv.bytes()
                        + post_conv.bytes()
                        + ffn_conv.bytes();
                    Some(DevVisit {
                        kv,
                        k_conv,
                        v_conv,
                        post_conv,
                        ffn_conv,
                        capacity,
                    })
                })
                .collect()
        };
        let nseq = self.nseq;
        self.dev_visits = (0..nseq).map(|_| build_visits()).collect();
        self.resident += bytes_added;
        if std::env::var_os("SCORIA_VRAM_REPORT").is_some() {
            // What a second decode sequence would cost: its own KV rings, convolution
            // histories and ffn caches, since those are per (layer, visit).
            let (free, total) = scoria_hip_rt::mem_info().unwrap_or((0, 0));
            eprintln!(
                "[vram] visit state {:.1} MiB ({nseq} sequences), resident total {:.1} MiB, free {:.1} MiB of {:.1} MiB",
                bytes_added as f64 / (1u64 << 20) as f64,
                self.resident as f64 / (1u64 << 20) as f64,
                free as f64 / (1u64 << 20) as f64,
                total as f64 / (1u64 << 20) as f64
            );
        }
        if std::env::var_os("SCORIA_TRACE_CHUNK").is_some() {
            eprintln!(
                "[dev-attn] tables {}/{}, visits {}/{}, pos_cap {}",
                self.dev_attn.iter().filter(|t| t.is_some()).count(),
                layers.len(),
                self.dev_visits[0].iter().filter(|v| v.is_some()).count(),
                visits.len(),
                pos_cap
            );
        }
    }

    /// Clear every per-visit KV ring and convolution history. `Model::reset` rebuilds the
    /// host caches and must clear these too: otherwise a reset model attends over the previous
    /// run's keys, which showed up as non-deterministic logits on the repeat check.
    fn reset_device_visits(&mut self) {
        for v in self.dev_visits.iter_mut().flatten().flatten() {
            let _ = v.kv.zero_async(&self.stream);
            let _ = v.k_conv.zero_async(&self.stream);
            let _ = v.v_conv.zero_async(&self.stream);
            let _ = v.post_conv.zero_async(&self.stream);
            let _ = v.ffn_conv.zero_async(&self.stream);
        }
        let _ = self.stream.synchronize();
    }

    /// Whether this visit can run its attention half entirely on the card.
    fn device_attn_ready_seq(&self, layer: usize, visit: usize, pos: usize, seq: usize) -> bool {
        if self.dev_attn.get(layer).is_none_or(|t| t.is_none()) {
            return false;
        }
        match self.dev_visits[seq].get(visit) {
            Some(Some(dv)) => {
                let sliding = self.dev_attn[layer].as_ref().is_some_and(|t| t.sliding);
                sliding || pos < dv.capacity
            }
            _ => false,
        }
    }

    /// Sequence 0's readiness, for the chunk path.
    fn device_attn_ready(&self, layer: usize, visit: usize, pos: usize) -> bool {
        self.device_attn_ready_seq(layer, visit, pos, 0)
    }

    /// The attention half of one visit, launch-only: the six projections (outputs left in the
    /// device buffer), the Q preparation, the static and dynamic 4-tap convolutions, the
    /// per-head clip and RMSNorm, the relative-position bias, ring decode attention, the
    /// output gate, `W_o` and the post-convolution. Only the final 2304 values come back.
    ///
    /// Returns the post-convolution output; the caller applies the residual, the block
    /// boundary and `block_attention`, exactly as it does for the host path.
    #[allow(clippy::too_many_arguments)]
    fn attn_finish_device(
        &mut self,
        layer: usize,
        visit: usize,
        ins: &AttnInputs,
        pos: usize,
        n_embd: usize,
        eps: f32,
        msg: Option<&[Vec<f32>]>,
        keep_on_card: bool,
        seq: usize,
    ) -> Option<Vec<f32>> {
        if !self.device_attn_ready_seq(layer, visit, pos.saturating_sub(1), seq) {
            return None;
        }
        let (n_heads, head_dim, kv_heads, kv_dim, d_rel, rel_extent, qk_clip, sliding) = {
            let t = self.dev_attn.get(layer)?.as_ref()?;
            (
                t.n_heads,
                t.head_dim,
                t.kv_heads,
                t.kv_dim,
                t.d_rel,
                t.rel_extent,
                t.qk_clip,
                t.sliding,
            )
        };
        let capacity = self.dev_visits[seq].get(visit)?.as_ref()?.capacity;
        let q_dim = n_heads * head_dim;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        // `ins.tau` uses the 1-based token position; the KV ring and the bias use the
        // 0-based key index, which is `self.pos - 1` for the position being appended. The
        // host path makes the same distinction (`kv_pos = cache.kv.count`).
        let kv_pos = pos.saturating_sub(1);
        let first = if sliding {
            (kv_pos + 1).saturating_sub(rel_extent.min(capacity))
        } else {
            0
        };
        let n_k = kv_pos + 1 - first;
        if n_k == 0 || n_k > 4096 {
            return None;
        }
        // Offsets of the six projection outputs inside `self.y`.
        // q, k, v, rel, gate, sink, laid end to end in `self.y`. The sink follows the gate
        // (both are `q_dim` wide up to the sink's `n_heads`), so its offset is the gate's plus
        // `q_dim`; using `2 * n_heads * d_rel` here instead overlapped the sink with the
        // gate's middle and clobbered the output gate.
        let off = [
            0usize,
            q_dim,
            q_dim + kv_dim,
            q_dim + 2 * kv_dim,
            q_dim + 2 * kv_dim + n_heads * d_rel,
            q_dim + 2 * kv_dim + n_heads * d_rel + q_dim,
        ];

        // 1. Inputs: qn, kn, vn contiguous. Skipped when `block_attention` already wrote
        // them into `streams_dev` on the card.
        if !ins.streams_on_card {
            let mut flat = Vec::with_capacity(3 * n_embd);
            flat.extend_from_slice(&ins.qn);
            flat.extend_from_slice(&ins.kn);
            flat.extend_from_slice(&ins.vn);
            let bytes =
                unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
            self.stage_upload(self.x.as_ptr(), bytes)?;
        }

        // 1b. The message gates (loop visits) and the input norms run here, into `streams_dev`.
        let mut x_base = self.x.as_ptr();
        // With `streams_on_card` the raw streams are the card's own `streams_dev`, and the
        // gate writes back into the same slot, so hidden and out are the same pointer.
        let hidden_base = if ins.streams_on_card {
            self.streams_dev.as_ptr()
        } else {
            self.x.as_ptr()
        };
        if ins.prenorm || ins.streams_on_card {
            let (input_norm, qkv, log_alpha, log_floor) = {
                let t = self.dev_attn.get(layer)?.as_ref()?;
                (
                    t.input_norm.as_ref().map(|b| b.as_ptr()),
                    t.qkv_norm.as_ref().map(|b| b.as_ptr()),
                    t.log_alpha,
                    t.log_floor,
                )
            };
            if ins.prenorm {
                // The four message vectors are either uploaded from the host or already in
                // `msg_dev`, computed by `messages_launch` from the previous pass's card state.
                let msg_base = match msg {
                    Some(msg) => {
                        let mut mflat = Vec::with_capacity(3 * n_embd);
                        for m in msg.iter().take(3) {
                            mflat.extend_from_slice(m);
                        }
                        let mb = unsafe {
                            std::slice::from_raw_parts(mflat.as_ptr() as *const u8, mflat.len() * 4)
                        };
                        self.stage_upload(self.gate_in.as_ptr(), mb)?;
                        self.gate_in.as_ptr()
                    }
                    None => self.msg_dev.as_ptr(),
                };
                let mut done = false;
                if self
                    .msg_gate_launch_grp(
                        layer,
                        &[0, 1, 2],
                        hidden_base,
                        msg_base,
                        self.streams_dev.as_ptr(),
                        n_embd,
                        eps,
                    )
                    .is_some()
                {
                    done = true;
                }
                if !done {
                    // Ranks differ across the layer's gates: fall back to one launch per slot.
                    for slot in 0..3 {
                        let hidden_p = unsafe {
                            (hidden_base as *mut u8).add(slot * n_embd * 4) as *mut c_void
                        };
                        let message_p =
                            unsafe { (msg_base as *mut u8).add(slot * n_embd * 4) as *mut c_void };
                        let out_p = unsafe {
                            (self.streams_dev.as_ptr() as *mut u8).add(slot * n_embd * 4)
                                as *mut c_void
                        };
                        self.msg_gate_launch(
                            layer, slot, hidden_p, message_p, out_p, n_embd, eps, 1,
                        )?;
                    }
                }
            }
            // The three input norms in one launch: `w_stride` is 0 when the layer shares one
            // norm across the streams (sliding) and `n_embd` when it has three (full layers).
            let (w_ptr, w_stride) = match (input_norm, qkv) {
                (Some(w), _) => (w, 0usize),
                (None, Some(w)) => (w, n_embd),
                _ => (std::ptr::null_mut(), 0usize),
            };
            if !w_ptr.is_null() {
                let mut x_in = self.streams_dev.as_ptr();
                let mut w_arg = w_ptr;
                let mut x_out = self.streams_dev.as_ptr();
                let mut n_slots = 3u32;
                let mut n_embd_u = n_embd as u32;
                let mut stride_u = w_stride as u32;
                let mut eps_f = eps;
                let mut args: [*mut c_void; 7] = [
                    &mut x_in as *mut *mut c_void as *mut c_void,
                    &mut w_arg as *mut *mut c_void as *mut c_void,
                    &mut x_out as *mut *mut c_void as *mut c_void,
                    &mut n_slots as *mut u32 as *mut c_void,
                    &mut n_embd_u as *mut u32 as *mut c_void,
                    &mut stride_u as *mut u32 as *mut c_void,
                    &mut eps_f as *mut f32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.rmsnorm_slots_f32,
                            [3, 1, 1],
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            }
            x_base = self.streams_dev.as_ptr();
            let _ = (log_alpha, log_floor);
        }

        // 2. The six projections into `self.y`.
        let refs = self.layers[layer].refs();
        let weights = [refs.q, refs.k, refs.v, refs.rel, refs.gate, refs.sink];
        let dims = [q_dim, kv_dim, kv_dim, n_heads * d_rel, q_dim, n_heads];
        let x_off = [0usize, n_embd, 2 * n_embd, 0usize, 0usize, 0usize];
        // The six projections are independent (disjoint outputs, one shared input), so the
        // first three go on the main stream and the last three on a second one: a fork/join
        // pair lets their ramp and drain overlap.
        let split = !self.pair_mode && std::env::var_os("SCORIA_ONE_STREAM").is_none();
        let seqf = self.seq_cur.get();
        if split {
            self.ev_fork[seqf].record(&self.stream).ok()?;
            self.proj_stream.wait_event(&self.ev_fork[seqf]).ok()?;
        }
        for i in 0..6 {
            if skip_stage("proj") {
                continue;
            }
            let stream = if split && i >= 3 {
                &self.proj_stream
            } else {
                &self.stream
            };
            let mut arg_w = weights[i].ptr;
            let mut arg_x = unsafe { (x_base as *mut u8).add(x_off[i] * 4) as *mut c_void };
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y = unsafe { (self.y.as_ptr() as *mut u8).add(off[i] * 4) as *mut c_void };
            let mut arg_n = dims[i] as u32;
            let mut arg_k = n_embd as u32;
            if let Some((handle, rows)) = weights[i].gemv {
                let mut args: [*mut c_void; 6] = [
                    &mut arg_w as *mut *mut c_void as *mut c_void,
                    &mut arg_x as *mut *mut c_void as *mut c_void,
                    &mut arg_bias as *mut *mut c_void as *mut c_void,
                    &mut arg_y as *mut *mut c_void as *mut c_void,
                    &mut arg_n as *mut u32 as *mut c_void,
                    &mut arg_k as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            handle,
                            [((dims[i] as u32).div_ceil(rows)), 1, 1],
                            [128, 1, 1],
                            0,
                            stream,
                            &mut args,
                        )
                        .ok()?;
                }
                continue;
            }
            let mut arg_m = 1u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut arg_m as *mut u32 as *mut c_void,
                &mut arg_n as *mut u32 as *mut c_void,
                &mut arg_k as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        weights[i].handle,
                        [(dims[i] as u32).div_ceil(waves_per_wg), 1, 1],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        if split {
            self.ev_join[seqf].record(&self.proj_stream).ok()?;
            self.stream.wait_event(&self.ev_join[seqf]).ok()?;
        }

        let _ = &self.y;
        // 3-7. The independent preparation as one launch, then the two dependent stages:
        // `prep` (query prep, relative-state prep, and the dynamic tap projections for a full
        // layer), `conv4_kv` (both 4-tap convolutions), `kv_finalize` (K clip, V RMSNorm and
        // the append into this visit's ring). Nine launches and two device-to-device copies
        // become three launches; a lone launch of this size costs more than its arithmetic
        // because a visit is a dependent chain.
        let has_dyn = self.dev_attn.get(layer)?.as_ref()?.conv_k_proj.is_some();
        let n_tap = kv_heads * 4;
        if !skip_stage("prep") {
            let tables = self.dev_attn.get(layer)?.as_ref()?;
            let (dyn_k, dyn_v) = if has_dyn {
                (
                    tables.conv_k_proj.as_ref()?.as_ptr(),
                    tables.conv_v_proj.as_ref()?.as_ptr(),
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            let mut arg_q = unsafe { (self.y.as_ptr() as *mut u8).add(off[0] * 4) as *mut c_void };
            let mut arg_qs = tables.q_clip.as_ptr();
            let mut arg_rel =
                unsafe { (self.y.as_ptr() as *mut u8).add(off[3] * 4) as *mut c_void };
            let mut arg_rs = tables.rel_scale.as_ptr();
            let mut arg_dk = dyn_k;
            let mut arg_dv = dyn_v;
            let mut arg_x = x_base;
            let mut arg_dout = self.dyn_buf.as_ptr();
            let mut n_heads_u = n_heads as u32;
            let mut d_rel_u = d_rel as u32;
            let mut q_clip_f = qk_clip;
            let mut rel_clip_f = tables.rel_clip;
            let mut n_embd_u = n_embd as u32;
            let mut n_tap_u = if has_dyn { n_tap as u32 } else { 0u32 };
            let mut head_dim_u = head_dim as u32;
            // The log-scale factor is computed on the card from the visit's position, so a
            // captured graph knows no host scalar. `alpha == 0` is the sliding case (tau = 1).
            let mut pos_arg = self.d_pos.as_ptr();
            let mut alpha_f = if sliding { 0.0f32 } else { tables.log_alpha };
            let mut floor_u = tables.log_floor as u32;
            let mut args: [*mut c_void; 18] = [
                &mut arg_q as *mut *mut c_void as *mut c_void,
                &mut arg_qs as *mut *mut c_void as *mut c_void,
                &mut arg_rel as *mut *mut c_void as *mut c_void,
                &mut arg_rs as *mut *mut c_void as *mut c_void,
                &mut arg_dk as *mut *mut c_void as *mut c_void,
                &mut arg_dv as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_dout as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut d_rel_u as *mut u32 as *mut c_void,
                &mut q_clip_f as *mut f32 as *mut c_void,
                &mut rel_clip_f as *mut f32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut n_tap_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut pos_arg as *mut *mut c_void as *mut c_void,
                &mut alpha_f as *mut f32 as *mut c_void,
                &mut floor_u as *mut u32 as *mut c_void,
            ];
            let blocks = 2 * n_heads as u32 + 2 * n_tap_u;
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.prep_f32,
                        [blocks, 1, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        // Both 4-tap convolutions, one launch.
        if !skip_stage("prep") {
            let tables = self.dev_attn.get(layer)?.as_ref()?;
            let dv = self.dev_visits[seq].get(visit)?.as_ref()?;
            let mut arg_x = unsafe { (self.y.as_ptr() as *mut u8).add(off[1] * 4) as *mut c_void };
            let mut arg_sk = tables.conv_k.as_ptr();
            let mut arg_sv = tables.conv_v.as_ptr();
            // The *projected* taps (`dyn_buf`), not the projection weights: `prep` wrote the
            // K rows at [0, n_tap) and the V rows at [n_tap, 2*n_tap).
            let mut arg_dk = self.dyn_buf.as_ptr();
            let mut arg_dv =
                unsafe { (self.dyn_buf.as_ptr() as *mut u8).add(n_tap * 4) as *mut c_void };
            let mut arg_ck = dv.k_conv.as_ptr();
            let mut arg_cv = dv.v_conv.as_ptr();
            let mut channels = kv_dim as u32;
            let mut head_dim_u = head_dim as u32;
            let mut has_dyn_u = u32::from(has_dyn);
            let mut args: [*mut c_void; 10] = [
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_sk as *mut *mut c_void as *mut c_void,
                &mut arg_sv as *mut *mut c_void as *mut c_void,
                &mut arg_dk as *mut *mut c_void as *mut c_void,
                &mut arg_dv as *mut *mut c_void as *mut c_void,
                &mut arg_ck as *mut *mut c_void as *mut c_void,
                &mut arg_cv as *mut *mut c_void as *mut c_void,
                &mut channels as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut has_dyn_u as *mut u32 as *mut c_void,
            ];
            let _ = (&tables, has_dyn, &n_tap);
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.conv4_kv_f32,
                        [(kv_dim as u32).div_ceil(256), 2, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        // K clip, V RMSNorm, and the ring append, one launch.
        let slot = if sliding { kv_pos % capacity } else { kv_pos };
        if !skip_stage("prep") {
            let dv = self.dev_visits[seq].get(visit)?.as_ref()?;
            let mut arg_x = unsafe { (self.y.as_ptr() as *mut u8).add(off[1] * 4) as *mut c_void };
            let mut n_kv_u = kv_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut clip = qk_clip;
            let mut eps_f = eps;
            let mut ring = dv.kv.as_ptr();
            let mut k_off = (slot * kv_dim) as u32;
            let mut v_off = (dv.capacity * kv_dim + slot * kv_dim) as u32;
            let mut args: [*mut c_void; 8] = [
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut n_kv_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut clip as *mut f32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
                &mut ring as *mut *mut c_void as *mut c_void,
                &mut k_off as *mut u32 as *mut c_void,
                &mut v_off as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.kv_finalize_f32,
                        [kv_heads as u32, 2, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        // 9. Relative-position bias, from the resident relative state.
        let bias = if skip_stage("relbias") {
            Vec::new()
        } else {
            let rel_ptr = unsafe { (self.y.as_ptr() as *mut u8).add(off[3] * 4) as *mut c_void };
            let window = if sliding { rel_extent } else { 0 };
            self.rel_bias_at(
                layer, rel_ptr, n_heads, d_rel, rel_extent, kv_pos, capacity, window, 0, false,
            )?
        };
        let _ = (&bias, n_k);

        if let Some(path) = std::env::var_os("SCORIA_DEV_RING_DUMP") {
            let n_k = kv_pos + 1;
            let mut kvv = vec![0f32; 2 * n_k * kv_dim];
            {
                let dv = self.dev_visits[seq].get(visit)?.as_ref()?;
                let bytes = n_k * kv_dim * 4;
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(kvv.as_mut_ptr() as *mut u8, bytes) };
                dv.kv.copy_to_host_at(0, dst).ok()?;
                let dst2 = unsafe {
                    std::slice::from_raw_parts_mut(
                        kvv.as_mut_ptr().add(n_k * kv_dim) as *mut u8,
                        bytes,
                    )
                };
                dv.kv.copy_to_host_at(dv.capacity * kv_dim * 4, dst2).ok()?;
            }
            let mut bytes = Vec::new();
            for x in kvv.iter() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(
                format!("{}.{}.{}", path.to_string_lossy(), layer, visit),
                bytes,
            )
            .ok();
        }

        // 9. Ring decode attention.
        if !skip_stage("attn") {
            let (kv_ptr, cap) = {
                let dv = self.dev_visits[seq].get(visit)?.as_ref()?;
                (dv.kv.as_ptr(), dv.capacity)
            };
            let mut arg_q = unsafe { (self.y.as_ptr() as *mut u8).add(off[0] * 4) as *mut c_void };
            let mut arg_k = kv_ptr;
            let mut arg_v = unsafe { (kv_ptr as *mut u8).add(cap * kv_dim * 4) as *mut c_void };
            let mut arg_bias = self.bias_buf.as_ptr();
            let mut arg_sink =
                unsafe { (self.y.as_ptr() as *mut u8).add(off[5] * 4) as *mut c_void };
            let mut arg_ml = self.part_ml.as_ptr();
            let mut arg_pacc = self.part_acc.as_ptr();
            let mut pos_p = self.d_pos.as_ptr();
            let mut n_heads_u = n_heads as u32;
            let mut n_kv_u = kv_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut window = if sliding { rel_extent as u32 } else { 0u32 };
            let mut cap_u = cap as u32;
            let mut nk_u = n_k as u32;
            let mut splits_u = SPLITS as u32;
            let mut args: [*mut c_void; 15] = [
                &mut arg_q as *mut *mut c_void as *mut c_void,
                &mut arg_k as *mut *mut c_void as *mut c_void,
                &mut arg_v as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_sink as *mut *mut c_void as *mut c_void,
                &mut arg_ml as *mut *mut c_void as *mut c_void,
                &mut arg_pacc as *mut *mut c_void as *mut c_void,
                &mut pos_p as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut n_kv_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut window as *mut u32 as *mut c_void,
                &mut cap_u as *mut u32 as *mut c_void,
                &mut nk_u as *mut u32 as *mut c_void,
                &mut splits_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.attn_decode_ring_split_f32,
                        [n_heads as u32, SPLITS as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        // 9b. Merge the splits and apply the output gate in one launch (they are both
        // per-head over the same layout).
        if !skip_stage("attn") {
            let mut arg_ml = self.part_ml.as_ptr();
            let mut arg_acc = self.part_acc.as_ptr();
            let mut arg_gate =
                unsafe { (self.y.as_ptr() as *mut u8).add(off[4] * 4) as *mut c_void };
            let mut arg_out = self.attn_buf.as_ptr();
            let mut n_heads_u = n_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut splits_u = SPLITS as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_ml as *mut *mut c_void as *mut c_void,
                &mut arg_acc as *mut *mut c_void as *mut c_void,
                &mut arg_gate as *mut *mut c_void as *mut c_void,
                &mut arg_out as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut splits_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.attn_merge_f32,
                        [n_heads as u32, 1, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        // 11. `W_o` into the output buffer.
        if !skip_stage("wo") {
            let refs = self.layers[layer].refs();
            let mut arg_w = refs.o.ptr;
            let mut arg_x = self.attn_buf.as_ptr();
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y = self.out_buf.as_ptr();
            let mut arg_n = n_embd as u32;
            let mut arg_k = q_dim as u32;
            if let Some((handle, rows)) = refs.o.gemv {
                let mut args: [*mut c_void; 6] = [
                    &mut arg_w as *mut *mut c_void as *mut c_void,
                    &mut arg_x as *mut *mut c_void as *mut c_void,
                    &mut arg_bias as *mut *mut c_void as *mut c_void,
                    &mut arg_y as *mut *mut c_void as *mut c_void,
                    &mut arg_n as *mut u32 as *mut c_void,
                    &mut arg_k as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            handle,
                            [(n_embd as u32).div_ceil(rows), 1, 1],
                            [128, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            } else {
                let mut arg_m = 1u32;
                let mut args: [*mut c_void; 7] = [
                    &mut arg_w as *mut *mut c_void as *mut c_void,
                    &mut arg_x as *mut *mut c_void as *mut c_void,
                    &mut arg_bias as *mut *mut c_void as *mut c_void,
                    &mut arg_y as *mut *mut c_void as *mut c_void,
                    &mut arg_m as *mut u32 as *mut c_void,
                    &mut arg_n as *mut u32 as *mut c_void,
                    &mut arg_k as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            refs.o.handle,
                            [(n_embd as u32).div_ceil(waves_per_wg), 1, 1],
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            }
        }

        // 12. Post-convolution, then the single download.
        if !skip_stage("wo") {
            let (w, cache) = {
                let tables = self.dev_attn.get(layer)?.as_ref()?;
                let dv = self.dev_visits[seq].get(visit)?.as_ref()?;
                (tables.post_conv.as_ptr(), dv.post_conv.as_ptr())
            };
            let mut arg_x = self.out_buf.as_ptr();
            let mut arg_w = w;
            let mut arg_cache = cache;
            let mut channels = n_embd as u32;
            let mut args: [*mut c_void; 4] = [
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_cache as *mut *mut c_void as *mut c_void,
                &mut channels as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_conv4_f32,
                        [(n_embd as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        if keep_on_card {
            return Some(Vec::new());
        }
        let t_dl = std::time::Instant::now();
        self.stream.synchronize().ok()?;
        let mut out = vec![0f32; n_embd];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n_embd * 4) };
        self.out_buf.copy_to_host(dst).ok()?;
        self.prof_dl += t_dl.elapsed().as_secs_f64();
        let _ = &bias;
        Some(out)
    }

    /// The relative-position bias for one query position, on the card.
    ///
    /// The host version costs 6 ms/token: 24 heads x `visible` distances, each a 16-element
    /// dot against the distance bank. The kernel keeps the bank resident and computes the
    /// dots with 24 blocks of 256 threads, so the same work is a launch plus one 98 KB
    /// download.
    #[allow(clippy::too_many_arguments)]
    fn rel_bias_device(
        &mut self,
        layer: usize,
        rel: &[f32],
        n_heads: usize,
        d_rel: usize,
        rel_extent: usize,
        kv_pos: usize,
        window: usize,
    ) -> Option<Vec<f32>> {
        // The row length the caller will index with: `min(kv_pos + 1, window)`, matching both
        // the kernel and the host's `visible`.
        let n_k = (kv_pos + 1).min(if window != 0 { window } else { usize::MAX });
        if n_k == 0 || n_k > 4096 || n_heads * n_k * 4 > self.bias_buf.bytes() {
            return None;
        }
        self.rel_in
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(rel.as_ptr() as *const u8, rel.len() * 4)
            })
            .ok()?;
        let rel_ptr = self.rel_in.as_ptr();
        self.rel_bias_at(
            layer, rel_ptr, n_heads, d_rel, rel_extent, kv_pos, 0, window, 0, true,
        )
    }

    /// The bias launch reading the relative state straight out of the device buffer that
    /// already holds it (the projection output during a device visit).
    #[allow(clippy::too_many_arguments)]
    fn rel_bias_at(
        &mut self,
        layer: usize,
        rel_ptr: *mut c_void,
        n_heads: usize,
        d_rel: usize,
        rel_extent: usize,
        kv_pos: usize,
        capacity: usize,
        window: usize,
        n_more: usize,
        download: bool,
    ) -> Option<Vec<f32>> {
        let span = if window != 0 { window } else { capacity };
        let n_k = (kv_pos + 1).min(span).max(1);
        if n_k > 4096 || n_heads * n_k * 4 > self.bias_buf.bytes() {
            return None;
        }
        self.stage_upload(self.d_pos.as_ptr(), unsafe {
            std::slice::from_raw_parts(&kv_pos as *const usize as *const u8, 4)
        })?;
        let mut arg_rel = rel_ptr;
        let mut arg_proj = self.rel_proj.get(layer)?.as_ref()?.as_ptr();
        let mut arg_bias = self.bias_buf.as_ptr();
        let mut n_heads_u = n_heads as u32;
        let mut d_rel_u = d_rel as u32;
        let mut extent_u = rel_extent as u32;
        let mut pos_p = self.d_pos.as_ptr();
        let mut cap_u = capacity as u32;
        let mut window_u = window as u32;
        let mut nk_u = n_k as u32;
        let _ = n_more;
        let mut args: [*mut c_void; 10] = [
            &mut arg_rel as *mut *mut c_void as *mut c_void,
            &mut arg_proj as *mut *mut c_void as *mut c_void,
            &mut arg_bias as *mut *mut c_void as *mut c_void,
            &mut n_heads_u as *mut u32 as *mut c_void,
            &mut d_rel_u as *mut u32 as *mut c_void,
            &mut extent_u as *mut u32 as *mut c_void,
            &mut pos_p as *mut *mut c_void as *mut c_void,
            &mut cap_u as *mut u32 as *mut c_void,
            &mut window_u as *mut u32 as *mut c_void,
            &mut nk_u as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.inkling2_rel_bias_f32,
                    [n_heads as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        // The device visits read the bias straight from `bias_buf` in the attention
        // launch, so downloading it would be a synchronisation and a PCIe round trip per
        // visit for a value nobody on the host looks at.
        if !download {
            return Some(Vec::new());
        }
        self.stream.synchronize().ok()?;
        let mut out = vec![0f32; n_heads * n_k];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n_heads * n_k * 4)
        };
        self.bias_buf.copy_to_host(dst).ok()?;
        Some(out)
    }

    /// The ffn message gate, its MoE input norm and the experts, as one launch sequence with
    /// **one** synchronisation: the gate writes `gate_out`, the norm rewrites it in place, and
    /// the indirect MoE reads it from there. The two round trips the separate calls paid (one
    /// for the gate's download, one for the MoE) were 24 x ~0.15 ms per token.
    fn moe_tail_device(
        &mut self,
        layer: usize,
        ffn_in: &[f32],
        msg: Option<&[f32]>,
        n_embd: usize,
        eps: f32,
    ) -> Option<Vec<f32>> {
        let ffn_norm = self.dev_attn.get(layer)?.as_ref()?.ffn_norm.as_ptr();
        let mut x_dev = self.gate_out.as_ptr();
        if let Some(msg) = msg {
            let mut flat = Vec::with_capacity(2 * n_embd);
            flat.extend_from_slice(ffn_in);
            flat.extend_from_slice(msg);
            let bytes =
                unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
            self.stage_upload(self.gate_in.as_ptr(), bytes)?;
            let hidden_p = self.gate_in.as_ptr();
            let message_p =
                unsafe { (self.gate_in.as_ptr() as *mut u8).add(n_embd * 4) as *mut c_void };
            let out_p = self.gate_out.as_ptr();
            self.msg_gate_launch(layer, 3, hidden_p, message_p, out_p, n_embd, eps, 1)?;
        } else {
            let bytes =
                unsafe { std::slice::from_raw_parts(ffn_in.as_ptr() as *const u8, n_embd * 4) };
            self.stage_upload(self.gate_out.as_ptr(), bytes)?;
            x_dev = self.gate_out.as_ptr();
        }
        // MoE input norm, in place.
        {
            let mut x_in = self.gate_out.as_ptr();
            let mut w = ffn_norm;
            let mut x_out = self.gate_out.as_ptr();
            let mut n_tokens = 1u32;
            let mut n_embd_u = n_embd as u32;
            let mut eps_f = eps;
            let mut args: [*mut c_void; 6] = [
                &mut x_in as *mut *mut c_void as *mut c_void,
                &mut w as *mut *mut c_void as *mut c_void,
                &mut x_out as *mut *mut c_void as *mut c_void,
                &mut n_tokens as *mut u32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.rmsnorm_f32,
                        [1, 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        self.run_moe_indirect_at(layer, &[], Some(x_dev), 1, n_embd, None)
    }

    /// The whole MoE for `m` positions on the card: route, bucket the assignments by
    /// expert, one fused gate_up + softcapped SwiGLU launch, one fused down launch, and the
    /// slot-ordered weighted reduce. Four launches and one synchronisation at any chunk size.
    ///
    /// Returns `None` when this layer's experts are not resident in the encoding the fused
    /// kernels decode, in which case the caller keeps the verified host path.
    fn run_moe_indirect(
        &mut self,
        layer: usize,
        x_flat: &[f32],
        m: usize,
        n_embd: usize,
    ) -> Option<Vec<f32>> {
        self.run_moe_indirect_at(layer, x_flat, None, m, n_embd, None)
    }

    /// The same, reading its input from a device buffer instead of uploading it: the fused
    /// gate+RMSNorm writes the MoE input straight into `gate_out`, which is what lets the ffn
    /// gate, the norm and the experts share one synchronisation.
    fn run_moe_indirect_at(
        &mut self,
        layer: usize,
        x_flat: &[f32],
        x_dev: Option<*mut c_void>,
        m: usize,
        n_embd: usize,
        epilogue: Option<MoeEpilogue>,
    ) -> Option<Vec<f32>> {
        let (gu_ptr, dn_ptr, gu_outer, dn_outer, router, ff, gu_k) = {
            let e = self.experts.get(layer)?.as_ref()?;
            let gu = e.gate_up.as_ref()?;
            let dn = e.down.as_ref()?;
            let r = e.router.as_ref()?;
            if gu.format != GgmlType::NVFP4 || dn.format != GgmlType::NVFP4 {
                return None;
            }
            (
                gu.buf.as_ptr(),
                dn.buf.as_ptr(),
                gu.outer_dev.as_ptr(),
                dn.outer_dev.as_ptr(),
                (
                    r.w.as_ptr(),
                    r.bias.as_ptr(),
                    r.scale,
                    r.n_experts,
                    r.top_k,
                    r.softmax,
                    r.gate_cap,
                    r.up_cap,
                ),
                gu.rows / 2,
                gu.k,
            )
        };
        let (router_w, router_bias, scale, n_experts, top_k, softmax, gate_cap, up_cap) = router;
        self.ensure_moe_scratch(m, n_experts, top_k, ff, n_embd)?;
        let scratch = self.moe[self.seq_cur.get()].as_ref()?;
        let (ids, wts, count, pos, awt, aof, act, down, xbuf, out) = (
            scratch.ids.as_ptr(),
            scratch.wts.as_ptr(),
            scratch.count.as_ptr(),
            scratch.pos.as_ptr(),
            scratch.awt.as_ptr(),
            scratch.aof.as_ptr(),
            scratch.act.as_ptr(),
            scratch.down.as_ptr(),
            scratch.x.as_ptr(),
            scratch.out.as_ptr(),
        );
        let out_len = m * n_embd;

        if x_dev.is_none() {
            let bytes =
                unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, m * n_embd * 4) };
            let cur = self.seq_cur.get();
            self.moe[cur].as_mut()?.x.copy_from_host(bytes).ok()?;
        }
        let cur = self.seq_cur.get();
        self.moe[cur]
            .as_mut()?
            .count
            .zero_async(&self.stream)
            .ok()?;

        let mt = m.min(8) as u32;
        let direct = m == 1;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        let mut ids_p = ids;
        let mut wts_p = wts;
        let mut count_p = count;
        let mut pos_p = pos;
        let mut awt_p = awt;
        let mut aof_p = aof;
        let mut act_p = act;
        let mut down_p = down;
        let mut xp = x_dev.unwrap_or(xbuf);
        let mut out_p = out;
        let mut router_w_p = router_w;
        let mut router_b_p = router_bias;
        let mut n_experts_u = n_experts as u32;
        let mut n_embd_u = n_embd as u32;
        let mut top_k_u = top_k as u32;
        let mut m_u = m as u32;
        let mut ff_u = ff as u32;
        let mut k_u = gu_k as u32;
        let mut scale_f = scale;
        let mut softmax_u = u32::from(softmax);
        let mut gate_cap_f = gate_cap;
        let mut up_cap_f = up_cap;
        let mut mt_u = mt;
        unsafe {
            let mut args: [*mut c_void; 10] = [
                &mut router_w_p as *mut *mut c_void as *mut c_void,
                &mut router_b_p as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut ids_p as *mut *mut c_void as *mut c_void,
                &mut wts_p as *mut *mut c_void as *mut c_void,
                &mut n_experts_u as *mut u32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut top_k_u as *mut u32 as *mut c_void,
                &mut scale_f as *mut f32 as *mut c_void,
                &mut softmax_u as *mut u32 as *mut c_void,
            ];
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.inkling2_router_topk_f32,
                    [1, m as u32, 1],
                    [n_experts as u32, 1, 1],
                    (n_experts * 4) as u32,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
            if !direct {
                let mut args: [*mut c_void; 9] = [
                    &mut ids_p as *mut *mut c_void as *mut c_void,
                    &mut wts_p as *mut *mut c_void as *mut c_void,
                    &mut count_p as *mut *mut c_void as *mut c_void,
                    &mut pos_p as *mut *mut c_void as *mut c_void,
                    &mut awt_p as *mut *mut c_void as *mut c_void,
                    &mut aof_p as *mut *mut c_void as *mut c_void,
                    &mut m_u as *mut u32 as *mut c_void,
                    &mut n_experts_u as *mut u32 as *mut c_void,
                    &mut top_k_u as *mut u32 as *mut c_void,
                ];
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_moe_bucket_u32,
                        [1, 1, 1],
                        [64, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            let mut gu_w = gu_ptr;
            let mut gu_o = gu_outer;
            let mut ids_gu = if direct { ids_p } else { std::ptr::null_mut() };
            let mut args: [*mut c_void; 14] = [
                &mut gu_w as *mut *mut c_void as *mut c_void,
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut count_p as *mut *mut c_void as *mut c_void,
                &mut pos_p as *mut *mut c_void as *mut c_void,
                &mut gu_o as *mut *mut c_void as *mut c_void,
                &mut act_p as *mut *mut c_void as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut ff_u as *mut u32 as *mut c_void,
                &mut k_u as *mut u32 as *mut c_void,
                &mut mt_u as *mut u32 as *mut c_void,
                &mut gate_cap_f as *mut f32 as *mut c_void,
                &mut up_cap_f as *mut f32 as *mut c_void,
                &mut ids_gu as *mut *mut c_void as *mut c_void,
                &mut top_k_u as *mut u32 as *mut c_void,
            ];
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.moe_gate_up_nvfp4,
                    [
                        (ff as u32).div_ceil(waves_per_wg),
                        if direct {
                            m as u32
                        } else {
                            (m as u32).div_ceil(mt)
                        },
                        if direct {
                            top_k as u32
                        } else {
                            n_experts as u32
                        },
                    ],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
            let mut dn_w = dn_ptr;
            let mut dn_o = dn_outer;
            let mut ids_dn = if direct { ids_p } else { std::ptr::null_mut() };
            let mut args: [*mut c_void; 11] = [
                &mut dn_w as *mut *mut c_void as *mut c_void,
                &mut act_p as *mut *mut c_void as *mut c_void,
                &mut count_p as *mut *mut c_void as *mut c_void,
                &mut dn_o as *mut *mut c_void as *mut c_void,
                &mut down_p as *mut *mut c_void as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut ff_u as *mut u32 as *mut c_void,
                &mut mt_u as *mut u32 as *mut c_void,
                &mut ids_dn as *mut *mut c_void as *mut c_void,
                &mut top_k_u as *mut u32 as *mut c_void,
            ];
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.moe_down_nvfp4,
                    [
                        (n_embd as u32).div_ceil(waves_per_wg),
                        if direct {
                            m as u32
                        } else {
                            (m as u32).div_ceil(mt)
                        },
                        if direct {
                            top_k as u32
                        } else {
                            n_experts as u32
                        },
                    ],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
            let mut aof_r = if direct { std::ptr::null_mut() } else { aof_p };
            let mut args: [*mut c_void; 7] = [
                &mut down_p as *mut *mut c_void as *mut c_void,
                &mut wts_p as *mut *mut c_void as *mut c_void,
                &mut aof_r as *mut *mut c_void as *mut c_void,
                &mut out_p as *mut *mut c_void as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut n_embd_u as *mut u32 as *mut c_void,
                &mut top_k_u as *mut u32 as *mut c_void,
            ];
            if let Some(ep) = epilogue {
                let mut residual_p = ep.residual;
                let mut post_w = ep.post_w;
                let mut post_cache = ep.post_cache;
                let mut ep_out = ep.out;
                let mut boundary_u = u32::from(ep.boundary);
                let mut args: [*mut c_void; 11] = [
                    &mut down_p as *mut *mut c_void as *mut c_void,
                    &mut wts_p as *mut *mut c_void as *mut c_void,
                    &mut aof_r as *mut *mut c_void as *mut c_void,
                    &mut residual_p as *mut *mut c_void as *mut c_void,
                    &mut post_w as *mut *mut c_void as *mut c_void,
                    &mut post_cache as *mut *mut c_void as *mut c_void,
                    &mut ep_out as *mut *mut c_void as *mut c_void,
                    &mut n_embd_u as *mut u32 as *mut c_void,
                    &mut top_k_u as *mut u32 as *mut c_void,
                    &mut m_u as *mut u32 as *mut c_void,
                    &mut boundary_u as *mut u32 as *mut c_void,
                ];
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.moe_reduce_postconv_f32,
                        [(n_embd as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
                return Some(Vec::new());
            }
            self.ctx
                .infer_module
                .launch_handle(
                    self.ctx.infer.inkling2_moe_reduce_f32,
                    [(n_embd as u32).div_ceil(256), m as u32, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        let t_moe_dl = std::time::Instant::now();
        self.stream.synchronize().ok()?;
        let mut outs = vec![0f32; out_len];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(outs.as_mut_ptr() as *mut u8, out_len * 4) };
        self.moe[self.seq_cur.get()]
            .as_ref()?
            .out
            .copy_to_host(dst)
            .ok()?;
        self.prof_dl += t_moe_dl.elapsed().as_secs_f64();
        Some(outs)
    }

    /// Grow the indirect-MoE scratch to hold `m` positions. Only grows: a decode step pays
    /// for its own 1-position buffers, a chunk grows them once.
    fn ensure_moe_scratch(
        &mut self,
        m: usize,
        n_experts: usize,
        top_k: usize,
        ff: usize,
        n_embd: usize,
    ) -> Option<()> {
        let fits = self.moe[0].as_ref().is_some_and(|s| {
            s.experts == n_experts
                && s.top_k == top_k
                && s.ff == ff
                && s.n_embd == n_embd
                && s.emax >= m
        });
        if fits {
            return Some(());
        }
        let emax = m;
        let alloc = |bytes: usize| DeviceBuf::alloc(bytes).ok();
        let make = || -> Option<MoeScratch> {
            Some(MoeScratch {
                ids: alloc(top_k * emax * 4)?,
                wts: alloc(top_k * emax * 4)?,
                count: alloc(n_experts * 4)?,
                pos: alloc(n_experts * emax * 4)?,
                awt: alloc(n_experts * emax * 4)?,
                aof: alloc(top_k * emax * 4)?,
                act: alloc(n_experts * emax * ff * 4)?,
                swig: alloc(top_k * ff * 4 * emax)?,
                down: alloc(n_experts * emax * n_embd * 4)?,
                x: alloc(emax * n_embd * 4)?,
                out: alloc(emax * n_embd * 4)?,
                experts: n_experts,
                top_k,
                emax,
                ff,
                n_embd,
            })
        };
        let per_copy = |s: &MoeScratch| {
            s.ids.bytes()
                + s.wts.bytes()
                + s.count.bytes()
                + s.pos.bytes()
                + s.awt.bytes()
                + s.aof.bytes()
                + s.act.bytes()
                + s.swig.bytes()
                + s.down.bytes()
                + s.x.bytes()
                + s.out.bytes()
        };
        let old: usize = self.moe.iter().flatten().map(per_copy).sum();
        // Every slot gets its own copy: the routed ids and per-expert activations are live for
        // the whole of a visit, so interleaved sequences may not share them.
        let nseq = self.nseq;
        let mut fresh = Vec::with_capacity(nseq);
        for _ in 0..nseq {
            fresh.push(Some(make()?));
        }
        self.resident = self.resident.saturating_sub(old);
        self.resident += nseq * per_copy(fresh[0].as_ref()?);
        self.moe = fresh;
        Some(())
    }

    /// `logits = softcap(W normed)`, computed on the card and copied back once.
    fn head_logits(&mut self, normed: &[f32], cap: f32) -> Option<Vec<f32>> {
        let vocab = self.launch_head_gemv(normed)?;
        let mut out = vec![0f32; vocab];
        {
            let h = self.head.as_mut()?;
            let mut arg_y = h.logits.as_ptr();
            let mut arg_n = vocab as u32;
            let mut cap_arg = cap;
            let mut args: [*mut c_void; 3] = [
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut arg_n as *mut u32 as *mut c_void,
                &mut cap_arg as *mut f32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.inkling2_softcap_f32,
                        [arg_n.div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            self.stream.synchronize().ok()?;
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, vocab * 4) };
            h.logits.copy_to_host(bytes).ok()?;
        }
        Some(out)
    }

    /// `argmax(softcap(W normed))` without bringing the 800 KB logit vector back.
    ///
    /// The softcap is skipped on purpose: `tanh(x / c) * c` is strictly monotone, so it
    /// cannot change the argmax or introduce a tie that was not already there, and for a
    /// greedy loop it is one fewer 200058-element launch per token.
    fn head_argmax(&mut self, normed: &[f32], _cap: f32) -> Option<u32> {
        let vocab = self.launch_head_gemv(normed)?;
        let mut count = ARGMAX_STAGE1_BLOCKS;
        let out_id;
        {
            let h = self.head.as_mut()?;
            let mut arg_in = h.logits.as_ptr();
            let mut arg_vals = h.argmax_vals.as_ptr();
            let mut arg_idxs = h.argmax_idxs.as_ptr();
            let mut arg_vocab = vocab as u32;
            let mut args: [*mut c_void; 4] = [
                &mut arg_in as *mut *mut c_void as *mut c_void,
                &mut arg_vals as *mut *mut c_void as *mut c_void,
                &mut arg_idxs as *mut *mut c_void as *mut c_void,
                &mut arg_vocab as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.argmax_stage1_f32,
                        [ARGMAX_STAGE1_BLOCKS, 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
                let mut arg_out = h.argmax_out.as_ptr();
                let mut args2: [*mut c_void; 4] = [
                    &mut arg_vals as *mut *mut c_void as *mut c_void,
                    &mut arg_idxs as *mut *mut c_void as *mut c_void,
                    &mut arg_out as *mut *mut c_void as *mut c_void,
                    &mut count as *mut u32 as *mut c_void,
                ];
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.argmax_stage2_f32,
                        [1, 1, 1],
                        [64, 1, 1],
                        0,
                        &self.stream,
                        &mut args2,
                    )
                    .ok()?;
            }
            self.stream.synchronize().ok()?;
            let mut bytes = [0u8; 4];
            h.argmax_out.copy_to_host(&mut bytes).ok()?;
            out_id = u32::from_le_bytes(bytes);
        }
        Some(out_id)
    }

    /// Upload the head's input and issue the unembedding GEMV, without synchronising: the
    /// caller appends its own epilogue and pays one round trip for the pair.
    fn launch_head_gemv(&mut self, normed: &[f32]) -> Option<usize> {
        let bytes =
            unsafe { std::slice::from_raw_parts(normed.as_ptr() as *const u8, normed.len() * 4) };
        let h = self.head.as_mut()?;
        h.normed.copy_from_host(bytes).ok()?;
        let vocab = h.vocab;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        let mut arg_w = h.w.buf.as_ptr();
        let mut arg_x = h.normed.as_ptr();
        let mut arg_bias: *mut c_void = std::ptr::null_mut();
        let mut arg_y = h.logits.as_ptr();
        let mut arg_m = 1u32;
        let mut arg_n = vocab as u32;
        let mut arg_k = normed.len() as u32;
        let mut args: [*mut c_void; 7] = [
            &mut arg_w as *mut *mut c_void as *mut c_void,
            &mut arg_x as *mut *mut c_void as *mut c_void,
            &mut arg_bias as *mut *mut c_void as *mut c_void,
            &mut arg_y as *mut *mut c_void as *mut c_void,
            &mut arg_m as *mut u32 as *mut c_void,
            &mut arg_n as *mut u32 as *mut c_void,
            &mut arg_k as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    h.w.handle,
                    [arg_n.div_ceil(waves_per_wg), 1, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .ok()?;
        }
        Some(vocab)
    }

    /// The six projections for a whole chunk: one upload per distinct input (`qn` feeds q,
    /// gate, rel and sink), one launch per projection with `m = chunk`, and a single
    /// synchronisation.
    #[allow(clippy::too_many_arguments)]
    fn run_projections_chunk(
        &mut self,
        bufs: GpuPtrs,
        qn: &[f32],
        kn: &[f32],
        vn: &[f32],
        m: usize,
        n_heads: usize,
        head_dim: usize,
        kv_dim: usize,
        d_rel: usize,
    ) -> [Vec<f32>; 6] {
        let n_embd = qn.len() / m;
        let q_dim = n_heads * head_dim;
        let dims = [q_dim, kv_dim, kv_dim, n_heads * d_rel, q_dim, n_heads];
        // Input regions in the upload buffer: qn, then kn, then vn. All three inputs are
        // `n_embd` wide -- `kv_dim` is the *output* width of the k/v projections, and using
        // it as the input stride was the bug that made only k and v wrong.
        let x_off = [0usize, m * n_embd, 2 * m * n_embd, 0, 0, 0];
        let in_dim = [n_embd, n_embd, n_embd, n_embd, n_embd, n_embd];
        let weights = [bufs.q, bufs.k, bufs.v, bufs.rel, bufs.gate, bufs.sink];

        let mut flat = Vec::with_capacity(3 * m * n_embd);
        flat.extend_from_slice(qn);
        flat.extend_from_slice(kn);
        flat.extend_from_slice(vn);
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        self.x.copy_from_host(bytes).expect("H2D chunk projections");

        let mut offsets = [0usize; 6];
        let mut total = 0usize;
        for (i, d) in dims.iter().enumerate() {
            offsets[i] = total;
            total += d * m;
        }
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        for i in 0..6 {
            let mut arg_w = weights[i].ptr;
            let mut arg_x =
                unsafe { (self.x.as_ptr() as *mut u8).add(x_off[i] * 4) as *mut c_void };
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y =
                unsafe { (self.y.as_ptr() as *mut u8).add(offsets[i] * 4) as *mut c_void };
            let mut arg_m = m as u32;
            let mut arg_n = dims[i] as u32;
            let mut arg_k = in_dim[i] as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut arg_m as *mut u32 as *mut c_void,
                &mut arg_n as *mut u32 as *mut c_void,
                &mut arg_k as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        weights[i].handle,
                        [
                            ((dims[i] as u32).div_ceil(waves_per_wg)).max(1),
                            m as u32,
                            1,
                        ],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .expect("chunked projection launch");
            }
        }
        self.stream.synchronize().expect("projection sync");
        let mut all = vec![0f32; total];
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(all.as_mut_ptr() as *mut u8, total * 4) };
        self.y
            .copy_to_host(out_bytes)
            .expect("D2H chunk projections");
        let mut out: [Vec<f32>; 6] = Default::default();
        for i in 0..6 {
            out[i] = all[offsets[i]..offsets[i] + dims[i] * m].to_vec();
        }
        out
    }

    /// One launch per group, one synchronisation: `groups` is
    /// `(expert, offset, count)` and `x_flat`/`y_flat` are indexed at
    /// `offset * k` / `offset * n_out`. This is how a batched prefill runs the experts: the
    /// positions that chose an expert become `count` rows of one GEMV, so the expert's
    /// weights are read once instead of once per position.
    #[allow(clippy::too_many_arguments)]
    fn run_groups(
        &mut self,
        handle: scoria_hip_rt::KernelHandle,
        base: *mut c_void,
        slab: usize,
        groups: &[(usize, usize, usize)],
        x_flat: &[f32],
        k: usize,
        n_out: usize,
    ) -> Vec<f32> {
        let bytes =
            unsafe { std::slice::from_raw_parts(x_flat.as_ptr() as *const u8, x_flat.len() * 4) };
        self.x.copy_from_host(bytes).expect("H2D chunk inputs");
        let mut n = n_out as u32;
        let mut kk = k as u32;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        let grid_x = n.div_ceil(waves_per_wg);
        for (expert, offset, count) in groups {
            if *count == 0 {
                continue;
            }
            let mut arg_w = unsafe { (base as *mut u8).add(expert * slab) as *mut c_void };
            let mut arg_x =
                unsafe { (self.x.as_ptr() as *mut u8).add(offset * k * 4) as *mut c_void };
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y =
                unsafe { (self.y.as_ptr() as *mut u8).add(offset * n_out * 4) as *mut c_void };
            let mut arg_m = *count as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut arg_m as *mut u32 as *mut c_void,
                &mut n as *mut u32 as *mut c_void,
                &mut kk as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        handle,
                        [grid_x, *count as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .expect("grouped GEMV launch");
            }
        }
        self.stream.synchronize().expect("stream sync");
        let total: usize = groups.iter().map(|g| g.2 * n_out).sum();
        let mut out = vec![0f32; total];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, total * 4) };
        self.y.copy_to_host(bytes).expect("D2H groups");
        out
    }

    /// Keep every expert tensor the device can decode resident, one allocation at a time,
    /// and give up on a tensor (not on the whole run) if VRAM runs out. This is the
    /// residency half of a tiered store: the hot set is whatever fits, the cold set is the
    /// GGUF mmap, and residency is decided per tensor because half an expert tensor is
    /// never useful.
    fn upload_experts(&mut self, file: &GgufFile, moes: &[Moe], residency: bool) -> usize {
        if !residency || std::env::var_os("SCORIA_NO_EXPERT_UPLOAD").is_some() {
            self.experts = (0..moes.len()).map(|_| None).collect();
            return 0;
        }
        let mut resident = 0;
        self.experts = Vec::with_capacity(moes.len());
        for moe in moes {
            let gu = moe.gate_up_tensor();
            let dn = moe.down_tensor();
            let gu_buf = upload_if_supported(
                file,
                &gu.info,
                &self.ctx,
                gu.out_dim,
                gu.in_dim,
                gu.outer.clone(),
            );
            let dn_buf = upload_if_supported(
                file,
                &dn.info,
                &self.ctx,
                dn.out_dim,
                dn.in_dim,
                dn.outer.clone(),
            );
            resident += gu_buf.as_ref().map(|t| t.buf.bytes()).unwrap_or(0);
            resident += dn_buf.as_ref().map(|t| t.buf.bytes()).unwrap_or(0);
            // The router is only worth uploading if both expert matrices landed.
            let router = if gu_buf.is_some() && dn_buf.is_some() {
                let (w, bias, scale, n_experts, top_k, softmax) = moe.router_parts();
                let wb = DeviceBuf::alloc(w.len() * 4).ok().and_then(|mut b| {
                    b.copy_from_host(unsafe {
                        std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)
                    })
                    .ok()
                    .map(|()| b)
                });
                let bb = DeviceBuf::alloc(bias.len() * 4).ok().and_then(|mut b| {
                    b.copy_from_host(unsafe {
                        std::slice::from_raw_parts(bias.as_ptr() as *const u8, bias.len() * 4)
                    })
                    .ok()
                    .map(|()| b)
                });
                match (wb, bb) {
                    (Some(wb), Some(bb)) => {
                        resident += wb.bytes() + bb.bytes();
                        let (gate_cap, up_cap) = moe.caps();
                        Some(MoeRouter {
                            w: wb,
                            bias: bb,
                            scale,
                            n_experts,
                            top_k,
                            softmax,
                            gate_cap,
                            up_cap,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            self.experts.push(Some(GpuExperts {
                gate_up: gu_buf,
                down: dn_buf,
                router,
            }));
        }
        resident
    }

    /// `y = W x` for one token through the projection's own codec.
    fn run_proj(&mut self, p: ProjRef, x: &[f32], n_out: usize) -> Vec<f32> {
        self.run_kernel(p.handle, p.ptr, x, n_out)
    }

    /// Several independent single-token GEMVs — one weight matrix and one input vector per
    /// slot — as **one** host-to-device copy, one launch per slot, and **one**
    /// synchronisation. The routed experts are independent, so this is where the launch
    /// round-trip stops dominating: sixteen synchronisations per visit became two.
    fn run_batch(
        &mut self,
        handle: scoria_hip_rt::KernelHandle,
        weights: &[*mut c_void],
        inputs: &[&[f32]],
        n_out: usize,
    ) -> Vec<f32> {
        assert_eq!(weights.len(), inputs.len(), "one weight per input");
        let k = inputs[0].len();
        assert!(
            inputs.iter().all(|i| i.len() == k),
            "inputs must share a width"
        );
        let mut flat = Vec::with_capacity(inputs.len() * k);
        for input in inputs {
            flat.extend_from_slice(input);
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        self.x.copy_from_host(bytes).expect("H2D batch inputs");
        let mut one = 1u32;
        let mut n = n_out as u32;
        let mut kk = k as u32;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        let grid_x = n.div_ceil(waves_per_wg);
        for (slot, weight) in weights.iter().enumerate() {
            let mut arg_w = *weight;
            let mut arg_x =
                unsafe { (self.x.as_ptr() as *mut u8).add(slot * k * 4) as *mut c_void };
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y =
                unsafe { (self.y.as_ptr() as *mut u8).add(slot * n_out * 4) as *mut c_void };
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut one as *mut u32 as *mut c_void,
                &mut n as *mut u32 as *mut c_void,
                &mut kk as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        handle,
                        [grid_x, 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .expect("batched GEMV launch");
            }
        }
        self.stream.synchronize().expect("stream sync");
        let total = weights.len() * n_out;
        let mut out = vec![0f32; total];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, total * 4) };
        self.y.copy_to_host(bytes).expect("D2H batch");
        out
    }

    fn run_kernel(
        &mut self,
        handle: scoria_hip_rt::KernelHandle,
        weight: *mut c_void,
        x: &[f32],
        n_out: usize,
    ) -> Vec<f32> {
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        self.x.copy_from_host(x_bytes).expect("H2D x");
        let mut m = 1u32;
        let mut n = n_out as u32;
        let mut k = x.len() as u32;
        let waves_per_wg = 256u32 / self.wave_size.max(1);
        let grid_x = n.div_ceil(waves_per_wg);
        // `hipModuleLaunchKernel` copies each argument *from the address* in this array,
        // including pointer arguments: the entry must be `&ptr`, not `ptr`. Passing the
        // pointer value makes HIP read the kernel argument out of device memory on the host,
        // which faults inside libamdhip64 (or, once the queue runs, raises
        // HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION from the kernel).
        let mut arg_w = weight;
        let mut arg_x = self.x.as_ptr();
        let mut arg_bias: *mut c_void = std::ptr::null_mut();
        let mut arg_y = self.y.as_ptr();
        let mut args: [*mut c_void; 7] = [
            &mut arg_w as *mut *mut c_void as *mut c_void,
            &mut arg_x as *mut *mut c_void as *mut c_void,
            &mut arg_bias as *mut *mut c_void as *mut c_void,
            &mut arg_y as *mut *mut c_void as *mut c_void,
            &mut m as *mut u32 as *mut c_void,
            &mut n as *mut u32 as *mut c_void,
            &mut k as *mut u32 as *mut c_void,
        ];
        unsafe {
            self.ctx
                .infer_module
                .launch_handle(
                    handle,
                    [grid_x, 1, 1],
                    [256, 1, 1],
                    0,
                    &self.stream,
                    &mut args,
                )
                .expect("linear_f32 launch");
        }
        self.stream.synchronize().expect("stream sync");
        let mut out = vec![0f32; n_out];
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n_out * 4) };
        self.y.copy_to_host(out_bytes).expect("D2H y");
        out
    }
}

pub struct Model {
    file: GgufFile,
    pub cfg: ModelConfig,
    params: Inkling2Params,
    layers: Vec<Layer>,
    moes: Vec<Moe>,
    caches: Vec<VisitCache>,
    visits: Vec<Visit>,
    head: Head,
    embd: TensorInfo,
    embd_row_bytes: usize,
    embd_norm: Vec<f32>,
    block_states: Vec<Vec<f32>>,
    /// Token position of the next forward, i.e. how much history the caches hold.
    pub pos: usize,
    /// The position of each batch slot; `pos` mirrors slot 0.
    pos_seq: Vec<usize>,
    /// Overrides the attention window (and the ring capacity) for tests; `None` uses the
    /// checkpoint's `sliding_window`.
    kv_window_override: Option<usize>,
    /// When false, windowed visits keep their whole history and rely on the mask alone.
    /// That is the oracle the ring is verified against.
    kv_ring: bool,
    /// Present when the projections run on the card; `None` keeps the verified host path.
    gpu: Option<Gpu>,
    /// Whether expert tensors may be uploaded to VRAM. Measured to be strongly
    /// path-dependent: residency is 2.5x faster for decode and 20-50x slower for the chunked
    /// prefill, so it is a policy, not a constant.
    expert_residency: bool,
    traces: Vec<VisitTrace>,
    /// Time spent in the MoE half of each visit, and in everything else.
    pub profile: Profile,
    /// Stop after this many visits and run the head there anyway. Only for depth sweeps:
    /// a truncated model is not a model, but where perplexity stops improving localises a
    /// broken layer.
    pub max_visits: usize,
    /// How many independent sequences the device state is sized for (batch slots). One by
    /// default: batching costs one set of KV rings (455 MiB) per extra slot, so it is opt-in.
    batch: usize,
    pub last_report: Option<StepReport>,
    /// When set, a prefill chunk computes the unembedding only for its last position. The
    /// head is 200058 rows; for a context measurement only the final position's logits are
    /// read, and the other `chunk - 1` are 800 KB each of arithmetic nobody looks at.
    logits_last_only: bool,
    /// The argmax of the last `forward_argmax`, when the head is resident.
    last_argmax: Option<u32>,
}

/// Diagnostics for the last layer visited, so a wrong-looking logit can be traced back to
/// the layer that produced it.
/// What a captured decode graph did: the direct run, the replayed run, whether they agree,
/// and the VRAM drift over the soak.
#[derive(Debug, Clone, Copy)]
pub struct DecodeGraphReport {
    pub visits: usize,
    pub direct_s: f64,
    pub replay_s: f64,
    pub matches: bool,
    pub worst: f32,
    pub drift_mib: f64,
    pub total_mib: f64,
}

/// Where a token's time goes, in seconds. Two buckets are enough to decide what to
/// optimise next.
#[derive(Debug, Clone, Copy, Default)]
pub struct Profile {
    pub attention: f64,
    pub moe: f64,
    /// Of `attention`, the part spent in GPU projections (if any).
    pub gpu_proj: f64,
    /// Of `moe`, the part spent in GPU expert GEMVs (if any).
    pub gpu_experts: f64,
    /// Where the host half of a visit goes: the attention-input block queries and message
    /// gates, the relative bias, the per-head decode, the diagnostics, and everything else
    /// (clips, convolutions, norms, the post-convolution and the block-residual query).
    pub attn_in: f64,
    /// Of `attn_in`: the block-attention queries and the message gates.
    pub block_attn: f64,
    pub msg_gate: f64,
    /// How many message gates ran on the card this token, and how many on the host.
    pub gate_calls_dev: usize,
    pub gate_calls_host: usize,
    pub rel_bias: f64,
    pub attn_heads: f64,
    pub traces: f64,
    pub visits: usize,
    /// The token ran visit-by-visit on the card with no synchronisation between visits, so the
    /// host-side stage timers above are all zero by construction.
    pub device_chain: bool,
}

/// Attention diagnostics for one visit, head 0: the peak softmax weight, how far back it
/// looks, and the mass that is not the sink. A model that ignores its history shows up
/// here as a tiny peak and a peak at distance 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct VisitTrace {
    pub layer: usize,
    pub peak: f32,
    pub peak_distance: usize,
    pub sink: f32,
    pub entropy: f32,
}

#[derive(Debug, Clone, Default)]
pub struct StepReport {
    pub hidden_norm: f32,
    pub block_snapshots: usize,
    /// `(layer, |out|)` for every visit, in order.
    pub per_visit: Vec<(usize, f32)>,
    pub attention: Vec<VisitTrace>,
}

impl Model {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, GgufError> {
        Self::open_with_router(path, RouterScore::Sigmoid)
    }

    /// The checkpoint does not name the router activation. Sigmoid is the default because
    /// `exp_probs_b.bias` is a noaux-tc feature, but the choice is testable: with sigmoid
    /// all 128 scores sit in [0, 1] and the top-8 weights come out nearly uniform, while
    /// softmax differentiates them.
    pub fn open_with_router(
        path: impl AsRef<std::path::Path>,
        score: RouterScore,
    ) -> Result<Self, GgufError> {
        let file = GgufFile::open(path)?;
        let cfg = ModelConfig::from_gguf(&file)?;
        Self::from_file_with_router(file, cfg, score)
    }

    pub fn from_file(file: GgufFile, cfg: ModelConfig) -> Result<Self, GgufError> {
        Self::from_file_with_router(file, cfg, RouterScore::Sigmoid)
    }

    pub fn from_file_with_router(
        file: GgufFile,
        cfg: ModelConfig,
        score: RouterScore,
    ) -> Result<Self, GgufError> {
        let params = Inkling2Params::from_gguf(&file, &cfg);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut moes = Vec::with_capacity(cfg.n_layers);
        for idx in 0..cfg.n_layers {
            layers.push(Layer::load(&file, &cfg, &params, idx)?);
            moes.push(Moe::load_layer(&file, &cfg, score, idx)?);
        }
        let visits = schedule(&cfg);
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let caches = visits
            .iter()
            .map(|v| {
                let sliding = layers[v.layer].sliding;
                let window = sliding.then(|| cfg.sliding_window.unwrap_or(1024));
                VisitCache::new(cfg.n_embd, kv_dim, window)
            })
            .collect();
        let embd = file
            .tensor("token_embd.weight")
            .ok_or_else(|| GgufError::MissingMetadata("token_embd.weight".into()))?
            .clone();
        let row_bytes = embd
            .ggml_type
            .tensor_byte_len(cfg.n_embd)
            .map_err(|_| GgufError::Malformed("token_embd row size".into()))?;
        let head = Head::load(&file, &cfg, &params)?;
        Ok(Self {
            embd_norm: dequant_tensor(&file, "token_embd_norm.weight")?,
            head,
            embd_row_bytes: row_bytes,
            embd,
            block_states: Vec::new(),
            caches,
            visits,
            layers,
            moes,
            pos: 0,
            pos_seq: vec![0],
            kv_window_override: None,
            kv_ring: true,
            gpu: None,
            expert_residency: true,
            traces: Vec::new(),
            profile: Profile::default(),
            max_visits: usize::MAX,
            batch: 1,
            params,
            cfg,
            file,
            last_report: None,
            logits_last_only: false,
            last_argmax: None,
        })
    }

    /// Move the projection weights to VRAM and run them on the card.
    ///
    /// 2.6 GB of f32 weights, uploaded once. Everything else stays on the host, so this is
    /// exactly the same arithmetic as `matvec` and the logits are the oracle.
    pub fn enable_gpu(&mut self) -> Result<usize, String> {
        if self.gpu.is_some() {
            return Ok(0);
        }
        let ctx = EngineContext::init(0).map_err(|e| format!("HIP init: {e:?}"))?;
        let max_in = self.cfg.n_embd;
        let max_out = (self.cfg.n_heads * self.cfg.head_dim).max(self.cfg.n_embd);
        let t_new = std::time::Instant::now();
        let mut gpu = Gpu::new(ctx, &self.file, &self.layers, max_in, max_out, self.batch);
        let t_proj = t_new.elapsed().as_secs_f64();
        let t_exp = std::time::Instant::now();
        let experts = gpu.upload_experts(&self.file, &self.moes, self.expert_residency);
        let t_experts = t_exp.elapsed().as_secs_f64();
        gpu.resident += experts;
        if std::env::var_os("SCORIA_GPU_TIMING").is_some() {
            eprintln!(
                "[gpu] projections {t_proj:.2}s, experts {t_experts:.2}s ({:.2} GiB)",
                experts as f64 / (1u64 << 30) as f64
            );
        }
        // The head is the last large tensor and the first thing that silently falls back to
        // the host, so whether it landed is reported by `gpu_head_active`.
        gpu.upload_head(&self.file, self.head.vocab, self.cfg.n_embd);
        // The KV ring holds a window's worth for sliding visits and up to `pos_cap` absolute
        // positions for the ones that keep full history; beyond that the visit falls back to
        // the host path rather than wrapping a ring it does not have.
        gpu.init_device_attention(
            &self.layers,
            &self.visits,
            2048,
            self.params.log_scale_alpha,
            self.params.log_scale_floor,
            self.cfg.n_embd,
            &self.head.query,
        );
        let resident = gpu.resident;
        self.gpu = Some(gpu);
        self.drop_host_projections();
        Ok(resident)
    }

    /// Rebuild the caches with a different attention window and/or with the ring eviction
    /// switched off. `ring = false` keeps every position and masks afterwards, which is the
    /// behaviour the ring has to reproduce exactly.
    pub fn configure_kv(&mut self, window: Option<usize>, ring: bool) {
        self.kv_window_override = window;
        self.kv_ring = ring;
        self.reset();
    }

    /// The routing decision of the last forward for `layer`, for locality analysis.
    pub fn route_of(&self, layer: usize) -> Option<&crate::inkling2_moe::Route> {
        self.moes[layer].last_route.as_ref()
    }

    /// Time `dequant_row` against the dot product for one expert matrix, so the question
    /// "would caching dequantised experts help?" is answered by arithmetic instead of hope.
    /// Returns `(dequant_seconds, dot_seconds)` for `reps` sweeps of the slab.
    /// `down = true` benchmarks the `ffn_down_exps` matrix, otherwise gate/up.
    pub fn bench_dequant(
        &self,
        layer: usize,
        down: bool,
        expert: usize,
        reps: usize,
    ) -> (f64, f64) {
        let tensor = if down {
            self.moes[layer].down_tensor()
        } else {
            self.moes[layer].gate_up_tensor()
        };
        let e = expert;
        let out_dim = tensor.out_dim;
        let in_dim = tensor.in_dim;
        let bytes = self
            .file
            .tensor_bytes(&tensor.info)
            .expect("expert tensor in mmap");
        let row_bytes = tensor
            .info
            .ggml_type
            .tensor_byte_len(in_dim)
            .expect("row size");
        let base = e * tensor.slab_bytes;
        let mut row = vec![0f32; in_dim];
        let x: Vec<f32> = (0..in_dim).map(|i| (i % 17) as f32 * 0.01).collect();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            for o in 0..out_dim {
                let start = base + o * row_bytes;
                scoria_gguf::dequant::dequant_row(
                    tensor.info.ggml_type,
                    &bytes[start..start + row_bytes],
                    &mut row,
                )
                .expect("row dequantises");
            }
        }
        let dequant = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            for o in 0..out_dim {
                let start = base + o * row_bytes;
                scoria_gguf::dequant::dequant_row(
                    tensor.info.ggml_type,
                    &bytes[start..start + row_bytes],
                    &mut row,
                )
                .expect("row dequantises");
                std::hint::black_box(row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>());
            }
        }
        let both = t1.elapsed().as_secs_f64();
        (dequant, (both - dequant).max(0.0))
    }

    /// The attention window in force for this model.
    fn mask_window(&self) -> Option<usize> {
        self.kv_window_override.or(self.cfg.sliding_window)
    }

    /// Bytes the KV history currently occupies, split by whether the visit is bounded.
    /// `(windowed, full)` in bytes.
    pub fn kv_bytes(&self) -> (usize, usize) {
        let mut windowed = 0;
        let mut full = 0;
        for (cache, v) in self.caches.iter().zip(&self.visits) {
            if self.layers[v.layer].sliding {
                windowed += cache.kv.bytes();
            } else {
                full += cache.kv.bytes();
            }
        }
        (windowed, full)
    }

    /// Keep expert tensors off the card. Decode wants them resident; the chunked prefill is
    /// 20-50x slower with them resident on this machine, so the two paths disagree and the
    /// caller decides.
    /// Size the device state for `n` independent decode sequences. Must be called before
    /// `enable_gpu`; each extra slot costs one set of KV/conv rings (455 MiB) plus scratch.
    pub fn set_batch(&mut self, n: usize) {
        self.batch = n.clamp(1, 8);
    }

    pub fn set_expert_residency(&mut self, on: bool) {
        self.expert_residency = on;
    }

    /// Only unembed the last position of a prefill chunk.
    pub fn set_logits_last_only(&mut self, on: bool) {
        self.logits_last_only = on;
    }

    /// Pre-fault the expert bytes that will still be read from the host.
    ///
    /// Decided by **format**, not by what the card currently holds, so this can run *before*
    /// `enable_gpu`. That ordering matters: copying ~2 GiB after the 12 GiB VRAM allocation
    /// meant copying under maximum memory pressure (the box was swapping), which is how the
    /// first attempt measured under 3.3 MB/s. Copying first, while RAM is free, is a plain
    /// sequential read.
    pub fn prefetch_host_experts(&mut self) -> usize {
        let decodable = |t: &crate::inkling2_moe::ExpertTensor| {
            matches!(
                t.info.ggml_type,
                GgmlType::NVFP4
                    | GgmlType::IQ4NL
                    | GgmlType::IQ3XXS
                    | GgmlType::IQ2XS
                    | GgmlType::IQ2S
                    | GgmlType::IQ3S
                    | GgmlType::Q3K
            )
        };
        let mut total = 0;
        for moe in self.moes.iter_mut() {
            let gu = decodable(moe.gate_up_tensor());
            let dn = decodable(moe.down_tensor());
            total += moe.prefetch_experts(&self.file, !gu, !dn);
        }
        total
    }

    pub fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Worker count for the MoE expert loop of every layer.
    pub fn set_threads(&mut self, threads: usize) {
        for moe in self.moes.iter_mut() {
            moe.set_threads(threads);
        }
    }

    pub fn reset(&mut self) {
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let ring = self.kv_ring;
        // The ring capacity is the *effective* window, so overriding it for a test shrinks
        // the ring too -- otherwise the store would never evict and the test would compare
        // two unbounded stores.
        let window = self.mask_window().unwrap_or(1024);
        for (c, v) in self.caches.iter_mut().zip(&self.visits) {
            let sliding = self.layers[v.layer].sliding;
            let capacity = sliding.then_some(window);
            *c = VisitCache::new(self.cfg.n_embd, kv_dim, if ring { capacity } else { None });
        }
        self.block_states.clear();
        self.pos = 0;
        self.pos_seq.iter_mut().for_each(|p| *p = 0);
        self.last_report = None;
        if let Some(g) = self.gpu.as_mut() {
            g.reset_device_visits();
        }
    }

    pub fn visits(&self) -> &[Visit] {
        &self.visits
    }

    /// Embedding + weighted RMSNorm, the reference's `Inkling2LoopNormedEmbedding`.
    fn embed(&self, token: u32) -> Vec<f32> {
        let start = token as usize * self.embd_row_bytes;
        let bytes = self.file.tensor_bytes(&self.embd).expect("embd in mmap");
        let mut h = vec![0f32; self.cfg.n_embd];
        scoria_gguf::dequant::dequant_row(
            self.embd.ggml_type,
            &bytes[start..start + self.embd_row_bytes],
            &mut h,
        )
        .expect("embedding row dequantises");
        rmsnorm(&mut h, &self.embd_norm, self.cfg.rms_eps);
        h
    }

    /// One token position through all visits, returning the softcapped logits.
    pub fn forward(&mut self, token: u32) -> Vec<f32> {
        let normed = self.forward_normed(token);
        self.logits_of(&normed)
    }

    /// The same stack, stopping at the argmax: the sampler never waits for a 800 KB logit
    /// copy back, which is what a greedy decode loop actually needs.
    pub fn forward_argmax(&mut self, token: u32) -> u32 {
        let normed = self.forward_normed(token);
        match self.argmax_of(&normed) {
            Some(id) => {
                self.last_argmax = Some(id);
                id
            }
            None => Model::top_k(&self.logits_of(&normed), 1)[0].0 as u32,
        }
    }

    /// Free the host f32 copies of the attention projections once they are resident on the
    /// card. They exist for the `--no-gpu` oracle and for the fallback launch; with the card
    /// holding the same weights they are 2.40 GiB of host RSS, which is enough to push this
    /// process into swap on a 31 GiB machine and turn a 100 ms chunk into minutes.
    pub fn drop_host_projections(&mut self) {
        if self.gpu.is_none() {
            return;
        }
        for l in &mut self.layers {
            for w in [
                &mut l.w_q,
                &mut l.w_k,
                &mut l.w_v,
                &mut l.w_gate,
                &mut l.w_o,
                &mut l.w_rel,
                &mut l.w_sink,
            ] {
                *w = Vec::new();
            }
        }
    }

    /// The attention half of one visit on the card, if this visit can run there.
    #[allow(clippy::too_many_arguments)]
    fn attn_half_device(
        &mut self,
        layer: usize,
        visit: usize,
        ins: &AttnInputs,
        pos: usize,
        n_embd: usize,
        eps: f32,
        msg: Option<&[Vec<f32>]>,
    ) -> Option<Vec<f32>> {
        let g = self.gpu.as_mut()?;
        let d0 = g.prof_dl;
        let out = g.attn_finish_device(layer, visit, ins, pos, n_embd, eps, msg, false, 0);
        let g = self.gpu.as_mut()?;
        self.profile.attn_heads += g.prof_dl - d0;
        out
    }

    /// Run the hipGraph capture probe: direct launch cost, replay cost, VRAM drift over
    /// `replays` replays, and whether the captured sequence reproduces the direct output.
    pub fn graph_probe(&mut self, replays: usize) -> Option<(f64, f64, usize, bool)> {
        self.gpu.as_mut()?.capture_probe(replays)
    }

    /// Whether the unembedding is resident and the head runs on the card.
    pub fn gpu_head_active(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.head.is_some())
    }

    /// How many layers' experts actually landed in VRAM, and whether the head did. A layer
    /// whose experts did not fit silently reads them from the mmap, which is 100x slower, so
    /// this is the number to look at when a run is inexplicably slow.
    /// `(expert layers resident, layers, head resident, attn table layers, dev visits)`.
    pub fn gpu_device_attention_report(&self) -> (usize, usize) {
        match self.gpu.as_ref() {
            Some(g) => (
                g.dev_attn.iter().filter(|t| t.is_some()).count(),
                g.dev_visits[0].iter().filter(|v| v.is_some()).count(),
            ),
            None => (0, 0),
        }
    }

    pub fn gpu_residency_report(&self) -> (usize, usize, bool) {
        let Some(g) = self.gpu.as_ref() else {
            return (0, 0, false);
        };
        let total = g.experts.len();
        let resident = g
            .experts
            .iter()
            .filter(|e| e.as_ref().is_some_and(|e| e.complete()))
            .count();
        (resident, total, g.head.is_some())
    }

    /// `logits = softcap(normed . W)` for the real vocabulary.
    pub fn logits_of(&mut self, normed: &[f32]) -> Vec<f32> {
        let cap = self.head.cap();
        if let Some(gpu) = self.gpu.as_mut()
            && let Some(logits) = gpu.head_logits(normed, cap)
        {
            return logits;
        }
        self.head.logits(&self.file, normed)
    }

    /// `argmax(logits)` with the reduction on the card, when the head is resident.
    fn argmax_of(&mut self, normed: &[f32]) -> Option<u32> {
        let cap = self.head.cap();
        self.gpu.as_mut()?.head_argmax(normed, cap)
    }

    /// One token position through all visits, returning the normalised head input.
    /// Whether this token can run the whole visit sequence on the card: every layer it will
    /// visit has its device tables and learned queries, every visit has its ring, and the
    /// position still fits the full-history rings.
    fn device_token_ready(&self) -> bool {
        if self.kv_window_override.is_some() {
            return false;
        }
        let Some(g) = self.gpu.as_ref() else {
            return false;
        };
        if g.dev_visits[0].len() != self.visits.len() {
            return false;
        }
        let kv_pos = self.pos;
        for (i, v) in self.visits.iter().enumerate() {
            let Some(t) = g.dev_attn.get(v.layer).and_then(|t| t.as_ref()) else {
                return false;
            };
            if t.ffn_q.is_none() || (t.attn_q.is_none() && v.layer != 0) {
                return false;
            }
            if g.dev_visits[0][i].is_none() {
                return false;
            }
            if !g.moe_indirect_ready(v.layer) && !g.moe_generic_ready(v.layer) {
                return false;
            }
            if !t.sliding && kv_pos >= 2048 {
                return false;
            }
        }
        true
    }

    /// Upload `h` and the block snapshots to the card, replacing whatever was there.
    fn gpu_upload_state(&mut self, h: &[f32], blocks: &[Vec<f32>]) -> Option<()> {
        let n_embd = self.cfg.n_embd;
        let g = self.gpu.as_mut()?;
        let dst = g.h_dev.as_ptr();
        let bytes = unsafe { std::slice::from_raw_parts(h.as_ptr() as *const u8, n_embd * 4) };
        g.stage_upload(dst, bytes)?;
        let mut flat = Vec::with_capacity(blocks.len() * n_embd);
        for b in blocks {
            flat.extend_from_slice(b);
        }
        if !flat.is_empty() {
            let dst = g.blocks_dev.as_ptr();
            let bytes =
                unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
            g.stage_upload(dst, bytes)?;
        }
        g.n_blocks[g.seq_cur.get()] = blocks.len();
        Some(())
    }

    /// Synchronise once and bring the hidden state and every block snapshot back. This is the
    /// only place a device token round-trips the host, apart from the logits.
    fn gpu_download_state(&mut self) -> Option<Vec<f32>> {
        let n_embd = self.cfg.n_embd;
        let g = self.gpu.as_mut()?;
        g.stream.synchronize().ok()?;
        let mut h = vec![0f32; n_embd];
        let dst = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, n_embd * 4) };
        g.h_dev.copy_to_host(dst).ok()?;
        let nb = g.n_blocks[g.seq_cur.get()];
        let mut blocks = vec![0f32; nb * n_embd];
        if nb > 0 {
            let dst = unsafe {
                std::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut u8, nb * n_embd * 4)
            };
            g.blocks_dev.copy_to_host(dst).ok()?;
        }
        self.block_states = blocks.chunks(n_embd).map(|c| c.to_vec()).collect();
        Some(h)
    }

    /// One visit on the card, with the host bridge for the layers whose experts the indirect
    /// kernels cannot decode.
    fn device_visit(
        &mut self,
        layer: usize,
        visit: usize,
        msg: Option<&[Vec<f32>]>,
        msg_on_card: bool,
        seq: usize,
    ) -> Option<()> {
        let n_embd = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let pos = self.pos_seq[seq];
        self.profile.visits += 1;
        self.gpu
            .as_mut()?
            .visit_chain(layer, visit, pos, n_embd, eps, msg, msg_on_card, seq)?;
        Some(())
    }

    /// `n` sequences, one token each, interleaved **visit by visit**: slot 0's chain on the
    /// main stream, slot `i`'s on its own, no join between them (the sequences share no state).
    /// Everything a visit touches is per slot — the `PerSeq` buffers, `dev_visits`, the block
    /// counters, the stage ring, the MoE scratch — and `select_seq` points the buffers and the
    /// live stream at the slot being issued.
    ///
    /// Returns each slot's normalised final state, so the caller runs the head per slot exactly
    /// as the single-sequence path does. Verified bit-exact against one sequence run alone at
    /// 1/6/18/48 visits (`--pair-check`).
    pub fn forward_batch(&mut self, tokens: &[u32]) -> Option<Vec<Vec<f32>>> {
        if !self.device_token_ready() {
            return None;
        }
        let n = tokens.len().min(self.gpu.as_ref()?.nseq).max(1);
        let (passes, start, end) = {
            let looped = matches!(
                (self.cfg.loop_count, self.cfg.loop_start, self.cfg.loop_end),
                (Some(p), Some(s), Some(e)) if p > 1 && e > s
            );
            if looped {
                (
                    self.cfg.loop_count.unwrap(),
                    self.cfg.loop_start.unwrap(),
                    self.cfg.loop_end.unwrap(),
                )
            } else {
                (1, 0, self.cfg.n_layers)
            }
        };
        let visit_of = |layer: usize, pass: usize| -> usize {
            if layer < start {
                layer
            } else if layer < end {
                start + pass * (end - start) + (layer - start)
            } else {
                start + passes * (end - start) + (layer - end)
            }
        };
        self.block_states.clear();
        self.traces.clear();
        self.profile = Profile::default();
        self.profile.device_chain = true;
        if let Some(g) = self.gpu.as_mut() {
            g.pair_mode = n > 1;
        }
        // Every slot starts at the same position: they are independent prompts, not a
        // continuation, so each begins where a single-sequence run of the same token would.
        self.pos += 1;
        if self.pos_seq.len() < n {
            self.pos_seq.resize(n, 0);
        }
        for seq in 0..n {
            self.pos_seq[seq] = self.pos;
            let h = self.embed(tokens[seq]);
            self.gpu.as_mut()?.select_seq(seq);
            self.gpu_upload_state(&h, &[])?;
        }
        let n_embd = self.cfg.n_embd;
        let budget = self.max_visits;
        let mut done = 0usize;

        // One visit for every slot, each on its own stream. No join: the chains are
        // independent, so the only synchronisation is the head's download at the end.
        macro_rules! visit_batch {
            ($layer:expr, $visit:expr, $card:expr) => {{
                for seq in 0..n {
                    self.gpu.as_mut()?.select_seq(seq);
                    self.device_visit($layer, $visit, None, $card, seq)?;
                }
                self.gpu.as_mut()?.select_seq(0);
            }};
        }

        for layer in 0..start {
            if done >= budget {
                return self.finish_batch(n);
            }
            visit_batch!(layer, visit_of(layer, 0), false);
            done += 1;
        }
        // Snapshot the pre-loop state of each slot; the block count is per slot.
        let mut num_pre = vec![0usize; n];
        for seq in 0..n {
            let g = self.gpu.as_mut()?;
            g.select_seq(seq);
            let bytes = n_embd * 4;
            g.pre_hidden
                .copy_from_device_async(0, &g.h_dev, 0, bytes, &g.stream)
                .ok()?;
            let nb = g.n_blocks[seq];
            if nb > 0 {
                g.pre_blocks
                    .copy_from_device_async(0, &g.blocks_dev, 0, nb * bytes, &g.stream)
                    .ok()?;
            }
            num_pre[seq] = nb;
        }
        for layer in start..end {
            if done >= budget {
                return self.finish_batch(n);
            }
            visit_batch!(layer, visit_of(layer, 0), false);
            done += 1;
        }
        for pass in 1..passes {
            for seq in 0..n {
                let g = self.gpu.as_mut()?;
                g.select_seq(seq);
                let bytes = n_embd * 4;
                g.prev_hidden
                    .copy_from_device_async(0, &g.h_dev, 0, bytes, &g.stream)
                    .ok()?;
                let nb = g.n_blocks[seq];
                let skip = num_pre[seq] + 1;
                let count = nb.saturating_sub(skip);
                if count > 0 {
                    g.prev_blocks
                        .copy_from_device_async(
                            0,
                            &g.blocks_dev,
                            skip * bytes,
                            count * bytes,
                            &g.stream,
                        )
                        .ok()?;
                }
                g.n_prev_blocks[seq] = count;
                g.h_dev
                    .copy_from_device_async(0, &g.pre_hidden, 0, bytes, &g.stream)
                    .ok()?;
                if num_pre[seq] > 0 {
                    g.blocks_dev
                        .copy_from_device_async(
                            0,
                            &g.pre_blocks,
                            0,
                            num_pre[seq] * bytes,
                            &g.stream,
                        )
                        .ok()?;
                }
                g.n_blocks[seq] = num_pre[seq];
            }
            for layer in start..end {
                if done >= budget {
                    return self.finish_batch(n);
                }
                visit_batch!(layer, visit_of(layer, pass), true);
                done += 1;
            }
        }
        for layer in end..self.cfg.n_layers {
            if done >= budget {
                return self.finish_batch(n);
            }
            visit_batch!(layer, visit_of(layer, 0), false);
            done += 1;
        }
        self.finish_batch(n)
    }

    /// Two sequences: the shape the batch-mode CLI and tests use.
    pub fn forward_pair(&mut self, tokens: [u32; 2]) -> Option<[Vec<f32>; 2]> {
        let out = self.forward_batch(&tokens)?;
        Some([out[0].clone(), out[1].clone()])
    }

    /// Download each slot's final state and run the head per slot.
    fn finish_batch(&mut self, n: usize) -> Option<Vec<Vec<f32>>> {
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
        for (seq, slot) in out.iter_mut().enumerate() {
            self.gpu.as_mut()?.select_seq(seq);
            *slot = self.device_head()?;
        }
        Some(out)
    }

    /// The head, from the card's final hidden state and block snapshots.
    fn device_head(&mut self) -> Option<Vec<f32>> {
        let h = self.gpu_download_state()?;
        let eps = self.cfg.rms_eps;
        let mut normed =
            block_attention(&self.head.query, 1, &self.block_states, &h, eps).remove(0);
        rmsnorm(&mut normed, &self.head.norm, self.head.eps);
        Some(normed)
    }

    /// The whole token visit-by-visit on the card. `None` means the device chain is not
    /// available (no GPU, a configured KV window, or a table that did not fit), in which case
    /// the caller keeps the verified host path.
    fn forward_normed_device(&mut self, token: u32, head: bool) -> Option<Vec<f32>> {
        if !self.device_token_ready() {
            return None;
        }
        self.pos += 1;
        self.pos_seq[0] = self.pos;
        if let Some(g) = self.gpu.as_mut() {
            g.pair_mode = false;
        }
        let h = self.embed(token);
        self.block_states.clear();
        self.traces.clear();
        self.profile = Profile::default();
        self.profile.device_chain = true;
        self.gpu_upload_state(&h, &[])?;

        let looped = matches!(
            (self.cfg.loop_count, self.cfg.loop_start, self.cfg.loop_end),
            (Some(p), Some(s), Some(e)) if p > 1 && e > s
        );
        let (passes, start, end) = if looped {
            (
                self.cfg.loop_count.unwrap(),
                self.cfg.loop_start.unwrap(),
                self.cfg.loop_end.unwrap(),
            )
        } else {
            (1, 0, self.cfg.n_layers)
        };
        let budget = self.max_visits;
        let visit_of = |layer: usize, pass: usize| -> usize {
            if layer < start {
                layer
            } else if layer < end {
                start + pass * (end - start) + (layer - start)
            } else {
                start + passes * (end - start) + (layer - end)
            }
        };
        let mut done = 0usize;
        let n_embd = self.cfg.n_embd;

        for layer in 0..start {
            if done >= budget {
                return if head {
                    self.device_finish()
                } else {
                    Some(Vec::new())
                };
            }
            self.device_visit(layer, visit_of(layer, 0), None, false, 0)?;
            done += 1;
        }
        // Snapshot the pre-loop state on the card: the loop restarts from it at every pass and
        // its snapshots are the prefix the messages skip.
        let num_pre = {
            let g = self.gpu.as_mut()?;
            let bytes = n_embd * 4;
            g.pre_hidden
                .copy_from_device_async(0, &g.h_dev, 0, bytes, &g.stream)
                .ok()?;
            let nb = g.n_blocks[g.seq_cur.get()];
            if nb > 0 {
                g.pre_blocks
                    .copy_from_device_async(0, &g.blocks_dev, 0, nb * bytes, &g.stream)
                    .ok()?;
            }
            nb
        };
        for layer in start..end {
            if done >= budget {
                return if head {
                    self.device_finish()
                } else {
                    Some(Vec::new())
                };
            }
            self.device_visit(layer, visit_of(layer, 0), None, false, 0)?;
            done += 1;
        }
        for pass in 1..passes {
            // The previous pass's hidden state and its snapshots from `num_pre + 1` on: the
            // context every message in this pass reads, copied device-to-device.
            let n_prev = {
                let g = self.gpu.as_mut()?;
                let bytes = n_embd * 4;
                g.prev_hidden
                    .copy_from_device_async(0, &g.h_dev, 0, bytes, &g.stream)
                    .ok()?;
                let nb = g.n_blocks[g.seq_cur.get()];
                let skip = num_pre + 1;
                let count = nb.saturating_sub(skip);
                if count > 0 {
                    g.prev_blocks
                        .copy_from_device_async(
                            0,
                            &g.blocks_dev,
                            skip * bytes,
                            count * bytes,
                            &g.stream,
                        )
                        .ok()?;
                }
                g.n_prev_blocks[g.seq_cur.get()] = count;
                count
            };
            if std::env::var_os("SCORIA_PASS_DEBUG").is_some() {
                let g = self.gpu.as_ref()?;
                eprintln!(
                    "[pass] pass {pass}: num_pre {num_pre} n_prev_blocks {n_prev} n_blocks {:?}",
                    g.n_blocks
                );
            }
            {
                // Restart from the pre-loop state.
                let g = self.gpu.as_mut()?;
                let bytes = n_embd * 4;
                g.h_dev
                    .copy_from_device_async(0, &g.pre_hidden, 0, bytes, &g.stream)
                    .ok()?;
                if num_pre > 0 {
                    g.blocks_dev
                        .copy_from_device_async(0, &g.pre_blocks, 0, num_pre * bytes, &g.stream)
                        .ok()?;
                }
                g.n_blocks[g.seq_cur.get()] = num_pre;
            }
            for layer in start..end {
                if done >= budget {
                    return self.device_finish();
                }
                self.device_visit(layer, visit_of(layer, pass), None, true, 0)?;
                done += 1;
            }
        }
        for layer in end..self.cfg.n_layers {
            if done >= budget {
                return if head {
                    self.device_finish()
                } else {
                    Some(Vec::new())
                };
            }
            self.device_visit(layer, visit_of(layer, 0), None, false, 0)?;
            done += 1;
        }

        if head {
            self.device_finish()
        } else {
            Some(Vec::new())
        }
    }

    /// Capture the whole decode token — its 48 visits, the loop-pass restores and the device
    /// message launches — into a hipGraph, verify the replay reproduces the direct result, then
    /// replay it `replays` times and report the VRAM drift.
    ///
    /// The visit sequence is launch-only: no synchronisation, no host scalar arguments (the
    /// position is read from `d_pos`), and no host reads between visits, which is what makes a
    /// capture possible at all. The head stays outside the graph because it downloads.
    pub fn capture_decode_graph(
        &mut self,
        token: u32,
        replays: usize,
    ) -> Option<DecodeGraphReport> {
        if !self.device_token_ready() {
            return None;
        }
        // The direct run, and the reference output it produces.
        self.reset();
        let t0 = std::time::Instant::now();
        let direct = self.forward_normed(token);
        let direct_s = t0.elapsed().as_secs_f64();

        // Capture the same position the direct run used: the position feeds the log-scale
        // factor and the ring slot, so the two runs must start from the same state.
        self.reset();
        self.gpu.as_ref()?.stream.begin_capture().ok()?;
        let captured = self.forward_normed_device(token, false);
        let graph = self.gpu.as_ref()?.stream.end_capture().ok()?;
        captured?;
        let exec = graph.instantiate().ok()?;

        let (free0, total) = scoria_hip_rt::mem_info().ok()?;
        exec.launch(&self.gpu.as_ref()?.stream).ok()?;
        self.gpu.as_ref()?.stream.synchronize().ok()?;
        let replay = self.device_head()?;
        let mut worst = 0f32;
        for (a, b) in direct.iter().zip(&replay) {
            worst = worst.max((a - b).abs());
        }
        let matches = worst <= 1e-4;

        let t1 = std::time::Instant::now();
        for _ in 0..replays {
            exec.launch(&self.gpu.as_ref()?.stream).ok()?;
        }
        self.gpu.as_ref()?.stream.synchronize().ok()?;
        let replay_s = t1.elapsed().as_secs_f64() / replays.max(1) as f64;
        let (free1, _) = scoria_hip_rt::mem_info().ok()?;
        let drift_mib = (free0 as f64 - free1 as f64) / (1024.0 * 1024.0);
        Some(DecodeGraphReport {
            visits: self.visits.len().min(self.max_visits),
            direct_s,
            replay_s,
            matches,
            worst,
            drift_mib,
            total_mib: total as f64 / (1024.0 * 1024.0),
        })
    }

    /// The head plus the report, for both the full token and a `--max-visits` truncation.
    fn device_finish(&mut self) -> Option<Vec<f32>> {
        let normed = self.device_head()?;
        self.last_report = Some(StepReport {
            hidden_norm: norm(&normed),
            block_snapshots: self.block_states.len(),
            ..Default::default()
        });
        Some(normed)
    }

    fn forward_normed(&mut self, token: u32) -> Vec<f32> {
        if let Some(normed) = self.forward_normed_device(token, true) {
            return normed;
        }
        self.pos += 1;
        let mut h = self.embed(token);
        self.block_states.clear();
        self.traces.clear();
        self.profile = Profile::default();
        let mut report = StepReport {
            hidden_norm: norm(&h),
            ..Default::default()
        };

        let looped = matches!(
            (self.cfg.loop_count, self.cfg.loop_start, self.cfg.loop_end),
            (Some(p), Some(s), Some(e)) if p > 1 && e > s
        );
        let (passes, start, end) = if looped {
            (
                self.cfg.loop_count.unwrap(),
                self.cfg.loop_start.unwrap(),
                self.cfg.loop_end.unwrap(),
            )
        } else {
            (1, 0, self.cfg.n_layers)
        };

        let budget = self.max_visits;
        let visit_of = |layer: usize, pass: usize| -> usize {
            if layer < start {
                layer
            } else if layer < end {
                start + pass * (end - start) + (layer - start)
            } else {
                start + passes * (end - start) + (layer - end)
            }
        };

        let mut done = 0usize;
        'stack: {
            for layer in 0..start {
                if done >= budget {
                    break 'stack;
                }
                h = self.layer_forward(layer, &h, None, visit_of(layer, 0));
                report.per_visit.push((layer, norm(&h)));
                done += 1;
            }

            let pre_hidden = h.clone();
            let pre_blocks = self.block_states.clone();
            let num_pre_blocks = pre_blocks.len();

            // Pass 0 is a plain run over the looped block. Passes 1.. get messages from
            // the pass before, and restart from the pre-loop state.
            for layer in start..end {
                if done >= budget {
                    break 'stack;
                }
                h = self.layer_forward(layer, &h, None, visit_of(layer, 0));
                report.per_visit.push((layer, norm(&h)));
                done += 1;
            }

            for pass in 1..passes {
                // The reference restarts from the pre-loop state and reads the previous pass's
                // *last* block snapshot plus its final hidden state as the message context.
                let prev_hidden = h.clone();
                let prev_blocks: Vec<Vec<f32>> = self
                    .block_states
                    .iter()
                    .skip((num_pre_blocks + 1).min(self.block_states.len()))
                    .cloned()
                    .collect();
                h = pre_hidden.clone();
                self.block_states = pre_blocks.clone();
                for layer in start..end {
                    if done >= budget {
                        break 'stack;
                    }
                    let i = layer - start;
                    let msg = self.messages(layer, &prev_blocks, &prev_hidden, i);
                    h = self.layer_forward(layer, &h, Some(&msg), visit_of(layer, pass));
                    report.per_visit.push((layer, norm(&h)));
                    done += 1;
                }
            }

            for layer in end..self.cfg.n_layers {
                if done >= budget {
                    break 'stack;
                }
                h = self.layer_forward(layer, &h, None, visit_of(layer, 0));
                report.per_visit.push((layer, norm(&h)));
                done += 1;
            }
        }

        // `final_input`: one learned query over the block snapshots plus the last hidden.
        let final_hidden = block_attention(
            &self.head.query,
            1,
            &self.block_states,
            &h,
            self.cfg.rms_eps,
        )
        .remove(0);
        let mut normed = final_hidden.clone();
        rmsnorm(&mut normed, &self.head.norm, self.head.eps);
        report.hidden_norm = norm(&normed);
        report.block_snapshots = self.block_states.len();
        report.attention = self.traces.clone();
        self.last_report = Some(report);
        normed
    }

    /// The four message queries for one loop layer: `[q, k, v, mlp]`, each a single
    /// non-causal attention over the previous pass's block snapshot(s) and hidden state.
    fn messages(
        &self,
        layer: usize,
        prev_blocks: &[Vec<f32>],
        prev_hidden: &[f32],
        _loop_idx: usize,
    ) -> Vec<Vec<f32>> {
        block_attention(
            &self.layers[layer].msg_query,
            4,
            prev_blocks,
            prev_hidden,
            self.cfg.rms_eps,
        )
    }

    /// The attention half of a visit: everything up to and including the normalised MoE
    /// input. Returns `(residual, moe_in)`.
    ///
    /// Split out so that a chunk of positions can run the same code per position and then
    /// share one batched MoE. The single-position path calls the two halves back to back,
    /// so batching cannot drift from it.
    /// The projection inputs for one position: the attention residual, the q/k/v streams after
    /// the message gates, their input norms, and the log-scale factor.
    ///
    /// Split out of `attention_half` so a chunk can compute every position's inputs and then
    /// run the six projection GEMVs once with `m = chunk`.
    fn attn_inputs(
        &mut self,
        layer: usize,
        visit: usize,
        h: &[f32],
        blocks: &[Vec<f32>],
        msg: Option<&[Vec<f32>]>,
    ) -> AttnInputs {
        let (block_residual, mut streams) = self.attn_streams(layer, h, blocks);
        let n_embd = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let device_finish = msg.is_some()
            && self.kv_window_override.is_none()
            && self.gpu.as_ref().is_some_and(|g| {
                g.gates_resident(layer)
                    && g.device_attn_ready(layer, visit, self.pos.saturating_sub(1))
            });
        if device_finish {
            return AttnInputs {
                block_residual,
                qn: streams[0].clone(),
                kn: streams[1].clone(),
                vn: streams[2].clone(),
                tau: 0.0,
                prenorm: true,
                streams_on_card: false,
            };
        }
        let t_gate = std::time::Instant::now();
        if let Some(msg) = msg {
            let device = self.gpu.as_ref().is_some_and(|g| g.gates_resident(layer));
            if device {
                let applied = self.gpu.as_mut().and_then(|g| {
                    g.apply_gates(
                        layer,
                        &[0, 1, 2],
                        &[
                            (&streams[0], &msg[0]),
                            (&streams[1], &msg[1]),
                            (&streams[2], &msg[2]),
                        ],
                        n_embd,
                        eps,
                    )
                });
                if let Some(outs) = applied {
                    self.profile.gate_calls_dev += 3;
                    for (slot, out) in outs.into_iter().enumerate() {
                        streams[slot] = out;
                    }
                }
            } else if let Some(gates) = self.layers[layer].gates.as_ref() {
                self.profile.gate_calls_host += 3;
                streams[0] = gates[0].apply(&streams[0], &msg[0], n_embd, eps);
                streams[1] = gates[1].apply(&streams[1], &msg[1], n_embd, eps);
                streams[2] = gates[2].apply(&streams[2], &msg[2], n_embd, eps);
            }
        }
        self.profile.msg_gate += t_gate.elapsed().as_secs_f64();
        let pos = self.pos;
        self.attn_norms(layer, block_residual, streams, pos)
    }

    /// The three projection inputs before the message gates: the block residual and the
    /// q/k/v streams from `attention_input`. Split out so a chunk can gate every position
    /// with one launch per gate instead of one launch per position.
    /// Debug-only: recompute one position's inputs with the pre-split logic and report the
    /// largest field mismatch against `attn_inputs`. Used to prove the streams/norms split is
    /// behaviour-neutral; enabled by `SCORIA_ATTN_SELFTEST`.
    pub fn attn_selftest(&mut self, token: u32) -> Vec<f32> {
        let h = self.embed(token);
        let blocks: Vec<Vec<f32>> = Vec::new();
        (0..self.cfg.n_layers)
            .map(|layer| self.attn_inputs_selftest(layer, &h, &blocks))
            .collect()
    }

    fn attn_inputs_selftest(&mut self, layer: usize, h: &[f32], blocks: &[Vec<f32>]) -> f32 {
        let cfg = &self.cfg;
        let eps = cfg.rms_eps;
        let lw = &self.layers[layer];
        // The pre-split body, verbatim.
        let mut streams: Vec<Vec<f32>> = if lw.idx == 0 {
            vec![h.to_vec(); lw.queries]
        } else {
            block_attention(&lw.attn_res_query, lw.queries, blocks, h, eps)
        };
        let (mut q_in, mut k_in, mut v_in) = if lw.queries == 3 {
            (streams.remove(0), streams.remove(0), streams.remove(0))
        } else {
            let s = streams.remove(0);
            (s.clone(), s.clone(), s)
        };
        let (qn, kn, vn) = if lw.sliding {
            let qn = {
                let mut t = q_in.clone();
                rmsnorm(&mut t, &lw.input_norm, eps);
                t
            };
            let kn = {
                let mut t = k_in.clone();
                rmsnorm(&mut t, &lw.input_norm, eps);
                t
            };
            let vn = {
                let mut t = v_in.clone();
                rmsnorm(&mut t, &lw.input_norm, eps);
                t
            };
            (qn, kn, vn)
        } else {
            let mut a = q_in.clone();
            let mut b = k_in.clone();
            let mut c = v_in.clone();
            rmsnorm(&mut a, &lw.q_norm, eps);
            rmsnorm(&mut b, &lw.k_norm, eps);
            rmsnorm(&mut c, &lw.v_norm, eps);
            (a, b, c)
        };
        let _ = (&mut q_in, &mut k_in, &mut v_in);
        let now = self.attn_inputs(layer, 0, h, blocks, None);
        let mut worst = 0f32;
        for (a, b) in now.qn.iter().zip(&qn) {
            worst = worst.max((a - b).abs());
        }
        for (a, b) in now.kn.iter().zip(&kn) {
            worst = worst.max((a - b).abs());
        }
        for (a, b) in now.vn.iter().zip(&vn) {
            worst = worst.max((a - b).abs());
        }
        worst
    }

    fn attn_streams(
        &self,
        layer: usize,
        h: &[f32],
        blocks: &[Vec<f32>],
    ) -> (Vec<f32>, [Vec<f32>; 3]) {
        let cfg = &self.cfg;
        let eps = cfg.rms_eps;
        let lw = &self.layers[layer];
        let block_residual = h.to_vec();
        let t_block = std::time::Instant::now();
        let mut streams: Vec<Vec<f32>> = if lw.idx == 0 {
            vec![h.to_vec(); lw.queries]
        } else {
            block_attention(&lw.attn_res_query, lw.queries, blocks, h, eps)
        };
        let el = t_block.elapsed().as_secs_f64();
        let streams = if lw.queries == 3 {
            let c = streams.remove(0);
            let k = streams.remove(0);
            let v = streams.remove(0);
            [c, k, v]
        } else {
            let s = streams.remove(0);
            [s.clone(), s.clone(), s]
        };
        let _ = el;
        (block_residual, streams)
    }

    /// The input norms and the log-scale factor for one position, in `AttnInputs` form.
    fn attn_norms(
        &self,
        layer: usize,
        block_residual: Vec<f32>,
        streams: [Vec<f32>; 3],
        pos: usize,
    ) -> AttnInputs {
        let cfg = &self.cfg;
        let eps = cfg.rms_eps;
        let lw = &self.layers[layer];
        let [mut q_in, mut k_in, mut v_in] = streams;
        let (qn, kn, vn) = if lw.sliding {
            let normed = |x: &mut Vec<f32>| {
                rmsnorm(x, &lw.input_norm, eps);
            };
            normed(&mut q_in);
            normed(&mut k_in);
            normed(&mut v_in);
            (q_in, k_in, v_in)
        } else {
            rmsnorm(&mut q_in, &lw.q_norm, eps);
            rmsnorm(&mut k_in, &lw.k_norm, eps);
            rmsnorm(&mut v_in, &lw.v_norm, eps);
            (q_in, k_in, v_in)
        };
        let tau = if lw.sliding {
            1.0
        } else {
            let x = (pos as f32) / self.params.log_scale_floor.max(1) as f32;
            1.0 + self.params.log_scale_alpha * x.max(1.0).ln()
        };
        AttnInputs {
            block_residual,
            qn,
            kn,
            vn,
            tau,
            prenorm: false,
            streams_on_card: false,
        }
    }

    /// The six projections for one position, on the card when the weights are resident.
    ///
    /// This goes through the *batched* path even at `m = 1`: the chunked launcher uploads
    /// its three input vectors once, issues the six GEMVs back to back on one stream and
    /// synchronises once, where the per-projection path paid a round trip per projection.
    /// Six round trips per visit is 288 per token, and it was the difference between
    /// attention at 1.9 ms/visit and 0.9 ms/visit.
    fn project_position(&mut self, layer: usize, ins: &AttnInputs) -> [Vec<f32>; 6] {
        if self.gpu.is_none() {
            return self.project_host(layer, ins);
        }
        let mut out = self.project_chunk(layer, std::slice::from_ref(ins));
        out.remove(0)
    }

    /// The verified host projections, six matvecs across six threads.
    fn project_host(&self, layer: usize, ins: &AttnInputs) -> [Vec<f32>; 6] {
        let qn: &[f32] = &ins.qn;
        let kn: &[f32] = &ins.kn;
        let vn: &[f32] = &ins.vn;
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let lw = &self.layers[layer];
        let n_heads = lw.n_heads;
        let head_dim = lw.head_dim;
        let kv_dim = lw.kv_dim;
        std::thread::scope(|scope| {
            let hq = scope.spawn(|| matvec(&lw.w_q, qn, n_heads * head_dim, n_embd));
            let hk = scope.spawn(|| matvec(&lw.w_k, kn, kv_dim, n_embd));
            let hv = scope.spawn(|| matvec(&lw.w_v, vn, kv_dim, n_embd));
            let hg = scope.spawn(|| matvec(&lw.w_gate, qn, n_heads * head_dim, n_embd));
            let hr = scope.spawn(|| matvec(&lw.w_rel, qn, n_heads * lw.d_rel, n_embd));
            let hs = scope.spawn(|| matvec(&lw.w_sink, qn, n_heads, n_embd));
            (
                hq.join().expect("q projection"),
                hk.join().expect("k projection"),
                hv.join().expect("v projection"),
                hr.join().expect("rel projection"),
                hg.join().expect("gate projection"),
                hs.join().expect("sink projection"),
            )
        })
        .into()
    }

    /// Everything after the projections for one position: the per-head clip and convolution,
    /// the relative bias, attention, the output gate, `W_o`, the post convolution, the block
    /// boundary, and the normalised MoE input.
    #[allow(clippy::too_many_arguments)]
    fn attn_finish(
        &mut self,
        layer: usize,
        h: &[f32],
        ins: &AttnInputs,
        proj: [Vec<f32>; 6],
        blocks: &mut Vec<Vec<f32>>,
        visit: usize,
        // The message gates are applied by `moe_input` (and, for a chunk, in one batched
        // launch), so this half no longer needs them.
        _msg: Option<&[Vec<f32>]>,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let eps = cfg.rms_eps;
        let n_embd = cfg.n_embd;
        let lw = &self.layers[layer];
        let mask_window = self.mask_window();
        let cache = &mut self.caches[visit];
        let n_heads = lw.n_heads;
        let head_dim = lw.head_dim;
        let kv_dim = lw.kv_dim;
        let group = n_heads / lw.kv_heads;
        let tau = ins.tau;
        let kn: &[f32] = &ins.kn;
        let vn: &[f32] = &ins.vn;
        let [mut q, mut k, mut v, mut rel, mut gate, sink] = proj;

        let gpu_ptrs = self.gpu.as_ref().map(|g| g.layers[layer].refs());
        for hh in 0..n_heads {
            scaled_l2_clip(
                &mut q[hh * head_dim..(hh + 1) * head_dim],
                &lw.q_clip[hh * head_dim..(hh + 1) * head_dim],
                lw.qk_clip,
            );
        }
        if tau != 1.0 {
            for value in q.iter_mut() {
                *value *= tau;
            }
        }

        match (&lw.conv_k_proj, &lw.conv_v_proj) {
            (Some(pk), Some(pv)) => {
                let dyn_k = matvec(pk, kn, lw.kv_heads * 4, n_embd);
                let dyn_v = matvec(pv, vn, lw.kv_heads * 4, n_embd);
                short_conv1d_4tap_dynamic(
                    &mut k,
                    &lw.conv_k,
                    &dyn_k,
                    &mut cache.k_conv,
                    kv_dim,
                    head_dim,
                );
                short_conv1d_4tap_dynamic(
                    &mut v,
                    &lw.conv_v,
                    &dyn_v,
                    &mut cache.v_conv,
                    kv_dim,
                    head_dim,
                );
            }
            _ => {
                short_conv1d_4tap(&mut k, &lw.conv_k, &mut cache.k_conv, kv_dim);
                short_conv1d_4tap(&mut v, &lw.conv_v, &mut cache.v_conv, kv_dim);
            }
        }
        for hh in 0..lw.kv_heads {
            l2_clip(&mut k[hh * head_dim..(hh + 1) * head_dim], lw.qk_clip);
            unweighted_rmsnorm(&mut v[hh * head_dim..(hh + 1) * head_dim], eps);
        }

        for g in gate.iter_mut() {
            *g = sigmoid(*g);
        }
        for hh in 0..n_heads {
            scaled_l2_clip(
                &mut rel[hh * lw.d_rel..(hh + 1) * lw.d_rel],
                &lw.rel_scale[hh * lw.d_rel..(hh + 1) * lw.d_rel],
                lw.rel_clip,
            );
        }
        if tau != 1.0 {
            for v in rel.iter_mut() {
                *v *= tau;
            }
        }

        let kv_pos = cache.kv.count;
        cache.kv.push(&k, &v);
        if let Some(path) = std::env::var_os("SCORIA_HOST_RING_DUMP") {
            let n = cache.kv.count * lw.kv_dim;
            let mut bytes = Vec::new();
            for x in cache.kv.k.iter().take(n).chain(cache.kv.v.iter().take(n)) {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(
                format!("{}.{}.{}", path.to_string_lossy(), layer, visit),
                bytes,
            )
            .ok();
        }

        // The visible set is the intersection of "still retained" (the ring's window) and
        // "inside the attention window". Trimming here instead of masking inside
        // `decode_head` keeps the two identical: the ring can only ever drop positions the
        // mask would have hidden anyway.
        let window = if lw.sliding {
            Some(mask_window.unwrap_or(lw.rel_extent))
        } else {
            None
        };
        let first_visible = match window {
            Some(w) => cache.kv.first().max((kv_pos + 1).saturating_sub(w)),
            None => cache.kv.first(),
        };
        let visible = kv_pos + 1 - first_visible;
        assert_eq!(visible, cache.kv.count - first_visible);

        let pos_k: Vec<usize> = (first_visible..=kv_pos).collect();
        let t_bias = std::time::Instant::now();
        let mut bias = vec![0f32; n_heads * visible];
        // Only when the window is the model's own: a `configure_kv` override changes what the
        // host considers visible, and the device kernel derives it independently.
        let device_bias = if self.kv_window_override.is_none() {
            let window = if lw.sliding { lw.rel_extent } else { 0 };
            self.gpu.as_mut().and_then(|g| {
                g.rel_bias_device(
                    layer,
                    &rel,
                    n_heads,
                    lw.d_rel,
                    lw.rel_extent,
                    kv_pos,
                    window,
                )
            })
        } else {
            None
        };
        match device_bias {
            Some(b) => bias = b,
            None => relative_bias(
                &rel,
                n_heads,
                lw.d_rel,
                &lw.rel_proj,
                lw.rel_extent,
                kv_pos,
                &pos_k,
                &mut bias,
            ),
        }
        self.profile.rel_bias += t_bias.elapsed().as_secs_f64();

        // Read each head straight out of the interleaved cache. The per-head copy this
        // replaces was 25 M floats per full-history visit at 4096 positions, i.e. the copy
        // loop rather than the dots dominated attention at long context.
        let slots: Vec<usize> = (first_visible..=kv_pos).map(|t| cache.kv.slot(t)).collect();
        let t_heads = std::time::Instant::now();
        let mut attn = vec![0f32; n_heads * head_dim];
        for hh in 0..n_heads {
            let kvh = hh / group;
            let out = decode_head_in_cache(
                &q[hh * head_dim..(hh + 1) * head_dim],
                &cache.kv.k,
                &cache.kv.v,
                &slots,
                lw.kv_heads,
                kvh,
                &bias[hh * visible..(hh + 1) * visible],
                sink[hh],
            );
            attn[hh * head_dim..(hh + 1) * head_dim].copy_from_slice(&out);
        }
        self.profile.attn_heads += t_heads.elapsed().as_secs_f64();

        // Diagnostics: head 0's attention distribution including the sink.
        let t_trace = std::time::Instant::now();
        {
            let mut logits = Vec::with_capacity(visible + 1);
            let scale = (head_dim as f32).sqrt().recip();
            // Head 0 only: `bias` is `heads * visible` long, so the row must be bounded
            // explicitly or the diagnostic walks into the next head's row.
            for (i, bias_t) in bias.iter().enumerate().take(visible) {
                let t = first_visible + i;
                let slot = cache.kv.slot(t);
                let base = slot * lw.kv_dim;
                let dot: f32 = (0..head_dim).map(|d| q[d] * cache.kv.k[base + d]).sum();
                logits.push(dot * scale + bias_t);
            }
            let mut with_sink = logits.clone();
            with_sink.push(sink[0]);
            let max = with_sink.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = with_sink.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|v| v / sum).collect();
            let (peak_idx, peak) = probs[..visible].iter().enumerate().fold(
                (0usize, f32::NEG_INFINITY),
                |(bi, bv), (i, v)| {
                    if *v > bv { (i, *v) } else { (bi, bv) }
                },
            );
            let entropy: f32 = probs
                .iter()
                .filter(|p| **p > 0.0)
                .map(|p| -p * p.ln())
                .sum();
            self.traces.push(VisitTrace {
                layer,
                peak,
                peak_distance: (visible - 1) - peak_idx,
                sink: probs[visible],
                entropy,
            });
        }
        self.profile.traces += t_trace.elapsed().as_secs_f64();

        let gated: Vec<f32> = attn.iter().zip(&gate).map(|(a, g)| a * g).collect();

        let mut out = match gpu_ptrs {
            Some(ptrs) => {
                let t = std::time::Instant::now();
                let g = self.gpu.as_mut().expect("gpu active");
                let out = g.run_proj(ptrs.o, &gated, n_embd);
                self.profile.gpu_proj += t.elapsed().as_secs_f64();
                out
            }
            None => matvec(&lw.w_o, &gated, n_embd, n_heads * head_dim),
        };
        short_conv1d_4tap(&mut out, &lw.post_conv, &mut cache.post_conv, n_embd);
        let block_residual = ins.block_residual.clone();
        self.attn_tail(layer, h, block_residual, out, blocks)
    }

    /// The shared tail of an attention half: the block boundary, the residual add and the
    /// `ffn_res_query`. The ffn message gate and the MoE input norm are `moe_input`'s job.
    fn attn_tail(
        &mut self,
        layer: usize,
        h: &[f32],
        block_residual: Vec<f32>,
        out: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
    ) -> (Vec<f32>, Vec<f32>) {
        let eps = self.cfg.rms_eps;
        let lw = &self.layers[layer];
        let residual = if lw.boundary {
            blocks.push(block_residual);
            out
        } else {
            h.iter().zip(&out).map(|(a, b)| a + b).collect()
        };
        let t_tail = std::time::Instant::now();
        let ffn_in = block_attention(&lw.ffn_res_query, 1, blocks, &residual, eps).remove(0);
        self.profile.attn_in += t_tail.elapsed().as_secs_f64();
        (residual, ffn_in)
    }

    /// The tail of a visit's attention half: the ffn message gate on loop passes, then the
    /// MoE input norm. Split out of `attn_finish` so a chunk can gate every position with one
    /// launch instead of one per position.
    fn moe_input(&mut self, layer: usize, ffn_in: Vec<f32>, msg: Option<&[Vec<f32>]>) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let mut x = ffn_in;
        if let Some(msg) = msg {
            let device = self.gpu.as_ref().is_some_and(|g| g.gates_resident(layer));
            if device {
                let applied = self
                    .gpu
                    .as_mut()
                    .and_then(|g| g.apply_gates(layer, &[3], &[(&x, &msg[3])], n_embd, eps));
                if let Some(mut outs) = applied {
                    self.profile.gate_calls_dev += 1;
                    x = outs.remove(0);
                }
            } else if let Some(gates) = self.layers[layer].gates.as_ref() {
                self.profile.gate_calls_host += 1;
                x = gates[3].apply(&x, &msg[3], n_embd, eps);
            }
        }
        rmsnorm(&mut x, &self.layers[layer].ffn_norm, eps);
        x
    }

    /// The six projections for a whole chunk, split back into one set per position.
    fn project_chunk(&mut self, layer: usize, ins: &[AttnInputs]) -> Vec<[Vec<f32>; 6]> {
        let m = ins.len();
        let lw = &self.layers[layer];
        let (n_heads, head_dim, kv_dim, d_rel) = (lw.n_heads, lw.head_dim, lw.kv_dim, lw.d_rel);
        let bufs = self.gpu.as_ref().map(|g| g.layers[layer].refs());
        let Some(bufs) = bufs else {
            return ins.iter().map(|i| self.project_host(layer, i)).collect();
        };

        let mut qn = Vec::with_capacity(m * self.cfg.n_embd);
        let mut kn = Vec::new();
        let mut vn = Vec::new();
        for i in ins {
            qn.extend_from_slice(&i.qn);
            kn.extend_from_slice(&i.kn);
            vn.extend_from_slice(&i.vn);
        }
        let t = std::time::Instant::now();
        let flat = self
            .gpu
            .as_mut()
            .expect("gpu")
            .run_projections_chunk(bufs, &qn, &kn, &vn, m, n_heads, head_dim, kv_dim, d_rel);
        self.profile.gpu_proj += t.elapsed().as_secs_f64();

        let dims = [
            n_heads * head_dim,
            kv_dim,
            kv_dim,
            n_heads * d_rel,
            n_heads * head_dim,
            n_heads,
        ];
        (0..m)
            .map(|p| {
                let mut per: [Vec<f32>; 6] = Default::default();
                for j in 0..6 {
                    let d = dims[j];
                    per[j] = flat[j][p * d..(p + 1) * d].to_vec();
                }
                per
            })
            .collect()
    }

    /// Compare the batched projection launch against the verified per-position path. Used by
    /// `--proj-selftest`: the batched path produced wrong logits once, and this is the
    /// smallest possible reproduction of that failure.
    pub fn projection_selftest(&mut self, m: usize) -> Vec<(usize, [f32; 6])> {
        let mut worst = Vec::new();
        let n_embd = self.cfg.n_embd;
        for layer in [0usize, 5, 12, 23] {
            let ins: Vec<AttnInputs> = (0..m)
                .map(|p| {
                    let mk = |salt: usize| -> Vec<f32> {
                        (0..n_embd)
                            .map(|i| (((i + salt) * 37 % 211) as f32 - 105.0) * 1e-3)
                            .collect()
                    };
                    AttnInputs {
                        block_residual: vec![0.0; n_embd],
                        qn: mk(p),
                        kn: mk(p + 1),
                        vn: mk(p + 2),
                        tau: 1.0,
                        prenorm: false,
                        streams_on_card: false,
                    }
                })
                .collect();
            let batched = self.project_chunk(layer, &ins);
            let mut layer_worst = [0f32; 6];
            for (p, i) in ins.iter().enumerate() {
                let single = self.project_position(layer, i);
                for j in 0..6 {
                    for (a, b) in batched[p][j].iter().zip(&single[j]) {
                        layer_worst[j] = layer_worst[j].max((a - b).abs());
                    }
                }
            }
            worst.push((layer, layer_worst));
        }
        worst
    }

    /// One position through a visit: inputs, projections, then the rest.
    fn attention_half(
        &mut self,
        layer: usize,
        h: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<&[Vec<f32>]>,
        visit: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let t_in = std::time::Instant::now();
        let ins = self.attn_inputs(layer, visit, h, blocks, msg);
        self.profile.attn_in += t_in.elapsed().as_secs_f64();
        let n_embd = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let pos = self.pos;
        let t_dev = std::time::Instant::now();
        let dev_out = if self.kv_window_override.is_none() {
            self.attn_half_device(layer, visit, &ins, pos, n_embd, eps, msg)
        } else {
            None
        };
        if dev_out.is_some() {
            self.profile.gpu_proj += t_dev.elapsed().as_secs_f64();
        }
        if self.kv_window_override.is_none()
            && let Some(out) = dev_out
        {
            let t = std::time::Instant::now();
            let block_residual = h.to_vec();
            let tail = self.attn_tail(layer, h, block_residual, out, blocks);
            self.profile.gpu_proj += t.elapsed().as_secs_f64();
            return tail;
        }
        let proj = self.project_position(layer, &ins);
        self.attn_finish(layer, h, &ins, proj, blocks, visit, msg)
    }

    /// The FFN half of a visit: `post_mlp_conv` and the residual add.
    fn ffn_half(
        &mut self,
        layer: usize,
        residual: &[f32],
        moe_out: &[f32],
        visit: usize,
    ) -> Vec<f32> {
        let n_embd = self.cfg.n_embd;
        let mut y = moe_out.to_vec();
        {
            let lw = &self.layers[layer];
            let cache = &mut self.caches[visit];
            short_conv1d_4tap(&mut y, &lw.ffn_post_conv, &mut cache.ffn_conv, n_embd);
        }
        residual.iter().zip(&y).map(|(a, b)| a + b).collect()
    }

    /// One position through a visit: the two halves with the MoE between them.
    fn layer_forward(
        &mut self,
        layer: usize,
        h: &[f32],
        msg: Option<&[Vec<f32>]>,
        visit: usize,
    ) -> Vec<f32> {
        let t_visit = std::time::Instant::now();
        self.profile.visits += 1;
        let n_embd = self.cfg.n_embd;
        let mut blocks = std::mem::take(&mut self.block_states);
        let (residual, ffn_in) = self.attention_half(layer, h, &mut blocks, msg, visit);
        self.block_states = blocks;
        let t_moe = std::time::Instant::now();
        let dl_before = self.gpu.as_ref().map(|g| g.prof_dl).unwrap_or(0.0);
        // One round trip for the ffn gate, the MoE input norm and the experts when they are
        // all resident; the host gate + norm stay as the fallback.
        let fused = {
            let eps = self.cfg.rms_eps;
            let msg3 = msg.map(|m| m[3].as_slice());
            self.gpu
                .as_mut()
                .and_then(|g| g.moe_tail_device(layer, &ffn_in, msg3, n_embd, eps))
        };
        let moe_out = match fused {
            Some(o) => o,
            None => {
                let moe_in = self.moe_input(layer, ffn_in, msg);
                Self::moe_forward_parts(
                    &mut self.gpu,
                    &self.moes[layer],
                    &self.file,
                    layer,
                    n_embd,
                    &moe_in,
                    &mut self.profile,
                )
            }
        };
        if let Some(g) = self.gpu.as_mut() {
            self.profile.attn_heads += g.prof_dl - dl_before;
        }
        let moe_time = t_moe.elapsed().as_secs_f64();
        self.profile.moe += moe_time;
        let out = self.ffn_half(layer, &residual, &moe_out, visit);
        self.profile.attention += t_visit.elapsed().as_secs_f64() - moe_time;
        out
    }

    /// The MoE half of a visit: expert GEMVs on the card when the layer's experts are
    /// resident and NVFP4, otherwise the verified host loop. The routing, the SwiGLU and
    /// the weighted accumulation are identical in both, so the host path stays the oracle.
    #[allow(clippy::too_many_arguments)]
    fn moe_forward_parts(
        gpu: &mut Option<Gpu>,
        moe: &Moe,
        file: &GgufFile,
        layer: usize,
        n_embd: usize,
        x: &[f32],
        profile: &mut Profile,
    ) -> Vec<f32> {
        // One fused device path when this layer's experts are resident in the encoding the
        // indirect kernels decode: route, bucket, gate_up+SwiGLU, down and reduce are four
        // launches and one sync instead of eighteen launches plus host routing and SwiGLU.
        if let Some(g) = gpu.as_mut() {
            let t = std::time::Instant::now();
            if let Some(outs) = g.run_moe_indirect(layer, x, 1, n_embd) {
                profile.gpu_experts += t.elapsed().as_secs_f64();
                return outs;
            }
        }
        let route = moe.route_pure(x);
        // Copy out what the launches need, then release the borrow so `run_batch` can take
        // `&mut gpu`.
        let resident = gpu
            .as_ref()
            .and_then(|g| g.experts.get(layer))
            .and_then(|e| e.as_ref());
        let gu_p = resident.and_then(|e| e.gate_up.as_ref()).map(snapshot);
        let dn_p = resident.and_then(|e| e.down.as_ref()).map(snapshot);
        let (gate_cap, up_cap) = moe.caps();
        let ff = moe.ff();

        // Down resident, gate/up not: run the gate/up half on the host and the down half on
        // the card. Before per-tensor residency these layers ran entirely on the host.
        if let (None, Some(dn)) = (&gu_p, &dn_p) {
            let dn = dn.clone();
            let t = std::time::Instant::now();
            // The host gate/up half is two thirds of the work for these layers, so it is
            // threaded across the routed experts exactly like `forward_route`; running it
            // serially made the per-tensor path *slower* than the all-host one.
            let tensor = moe.gate_up_tensor();
            let acts: Vec<Vec<f32>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(route.indices.len());
                for &e in &route.indices {
                    handles.push(scope.spawn(move || {
                        let mut gu = vec![0f32; tensor.out_dim];
                        let mut row = Vec::new();
                        let (mut gate, mut up, mut act) =
                            (vec![0f32; ff], vec![0f32; ff], vec![0f32; ff]);
                        tensor.row_matvec(file, e, x, &mut gu, &mut row);
                        gate.copy_from_slice(&gu[..ff]);
                        up.copy_from_slice(&gu[ff..]);
                        swiglu_softcapped_public(&gate, &up, gate_cap, up_cap, &mut act);
                        act
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("gate/up worker panicked"))
                    .collect()
            });
            let weights: Vec<*mut c_void> = route
                .indices
                .iter()
                .map(|&e| unsafe { (dn.ptr as *mut u8).add(e * dn.slab) as *mut c_void })
                .collect();
            let inputs: Vec<&[f32]> = acts.iter().map(|a| a.as_slice()).collect();
            let downs = gpu
                .as_mut()
                .expect("gpu active")
                .run_batch(dn.handle, &weights, &inputs, n_embd);
            let mut acc = vec![0f32; n_embd];
            for (slot, &e) in route.indices.iter().enumerate() {
                let scale = dn.outer[e];
                let w = route.weights[slot];
                for (a, m) in acc
                    .iter_mut()
                    .zip(&downs[slot * n_embd..(slot + 1) * n_embd])
                {
                    *a += w * m * scale;
                }
            }
            profile.gpu_experts += t.elapsed().as_secs_f64();
            return acc;
        }

        if gu_p.is_none() || dn_p.is_none() {
            return moe.forward_route(file, x, &route);
        }
        let (gu, dn) = (gu_p.unwrap(), dn_p.unwrap());

        let t_batch = std::time::Instant::now();
        let weights: Vec<*mut c_void> = route
            .indices
            .iter()
            .map(|&e| unsafe { (gu.ptr as *mut u8).add(e * gu.slab) as *mut c_void })
            .collect();
        let inputs: Vec<&[f32]> = (0..route.indices.len()).map(|_| x).collect();
        let gate_up = gpu
            .as_mut()
            .expect("gpu active")
            .run_batch(gu.handle, &weights, &inputs, gu.rows);

        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(route.indices.len());
        let (mut g, mut u, mut act) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; ff]);
        for (slot, &expert) in route.indices.iter().enumerate() {
            let scale = gu.outer[expert];
            let row = &gate_up[slot * gu.rows..(slot + 1) * gu.rows];
            for (dst, src) in g.iter_mut().zip(&row[..ff]) {
                *dst = src * scale;
            }
            for (dst, src) in u.iter_mut().zip(&row[ff..]) {
                *dst = src * scale;
            }
            swiglu_softcapped_public(&g, &u, gate_cap, up_cap, &mut act);
            acts.push(act.clone());
        }

        let weights: Vec<*mut c_void> = route
            .indices
            .iter()
            .map(|&e| unsafe { (dn.ptr as *mut u8).add(e * dn.slab) as *mut c_void })
            .collect();
        let inputs: Vec<&[f32]> = acts.iter().map(|a| a.as_slice()).collect();
        let downs = gpu
            .as_mut()
            .expect("gpu active")
            .run_batch(dn.handle, &weights, &inputs, n_embd);
        profile.gpu_experts += t_batch.elapsed().as_secs_f64();

        let mut acc = vec![0f32; n_embd];
        for (slot, &expert) in route.indices.iter().enumerate() {
            let scale = dn.outer[expert];
            let w = route.weights[slot];
            let row = &downs[slot * n_embd..(slot + 1) * n_embd];
            for (a, m) in acc.iter_mut().zip(row) {
                *a += w * m * scale;
            }
        }
        acc
    }

    /// Prefill a token sequence in chunks of `chunk` positions, returning the logits of the
    /// last position.
    ///
    /// The 48 visits, the block snapshots and the message context are all per position, so
    /// a chunk is carried as one vector per position throughout; only the expert GEMVs and
    /// (on the card) the projections are shared, which is where the amortisation lives.
    pub fn prefill(&mut self, tokens: &[u32], chunk: usize) -> Vec<Vec<f32>> {
        let chunk = chunk.clamp(1, CHUNK_MAX);
        let mut logits = Vec::with_capacity(tokens.len());
        let mut at = 0;
        while at < tokens.len() {
            let end = (at + chunk).min(tokens.len());
            logits.extend(self.forward_chunk(&tokens[at..end]));
            at = end;
        }
        logits
    }

    /// One chunk of positions through the whole stack, returning the logits of every
    /// position in it (the head is cheap next to a visit, and per-position logits are what
    /// perplexity needs).
    fn forward_chunk(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let n = tokens.len();
        let base_pos = self.pos;
        let eps = self.cfg.rms_eps;
        let mut h: Vec<Vec<f32>> = tokens.iter().map(|&t| self.embed(t)).collect();
        let mut blocks: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n];

        let looped = matches!(
            (self.cfg.loop_count, self.cfg.loop_start, self.cfg.loop_end),
            (Some(p), Some(s), Some(e)) if p > 1 && e > s
        );
        let (passes, start, end) = if looped {
            (
                self.cfg.loop_count.unwrap(),
                self.cfg.loop_start.unwrap(),
                self.cfg.loop_end.unwrap(),
            )
        } else {
            (1, 0, self.cfg.n_layers)
        };
        let visit_of = |layer: usize, pass: usize| -> usize {
            if layer < start {
                layer
            } else if layer < end {
                start + pass * (end - start) + (layer - start)
            } else {
                start + passes * (end - start) + (layer - end)
            }
        };

        for layer in 0..start {
            self.chunk_visit(
                layer,
                &mut h,
                &mut blocks,
                None,
                visit_of(layer, 0),
                base_pos,
            );
        }
        let pre_h = h.clone();
        let pre_blocks = blocks.clone();
        let num_pre = blocks.first().map(|b| b.len()).unwrap_or(0);

        // Pass 0 is a plain run over the looped block, with no messages.
        for layer in start..end {
            self.chunk_visit(
                layer,
                &mut h,
                &mut blocks,
                None,
                visit_of(layer, 0),
                base_pos,
            );
        }

        for pass in 1..passes {
            let prev_h = h.clone();
            let prev_blocks: Vec<Vec<Vec<f32>>> = blocks
                .iter()
                .map(|b| b.iter().skip((num_pre + 1).min(b.len())).cloned().collect())
                .collect();
            h = pre_h.clone();
            blocks = pre_blocks.clone();
            for layer in start..end {
                self.chunk_visit(
                    layer,
                    &mut h,
                    &mut blocks,
                    Some((&prev_blocks, &prev_h)),
                    visit_of(layer, pass),
                    base_pos,
                );
            }
        }

        for layer in end..self.cfg.n_layers {
            self.chunk_visit(
                layer,
                &mut h,
                &mut blocks,
                None,
                visit_of(layer, 0),
                base_pos,
            );
        }
        self.pos = base_pos + n;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if self.logits_last_only && i + 1 != n {
                out.push(Vec::new());
                continue;
            }
            let final_hidden =
                block_attention(&self.head.query, 1, &blocks[i], &h[i], eps).remove(0);
            let mut normed = final_hidden;
            rmsnorm(&mut normed, &self.head.norm, self.head.eps);
            out.push(self.logits_of(&normed));
        }
        out
    }

    /// One visit over a chunk: attention half per position, one batched MoE, FFN half per
    /// position.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn chunk_visit(
        &mut self,
        layer: usize,
        h: &mut [Vec<f32>],
        blocks: &mut [Vec<Vec<f32>>],
        prev: Option<(&Vec<Vec<Vec<f32>>>, &Vec<Vec<f32>>)>,
        visit: usize,
        base_pos: usize,
    ) {
        let n = h.len();
        let t_visit = std::time::Instant::now();
        self.profile.visits += n;
        let mut residuals: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut moe_ins: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut msgs: Vec<Option<Vec<Vec<f32>>>> = Vec::with_capacity(n);
        let mut ins_all: Vec<AttnInputs> = Vec::with_capacity(n);
        // Phase 1: the block queries for every position.
        let mut streams_all: Vec<(Vec<f32>, [Vec<f32>; 3])> = Vec::with_capacity(n);
        for i in 0..n {
            // The log-scale uses the token's absolute position.
            self.pos = base_pos + i + 1;
            let msg = prev.map(|(pb, ph)| self.messages(layer, &pb[i], &ph[i], i));
            streams_all.push(self.attn_streams(layer, &h[i], &blocks[i]));
            msgs.push(msg);
        }
        // Phase 2: every position's q/k/v message gate, one launch per gate for the whole
        // chunk instead of one per position. At chunk 32 this is the difference between 96
        // gate round trips per visit and 3.
        let n_embd = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        if msgs.first().is_some_and(|m| m.is_some())
            && self.gpu.as_ref().is_some_and(|g| g.gates_resident(layer))
        {
            for slot in 0..3 {
                let outs = {
                    let pairs: Vec<(&[f32], &[f32])> = (0..n)
                        .map(|i| {
                            (
                                streams_all[i].1[slot].as_slice(),
                                msgs[i].as_ref().expect("gate needs a message")[slot].as_slice(),
                            )
                        })
                        .collect();
                    self.gpu
                        .as_mut()
                        .and_then(|g| g.apply_gate_m(layer, slot, &pairs, n_embd, eps))
                };
                if let Some(outs) = outs {
                    self.profile.gate_calls_dev += n;
                    for (i, out) in outs.into_iter().enumerate() {
                        streams_all[i].1[slot] = out;
                    }
                }
            }
        } else if msgs.first().is_some_and(|m| m.is_some())
            && let Some(gates) = self.layers[layer].gates.as_ref()
        {
            for i in 0..n {
                let msg = msgs[i].as_ref().expect("gate needs a message");
                for slot in 0..3 {
                    streams_all[i].1[slot] =
                        gates[slot].apply(&streams_all[i].1[slot], &msg[slot], n_embd, eps);
                }
                self.profile.gate_calls_host += 3;
            }
        }
        // Phase 3: the input norms and the log-scale factor.
        for (i, (br, st)) in streams_all.into_iter().enumerate() {
            ins_all.push(self.attn_norms(layer, br, st, base_pos + i + 1));
        }
        let mut ffn_ins: Vec<Vec<f32>> = Vec::with_capacity(n);
        // The chunk's attention half on the card when this visit can run there: one launch per
        // stage for all `n` positions instead of the host half per position.
        let device_ok = self.kv_window_override.is_none()
            && self
                .gpu
                .as_ref()
                .is_some_and(|g| (0..n).all(|i| g.device_attn_ready(layer, visit, base_pos + i)));
        let chunk_outs = if device_ok {
            self.gpu
                .as_mut()
                .and_then(|g| g.attn_chunk_device(layer, visit, &ins_all, base_pos, n_embd, eps))
        } else {
            None
        };
        if std::env::var_os("SCORIA_TRACE_CHUNK").is_some() {
            let ready0 = self
                .gpu
                .as_ref()
                .is_some_and(|g| g.device_attn_ready(layer, visit, base_pos));
            if std::env::var_os("SCORIA_TRACE_CHUNK").is_some()
                && let Some(g) = self.gpu.as_ref()
            {
                eprintln!(
                    "[dbg] tables {} visits {} t0 {} v0 {}",
                    g.dev_attn.len(),
                    g.dev_visits[0].len(),
                    g.dev_attn.get(layer).is_some_and(|t| t.is_some()),
                    g.dev_visits[0].get(visit).is_some_and(|v| v.is_some())
                );
            }
            eprintln!(
                "  attn chunk layer {layer} visit {visit}: device_ok={device_ok} out={} ready0={ready0} win={} n={n}",
                chunk_outs.is_some(),
                self.kv_window_override.is_none(),
            );
        }
        if let Some(outs) = chunk_outs {
            for i in 0..n {
                let mut blk = std::mem::take(&mut blocks[i]);
                let block_residual = ins_all[i].block_residual.clone();
                let out = outs[i * n_embd..(i + 1) * n_embd].to_vec();
                let (residual, ffn_in) =
                    self.attn_tail(layer, &h[i], block_residual, out, &mut blk);
                blocks[i] = blk;
                residuals.push(residual);
                ffn_ins.push(ffn_in);
            }
        } else {
            // A host half advances only the host caches, so the device rings no longer
            // describe the sequence: drop them and let later visits use the host path.
            if let Some(g) = self.gpu.as_mut() {
                g.dev_visits[0].clear();
                g.dev_visits[1].clear();
            }
            let mut proj_all = self.project_chunk(layer, &ins_all);
            for i in 0..n {
                let mut blk = std::mem::take(&mut blocks[i]);
                let proj = std::mem::take(&mut proj_all[i]);
                let (residual, ffn_in) = self.attn_finish(
                    layer,
                    &h[i],
                    &ins_all[i],
                    proj,
                    &mut blk,
                    visit,
                    msgs[i].as_deref(),
                );
                blocks[i] = blk;
                residuals.push(residual);
                ffn_ins.push(ffn_in);
            }
        }
        // The ffn message gate for every position in one launch, then the MoE input norm.
        if msgs.first().is_some_and(|m| m.is_some())
            && self.gpu.as_ref().is_some_and(|g| g.gates_resident(layer))
        {
            let outs = {
                let pairs: Vec<(&[f32], &[f32])> = (0..n)
                    .map(|i| {
                        (
                            ffn_ins[i].as_slice(),
                            msgs[i].as_ref().expect("gate needs a message")[3].as_slice(),
                        )
                    })
                    .collect();
                self.gpu
                    .as_mut()
                    .and_then(|g| g.apply_gate_m(layer, 3, &pairs, n_embd, eps))
            };
            if let Some(outs) = outs {
                self.profile.gate_calls_dev += n;
                for (i, out) in outs.into_iter().enumerate() {
                    ffn_ins[i] = out;
                }
            }
        }
        for ffn_in in ffn_ins {
            moe_ins.push(self.moe_input(layer, ffn_in, None));
        }

        let n_embd = self.cfg.n_embd;
        let t_moe = std::time::Instant::now();
        // The epilogue path writes the next visit's `h` itself, replacing both the MoE and
        // `ffn_half`; it is only taken for codecs with an indirect expert GEMV.
        let fused = {
            let (post_w, post_cache, ff, ready) = match self.gpu.as_ref() {
                Some(g) => {
                    let ready = g.moe_generic_ready(layer);
                    let t = g.dev_attn.get(layer).and_then(|t| t.as_ref());
                    let dv = g.dev_visits[0].get(visit).and_then(|v| v.as_ref());
                    let ff = g
                        .experts
                        .get(layer)
                        .and_then(|e| e.as_ref())
                        .and_then(|e| e.gate_up.as_ref())
                        .map(|t| t.rows / 2)
                        .unwrap_or(0);
                    match (t, dv) {
                        (Some(t), Some(dv)) => {
                            (t.ffn_post_conv.as_ptr(), dv.ffn_conv.as_ptr(), ff, ready)
                        }
                        _ => (std::ptr::null_mut(), std::ptr::null_mut(), ff, false),
                    }
                }
                None => (std::ptr::null_mut(), std::ptr::null_mut(), 0, false),
            };
            if ready && ff > 0 {
                self.gpu.as_mut().and_then(|g| {
                    g.moe_generic_chunk_m(
                        layer, &moe_ins, &residuals, post_w, post_cache, n_embd, ff,
                    )
                })
            } else {
                None
            }
        };
        let fused_path = fused.is_some();
        if let Some(flat_h) = fused {
            for i in 0..n {
                h[i].copy_from_slice(&flat_h[i * n_embd..(i + 1) * n_embd]);
            }
        } else {
            let moe_outs = Self::moe_chunk_parts(
                &mut self.gpu,
                &mut self.moes[layer],
                &self.file,
                layer,
                n_embd,
                &moe_ins,
                &mut self.profile,
            );
            for i in 0..n {
                h[i] = self.ffn_half(layer, &residuals[i], &moe_outs[i], visit);
            }
        }
        self.profile.moe += t_moe.elapsed().as_secs_f64();
        let _ = fused_path;
        self.profile.attention += t_visit.elapsed().as_secs_f64() - t_moe.elapsed().as_secs_f64();
    }

    /// A chunk of positions through the MoE of one layer.
    ///
    /// Positions that routed to the same expert are gathered, so either path pays the
    /// expert's dequantisation/weight read once per expert instead of once per position.
    #[allow(clippy::too_many_arguments)]
    fn moe_chunk_parts(
        gpu: &mut Option<Gpu>,
        moe: &mut Moe,
        file: &GgufFile,
        layer: usize,
        n_embd: usize,
        xs: &[Vec<f32>],
        profile: &mut Profile,
    ) -> Vec<Vec<f32>> {
        let mut outs = vec![vec![0f32; n_embd]; xs.len()];
        let trace = std::env::var_os("SCORIA_TRACE_CHUNK").is_some();
        let t_entry = std::time::Instant::now();

        // The device MoE is one code path for decode (m = 1) and prefill (m = chunk), so a
        // chunk reads each selected expert's weights once per tile instead of either
        // dispatching ~100 tiny launches or reading all 128 experts off the host.
        if let Some(g) = gpu.as_mut() {
            let mut flat = Vec::with_capacity(xs.len() * n_embd);
            for x in xs {
                flat.extend_from_slice(x);
            }
            if let Some(flat_out) = g.run_moe_indirect(layer, &flat, xs.len(), n_embd) {
                for (dst, src) in outs.iter_mut().zip(flat_out.chunks(n_embd)) {
                    dst.copy_from_slice(src);
                }
                return outs;
            }
        }
        // Gathering only pays when positions *share* experts: with 128 experts and 8 routed
        // per position, a chunk of C positions makes `C * 8` draws whose distinct count is
        // 128 * (1 - (1 - 8/128)^C). Measured: at C=1 the per-position path is faster
        // (1.63 vs 1.86 s/token), at C=8 the gathered path is much faster (0.70 vs 1.47).
        // So: one position is decode, anything larger gathers.
        if xs.len() == 1 {
            for (i, x) in xs.iter().enumerate() {
                outs[i] = Self::moe_forward_parts(gpu, moe, file, layer, n_embd, x, profile);
            }
            if trace {
                eprintln!(
                    "  chunk n=1 layer {layer}: {:.4}s (per-position)",
                    t_entry.elapsed().as_secs_f64()
                );
            }
            return outs;
        }
        let gpu_ready = gpu
            .as_ref()
            .and_then(|g| g.experts.get(layer))
            .and_then(|e| e.as_ref())
            .map(|e| e.complete())
            .unwrap_or(false);
        if !gpu_ready {
            if std::env::var_os("SCORIA_TRACE_CHUNK").is_some() {
                eprintln!(
                    "  chunk moe layer {layer}: HOST (resident={})",
                    gpu.as_ref().map(|g| g.experts.len()).unwrap_or(0)
                );
            }
            moe.forward_chunk(file, xs, &mut outs);
            if trace {
                eprintln!(
                    "  chunk n={} layer {layer}: {:.4}s HOST",
                    xs.len(),
                    t_entry.elapsed().as_secs_f64()
                );
            }
            return outs;
        }

        let t_batch = std::time::Instant::now();
        let (gate_cap, up_cap) = moe.caps();
        let ff = moe.ff();
        let e = gpu.as_ref().unwrap().experts[layer].as_ref().unwrap();
        let (gu_snap, dn_snap) = (
            snapshot(e.gate_up.as_ref().unwrap()),
            snapshot(e.down.as_ref().unwrap()),
        );
        let (gu_rows, gu_k) = (gu_snap.rows, e.gate_up.as_ref().unwrap().k);
        let (dn_rows, dn_k) = (dn_snap.rows, e.down.as_ref().unwrap().k);
        let gu_slab = gu_snap.slab;
        let dn_slab = dn_snap.slab;
        let gu_ptr = gu_snap.ptr;
        let dn_ptr = dn_snap.ptr;
        let gu_outer = gu_snap.outer.clone();
        let dn_outer = dn_snap.outer.clone();

        // Routing for every position, then a gather per expert.
        let routes: Vec<crate::inkling2_moe::Route> =
            xs.iter().map(|x| moe.route_pure(x)).collect();
        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); gu_outer.len()];
        for (pos, route) in routes.iter().enumerate() {
            for (slot, &expert) in route.indices.iter().enumerate() {
                buckets[expert].push((pos, route.weights[slot]));
            }
        }
        let mut groups: Vec<(usize, usize, usize)> = Vec::new();
        let mut flat: Vec<f32> = Vec::new();
        let mut offset = 0usize;
        for (expert, hits) in buckets.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            groups.push((expert, offset, hits.len()));
            for (pos, _) in hits {
                flat.extend_from_slice(&xs[*pos]);
            }
            offset += hits.len();
        }
        let gate_up = gpu.as_mut().unwrap().run_groups(
            gu_snap.handle,
            gu_ptr,
            gu_slab,
            &groups,
            &flat,
            gu_k,
            gu_rows,
        );

        // SwiGLU per (position, expert), with the outer scale applied where the CPU does.
        let mut per_position: Vec<Vec<(usize, Vec<f32>)>> = vec![Vec::new(); xs.len()];
        let (mut g, mut u, mut act) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; ff]);
        let mut base = 0usize;
        for (expert, hits) in buckets.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            let scale = gu_outer[expert];
            for (which, (pos, weight)) in hits.iter().enumerate() {
                let row = &gate_up[(base + which) * gu_rows..(base + which + 1) * gu_rows];
                for (dst, src) in g.iter_mut().zip(&row[..ff]) {
                    *dst = src * scale;
                }
                for (dst, src) in u.iter_mut().zip(&row[ff..]) {
                    *dst = src * scale;
                }
                swiglu_softcapped_public(&g, &u, gate_cap, up_cap, &mut act);
                per_position[*pos].push((expert, {
                    let mut a = act.clone();
                    a.push(*weight);
                    a
                }));
            }
            base += hits.len();
        }

        // Down phase: gather the activations the same way.
        // Group the gathered activations in expert order.
        let mut by_expert: Vec<Vec<(usize, &[f32], f32)>> = vec![Vec::new(); gu_outer.len()];
        for (pos, entries) in per_position.iter().enumerate() {
            for (expert, payload) in entries {
                let weight = payload[ff];
                by_expert[*expert].push((pos, &payload[..ff], weight));
            }
        }
        let mut flat_acts: Vec<f32> = Vec::new();
        let mut offsets: Vec<(usize, usize, usize)> = Vec::new();
        // The second gather starts at zero again: `offset` is an index into the batch
        // buffers, and carrying it over from the gate/up gather writes the down outputs past
        // the region that is downloaded, so the caller reads back stale gate/up values.
        offset = 0;
        for (expert, hits) in by_expert.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            offsets.push((expert, offset, hits.len()));
            for (_, act_slice, _) in hits {
                flat_acts.extend_from_slice(act_slice);
            }
            offset += hits.len();
        }
        let downs = gpu.as_mut().unwrap().run_groups(
            dn_snap.handle,
            dn_ptr,
            dn_slab,
            &offsets,
            &flat_acts,
            dn_k,
            dn_rows,
        );
        let mut base = 0usize;
        for (expert, hits) in by_expert.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            let scale = dn_outer[expert];
            for (which, (pos, _, weight)) in hits.iter().enumerate() {
                let row = &downs[(base + which) * dn_rows..(base + which + 1) * dn_rows];
                for (a, m) in outs[*pos].iter_mut().zip(row) {
                    *a += weight * m * scale;
                }
            }
            base += hits.len();
        }
        profile.gpu_experts += t_batch.elapsed().as_secs_f64();
        if trace {
            eprintln!(
                "  chunk n={} layer {layer}: {:.4}s GATHERED",
                xs.len(),
                t_entry.elapsed().as_secs_f64()
            );
        }
        outs
    }

    /// The top-`k` `(token, logit)` pairs, highest first.
    pub fn top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        idx.into_iter().take(k).map(|i| (i, logits[i])).collect()
    }
}

impl Gpu {
    /// The attention half of a whole chunk, launch-only: six projection launches into
    /// region-major device buffers, the two dynamic-tap projections, one ring append for all
    /// positions, then one launch each of `q_prep`, `rel_prep`, `conv4`, `head_clip`,
    /// `head_rmsnorm`, `kv_append`, `rel_bias`, `attn_decode_ring`, `mul_sigmoid`, `W_o` and
    /// the post-convolution, ending with a single download. ~17 launches per visit instead of
    /// the ~448 a per-position chain issues.
    #[allow(clippy::too_many_arguments)]
    fn attn_chunk_device(
        &mut self,
        layer: usize,
        visit: usize,
        xs: &[AttnInputs],
        pos0: usize,
        n_embd: usize,
        eps: f32,
    ) -> Option<Vec<f32>> {
        let (
            n_heads,
            head_dim,
            kv_heads,
            kv_dim,
            d_rel,
            rel_extent,
            qk_clip,
            rel_clip,
            sliding,
            log_alpha,
            log_floor,
        ) = {
            let t = self.dev_attn.get(layer)?.as_ref()?;
            (
                t.n_heads,
                t.head_dim,
                t.kv_heads,
                t.kv_dim,
                t.d_rel,
                t.rel_extent,
                t.qk_clip,
                t.rel_clip,
                t.sliding,
                t.log_alpha,
                t.log_floor,
            )
        };
        let capacity = self.dev_visits[0].get(visit)?.as_ref()?.capacity;
        let m = xs.len();
        let q_dim = n_heads * head_dim;
        let waves_per_wg = 256u32 / self.wave_size.max(1);

        let dims = [q_dim, kv_dim, kv_dim, n_heads * d_rel, q_dim, n_heads];
        let mut roff = [0usize; 6];
        let mut total = 0usize;
        for (i, d) in dims.iter().enumerate() {
            roff[i] = total;
            total += d * m;
        }
        if total * 4 > self.y.bytes() || 3 * m * n_embd * 4 > self.x.bytes() {
            return None;
        }
        let mut flat = Vec::with_capacity(3 * m * n_embd);
        for i in xs {
            flat.extend_from_slice(&i.qn);
        }
        for i in xs {
            flat.extend_from_slice(&i.kn);
        }
        for i in xs {
            flat.extend_from_slice(&i.vn);
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, flat.len() * 4) };
        self.x.copy_from_host(bytes).ok()?;

        let refs = self.layers[layer].refs();
        let weights = [refs.q, refs.k, refs.v, refs.rel, refs.gate, refs.sink];
        let x_off = [0usize, m * n_embd, 2 * m * n_embd, 0usize, 0usize, 0usize];
        for i in 0..6 {
            let mut arg_w = weights[i].ptr;
            let mut arg_x =
                unsafe { (self.x.as_ptr() as *mut u8).add(x_off[i] * 4) as *mut c_void };
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y = unsafe { (self.y.as_ptr() as *mut u8).add(roff[i] * 4) as *mut c_void };
            let mut arg_m = m as u32;
            let mut arg_n = dims[i] as u32;
            let mut arg_k = n_embd as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut arg_m as *mut u32 as *mut c_void,
                &mut arg_n as *mut u32 as *mut c_void,
                &mut arg_k as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        weights[i].handle,
                        [(dims[i] as u32).div_ceil(waves_per_wg), m as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        let has_dyn = self.dev_attn.get(layer)?.as_ref()?.conv_k_proj.is_some();
        if has_dyn {
            let (wk, wv) = {
                let t = self.dev_attn.get(layer)?.as_ref()?;
                (
                    t.conv_k_proj.as_ref()?.as_ptr(),
                    t.conv_v_proj.as_ref()?.as_ptr(),
                )
            };
            for (i, w) in [(0usize, wk), (1usize, wv)] {
                let mut arg_w = w;
                let mut arg_x =
                    unsafe { (self.x.as_ptr() as *mut u8).add(x_off[i + 1] * 4) as *mut c_void };
                let mut arg_bias: *mut c_void = std::ptr::null_mut();
                let mut arg_y = unsafe {
                    (self.dyn_buf.as_ptr() as *mut u8).add(i * m * kv_heads * 4 * 4) as *mut c_void
                };
                let mut arg_m = m as u32;
                let mut arg_n = (kv_heads * 4) as u32;
                let mut arg_k = n_embd as u32;
                let mut args: [*mut c_void; 7] = [
                    &mut arg_w as *mut *mut c_void as *mut c_void,
                    &mut arg_x as *mut *mut c_void as *mut c_void,
                    &mut arg_bias as *mut *mut c_void as *mut c_void,
                    &mut arg_y as *mut *mut c_void as *mut c_void,
                    &mut arg_m as *mut u32 as *mut c_void,
                    &mut arg_n as *mut u32 as *mut c_void,
                    &mut arg_k as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.linear_f32,
                            [((kv_heads * 4) as u32).div_ceil(waves_per_wg), m as u32, 1],
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            }
        }

        for (i, is_v) in [(0usize, false), (1usize, true)] {
            let (static_ptr, cache_ptr) = {
                let t = self.dev_attn.get(layer)?.as_ref()?;
                let dv = self.dev_visits[0].get(visit)?.as_ref()?;
                if is_v {
                    (t.conv_v.as_ptr(), dv.v_conv.as_ptr())
                } else {
                    (t.conv_k.as_ptr(), dv.k_conv.as_ptr())
                }
            };
            let mut arg_x =
                unsafe { (self.y.as_ptr() as *mut u8).add(roff[1 + i] * 4) as *mut c_void };
            let mut arg_static = static_ptr;
            let mut arg_cache = cache_ptr;
            let mut arg_dyn = unsafe {
                (self.dyn_buf.as_ptr() as *mut u8).add(i * m * kv_heads * 4 * 4) as *mut c_void
            };
            let mut channels = kv_dim as u32;
            let mut head_dim_u = head_dim as u32;
            let mut m_u = m as u32;
            let grid = [(kv_dim as u32).div_ceil(256), 1, 1];
            unsafe {
                if has_dyn {
                    let mut args: [*mut c_void; 7] = [
                        &mut arg_x as *mut *mut c_void as *mut c_void,
                        &mut arg_static as *mut *mut c_void as *mut c_void,
                        &mut arg_dyn as *mut *mut c_void as *mut c_void,
                        &mut arg_cache as *mut *mut c_void as *mut c_void,
                        &mut channels as *mut u32 as *mut c_void,
                        &mut head_dim_u as *mut u32 as *mut c_void,
                        &mut m_u as *mut u32 as *mut c_void,
                    ];
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.conv4_dyn_chunk_f32,
                            grid,
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                } else {
                    let mut args: [*mut c_void; 5] = [
                        &mut arg_x as *mut *mut c_void as *mut c_void,
                        &mut arg_static as *mut *mut c_void as *mut c_void,
                        &mut arg_cache as *mut *mut c_void as *mut c_void,
                        &mut channels as *mut u32 as *mut c_void,
                        &mut m_u as *mut u32 as *mut c_void,
                    ];
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.conv4_chunk_f32,
                            grid,
                            [256, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            }
        }

        {
            let mut arg_k = unsafe { (self.y.as_ptr() as *mut u8).add(roff[1] * 4) as *mut c_void };
            let mut arg_null: *mut c_void = std::ptr::null_mut();
            let mut n_kv_u = kv_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut clip = qk_clip;
            let mut m_u = m as u32;
            let mut args: [*mut c_void; 6] = [
                &mut arg_k as *mut *mut c_void as *mut c_void,
                &mut arg_null as *mut *mut c_void as *mut c_void,
                &mut n_kv_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut clip as *mut f32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.head_clip_chunk_f32,
                        [kv_heads as u32, m as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            let mut arg_v = unsafe { (self.y.as_ptr() as *mut u8).add(roff[2] * 4) as *mut c_void };
            let mut eps_f = eps;
            let mut args: [*mut c_void; 5] = [
                &mut arg_v as *mut *mut c_void as *mut c_void,
                &mut n_kv_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut eps_f as *mut f32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.head_rmsnorm_chunk_f32,
                        [kv_heads as u32, m as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        {
            let kv_ptr = self.dev_visits[0].get(visit)?.as_ref()?.kv.as_ptr();
            let mut arg_k = unsafe { (self.y.as_ptr() as *mut u8).add(roff[1] * 4) as *mut c_void };
            let mut arg_v = unsafe { (self.y.as_ptr() as *mut u8).add(roff[2] * 4) as *mut c_void };
            let mut arg_kv = kv_ptr;
            let mut pos0_u = pos0 as u32;
            let mut m_u = m as u32;
            let mut cap_u = capacity as u32;
            let mut kv_dim_u = kv_dim as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_k as *mut *mut c_void as *mut c_void,
                &mut arg_v as *mut *mut c_void as *mut c_void,
                &mut arg_kv as *mut *mut c_void as *mut c_void,
                &mut pos0_u as *mut u32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut cap_u as *mut u32 as *mut c_void,
                &mut kv_dim_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.kv_append_ring_chunk,
                        [(kv_dim as u32).div_ceil(256), m as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        let alpha = if sliding { 0.0f32 } else { log_alpha };
        {
            let q_clip = self.dev_attn.get(layer)?.as_ref()?.q_clip.as_ptr();
            let mut arg_q = unsafe { (self.y.as_ptr() as *mut u8).add(roff[0] * 4) as *mut c_void };
            let mut arg_s = q_clip;
            let mut n_heads_u = n_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut clip = qk_clip;
            let mut pos1 = (pos0 + 1) as u32;
            let mut alpha_f = alpha;
            let mut floor_u = log_floor as u32;
            let mut args: [*mut c_void; 8] = [
                &mut arg_q as *mut *mut c_void as *mut c_void,
                &mut arg_s as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut clip as *mut f32 as *mut c_void,
                &mut pos1 as *mut u32 as *mut c_void,
                &mut alpha_f as *mut f32 as *mut c_void,
                &mut floor_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.q_prep_chunk_f32,
                        [n_heads as u32, m as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        {
            let rel_scale = self.dev_attn.get(layer)?.as_ref()?.rel_scale.as_ptr();
            let mut arg_r = unsafe { (self.y.as_ptr() as *mut u8).add(roff[3] * 4) as *mut c_void };
            let mut arg_rs = rel_scale;
            let mut n_heads_u = n_heads as u32;
            let mut d_rel_u = d_rel as u32;
            let mut rel_clip_f = rel_clip;
            let mut pos1 = (pos0 + 1) as u32;
            let mut alpha_f = alpha;
            let mut floor_u = log_floor as u32;
            let mut args: [*mut c_void; 8] = [
                &mut arg_r as *mut *mut c_void as *mut c_void,
                &mut arg_rs as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut d_rel_u as *mut u32 as *mut c_void,
                &mut rel_clip_f as *mut f32 as *mut c_void,
                &mut pos1 as *mut u32 as *mut c_void,
                &mut alpha_f as *mut f32 as *mut c_void,
                &mut floor_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.rel_prep_chunk_f32,
                        [n_heads as u32, m as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }

        let span = if sliding { rel_extent } else { capacity };
        let nk_stride = span.min(pos0 + m).max(1);
        if self.bias_buf.bytes() < m * n_heads * nk_stride * 4 {
            return None;
        }
        let sink_ptr = unsafe { (self.y.as_ptr() as *mut u8).add(roff[5] * 4) as *mut c_void };
        {
            let proj_ptr = self.dev_attn.get(layer)?.as_ref()?.rel_proj.as_ptr();
            let mut arg_rel =
                unsafe { (self.y.as_ptr() as *mut u8).add(roff[3] * 4) as *mut c_void };
            let mut arg_proj = proj_ptr;
            let mut arg_bias = self.bias_buf.as_ptr();
            let mut n_heads_u = n_heads as u32;
            let mut d_rel_u = d_rel as u32;
            let mut extent_u = rel_extent as u32;
            let mut pos0_u = pos0 as u32;
            let mut m_u = m as u32;
            let mut cap_u = capacity as u32;
            let mut window = if sliding { rel_extent as u32 } else { 0u32 };
            let mut nk_u = nk_stride as u32;
            let mut args: [*mut c_void; 11] = [
                &mut arg_rel as *mut *mut c_void as *mut c_void,
                &mut arg_proj as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut d_rel_u as *mut u32 as *mut c_void,
                &mut extent_u as *mut u32 as *mut c_void,
                &mut pos0_u as *mut u32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut cap_u as *mut u32 as *mut c_void,
                &mut window as *mut u32 as *mut c_void,
                &mut nk_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.rel_bias_chunk_f32,
                        [n_heads as u32, m as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        {
            let kv_ptr = self.dev_visits[0].get(visit)?.as_ref()?.kv.as_ptr();
            let mut arg_q = unsafe { (self.y.as_ptr() as *mut u8).add(roff[0] * 4) as *mut c_void };
            let mut arg_k = kv_ptr;
            let mut arg_v =
                unsafe { (kv_ptr as *mut u8).add(capacity * kv_dim * 4) as *mut c_void };
            let mut arg_b = self.bias_buf.as_ptr();
            let mut arg_sink = sink_ptr;
            let mut arg_out = self.attn_buf.as_ptr();
            let mut pos0_u = pos0 as u32;
            let mut n_heads_u = n_heads as u32;
            let mut n_kv_u = kv_heads as u32;
            let mut head_dim_u = head_dim as u32;
            let mut window = if sliding { rel_extent as u32 } else { 0u32 };
            let mut cap_u = capacity as u32;
            let mut nk_u = nk_stride as u32;
            let mut m_u = m as u32;
            let mut args: [*mut c_void; 14] = [
                &mut arg_q as *mut *mut c_void as *mut c_void,
                &mut arg_k as *mut *mut c_void as *mut c_void,
                &mut arg_v as *mut *mut c_void as *mut c_void,
                &mut arg_b as *mut *mut c_void as *mut c_void,
                &mut arg_sink as *mut *mut c_void as *mut c_void,
                &mut arg_out as *mut *mut c_void as *mut c_void,
                &mut pos0_u as *mut u32 as *mut c_void,
                &mut n_heads_u as *mut u32 as *mut c_void,
                &mut n_kv_u as *mut u32 as *mut c_void,
                &mut head_dim_u as *mut u32 as *mut c_void,
                &mut window as *mut u32 as *mut c_void,
                &mut cap_u as *mut u32 as *mut c_void,
                &mut nk_u as *mut u32 as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.attn_decode_ring_chunk_f32,
                        [n_heads as u32, m as u32, 1],
                        [32, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            let mut arg_attn = self.attn_buf.as_ptr();
            let mut arg_gate =
                unsafe { (self.y.as_ptr() as *mut u8).add(roff[4] * 4) as *mut c_void };
            let mut n_u = q_dim as u32;
            let mut m_u2 = m as u32;
            let mut args: [*mut c_void; 4] = [
                &mut arg_attn as *mut *mut c_void as *mut c_void,
                &mut arg_gate as *mut *mut c_void as *mut c_void,
                &mut n_u as *mut u32 as *mut c_void,
                &mut m_u2 as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.mul_sigmoid_chunk_f32,
                        [(q_dim as u32).div_ceil(256), m as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        {
            let mut arg_w = refs.o.ptr;
            let mut arg_x = self.attn_buf.as_ptr();
            let mut arg_bias: *mut c_void = std::ptr::null_mut();
            let mut arg_y = self.out_buf.as_ptr();
            let mut m_u = m as u32;
            let mut arg_n = n_embd as u32;
            let mut arg_k = q_dim as u32;
            let mut args: [*mut c_void; 7] = [
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_bias as *mut *mut c_void as *mut c_void,
                &mut arg_y as *mut *mut c_void as *mut c_void,
                &mut m_u as *mut u32 as *mut c_void,
                &mut arg_n as *mut u32 as *mut c_void,
                &mut arg_k as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        refs.o.handle,
                        [(n_embd as u32).div_ceil(waves_per_wg), m as u32, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
            let (w, cache) = {
                let t = self.dev_attn.get(layer)?.as_ref()?;
                let dv = self.dev_visits[0].get(visit)?.as_ref()?;
                (t.post_conv.as_ptr(), dv.post_conv.as_ptr())
            };
            let mut arg_x = self.out_buf.as_ptr();
            let mut arg_w = w;
            let mut arg_cache = cache;
            let mut channels = n_embd as u32;
            let mut m_u3 = m as u32;
            let mut args: [*mut c_void; 5] = [
                &mut arg_x as *mut *mut c_void as *mut c_void,
                &mut arg_w as *mut *mut c_void as *mut c_void,
                &mut arg_cache as *mut *mut c_void as *mut c_void,
                &mut channels as *mut u32 as *mut c_void,
                &mut m_u3 as *mut u32 as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .infer_module
                    .launch_handle(
                        self.ctx.infer.conv4_chunk_f32,
                        [(n_embd as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        0,
                        &self.stream,
                        &mut args,
                    )
                    .ok()?;
            }
        }
        self.stream.synchronize().ok()?;
        let total_out = m * n_embd;
        let mut out = vec![0f32; total_out];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, total_out * 4) };
        self.out_buf.copy_to_host(dst).ok()?;
        Some(out)
    }
}

impl Gpu {
    /// Capture one visit's worth of the split attention as a graph and measure three things the
    /// objective asks for: what a replay costs against the same launches issued from the host,
    /// whether 1000 replays drift in VRAM, and whether the captured sequence reproduces the
    /// direct one. The probe uses the buffers of visit 0 with the position left where it is, so
    /// every replay is the same arithmetic — a soak of the launch machinery, not of the model.
    ///
    /// Returns `(direct_us, replay_us, drift_bytes, matches)`.
    pub fn capture_probe(&mut self, replays: usize) -> Option<(f64, f64, usize, bool)> {
        let (n_heads, head_dim, kv_heads, kv_dim) = {
            let t = self.dev_attn.iter().flatten().next()?;
            (t.n_heads, t.head_dim, t.kv_heads, t.kv_dim)
        };
        let dv = self.dev_visits.iter().flatten().next()?;
        let dv = dv.as_ref()?;
        let capacity = dv.capacity;
        let kv_ptr = dv.kv.as_ptr();
        // A fixed reference vector stands in for the query; the probe is about launch cost.
        let n_q = n_heads * head_dim;
        let mut q = vec![0f32; n_q];
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i % 37) as f32 - 18.0) * 0.01;
        }
        let qbytes = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, n_q * 4) };
        self.q_probe.copy_from_host(qbytes).ok()?;
        self.d_pos.copy_from_host(&1u32.to_le_bytes()).ok()?;

        let nk_stride = capacity.clamp(1, 1024);
        let window = if capacity < 4096 { 1024u32 } else { 0u32 };
        let waves = [n_heads as u32, SPLITS as u32, 1];
        let one = [n_heads as u32, 1, 1];

        // One "visit": the split attention plus its merge.
        macro_rules! issue {
            () => {{
                let (mut arg_q, mut arg_k, mut arg_v) = (self.q_probe.as_ptr(), kv_ptr, unsafe {
                    (kv_ptr as *mut u8).add(capacity * kv_dim * 4) as *mut c_void
                });
                let (mut arg_b, mut arg_s) = (self.bias_buf.as_ptr(), self.q_probe.as_ptr());
                // `attn_buf` is written by the merge, never read as an argument here.
                let (mut arg_ml, mut arg_pacc) = (self.part_ml.as_ptr(), self.part_acc.as_ptr());
                let mut arg_pos = self.d_pos.as_ptr();
                let (mut nh, mut nkv) = (n_heads as u32, kv_heads as u32);
                let (mut hd, mut win, mut cap) = (head_dim as u32, window, capacity as u32);
                let (mut nk, mut sp) = (nk_stride as u32, SPLITS as u32);
                let mut args: [*mut c_void; 15] = [
                    &mut arg_q as *mut *mut c_void as *mut c_void,
                    &mut arg_k as *mut *mut c_void as *mut c_void,
                    &mut arg_v as *mut *mut c_void as *mut c_void,
                    &mut arg_b as *mut *mut c_void as *mut c_void,
                    &mut arg_s as *mut *mut c_void as *mut c_void,
                    &mut arg_ml as *mut *mut c_void as *mut c_void,
                    &mut arg_pacc as *mut *mut c_void as *mut c_void,
                    &mut arg_pos as *mut *mut c_void as *mut c_void,
                    &mut nh as *mut u32 as *mut c_void,
                    &mut nkv as *mut u32 as *mut c_void,
                    &mut hd as *mut u32 as *mut c_void,
                    &mut win as *mut u32 as *mut c_void,
                    &mut cap as *mut u32 as *mut c_void,
                    &mut nk as *mut u32 as *mut c_void,
                    &mut sp as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.attn_decode_ring_split_f32,
                            waves,
                            [32, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
                let (mut arg_ml, mut arg_pacc2) = (self.part_ml.as_ptr(), self.part_acc.as_ptr());
                let (mut arg_o, mut nh2) = (self.attn_buf.as_ptr(), n_heads as u32);
                let (mut hd2, mut sp2) = (head_dim as u32, SPLITS as u32);
                let mut args: [*mut c_void; 6] = [
                    &mut arg_ml as *mut *mut c_void as *mut c_void,
                    &mut arg_pacc2 as *mut *mut c_void as *mut c_void,
                    &mut arg_o as *mut *mut c_void as *mut c_void,
                    &mut nh2 as *mut u32 as *mut c_void,
                    &mut hd2 as *mut u32 as *mut c_void,
                    &mut sp2 as *mut u32 as *mut c_void,
                ];
                unsafe {
                    self.ctx
                        .infer_module
                        .launch_handle(
                            self.ctx.infer.attn_merge_f32,
                            one,
                            [32, 1, 1],
                            0,
                            &self.stream,
                            &mut args,
                        )
                        .ok()?;
                }
            }};
        }

        // Reference output from the direct path.
        issue!();
        self.stream.synchronize().ok()?;
        let out_bytes = n_q * 4;
        let mut want = vec![0f32; n_q];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(want.as_mut_ptr() as *mut u8, out_bytes) };
        self.attn_buf.copy_to_host(dst).ok()?;

        // Direct cost: 48 visits' worth of the pair, issued from the host, 10 times.
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            for _ in 0..48 {
                issue!();
            }
        }
        self.stream.synchronize().ok()?;
        let direct = t0.elapsed().as_secs_f64() / (10.0 * 48.0) * 1e6;

        // Capture the same sequence and replay it.
        self.stream.synchronize().ok()?;
        self.stream.begin_capture().ok()?;
        let captured = (|| -> Option<()> {
            for _ in 0..48 {
                issue!();
            }
            Some(())
        })();
        let graph = self.stream.end_capture().ok()?;
        captured?;
        let exec = graph.instantiate().ok()?;

        let t1 = std::time::Instant::now();
        for _ in 0..10 {
            exec.launch(&self.stream).ok()?;
        }
        self.stream.synchronize().ok()?;
        let replay = t1.elapsed().as_secs_f64() / (10.0 * 48.0) * 1e6;

        // Does the replay reproduce the direct output?
        let mut got = vec![0f32; n_q];
        let dst = unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, out_bytes) };
        self.attn_buf.copy_to_host(dst).ok()?;
        let matches = want
            .iter()
            .zip(&got)
            .all(|(a, b)| (a - b).abs() <= 1e-5 * a.abs().max(1.0));

        // VRAM drift over `replays` replays.
        let before = scoria_hip_rt::mem_info().ok()?.0;
        for _ in 0..replays {
            exec.launch(&self.stream).ok()?;
        }
        self.stream.synchronize().ok()?;
        let after = scoria_hip_rt::mem_info().ok()?.0;
        let drift = before.saturating_sub(after);
        Some((direct, replay, drift, matches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_attention_with_three_queries_returns_three_convex_combinations() {
        let eps = 1e-6;
        let blocks = vec![vec![1.0f32, 0.0], vec![0.0, 2.0]];
        let partial = vec![1.0f32, 1.0];
        // Three queries: one favouring each block's direction and one neutral.
        let query = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let out = block_attention(&query, 3, &blocks, &partial, eps);
        assert_eq!(out.len(), 3);
        for row in &out {
            assert_eq!(row.len(), 2);
            assert!(row.iter().all(|v| v.is_finite()));
        }
        // Query 0 projects onto the first axis, query 1 onto the second: each must
        // emphasise its own direction.
        assert!(out[0][0].abs() > out[0][1].abs(), "{:?}", out[0]);
        assert!(out[1][1].abs() > out[1][0].abs(), "{:?}", out[1]);
        // The neutral query averages, so it lies between the two extremes.
        assert_ne!(out[0], out[2]);
    }

    #[test]
    fn message_gate_is_a_convex_mix_when_the_gates_saturate() {
        // A gate whose forget and message projections are zero gives tanh(0) = 0 for both,
        // so the output is exactly the hidden state: (1-0)*hidden + 0*message.
        let n = 2;
        let gate = MessageGate {
            down: vec![0.0; 2 * 2],
            forget: vec![0.0; n],
            message: vec![0.0; n],
            rank: 1,
        };
        let hidden = vec![3.0f32, -4.0];
        let message = vec![100.0f32, 100.0];
        let out = gate.apply(&hidden, &message, n, 1e-6);
        assert_eq!(out, hidden);
        // `down` must be non-zero for the gates to see anything: a zero down projection
        // makes z = 0, so both tanh terms are zero and the output is the hidden state no
        // matter how large the gate weights are (which is what the first case relies on).
        let gate = MessageGate {
            down: vec![1.0; 2 * n],
            forget: vec![1e9; n],
            message: vec![1e9; n],
            rank: 1,
        };
        let out = gate.apply(&hidden, &message, n, 1e-6);
        for (o, m) in out.iter().zip(&message) {
            assert!((*o - m).abs() < 1e-4, "{out:?} vs {message:?}");
        }
    }

    #[test]
    fn kv_ring_keeps_exactly_the_window_and_maps_absolute_positions() {
        // A window of 4 over 10 positions: positions 0..5 are evicted, and absolute
        // position `t` still reads back its own values through the modulo slot.
        let dim = 2;
        let mut kv = KvStore::new(Some(4), dim);
        for t in 0..10usize {
            kv.push(&[t as f32, -1.0], &[t as f32, 100.0]);
            assert_eq!(kv.count, t + 1);
            let expect_first = (t + 1).saturating_sub(4);
            assert_eq!(kv.first(), expect_first, "first after {t}");
            // Everything retained reads back its own value, nothing older is reachable.
            for u in expect_first..=t {
                let slot = kv.slot(u);
                assert_eq!(kv.k[slot * dim], u as f32, "k[{u}] after {t}");
                assert_eq!(kv.v[slot * dim], u as f32, "v[{u}] after {t}");
            }
            assert!(kv.k.len() <= 4 * dim, "capacity must not exceed the window");
        }
        assert_eq!(kv.count, 10);
        assert_eq!(kv.first(), 6);
        assert_eq!(kv.slot(6), 2);
        assert_eq!(kv.slot(9), 1);

        // An unbounded store keeps everything and never evicts.
        let mut full = KvStore::new(None, dim);
        for t in 0..10usize {
            full.push(&[t as f32, 0.0], &[0.0, t as f32]);
        }
        assert_eq!(full.first(), 0);
        assert_eq!(full.count, 10);
        assert_eq!(full.k.len(), 10 * dim);
    }

    #[test]
    fn kv_ring_grows_lazily_without_repacking() {
        // The first 16 slots are allocated up front, then doubled up to the window. While
        // `count <= cap <= window` the slot index equals the absolute position, so growth
        // is a resize and no position has to be moved.
        let dim = 1;
        let mut kv = KvStore::new(Some(64), dim);
        kv.push(&[0.0], &[0.0]);
        assert_eq!(kv.k.len(), 16);
        for t in 1..64usize {
            kv.push(&[t as f32], &[t as f32]);
        }
        assert_eq!(kv.k.len(), 64, "grown to the window, not beyond");
        for (t, value) in kv.k.iter().enumerate() {
            assert_eq!(*value, t as f32, "k[{t}] survived the growth");
        }
        // The 65th position overwrites slot 0 and nothing else.
        kv.push(&[64.0], &[64.0]);
        assert_eq!(kv.k[0], 64.0);
        assert_eq!(kv.first(), 1);
        assert_eq!(kv.k.len(), 64);
    }

    #[test]
    fn top_k_breaks_ties_by_index_and_is_ordered() {
        let logits = vec![1.0f32, 3.0, 3.0, -1.0];
        let top = Model::top_k(&logits, 3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0], (1, 3.0));
        assert_eq!(top[1], (2, 3.0), "ties resolve to the lower id");
        assert_eq!(top[2], (0, 1.0));
    }
}
