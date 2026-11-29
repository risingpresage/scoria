use std::ffi::c_void;

pub(crate) trait KernelArg {
    fn as_arg_ptr(&mut self) -> *mut c_void;
}

impl KernelArg for *mut c_void {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut *mut c_void) as *mut c_void
    }
}

impl KernelArg for *const c_void {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut *const c_void) as *mut c_void
    }
}

impl KernelArg for u32 {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut u32) as *mut c_void
    }
}

impl KernelArg for i32 {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut i32) as *mut c_void
    }
}

impl KernelArg for u64 {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut u64) as *mut c_void
    }
}

impl KernelArg for f32 {
    #[inline(always)]
    fn as_arg_ptr(&mut self) -> *mut c_void {
        (self as *mut f32) as *mut c_void
    }
}

macro_rules! hip_launch {
    ($ctx:expr, $stream:expr, $handle:expr, $grid:expr, $block:expr; $($val:expr),+ $(,)?) => {{
        hip_launch!(@step $ctx, $stream, $handle, $grid, $block, 0u32; []; $($val),+)
    }};
    (@step $ctx:expr, $stream:expr, $handle:expr, $grid:expr, $block:expr, $smem:expr; [$($ptr:ident),*]; $head:expr, $($tail:expr),+) => {{
        let mut arg = $head;
        let ptr = crate::KernelArg::as_arg_ptr(&mut arg);
        hip_launch!(@step $ctx, $stream, $handle, $grid, $block, $smem; [$($ptr,)* ptr]; $($tail),+)
    }};
    (@step $ctx:expr, $stream:expr, $handle:expr, $grid:expr, $block:expr, $smem:expr; [$($ptr:ident),*]; $last:expr) => {{
        let mut arg = $last;
        let ptr = crate::KernelArg::as_arg_ptr(&mut arg);
        let mut args = [$($ptr,)* ptr];
        unsafe {
            $ctx.infer_module.launch_handle(
                $handle,
                $grid,
                $block,
                $smem,
                $stream,
                &mut args,
            )
        }
    }};
}

/// Like [`hip_launch!`] but with an explicit dynamic shared-memory size.
macro_rules! hip_launch_smem {
    ($ctx:expr, $stream:expr, $handle:expr, $grid:expr, $block:expr, $smem:expr; $($val:expr),+ $(,)?) => {{
        hip_launch!(@step $ctx, $stream, $handle, $grid, $block, $smem; []; $($val),+)
    }};
}

pub mod inkling2;
pub mod inkling2_attn;
pub mod inkling2_head;
pub mod inkling2_layer;
pub mod inkling2_model;
pub mod inkling2_moe;
pub mod qwen2;
pub mod session;
pub mod strata;

use scoria_gguf::QuantCodec;
use scoria_hip_rt::{
    HipModule, HipResult, KernelHandle, TargetArch, detect_arch, set_device, warp_size,
};
use scoria_kernels::{gate_hsaco_for_arch, infer_hsaco_for_arch, infer_names};

macro_rules! define_infer_kernels {
    (
        required {
            $($req_field:ident => $req_sym:expr),* $(,)?
        }
        rdna4_optional {
            $($opt_field:ident => $opt_sym:expr),* $(,)?
        }
    ) => {
        pub struct InferKernels {
            $(pub $req_field: KernelHandle,)*
            $(pub $opt_field: Option<KernelHandle>,)*
        }

        impl InferKernels {
            fn resolve_all(m: &HipModule, _arch: &TargetArch) -> HipResult<Self> {
                Ok(Self {
                    $($req_field: m.resolve($req_sym)?,)*
                    $($opt_field: if _arch.is_rdna4() {
                        Some(m.resolve($opt_sym)?)
                    } else {
                        None
                    },)*
                })
            }
        }
    };
}

define_infer_kernels! {
    required {
        embed_f32 => infer_names::EMBED_LOOKUP_F32,
        embed_f16 => infer_names::EMBED_LOOKUP_F16,
        embed_q8_0 => infer_names::EMBED_LOOKUP_Q8_0,
        embed_q4_k => infer_names::EMBED_LOOKUP_Q4_K,
        embed_q5_k => infer_names::EMBED_LOOKUP_Q5_K,
        embed_q6_k => infer_names::EMBED_LOOKUP_Q6_K,
        rmsnorm_f32 => infer_names::RMSNORM_F32,
        qk_rmsnorm_f32 => infer_names::QK_RMSNORM_F32,
        linear_f32 => infer_names::LINEAR_F32,
        linear_f16 => infer_names::LINEAR_F16,
        linear_q5_0 => infer_names::LINEAR_Q5_0,
        linear_q8_0 => infer_names::LINEAR_Q8_0,
        linear_q4_k => infer_names::LINEAR_Q4_K,
        linear_q5_k => infer_names::LINEAR_Q5_K,
        linear_q6_k => infer_names::LINEAR_Q6_K,
        linear_bf16 => infer_names::LINEAR_BF16,
        linear_nvfp4 => infer_names::LINEAR_NVFP4,
        linear_iq4nl => infer_names::LINEAR_IQ4NL,
        linear_iq2_xs => infer_names::LINEAR_IQ2XS,
        linear_iq2_s => infer_names::LINEAR_IQ2S,
        linear_iq3_xxs => infer_names::LINEAR_IQ3XXS,
        linear_iq3_s => infer_names::LINEAR_IQ3S,
        linear_q3_k => infer_names::LINEAR_Q3_K,
        rope_neox_f32 => infer_names::ROPE_NEOX_F32,
        kv_cache_append_f32 => infer_names::KV_CACHE_APPEND_F32,
        kv_cache_append_f16 => infer_names::KV_CACHE_APPEND_F16,
        kv_cache_append_fp8 => infer_names::KV_CACHE_APPEND_FP8,
        qk_norm_rope_kv_f32 => infer_names::QK_NORM_ROPE_KV_F32,
        qk_norm_rope_kv_f16 => infer_names::QK_NORM_ROPE_KV_F16,
        qk_norm_rope_kv_fp8 => infer_names::QK_NORM_ROPE_KV_FP8,
        inkling2_conv4_f32 => infer_names::INKLING2_CONV4_F32,
        inkling2_softcap_f32 => infer_names::INKLING2_SOFTCAP_F32,
        inkling2_router_topk_f32 => infer_names::INKLING2_ROUTER_TOPK_F32,
        inkling2_moe_bucket_u32 => infer_names::INKLING2_MOE_BUCKET_U32,
        inkling2_moe_reduce_f32 => infer_names::INKLING2_MOE_REDUCE_F32,
        prep_f32 => infer_names::INKLING2_PREP_F32,
        swiglu_capped_f32 => infer_names::INKLING2_SWIGLU_CAPPED_F32,
        moe_gemv_iq4nl => infer_names::MOE_GEMV_IQ4NL,
        moe_gemv_iq2_xs => infer_names::MOE_GEMV_IQ2_XS,
        moe_gemv_iq2_s => infer_names::MOE_GEMV_IQ2_S,
        moe_gemv_iq3_xxs => infer_names::MOE_GEMV_IQ3_XXS,
        moe_gemv_iq3_s => infer_names::MOE_GEMV_IQ3_S,
        moe_gemv_q3_k => infer_names::MOE_GEMV_Q3_K,
        moe_gemv_nvfp4 => infer_names::MOE_GEMV_NVFP4,
        conv4_kv_f32 => infer_names::INKLING2_CONV4_KV_F32,
        kv_finalize_f32 => infer_names::INKLING2_KV_FINALIZE_F32,
        msg_gate_z_f32 => infer_names::INKLING2_MSG_GATE_Z_F32,
        msg_gate_z4_f32 => infer_names::INKLING2_MSG_GATE_Z4_F32,
        msg_gate_apply4_f32 => infer_names::INKLING2_MSG_GATE_APPLY4_F32,
        msg_gate_apply_f32 => infer_names::INKLING2_MSG_GATE_APPLY_F32,
        inkling2_rel_bias_f32 => infer_names::INKLING2_REL_BIAS_F32,
        q_prep_chunk_f32 => infer_names::INKLING2_Q_PREP_CHUNK_F32,
        rel_prep_chunk_f32 => infer_names::INKLING2_REL_PREP_CHUNK_F32,
        conv4_chunk_f32 => infer_names::INKLING2_CONV4_CHUNK_F32,
        conv4_dyn_chunk_f32 => infer_names::INKLING2_CONV4_DYN_CHUNK_F32,
        head_clip_chunk_f32 => infer_names::INKLING2_HEAD_CLIP_CHUNK_F32,
        head_rmsnorm_chunk_f32 => infer_names::INKLING2_HEAD_RMSNORM_CHUNK_F32,
        rel_bias_chunk_f32 => infer_names::INKLING2_REL_BIAS_CHUNK_F32,
        attn_decode_ring_chunk_f32 => infer_names::INKLING2_ATTN_DECODE_RING_CHUNK_F32,
        mul_sigmoid_chunk_f32 => infer_names::INKLING2_MUL_SIGMOID_CHUNK_F32,
        kv_append_ring_chunk => infer_names::INKLING2_KV_APPEND_RING_CHUNK,
        block_attn_f32 => infer_names::INKLING2_BLOCK_ATTN_F32,
        moe_reduce_postconv_f32 => infer_names::INKLING2_MOE_REDUCE_POSTCONV_F32,
        attn_decode_ring_split_f32 => infer_names::INKLING2_ATTN_DECODE_RING_SPLIT_F32,
        attn_merge_f32 => infer_names::INKLING2_ATTN_MERGE_F32,
        rmsnorm_slots_f32 => infer_names::INKLING2_RMSNORM_SLOTS_F32,
        moe_gate_up_nvfp4 => infer_names::MOE_GATE_UP_NVFP4,
        moe_down_nvfp4 => infer_names::MOE_DOWN_NVFP4,
        moe_gate_up_nvfp4_decode => infer_names::MOE_GATE_UP_NVFP4_DECODE,
        moe_down_nvfp4_decode => infer_names::MOE_DOWN_NVFP4_DECODE,
        gated_delta_net_step_f32 => infer_names::GATED_DELTA_NET_STEP_F32,
        gqa_attn_f32 => infer_names::GQA_ATTN_F32,
        gqa_attn_f16 => infer_names::GQA_ATTN_F16,
        gqa_attn_fp8 => infer_names::GQA_ATTN_FP8,
        silu_mul_f32 => infer_names::SILU_MUL_F32,
        add_inplace_f32 => infer_names::ADD_INPLACE_F32,
        add_rmsnorm_f32 => infer_names::ADD_RMSNORM_F32,
        decode_advance_u32 => infer_names::DECODE_ADVANCE_U32,
        argmax_stage1_f32 => infer_names::ARGMAX_STAGE1_F32,
        argmax_stage2_f32 => infer_names::ARGMAX_STAGE2_F32,
        gemv_f16_f32 => infer_names::GEMV_F16_F32,
        gemv_q5_0_f32 => infer_names::GEMV_Q5_0_F32,
        gemv_q8_0_f32 => infer_names::GEMV_Q8_0_F32,
        gemv_q8_0_r2_f32 => infer_names::GEMV_Q8_0_R2_F32,
        gemv_q4_k_f32 => infer_names::GEMV_Q4_K_F32,
        gemv_q4_k_r4_f32 => infer_names::GEMV_Q4_K_R4_F32,
        gemv_q4_k_r8_f32 => infer_names::GEMV_Q4_K_R8_F32,
        gemv_q5_k_f32 => infer_names::GEMV_Q5_K_F32,
        gemv_q4_k_gate_up_silu_f32 => infer_names::GEMV_Q4_K_GATE_UP_SILU_F32,
        quantize_q8_1_f32 => infer_names::QUANTIZE_Q8_1_F32,
        gemv_q4_k_q8_1_f32 => infer_names::GEMV_Q4_K_Q8_1_F32,
        gemv_q4_k_gate_up_silu_q8_1_f32 => infer_names::GEMV_Q4_K_GATE_UP_SILU_Q8_1_F32,
        gemv_q6_k_f32 => infer_names::GEMV_Q6_K_F32,
    }
    rdna4_optional {
        wmma_probe_fp8 => infer_names::WMMA_PROBE_FP8,
        gemm_wmma_f16 => infer_names::GEMM_WMMA_F16,
        gemm_wmma_q5_0 => infer_names::GEMM_WMMA_Q5_0,
        gemm_wmma_q8_0 => infer_names::GEMM_WMMA_Q8_0,
        gemm_wmma_q4_k => infer_names::GEMM_WMMA_Q4_K,
        gemm_wmma_q4_k_fp8 => infer_names::GEMM_WMMA_Q4_K_FP8,
        gemm_wmma_q6_k => infer_names::GEMM_WMMA_Q6_K,
        gemm_wmma_narrow_f16 => infer_names::GEMM_WMMA_NARROW_F16,
        gemm_wmma_narrow_q5_0 => infer_names::GEMM_WMMA_NARROW_Q5_0,
        gemm_wmma_narrow_q8_0 => infer_names::GEMM_WMMA_NARROW_Q8_0,
        gemm_wmma_narrow_q4_k => infer_names::GEMM_WMMA_NARROW_Q4_K,
        gemm_wmma_narrow_q4_k_fp8 => infer_names::GEMM_WMMA_NARROW_Q4_K_FP8,
        gemm_wmma_narrow_q6_k => infer_names::GEMM_WMMA_NARROW_Q6_K,
    }
}

pub struct EngineContext {
    pub device_id: i32,
    pub arch: TargetArch,
    pub wave_size: u32,
    pub gate_module: HipModule,
    pub infer_module: HipModule,
    pub infer: InferKernels,
}

impl EngineContext {
    pub fn init(device_id: i32) -> HipResult<Self> {
        set_device(device_id)?;
        let arch = detect_arch(device_id)?;
        let wave_size = warp_size(device_id)?;
        let hsaco = gate_hsaco_for_arch(arch.as_str()).unwrap_or_else(|| {
            panic!(
                "no compiled HSACO kernels for detected AMDGPU arch `{}`",
                arch.as_str()
            )
        });
        let gate_module = HipModule::from_hsaco(hsaco)?;
        let infer_hsaco = infer_hsaco_for_arch(arch.as_str()).unwrap_or_else(|| {
            panic!(
                "no compiled inference HSACO kernels for detected AMDGPU arch `{}`",
                arch.as_str()
            )
        });
        let infer_module = HipModule::from_hsaco(infer_hsaco)?;
        let infer = InferKernels::resolve_all(&infer_module, &arch)?;
        Ok(Self {
            device_id,
            arch,
            wave_size,
            gate_module,
            infer_module,
            infer,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearOp {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub codec: QuantCodec,
}

pub trait LinearKernel {
    fn name(&self) -> &'static str;
    fn supports(&self, codec: QuantCodec) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    FullAttn,
    SlidingWindowAttn(usize),
    LinearRecurrent,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSpec {
    pub layer_id: usize,
    pub mixer: MixerKind,
    pub moe: Option<MoeSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSpec {
    pub top_k: usize,
    pub num_experts: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage {
    Dense(Vec<LayerSpec>),
    Looped {
        layers: Vec<LayerSpec>,
        passes: usize,
        cross_pass_gate: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionGraph {
    pub stages: Vec<Stage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvSlotKey {
    pub layer_id: usize,
    pub loop_pass: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedStep {
    pub logical_step: usize,
    pub kv_key: KvSlotKey,
    pub mixer: MixerKind,
    pub moe: Option<MoeSpec>,
    pub cross_pass_gate: bool,
}

impl ExecutionGraph {
    pub fn expand_steps(&self) -> Vec<ExpandedStep> {
        let mut steps = Vec::new();
        for stage in &self.stages {
            match stage {
                Stage::Dense(layers) => {
                    for layer in layers {
                        let logical_step = steps.len();
                        steps.push(ExpandedStep {
                            logical_step,
                            kv_key: KvSlotKey {
                                layer_id: layer.layer_id,
                                loop_pass: 0,
                            },
                            mixer: layer.mixer,
                            moe: layer.moe,
                            cross_pass_gate: false,
                        });
                    }
                }
                Stage::Looped {
                    layers,
                    passes,
                    cross_pass_gate,
                } => {
                    for pass in 0..*passes {
                        for layer in layers {
                            let logical_step = steps.len();
                            steps.push(ExpandedStep {
                                logical_step,
                                kv_key: KvSlotKey {
                                    layer_id: layer.layer_id,
                                    loop_pass: pass,
                                },
                                mixer: layer.mixer,
                                moe: layer.moe,
                                cross_pass_gate: *cross_pass_gate && pass > 0,
                            });
                        }
                    }
                }
            }
        }
        steps
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorTier {
    Vram {
        device_offset: u64,
        bytes: usize,
    },
    PinnedRam {
        host_offset: u64,
        bytes: usize,
    },
    NvmeExtent {
        drive_id: u8,
        offset: u64,
        bytes: usize,
    },
}

pub trait TensorStore {
    fn tier_of(&self, tensor_id: u64) -> Option<&TensorTier>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_inkling2_mini_looped_schedule() {
        let make_layers = |range: std::ops::Range<usize>| -> Vec<LayerSpec> {
            range
                .map(|id| LayerSpec {
                    layer_id: id,
                    mixer: if id % 6 == 5 {
                        MixerKind::FullAttn
                    } else {
                        MixerKind::SlidingWindowAttn(1024)
                    },
                    moe: Some(MoeSpec {
                        top_k: 8,
                        num_experts: 128,
                    }),
                })
                .collect()
        };

        let graph = ExecutionGraph {
            stages: vec![
                Stage::Dense(make_layers(0..6)),
                Stage::Looped {
                    layers: make_layers(6..18),
                    passes: 3,
                    cross_pass_gate: true,
                },
                Stage::Dense(make_layers(18..24)),
            ],
        };

        let steps = graph.expand_steps();
        assert_eq!(steps.len(), 48);
        assert_eq!(
            steps[6].kv_key,
            KvSlotKey {
                layer_id: 6,
                loop_pass: 0
            }
        );
        assert!(!steps[6].cross_pass_gate);
        assert_eq!(
            steps[18].kv_key,
            KvSlotKey {
                layer_id: 6,
                loop_pass: 1
            }
        );
        assert!(steps[18].cross_pass_gate);
        assert_eq!(
            steps[47].kv_key,
            KvSlotKey {
                layer_id: 23,
                loop_pass: 0
            }
        );
    }
}
