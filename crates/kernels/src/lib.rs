pub const GATE_KERNELS_GFX1201_HSACO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gate_kernels_gfx1201.hsaco"));

pub const GATE_KERNELS_GFX942_HSACO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/gate_kernels_gfx942.hsaco"));

pub const INFER_KERNELS_GFX1201_HSACO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/infer_kernels_gfx1201.hsaco"));

pub const INFER_KERNELS_GFX942_HSACO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/infer_kernels_gfx942.hsaco"));

pub fn gate_hsaco_for_arch(gcn_arch: &str) -> Option<&'static [u8]> {
    let base = gcn_arch.split(':').next().unwrap_or(gcn_arch);
    match base {
        "gfx1200" | "gfx1201" => Some(GATE_KERNELS_GFX1201_HSACO),
        "gfx942" => Some(GATE_KERNELS_GFX942_HSACO),
        _ => None,
    }
}

pub fn infer_hsaco_for_arch(gcn_arch: &str) -> Option<&'static [u8]> {
    let base = gcn_arch.split(':').next().unwrap_or(gcn_arch);
    match base {
        "gfx1200" | "gfx1201" => Some(INFER_KERNELS_GFX1201_HSACO),
        "gfx942" => Some(INFER_KERNELS_GFX942_HSACO),
        _ => None,
    }
}

pub mod names {
    pub const SOAK_TOUCH: &str = "soak_touch";
    pub const STREAM_BW_DEFAULT: &str = "stream_bw_default";
    pub const STREAM_BW_NT: &str = "stream_bw_nt";
    pub const STREAM_BW_LU: &str = "stream_bw_lu";
    pub const L3_PROBE_HT: &str = "l3_probe_ht";
    pub const WMMA_BENCH_F16: &str = "wmma_bench_f16";
    pub const WMMA_BENCH_FP8: &str = "wmma_bench_fp8";
    pub const WMMA_BENCH_IU4: &str = "wmma_bench_iu4";
    pub const SWMMAC_BENCH_F16: &str = "swmmac_bench_f16";
    pub const SWMMAC_BENCH_FP8: &str = "swmmac_bench_fp8";
    pub const MFMA_BENCH_F16: &str = "mfma_bench_f16";
    pub const MFMA_BENCH_FP8: &str = "mfma_bench_fp8";
    pub const MFMA_BENCH_I8: &str = "mfma_bench_i8";
    pub const LUT_BENCH_PERMLANE: &str = "lut_bench_permlane";
    pub const LUT_BENCH_LDS: &str = "lut_bench_lds";
    pub const BITCOS_BENCH: &str = "bitcos_bench";
}

pub mod infer_names {
    pub const EMBED_LOOKUP_F32: &str = "embed_lookup_f32";
    pub const EMBED_LOOKUP_F16: &str = "embed_lookup_f16";
    pub const EMBED_LOOKUP_Q8_0: &str = "embed_lookup_q8_0";
    pub const EMBED_LOOKUP_Q4_K: &str = "embed_lookup_q4_k";
    pub const EMBED_LOOKUP_Q5_K: &str = "embed_lookup_q5_k";
    pub const EMBED_LOOKUP_Q6_K: &str = "embed_lookup_q6_k";
    pub const RMSNORM_F32: &str = "rmsnorm_f32";
    pub const QK_RMSNORM_F32: &str = "qk_rmsnorm_f32";
    pub const LINEAR_F32: &str = "linear_f32";
    pub const LINEAR_F16: &str = "linear_f16";
    pub const LINEAR_Q5_0: &str = "linear_q5_0";
    pub const LINEAR_Q8_0: &str = "linear_q8_0";
    pub const LINEAR_Q4_K: &str = "linear_q4_k";
    pub const LINEAR_Q5_K: &str = "linear_q5_k";
    pub const LINEAR_Q6_K: &str = "linear_q6_k";
    pub const LINEAR_BF16: &str = "linear_bf16";
    pub const LINEAR_NVFP4: &str = "linear_nvfp4";
    pub const LINEAR_IQ4NL: &str = "linear_iq4nl";
    pub const LINEAR_IQ2XS: &str = "linear_iq2_xs";
    pub const LINEAR_IQ2S: &str = "linear_iq2_s";
    pub const LINEAR_IQ3XXS: &str = "linear_iq3_xxs";
    pub const LINEAR_IQ3S: &str = "linear_iq3_s";
    pub const LINEAR_Q3_K: &str = "linear_q3_k";
    pub const ROPE_NEOX_F32: &str = "rope_neox_f32";
    pub const KV_CACHE_APPEND_F32: &str = "kv_cache_append_f32";
    pub const KV_CACHE_APPEND_F16: &str = "kv_cache_append_f16";
    pub const KV_CACHE_APPEND_FP8: &str = "kv_cache_append_fp8";
    pub const QK_NORM_ROPE_KV_F32: &str = "qk_norm_rope_kv_f32";
    pub const QK_NORM_ROPE_KV_F16: &str = "qk_norm_rope_kv_f16";
    pub const QK_NORM_ROPE_KV_FP8: &str = "qk_norm_rope_kv_fp8";
    pub const INKLING2_ATTN_DECODE_F32: &str = "inkling2_attn_decode_f32";
    pub const INKLING2_CONV4_F32: &str = "inkling2_conv4_f32";
    pub const INKLING2_HEAD_CLIP_F32: &str = "inkling2_head_clip_f32";
    pub const INKLING2_HEAD_RMSNORM_F32: &str = "inkling2_head_rmsnorm_f32";
    pub const INKLING2_SIGMOID_F32: &str = "inkling2_sigmoid_f32";
    pub const INKLING2_SOFTCAP_F32: &str = "inkling2_softcap_f32";
    pub const INKLING2_ROUTER_TOPK_F32: &str = "inkling2_router_topk_f32";
    pub const INKLING2_MOE_BUCKET_U32: &str = "inkling2_moe_bucket_u32";
    pub const INKLING2_MOE_REDUCE_F32: &str = "inkling2_moe_reduce_f32";
    pub const INKLING2_PREP_F32: &str = "inkling2_prep_f32";
    pub const INKLING2_SWIGLU_CAPPED_F32: &str = "inkling2_swiglu_capped_f32";
    pub const MOE_GEMV_IQ4NL: &str = "moe_gemv_iq4nl";
    pub const MOE_GEMV_IQ2_XS: &str = "moe_gemv_iq2_xs";
    pub const MOE_GEMV_IQ2_S: &str = "moe_gemv_iq2_s";
    pub const MOE_GEMV_IQ3_XXS: &str = "moe_gemv_iq3_xxs";
    pub const MOE_GEMV_IQ3_S: &str = "moe_gemv_iq3_s";
    pub const MOE_GEMV_Q3_K: &str = "moe_gemv_q3_k";
    pub const MOE_GEMV_NVFP4: &str = "moe_gemv_nvfp4";
    pub const INKLING2_CONV4_KV_F32: &str = "inkling2_conv4_kv_f32";
    pub const INKLING2_KV_FINALIZE_F32: &str = "inkling2_kv_finalize_f32";
    pub const INKLING2_MSG_GATE_F32: &str = "inkling2_msg_gate_f32";
    pub const INKLING2_MSG_GATE_Z_F32: &str = "inkling2_msg_gate_z_f32";
    pub const INKLING2_MSG_GATE_Z4_F32: &str = "inkling2_msg_gate_z4_f32";
    pub const INKLING2_MSG_GATE_APPLY4_F32: &str = "inkling2_msg_gate_apply4_f32";
    pub const INKLING2_MSG_GATE_APPLY_F32: &str = "inkling2_msg_gate_apply_f32";
    pub const INKLING2_Q_PREP_F32: &str = "inkling2_q_prep_f32";
    pub const INKLING2_REL_PREP_F32: &str = "inkling2_rel_prep_f32";
    pub const INKLING2_CONV4_DYN_F32: &str = "inkling2_conv4_dyn_f32";
    pub const INKLING2_REL_BIAS_F32: &str = "inkling2_rel_bias_f32";
    pub const INKLING2_ATTN_DECODE_RING_F32: &str = "inkling2_attn_decode_ring_f32";
    pub const INKLING2_MUL_SIGMOID_F32: &str = "inkling2_mul_sigmoid_f32";
    pub const INKLING2_Q_PREP_CHUNK_F32: &str = "inkling2_q_prep_chunk_f32";
    pub const INKLING2_REL_PREP_CHUNK_F32: &str = "inkling2_rel_prep_chunk_f32";
    pub const INKLING2_CONV4_CHUNK_F32: &str = "inkling2_conv4_chunk_f32";
    pub const INKLING2_CONV4_DYN_CHUNK_F32: &str = "inkling2_conv4_dyn_chunk_f32";
    pub const INKLING2_HEAD_CLIP_CHUNK_F32: &str = "inkling2_head_clip_chunk_f32";
    pub const INKLING2_HEAD_RMSNORM_CHUNK_F32: &str = "inkling2_head_rmsnorm_chunk_f32";
    pub const INKLING2_REL_BIAS_CHUNK_F32: &str = "inkling2_rel_bias_chunk_f32";
    pub const INKLING2_ATTN_DECODE_RING_CHUNK_F32: &str = "inkling2_attn_decode_ring_chunk_f32";
    pub const INKLING2_MUL_SIGMOID_CHUNK_F32: &str = "inkling2_mul_sigmoid_chunk_f32";
    pub const INKLING2_KV_APPEND_RING_CHUNK: &str = "inkling2_kv_append_ring_chunk";
    pub const INKLING2_BLOCK_ATTN_F32: &str = "inkling2_block_attn_f32";
    pub const INKLING2_MOE_REDUCE_POSTCONV_F32: &str = "inkling2_moe_reduce_postconv_f32";
    pub const INKLING2_ATTN_DECODE_RING_SPLIT_F32: &str = "inkling2_attn_decode_ring_split_f32";
    pub const INKLING2_ATTN_MERGE_F32: &str = "inkling2_attn_merge_f32";
    pub const INKLING2_RMSNORM_SLOTS_F32: &str = "inkling2_rmsnorm_slots_f32";
    pub const MOE_GATE_UP_NVFP4: &str = "moe_gate_up_nvfp4";
    pub const MOE_DOWN_NVFP4: &str = "moe_down_nvfp4";
    pub const GATED_DELTA_NET_STEP_F32: &str = "gated_delta_net_step_f32";
    pub const GQA_ATTN_F32: &str = "gqa_attn_f32";
    pub const GQA_ATTN_F16: &str = "gqa_attn_f16";
    pub const GQA_ATTN_FP8: &str = "gqa_attn_fp8";
    pub const SILU_MUL_F32: &str = "silu_mul_f32";
    pub const ADD_INPLACE_F32: &str = "add_inplace_f32";
    pub const ADD_RMSNORM_F32: &str = "add_rmsnorm_f32";
    pub const DECODE_ADVANCE_U32: &str = "decode_advance_u32";
    pub const ARGMAX_STAGE1_F32: &str = "argmax_stage1_f32";
    pub const ARGMAX_STAGE2_F32: &str = "argmax_stage2_f32";
    pub const GEMV_F16_F32: &str = "gemv_f16_f32";
    pub const GEMV_Q5_0_F32: &str = "gemv_q5_0_f32";
    pub const GEMV_Q8_0_F32: &str = "gemv_q8_0_f32";
    pub const GEMV_Q4_K_F32: &str = "gemv_q4_k_f32";
    pub const GEMV_Q4_K_R4_F32: &str = "gemv_q4_k_r4_f32";
    pub const GEMV_Q4_K_R8_F32: &str = "gemv_q4_k_r8_f32";
    pub const GEMV_Q4_K_GATE_UP_SILU_F32: &str = "gemv_q4_k_gate_up_silu_f32";
    pub const QUANTIZE_Q8_1_F32: &str = "quantize_q8_1_f32";
    pub const GEMV_Q4_K_Q8_1_F32: &str = "gemv_q4_k_q8_1_f32";
    pub const GEMV_Q4_K_GATE_UP_SILU_Q8_1_F32: &str = "gemv_q4_k_gate_up_silu_q8_1_f32";
    pub const GEMV_Q6_K_F32: &str = "gemv_q6_k_f32";
    /// Not a kernel yet: the NVFP4 expert path uses `linear_nvfp4`.
    pub const WMMA_PROBE_F16: &str = "wmma_probe_f16";
    pub const WMMA_PROBE_FP8: &str = "wmma_probe_fp8";
    pub const GEMM_WMMA_F16: &str = "gemm_wmma_f16";
    pub const GEMM_WMMA_Q5_0: &str = "gemm_wmma_q5_0";
    pub const GEMM_WMMA_Q8_0: &str = "gemm_wmma_q8_0";
    pub const GEMM_WMMA_Q4_K: &str = "gemm_wmma_q4_k";
    pub const GEMM_WMMA_Q4_K_FP8: &str = "gemm_wmma_q4_k_fp8";
    pub const GEMM_WMMA_Q6_K: &str = "gemm_wmma_q6_k";
    pub const GEMM_WMMA_NARROW_F16: &str = "gemm_wmma_narrow_f16";
    pub const GEMM_WMMA_NARROW_Q5_0: &str = "gemm_wmma_narrow_q5_0";
    pub const GEMM_WMMA_NARROW_Q8_0: &str = "gemm_wmma_narrow_q8_0";
    pub const GEMM_WMMA_NARROW_Q4_K: &str = "gemm_wmma_narrow_q4_k";
    pub const GEMM_WMMA_NARROW_Q4_K_FP8: &str = "gemm_wmma_narrow_q4_k_fp8";
    pub const GEMM_WMMA_NARROW_Q6_K: &str = "gemm_wmma_narrow_q6_k";
}

#[cfg(test)]
mod tests {
    use super::{
        GATE_KERNELS_GFX942_HSACO, GATE_KERNELS_GFX1201_HSACO, INFER_KERNELS_GFX942_HSACO,
        INFER_KERNELS_GFX1201_HSACO,
    };
    use std::fs;
    use std::process::Command;

    fn disasm(hsaco: &[u8], mcpu: &str, tag: &str) -> String {
        let tmp = std::env::temp_dir().join(format!(
            "scoria_isa_{}_{}_{}.hsaco",
            tag,
            mcpu,
            std::process::id()
        ));
        fs::write(&tmp, hsaco).expect("write hsaco temp");
        let output = Command::new("/opt/rocm/lib/llvm/bin/llvm-objdump")
            .args(["-d", &format!("--mcpu={mcpu}")])
            .arg(&tmp)
            .output()
            .expect("run llvm-objdump");
        let _ = fs::remove_file(&tmp);
        assert!(
            output.status.success(),
            "llvm-objdump ({mcpu}) failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }

    #[test]
    fn verify_gfx1201_isa_emission() {
        let asm = disasm(GATE_KERNELS_GFX1201_HSACO, "gfx1201", "rdna4");
        let required = [
            "v_wmma_f32_16x16x16_f16",
            "v_wmma_f32_16x16x16_fp8_fp8",
            "v_wmma_i32_16x16x32_iu4",
            "v_swmmac_f32_16x16x32_f16",
            "v_swmmac_f32_16x16x32_fp8_fp8",
            "v_permlane16_var_b32",
            "th:TH_LOAD_NT",
            "th:TH_LOAD_HT",
            "th:TH_LOAD_LU",
            "s_wait_loadcnt",
            "v_bcnt_u32_b32",
        ];
        for mnem in required {
            assert!(
                asm.contains(mnem),
                "expected gfx1201 mnemonic `{mnem}` not emitted"
            );
        }
    }

    #[test]
    fn verify_gfx942_cdna_isa_emission() {
        let asm = disasm(GATE_KERNELS_GFX942_HSACO, "gfx942", "cdna3");
        let required = [
            "v_mfma_f32_16x16x16_f16",
            "v_mfma_f32_16x16x32_fp8_fp8",
            "v_mfma_i32_16x16x32_i8",
            "ds_bpermute_b32",
            "global_load_dwordx4",
            "v_bcnt_u32_b32",
        ];
        for mnem in required {
            assert!(
                asm.contains(mnem),
                "expected gfx942 mnemonic `{mnem}` not emitted"
            );
        }
    }

    #[test]
    fn verify_infer_gfx1201_isa() {
        let asm = disasm(INFER_KERNELS_GFX1201_HSACO, "gfx1201", "infer_rdna4");
        for sym in [
            "rmsnorm_f32",
            "qk_rmsnorm_f32",
            "embed_lookup_q5_k",
            "embed_lookup_q6_k",
            "decode_advance_u32",
            "linear_q5_0",
            "linear_q5_k",
            "linear_bf16",
            "inkling2_router_topk_f32",
            "inkling2_moe_bucket_u32",
            "inkling2_moe_reduce_f32",
            "inkling2_prep_f32",
            "inkling2_swiglu_capped_f32",
            "moe_gemv_iq4nl",
            "moe_gemv_iq2_xs",
            "moe_gemv_iq2_s",
            "moe_gemv_iq3_xxs",
            "moe_gemv_iq3_s",
            "moe_gemv_q3_k",
            "moe_gemv_nvfp4",
            "inkling2_conv4_kv_f32",
            "inkling2_kv_finalize_f32",
            "inkling2_msg_gate_f32",
            "inkling2_msg_gate_z_f32",
            "inkling2_msg_gate_z4_f32",
            "inkling2_msg_gate_apply4_f32",
            "inkling2_msg_gate_apply_f32",
            "inkling2_q_prep_f32",
            "inkling2_rel_prep_f32",
            "inkling2_conv4_dyn_f32",
            "inkling2_rel_bias_f32",
            "inkling2_attn_decode_ring_f32",
            "inkling2_mul_sigmoid_f32",
            "inkling2_q_prep_chunk_f32",
            "inkling2_rel_prep_chunk_f32",
            "inkling2_conv4_chunk_f32",
            "inkling2_conv4_dyn_chunk_f32",
            "inkling2_head_clip_chunk_f32",
            "inkling2_head_rmsnorm_chunk_f32",
            "inkling2_rel_bias_chunk_f32",
            "inkling2_attn_decode_ring_chunk_f32",
            "inkling2_mul_sigmoid_chunk_f32",
            "inkling2_kv_append_ring_chunk",
            "inkling2_block_attn_f32",
            "inkling2_moe_reduce_postconv_f32",
            "inkling2_attn_decode_ring_split_f32",
            "inkling2_attn_merge_f32",
            "inkling2_rmsnorm_slots_f32",
            "moe_gate_up_nvfp4",
            "moe_down_nvfp4",
            "linear_q4_k",
            "linear_q6_k",
            "linear_iq2_xs",
            "linear_iq2_s",
            "linear_iq3_s",
            "linear_q3_k",
            "gemv_q4_k_r4_f32",
            "gemv_q4_k_r8_f32",
            "gemv_q4_k_q8_1_f32",
            "v_dot4_i32_iu8",
            "gqa_attn_f32",
            "gqa_attn_f16",
            "gqa_attn_fp8",
            "qk_norm_rope_kv_fp8",
            "kv_cache_append_fp8",
            "gated_delta_net_step_f32",
            "gemm_wmma_q4_k",
            "gemm_wmma_q4_k_fp8",
            "gemm_wmma_narrow_q4_k",
            "gemm_wmma_narrow_q4_k_fp8",
            "v_wmma_f32_16x16x16_f16",
            "v_wmma_f32_16x16x16_fp8_fp8",
            "v_cvt_pk_fp8_f32",
            "v_cvt_pk_f32_fp8",
            "v_add_f32_dpp",
            "v_permlanex16_b32",
        ] {
            assert!(asm.contains(sym), "missing symbol `{sym}` in gfx1201 asm");
        }
        for banned in [
            "ds_load_tr",
            "v_bitop3_b32",
            "v_cvt_pk_f16_fp8",
            "v_wmma_scale_",
        ] {
            assert!(
                !asm.contains(banned),
                "banned gfx1201 mnemonic `{banned}` emitted"
            );
        }
    }

    #[test]
    fn verify_infer_gfx942_isa() {
        let asm = disasm(INFER_KERNELS_GFX942_HSACO, "gfx942", "infer_cdna3");
        for sym in [
            "rmsnorm_f32",
            "qk_rmsnorm_f32",
            "embed_lookup_q5_k",
            "embed_lookup_q6_k",
            "decode_advance_u32",
            "linear_q5_0",
            "linear_q4_k",
            "linear_q6_k",
            "linear_iq2_xs",
            "linear_iq2_s",
            "linear_iq3_s",
            "linear_q3_k",
            "gemv_q4_k_r4_f32",
            "gqa_attn_f32",
            "gqa_attn_f16",
            "gqa_attn_fp8",
            "qk_norm_rope_kv_fp8",
            "kv_cache_append_fp8",
            "gated_delta_net_step_f32",
        ] {
            assert!(asm.contains(sym), "missing symbol `{sym}` in gfx942 asm");
        }
    }

    #[test]
    fn verify_zero_spills_and_vgpr_budgets() {
        let read_notes = |hsaco: &[u8], tag: &str| -> Vec<(String, u32, u32, u32)> {
            let tmp = std::env::temp_dir().join(format!(
                "scoria_notes_{}_{}.hsaco",
                tag,
                std::process::id()
            ));
            fs::write(&tmp, hsaco).expect("write hsaco temp");
            let output = Command::new("/opt/rocm/lib/llvm/bin/llvm-readelf")
                .args(["--notes"])
                .arg(&tmp)
                .output()
                .expect("run llvm-readelf");
            let _ = fs::remove_file(&tmp);
            assert!(
                output.status.success(),
                "llvm-readelf failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let txt = String::from_utf8_lossy(&output.stdout);
            let mut rows = Vec::new();
            for blk in txt.split("\n  - .").skip(1) {
                let mut name = None;
                let mut vgpr = 0u32;
                let mut vsp = 0u32;
                let mut ssp = 0u32;
                for line in blk.lines() {
                    let t = line.trim();
                    if let Some(v) = t.strip_prefix(".name:") {
                        name = Some(v.trim().to_string());
                    } else if let Some(v) = t.strip_prefix(".vgpr_count:") {
                        vgpr = v.trim().parse().unwrap_or(0);
                    } else if let Some(v) = t.strip_prefix(".vgpr_spill_count:") {
                        vsp = v.trim().parse().unwrap_or(0);
                    } else if let Some(v) = t.strip_prefix(".sgpr_spill_count:") {
                        ssp = v.trim().parse().unwrap_or(0);
                    }
                }
                if let Some(n) = name {
                    rows.push((n, vgpr, vsp, ssp));
                }
            }
            assert!(!rows.is_empty(), "parsed zero kernel notes for {tag}");
            rows
        };

        for (hsaco, tag) in [
            (GATE_KERNELS_GFX1201_HSACO, "gate_gfx1201"),
            (GATE_KERNELS_GFX942_HSACO, "gate_gfx942"),
            (INFER_KERNELS_GFX1201_HSACO, "infer_gfx1201"),
            (INFER_KERNELS_GFX942_HSACO, "infer_gfx942"),
        ] {
            for (name, vgpr, vsp, ssp) in read_notes(hsaco, tag) {
                assert_eq!(
                    vsp, 0,
                    "{tag}::{name} spilled {vsp} VGPRs (vgpr_count={vgpr})"
                );
                assert_eq!(
                    ssp, 0,
                    "{tag}::{name} spilled {ssp} SGPRs (vgpr_count={vgpr})"
                );
            }
        }

        let infer_1201 = read_notes(INFER_KERNELS_GFX1201_HSACO, "infer_gfx1201_budget");
        for &(sym, max_vgpr) in &[
            ("gemv_q6_k_f32", 48u32),
            ("gemv_q4_k_q8_1_f32", 72u32),
            ("gemm_wmma_q4_k", 128u32),
            // LDS (29,184 B) caps gfx1201 at 4 WGs/WGP (8 waves/SIMD32), where 1536
            // VGPRs/SIMD32 allows up to 192 VGPRs/wave at full occupancy with 0 spills.
            ("gemm_wmma_q4_k_fp8", 176u32),
            ("gemm_wmma_narrow_q4_k_fp8", 96u32),
            ("gqa_attn_fp8", 64u32),
            ("gated_delta_net_step_f32", 48u32),
            ("gemv_q4_k_r4_f32", 96u32),
            ("gemv_q4_k_gate_up_silu_f32", 96u32),
            ("linear_nvfp4", 96u32),
            ("linear_iq4nl", 72u32),
            ("linear_q5_k", 96u32),
            ("linear_bf16", 48u32),
            ("moe_gate_up_nvfp4", 128u32),
            ("moe_down_nvfp4", 96u32),
            ("inkling2_router_topk_f32", 48u32),
            ("inkling2_prep_f32", 40u32),
            ("inkling2_swiglu_capped_f32", 32u32),
            // One codec per instantiation: as a runtime switch the union of all seven needed
            // 152 VGPRs, so the arms are templates. These decode the same blocks as the
            // pre-existing `linear_*` kernels for these formats (measured: iq2_xs 80,
            // iq2_s 98, iq3_xxs 69, iq3_s 72, q3_k 128), which is why the ceiling follows
            // the format rather than the 96-VGPR fused-GEMV budget; 0 spills is the invariant.
            ("moe_gemv_iq4nl", 64u32),
            ("moe_gemv_iq2_xs", 104u32),
            ("moe_gemv_iq2_s", 104u32),
            ("moe_gemv_iq3_xxs", 96u32),
            ("moe_gemv_iq3_s", 80u32),
            ("moe_gemv_q3_k", 128u32),
            ("moe_gemv_nvfp4", 56u32),
            ("inkling2_conv4_kv_f32", 32u32),
            ("inkling2_kv_finalize_f32", 32u32),
            ("inkling2_msg_gate_f32", 40u32),
            ("inkling2_msg_gate_z_f32", 40u32),
            ("inkling2_msg_gate_z4_f32", 40u32),
            ("inkling2_msg_gate_apply4_f32", 32u32),
            ("inkling2_msg_gate_apply_f32", 32u32),
            ("inkling2_q_prep_f32", 32u32),
            ("inkling2_rel_prep_f32", 24u32),
            ("inkling2_conv4_dyn_f32", 32u32),
            ("inkling2_rel_bias_f32", 32u32),
            ("inkling2_attn_decode_ring_f32", 48u32),
            ("inkling2_mul_sigmoid_f32", 16u32),
            ("inkling2_q_prep_chunk_f32", 96u32),
            ("inkling2_rel_prep_chunk_f32", 96u32),
            ("inkling2_conv4_chunk_f32", 96u32),
            ("inkling2_conv4_dyn_chunk_f32", 96u32),
            ("inkling2_head_clip_chunk_f32", 96u32),
            ("inkling2_head_rmsnorm_chunk_f32", 96u32),
            ("inkling2_rel_bias_chunk_f32", 96u32),
            ("inkling2_attn_decode_ring_chunk_f32", 96u32),
            ("inkling2_mul_sigmoid_chunk_f32", 96u32),
            ("inkling2_kv_append_ring_chunk", 24u32),
            ("inkling2_block_attn_f32", 40u32),
            ("inkling2_moe_reduce_postconv_f32", 32u32),
            ("inkling2_attn_decode_ring_split_f32", 48u32),
            ("inkling2_attn_merge_f32", 40u32),
        ] {
            let (_, vgpr, _, _) = infer_1201
                .iter()
                .find(|(n, _, _, _)| n == sym)
                .unwrap_or_else(|| panic!("missing {sym} in infer_gfx1201 notes"));
            assert!(
                *vgpr <= max_vgpr,
                "{sym} VGPR count regressed: {vgpr} > budget {max_vgpr}"
            );
        }
    }
}
