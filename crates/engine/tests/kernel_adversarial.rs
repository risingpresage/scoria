use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use scoria_engine::EngineContext;
use scoria_gguf::dequant::{dequant_row, f16_to_f32};
use scoria_gguf::{GgmlType, GgufFile};
use scoria_hip_rt::{DeviceBuf, HipEvent, HipStream, KernelHandle};
use scoria_kernels::names;

const GUARD_BYTES: usize = 4096;
const GUARD_MAGIC: u32 = 0xDEAD_BEEF;

struct GuardedDeviceBuf {
    inner: DeviceBuf,
    active_bytes: usize,
    trailing_offset: usize,
}

impl GuardedDeviceBuf {
    fn alloc(active_bytes: usize) -> Self {
        let trailing_offset = GUARD_BYTES + active_bytes;
        let total_bytes = trailing_offset + GUARD_BYTES;
        let mut inner = DeviceBuf::alloc(total_bytes).expect("GuardedDeviceBuf::alloc");
        let canary = vec![GUARD_MAGIC; GUARD_BYTES / 4];
        inner
            .copy_from_host_at(0, to_bytes(&canary))
            .expect("write leading guard");
        inner
            .copy_from_host_at(trailing_offset, to_bytes(&canary))
            .expect("write trailing guard");
        Self {
            inner,
            active_bytes,
            trailing_offset,
        }
    }

    fn as_ptr(&self) -> *mut c_void {
        unsafe { (self.inner.as_ptr() as *mut u8).add(GUARD_BYTES) as *mut c_void }
    }

    fn copy_from_host(&mut self, src: &[u8]) {
        assert_eq!(src.len(), self.active_bytes);
        if !src.is_empty() {
            self.inner
                .copy_from_host_at(GUARD_BYTES, src)
                .expect("GuardedDeviceBuf::copy_from_host");
        }
    }

    fn copy_to_host(&self, dst: &mut [u8]) {
        assert_eq!(dst.len(), self.active_bytes);
        if !dst.is_empty() {
            self.inner
                .copy_to_host_at(GUARD_BYTES, dst)
                .expect("GuardedDeviceBuf::copy_to_host");
        }
    }

    fn assert_guards_intact(&self, ctx_label: &str) {
        let mut front = vec![0u32; GUARD_BYTES / 4];
        let mut back = vec![0u32; GUARD_BYTES / 4];
        self.inner
            .copy_to_host_at(0, to_bytes_mut(&mut front))
            .expect("read leading guard");
        self.inner
            .copy_to_host_at(self.trailing_offset, to_bytes_mut(&mut back))
            .expect("read trailing guard");
        for (i, &w) in front.iter().enumerate() {
            assert_eq!(
                w, GUARD_MAGIC,
                "{ctx_label}: leading guard corrupted at word {i}: {w:#x}"
            );
        }
        for (i, &w) in back.iter().enumerate() {
            assert_eq!(
                w, GUARD_MAGIC,
                "{ctx_label}: trailing guard corrupted at word {i}: {w:#x}"
            );
        }
    }
}

fn to_bytes<T>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn to_bytes_mut<T>(slice: &mut [T]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, std::mem::size_of_val(slice))
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00
        };
    }
    let exp_f16 = exp - 127 + 15;
    if exp_f16 >= 31 {
        return sign | 0x7c00;
    }
    if exp_f16 <= 0 {
        if exp_f16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - exp_f16);
        return sign | ((m + 1) >> 1) as u16;
    }
    let half_mant = (mant + 0x1000) >> 13;
    if (half_mant & 0x0400) != 0 {
        return sign | (((exp_f16 + 1) as u16) << 10);
    }
    sign | ((exp_f16 as u16) << 10) | (half_mant as u16)
}

fn round_f16(v: f32) -> f32 {
    f16_to_f32(f32_to_f16_bits(v))
}

enum ArgVal {
    Ptr(*mut c_void),
    U32(u32),
    F32(f32),
}

impl ArgVal {
    fn as_ptr(&mut self) -> *mut c_void {
        match self {
            ArgVal::Ptr(p) => (p as *mut *mut c_void) as *mut c_void,
            ArgVal::U32(u) => (u as *mut u32) as *mut c_void,
            ArgVal::F32(f) => (f as *mut f32) as *mut c_void,
        }
    }
}

fn launch(
    ctx: &EngineContext,
    stream: &HipStream,
    handle: KernelHandle,
    grid: [u32; 3],
    block: [u32; 3],
    mut args: Vec<ArgVal>,
) {
    let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(|a| a.as_ptr()).collect();
    unsafe {
        ctx.infer_module
            .launch_handle(handle, grid, block, 0, stream, &mut ptrs)
            .expect("kernel launch failed");
    }
}

fn launch_smem(
    ctx: &EngineContext,
    stream: &HipStream,
    handle: KernelHandle,
    grid: [u32; 3],
    block: [u32; 3],
    smem: u32,
    mut args: Vec<ArgVal>,
) {
    let mut ptrs: Vec<*mut c_void> = args.iter_mut().map(|a| a.as_ptr()).collect();
    unsafe {
        ctx.infer_module
            .launch_handle(handle, grid, block, smem, stream, &mut ptrs)
            .expect("kernel launch failed");
    }
}

#[test]
fn adversarial_gqa_attn_f16_fallback_and_fast_paths() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    for &(head_dim, kv_len, m) in &[
        (32usize, 1usize, 1usize),
        (32usize, 17usize, 2usize),
        (96usize, 1usize, 1usize),
        (96usize, 17usize, 2usize),
        (128usize, 17usize, 2usize),
    ] {
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let start_pos = kv_len - 1;
        let total_kv = start_pos + m;

        let q: Vec<f32> = (0..m * n_heads * head_dim)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let k_f16_bits: Vec<u16> = (0..total_kv * n_kv_heads * head_dim)
            .map(|i| f32_to_f16_bits((((i * 7 + 3) % 23) as f32 - 11.0) * 0.06))
            .collect();
        let v_f16_bits: Vec<u16> = (0..total_kv * n_kv_heads * head_dim)
            .map(|i| f32_to_f16_bits((((i * 11 + 1) % 31) as f32 - 15.0) * 0.04))
            .collect();

        // CPU reference using FP16-rounded K and V
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let kv_group = n_heads / n_kv_heads;
        let mut cpu_out = vec![0.0f32; m * n_heads * head_dim];
        for tok in 0..m {
            let valid_kv = start_pos + tok + 1;
            for h in 0..n_heads {
                let kvh = h / kv_group;
                let q_slice =
                    &q[(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(valid_kv);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..valid_kv {
                    let k_off = (t * n_kv_heads + kvh) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_slice[d] * f16_to_f32(k_f16_bits[k_off + d]);
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut l_sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    l_sum += *s;
                }
                let out_slice = &mut cpu_out
                    [(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    let v_off = (t * n_kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        out_slice[d] += (w / l_sum) * f16_to_f32(v_f16_bits[v_off + d]);
                    }
                }
            }
        }

        let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_k = DeviceBuf::alloc(k_f16_bits.len() * 2).unwrap();
        let mut d_v = DeviceBuf::alloc(v_f16_bits.len() * 2).unwrap();
        let d_out = GuardedDeviceBuf::alloc(cpu_out.len() * 4);
        let mut d_pos = DeviceBuf::alloc(4).unwrap();
        d_q.copy_from_host(to_bytes(&q)).unwrap();
        d_k.copy_from_host(to_bytes(&k_f16_bits)).unwrap();
        d_v.copy_from_host(to_bytes(&v_f16_bits)).unwrap();
        d_pos
            .copy_from_host(&(start_pos as u32).to_le_bytes())
            .unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.gqa_attn_f16,
            [n_heads as u32, m as u32, 1],
            [ctx.wave_size * 4, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_k.as_ptr()),
                ArgVal::Ptr(d_v.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_out.assert_guards_intact(&format!(
            "gqa_attn_f16 head_dim={head_dim} kv_len={kv_len} m={m}"
        ));
        let mut gpu_out = vec![0.0f32; cpu_out.len()];
        d_out.copy_to_host(to_bytes_mut(&mut gpu_out));
        let max_diff = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "gqa_attn_f16 parity failed for head_dim={head_dim} kv_len={kv_len} m={m}: max_diff={max_diff}"
        );
    }
}

#[test]
fn adversarial_argmax_sentinels_ties_and_stage2_loop() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let run_argmax = |vals: &[f32], grid_x: u32| -> u32 {
        let mut d_vals = DeviceBuf::alloc(vals.len() * 4).unwrap();
        let d_s1_v = DeviceBuf::alloc(grid_x as usize * 4).unwrap();
        let d_s1_i = DeviceBuf::alloc(grid_x as usize * 4).unwrap();
        let d_out = DeviceBuf::alloc(4).unwrap();
        d_vals.copy_from_host(to_bytes(vals)).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.argmax_stage1_f32,
            [grid_x, 1, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_vals.as_ptr()),
                ArgVal::Ptr(d_s1_v.as_ptr()),
                ArgVal::Ptr(d_s1_i.as_ptr()),
                ArgVal::U32(vals.len() as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.argmax_stage2_f32,
            [1, 1, 1],
            [64, 1, 1],
            vec![
                ArgVal::Ptr(d_s1_v.as_ptr()),
                ArgVal::Ptr(d_s1_i.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::U32(grid_x),
            ],
        );
        stream.synchronize().unwrap();
        let mut out = [0u32; 1];
        d_out.copy_to_host(to_bytes_mut(&mut out)).unwrap();
        out[0]
    };

    // 1. All -INFINITY -> index 0 must win
    let all_neginf = vec![f32::NEG_INFINITY; 300];
    assert_eq!(run_argmax(&all_neginf, 16), 0);

    // 2. All -3e38 except last index at -2e38 (below old -1e38 sentinel)
    let mut below_sentinel = vec![-3.0e38f32; 515];
    below_sentinel[514] = -2.0e38f32;
    assert_eq!(run_argmax(&below_sentinel, 32), 514);

    // 3. Equal-value ties -> lowest index wins
    let mut ties = vec![-5.0f32; 513];
    ties[7] = 42.0;
    ties[257] = 42.0;
    ties[512] = 42.0;
    assert_eq!(run_argmax(&ties, 16), 7);

    // 4. Direct stage2 with count = 130 > blockDim.x (64)
    let s2_vals: Vec<f32> = (0..130)
        .map(|i| if i == 129 { 99.5 } else { i as f32 * 0.5 })
        .collect();
    let s2_idxs: Vec<u32> = (0..130).map(|i| 1000 + i).collect();
    let mut d_v = DeviceBuf::alloc(s2_vals.len() * 4).unwrap();
    let mut d_i = DeviceBuf::alloc(s2_idxs.len() * 4).unwrap();
    let d_o = DeviceBuf::alloc(4).unwrap();
    d_v.copy_from_host(to_bytes(&s2_vals)).unwrap();
    d_i.copy_from_host(to_bytes(&s2_idxs)).unwrap();
    launch(
        &ctx,
        &stream,
        ctx.infer.argmax_stage2_f32,
        [1, 1, 1],
        [64, 1, 1],
        vec![
            ArgVal::Ptr(d_v.as_ptr()),
            ArgVal::Ptr(d_i.as_ptr()),
            ArgVal::Ptr(d_o.as_ptr()),
            ArgVal::U32(130),
        ],
    );
    stream.synchronize().unwrap();
    let mut stage2_out = [0u32; 1];
    d_o.copy_to_host(to_bytes_mut(&mut stage2_out)).unwrap();
    assert_eq!(stage2_out[0], 1129);
}

#[test]
fn adversarial_quantize_q8_1_non_multiple_of_32() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    if !ctx.arch.is_rdna4() {
        return;
    }
    let stream = HipStream::new().expect("HipStream::new");

    let k = 33usize;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) - 16.0) * 0.125).collect();
    let n_blocks = k.div_ceil(32);

    let mut d_x = DeviceBuf::alloc(k * 4).unwrap();
    let d_out = DeviceBuf::alloc(n_blocks * 48).unwrap();
    d_x.copy_from_host(to_bytes(&x)).unwrap();

    launch(
        &ctx,
        &stream,
        ctx.infer.quantize_q8_1_f32,
        [n_blocks as u32, 1, 1],
        [ctx.wave_size, 1, 1],
        vec![
            ArgVal::Ptr(d_x.as_ptr()),
            ArgVal::Ptr(d_out.as_ptr()),
            ArgVal::U32(k as u32),
        ],
    );
    stream.synchronize().unwrap();
    let mut gpu_bytes = vec![0u8; n_blocks * 48];
    d_out.copy_to_host(&mut gpu_bytes).unwrap();

    for b in 0..n_blocks {
        let mut blk_x = [0.0f32; 32];
        for (lane, slot) in blk_x.iter_mut().enumerate() {
            let idx = b * 32 + lane;
            if idx < k {
                *slot = x[idx];
            }
        }
        let amax = blk_x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_ref = amax / 127.0;
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut sum_q = 0i32;
        let mut q_ref = [0i8; 32];
        for lane in 0..32 {
            let q = (blk_x[lane] * inv_d).round_ties_even().clamp(-127.0, 127.0) as i8;
            q_ref[lane] = q;
            sum_q += q as i32;
        }
        let s_ref = d_ref * sum_q as f32;

        let blk = &gpu_bytes[b * 48..(b + 1) * 48];
        for lane in 0..32 {
            let q_gpu = blk[lane] as i8;
            assert!(
                (q_gpu as i32 - q_ref[lane] as i32).abs() <= 1,
                "q8_1 mismatch at blk={b} lane={lane}: gpu={q_gpu} ref={}",
                q_ref[lane]
            );
        }
        let d_gpu = f32::from_le_bytes(blk[32..36].try_into().unwrap());
        let s_gpu = f32::from_le_bytes(blk[36..40].try_into().unwrap());
        assert!(
            (d_gpu - d_ref).abs() < 1e-6,
            "blk={b} d: {d_gpu} vs {d_ref}"
        );
        assert!(
            (s_gpu - s_ref).abs() < 1e-4,
            "blk={b} s: {s_gpu} vs {s_ref}"
        );
    }
}

#[test]
fn adversarial_gemm_wmma_q4_k_odd_shapes_and_zero_m() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let Some(handle) = ctx.infer.gemm_wmma_q4_k else {
        return;
    };
    let stream = HipStream::new().expect("HipStream::new");

    // Helper constructing valid 144-byte Q4_K blocks for a given shape (n, k=256)
    let build_q4k_weights = |n: usize, k: usize| -> (Vec<u8>, Vec<f32>) {
        assert_eq!(k % 256, 0);
        let nb = k / 256;
        let mut raw = vec![0u8; n * nb * 144];
        for row in 0..n {
            for b in 0..nb {
                let off = (row * nb + b) * 144;
                let d_bits = f32_to_f16_bits(0.02 + ((row + b) % 5) as f32 * 0.005);
                let dmin_bits = f32_to_f16_bits(0.01 + ((row * 3 + b) % 4) as f32 * 0.003);
                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&dmin_bits.to_le_bytes());
                for j in 0..12 {
                    raw[off + 4 + j] = (((row * 7 + b * 3 + j) % 63) + 1) as u8;
                }
                for j in 0..128 {
                    let lo = ((row + b + j) % 15) as u8;
                    let hi = ((row * 3 + b + j * 5) % 15) as u8;
                    raw[off + 16 + j] = lo | (hi << 4);
                }
            }
        }
        let mut deq = vec![0.0f32; n * k];
        for row in 0..n {
            dequant_row(
                GgmlType::Q4K,
                &raw[row * nb * 144..(row + 1) * nb * 144],
                &mut deq[row * k..(row + 1) * k],
            )
            .unwrap();
        }
        (raw, deq)
    };

    for &(m, n, k) in &[(1usize, 1usize, 256usize), (17, 65, 256), (65, 129, 256)] {
        let (w_raw, w_deq) = build_q4k_weights(n, k);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.02)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.01).collect();

        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for row in 0..n {
                let mut acc = bias[row];
                for c in 0..k {
                    acc += w_deq[row * k + c] * x[tok * k + c];
                }
                cpu_y[tok * n + row] = acc;
            }
        }

        let mut d_w = DeviceBuf::alloc(w_raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(bias.len() * 4).unwrap();
        let d_y = DeviceBuf::alloc(cpu_y.len() * 4).unwrap();
        d_w.copy_from_host(&w_raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        d_b.copy_from_host(to_bytes(&bias)).unwrap();

        launch(
            &ctx,
            &stream,
            handle,
            [(n as u32).div_ceil(128), (m as u32).div_ceil(64), 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(d_b.as_ptr()),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        let max_diff = cpu_y
            .iter()
            .zip(&gpu_y)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-1,
            "gemm_wmma_q4_k parity failed at m={m} n={n} k={k}: max_diff={max_diff}"
        );
    }

    // m = 0 must be a safe no-op leaving sentinel buffer untouched
    let (w_raw, _) = build_q4k_weights(128, 256);
    let mut d_w = DeviceBuf::alloc(w_raw.len()).unwrap();
    let d_x = DeviceBuf::alloc(256 * 4).unwrap();
    let mut d_y = DeviceBuf::alloc(128 * 4).unwrap();
    d_w.copy_from_host(&w_raw).unwrap();
    let sentinel = vec![123.25f32; 128];
    d_y.copy_from_host(to_bytes(&sentinel)).unwrap();
    launch(
        &ctx,
        &stream,
        handle,
        [1, 1, 1],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_w.as_ptr()),
            ArgVal::Ptr(d_x.as_ptr()),
            ArgVal::Ptr(ptr::null_mut()),
            ArgVal::Ptr(d_y.as_ptr()),
            ArgVal::U32(0),
            ArgVal::U32(128),
            ArgVal::U32(256),
        ],
    );
    stream.synchronize().unwrap();
    let mut out = vec![0.0f32; 128];
    d_y.copy_to_host(to_bytes_mut(&mut out)).unwrap();
    assert_eq!(out, sentinel);
}

#[test]
fn adversarial_qk_norm_rope_kv_f32_and_f16() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let freq_base = 1_000_000.0f32;
    let eps = 1e-6f32;

    for &(head_dim, pos, use_f16) in &[
        (128usize, 0u32, false),
        (128usize, 16384u32, false),
        (64usize, 16384u32, false),
        (128usize, 16384u32, true),
        (64usize, 16384u32, true),
    ] {
        let m = 2usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;

        let q_init: Vec<f32> = (0..m * n_heads * head_dim)
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let k_in: Vec<f32> = (0..m * n_kv_heads * head_dim)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let v_in: Vec<f32> = (0..m * n_kv_heads * head_dim)
            .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let q_norm_w: Vec<f32> = (0..head_dim).map(|i| 0.75 + i as f32 * 0.004).collect();
        let k_norm_w: Vec<f32> = (0..head_dim).map(|i| 1.10 - i as f32 * 0.003).collect();

        // CPU f64 reference
        let half = head_dim / 2;
        let mut cpu_q = q_init.clone();
        let cache_slots = pos as usize + m;
        let mut cpu_kc = vec![0.0f32; cache_slots * n_kv_heads * head_dim];
        let mut cpu_vc = vec![0.0f32; cache_slots * n_kv_heads * head_dim];

        for tok in 0..m {
            let p = pos as f64 + tok as f64;
            for h in 0..n_heads {
                let off = (tok * n_heads + h) * head_dim;
                let s = &mut cpu_q[off..off + head_dim];
                let ss: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = 1.0 / (ss / head_dim as f64 + eps as f64).sqrt();
                for i in 0..half {
                    let x0 = s[i] as f64 * inv * q_norm_w[i] as f64;
                    let x1 = s[i + half] as f64 * inv * q_norm_w[i + half] as f64;
                    let inv_freq = (freq_base as f64).powf(-2.0 * i as f64 / head_dim as f64);
                    let theta = p * inv_freq;
                    let (sv, cv) = theta.sin_cos();
                    s[i] = (x0 * cv - x1 * sv) as f32;
                    s[i + half] = (x0 * sv + x1 * cv) as f32;
                }
            }
            for kvh in 0..n_kv_heads {
                let in_off = (tok * n_kv_heads + kvh) * head_dim;
                let dst_off = ((pos as usize + tok) * n_kv_heads + kvh) * head_dim;
                let ks = &k_in[in_off..in_off + head_dim];
                let ss: f64 = ks.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = 1.0 / (ss / head_dim as f64 + eps as f64).sqrt();
                for i in 0..half {
                    let x0 = ks[i] as f64 * inv * k_norm_w[i] as f64;
                    let x1 = ks[i + half] as f64 * inv * k_norm_w[i + half] as f64;
                    let inv_freq = (freq_base as f64).powf(-2.0 * i as f64 / head_dim as f64);
                    let theta = p * inv_freq;
                    let (sv, cv) = theta.sin_cos();
                    let o0 = (x0 * cv - x1 * sv) as f32;
                    let o1 = (x0 * sv + x1 * cv) as f32;
                    cpu_kc[dst_off + i] = if use_f16 { round_f16(o0) } else { o0 };
                    cpu_kc[dst_off + i + half] = if use_f16 { round_f16(o1) } else { o1 };
                }
                for d in 0..head_dim {
                    let v = v_in[in_off + d];
                    cpu_vc[dst_off + d] = if use_f16 { round_f16(v) } else { v };
                }
            }
        }

        let elem_bytes = if use_f16 { 2 } else { 4 };
        let mut d_q = DeviceBuf::alloc(q_init.len() * 4).unwrap();
        let mut d_kin = DeviceBuf::alloc(k_in.len() * 4).unwrap();
        let mut d_vin = DeviceBuf::alloc(v_in.len() * 4).unwrap();
        let mut d_qw = DeviceBuf::alloc(q_norm_w.len() * 4).unwrap();
        let mut d_kw = DeviceBuf::alloc(k_norm_w.len() * 4).unwrap();
        let mut d_kc = DeviceBuf::alloc(cpu_kc.len() * elem_bytes).unwrap();
        let mut d_vc = DeviceBuf::alloc(cpu_vc.len() * elem_bytes).unwrap();
        let mut d_pos = DeviceBuf::alloc(4).unwrap();
        d_kc.zero_async(&stream).unwrap();
        d_vc.zero_async(&stream).unwrap();
        d_q.copy_from_host(to_bytes(&q_init)).unwrap();
        d_kin.copy_from_host(to_bytes(&k_in)).unwrap();
        d_vin.copy_from_host(to_bytes(&v_in)).unwrap();
        d_qw.copy_from_host(to_bytes(&q_norm_w)).unwrap();
        d_kw.copy_from_host(to_bytes(&k_norm_w)).unwrap();
        d_pos.copy_from_host(&pos.to_le_bytes()).unwrap();

        let handle = if use_f16 {
            ctx.infer.qk_norm_rope_kv_f16
        } else {
            ctx.infer.qk_norm_rope_kv_f32
        };
        launch(
            &ctx,
            &stream,
            handle,
            [m as u32, (n_heads + n_kv_heads) as u32, 1],
            [ctx.wave_size, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_kin.as_ptr()),
                ArgVal::Ptr(d_vin.as_ptr()),
                ArgVal::Ptr(d_qw.as_ptr()),
                ArgVal::Ptr(d_kw.as_ptr()),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::F32(freq_base),
                ArgVal::F32(eps),
            ],
        );
        stream.synchronize().unwrap();

        let mut gpu_q = vec![0.0f32; cpu_q.len()];
        d_q.copy_to_host(to_bytes_mut(&mut gpu_q)).unwrap();
        let q_diff = cpu_q
            .iter()
            .zip(&gpu_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // At pos=16384, multiplying a 24-bit FP32 inv_freq by 16384 leaves ~10 fractional bits
        // of angle (~1e-3 rad) relative to f64 sin/cos; verify exact <1e-5 at pos=0 and <2e-3 at pos=16384.
        let q_tol_f64 = if pos == 0 { 1e-5 } else { 2e-3 };
        assert!(
            q_diff < q_tol_f64,
            "qk_norm_rope_kv Q diff vs f64 too large (head_dim={head_dim}, pos={pos}, f16={use_f16}): {q_diff}"
        );

        let k_diff = if use_f16 {
            let mut gpu_k_bits = vec![0u16; cpu_kc.len()];
            d_kc.copy_to_host(to_bytes_mut(&mut gpu_k_bits)).unwrap();
            cpu_kc
                .iter()
                .zip(&gpu_k_bits)
                .map(|(&a, &b)| (a - f16_to_f32(b)).abs())
                .fold(0.0f32, f32::max)
        } else {
            let mut gpu_k = vec![0.0f32; cpu_kc.len()];
            d_kc.copy_to_host(to_bytes_mut(&mut gpu_k)).unwrap();
            cpu_kc
                .iter()
                .zip(&gpu_k)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let k_tol = if use_f16 {
            5e-3
        } else if pos == 0 {
            1e-5
        } else {
            2e-3
        };
        assert!(
            k_diff < k_tol,
            "qk_norm_rope_kv K diff vs f64 too large (head_dim={head_dim}, pos={pos}, f16={use_f16}): {k_diff}"
        );
    }
}

#[test]
fn adversarial_iq2xs_iq2s_iq3s_q3k_linear_parity() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let run_case = |label: &str,
                    handle: KernelHandle,
                    ggml_type: GgmlType,
                    raw: &[u8],
                    m: usize,
                    n: usize,
                    k: usize,
                    use_bias: bool,
                    tol: f32| {
        let row_bytes = ggml_type.tensor_byte_len(k).unwrap();
        assert_eq!(raw.len(), n * row_bytes);

        let mut deq_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_row(
                ggml_type,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_w[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 2.0) * 0.15).collect();

        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for r in 0..n {
                let mut acc = if use_bias { bias[r] } else { 0.0f32 };
                for c in 0..k {
                    acc += deq_w[r * k + c] * x[tok * k + c];
                }
                cpu_y[tok * n + r] = acc;
            }
        }

        let mut d_w = DeviceBuf::alloc(raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(bias.len() * 4).unwrap();
        let d_y = DeviceBuf::alloc(cpu_y.len() * 4).unwrap();
        d_w.copy_from_host(raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        if use_bias {
            d_b.copy_from_host(to_bytes(&bias)).unwrap();
        }

        let waves_per_wg = 4u32;
        launch(
            &ctx,
            &stream,
            handle,
            [(n as u32).div_ceil(waves_per_wg), m as u32, 1],
            [ctx.wave_size * waves_per_wg, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        let mut max_diff = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst = (0usize, 0.0f32, 0.0f32);
        for (idx, (&a, &b)) in cpu_y.iter().zip(&gpu_y).enumerate() {
            let d = (a - b).abs();
            let rel = d / a.abs().max(1.0);
            if d > max_diff {
                max_diff = d;
                worst = (idx, a, b);
            }
            max_rel = max_rel.max(rel);
        }
        assert!(
            max_diff < tol || max_rel < 2e-4,
            "{label} parity failed (m={m}, n={n}, k={k}, bias={use_bias}): max_diff={max_diff} max_rel={max_rel} worst={worst:?}"
        );
    };

    // 1. Synthetic hostile inputs (row 0 blk 0 = all-zero block, subsequent blocks cover max indices & extreme signs)
    let (m, n, k) = (3usize, 5usize, 512usize);
    let nb = k / 256;

    // IQ2_XS: 74 B/blk
    {
        let mut raw = vec![0u8; n * nb * 74];
        for r in 0..n {
            for b in 0..nb {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb + b) * 74;
                let d_bits = f32_to_f16_bits(if r % 2 == 0 { 0.045 } else { -0.035 });
                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for c in 0..32 {
                    let grid_idx = ((r * 97 + b * 53 + c * 31) % 512) as u16;
                    let sign_idx = ((r * 19 + b * 11 + c * 7) % 128) as u16;
                    let code = if r == n - 1 && c == 31 {
                        511 | (127 << 9)
                    } else {
                        grid_idx | (sign_idx << 9)
                    };
                    raw[off + 2 + 2 * c..off + 4 + 2 * c].copy_from_slice(&code.to_le_bytes());
                }
                for s in 0..8 {
                    raw[off + 66 + s] = (((r * 13 + b * 7 + s * 3) & 0x0F) as u8)
                        | ((((r * 5 + s * 11) & 0x0F) as u8) << 4);
                }
            }
        }
        run_case(
            "synth_iq2_xs_bias",
            ctx.infer.linear_iq2_xs,
            GgmlType::IQ2XS,
            &raw,
            m,
            n,
            k,
            true,
            1e-3,
        );
        run_case(
            "synth_iq2_xs_nobias",
            ctx.infer.linear_iq2_xs,
            GgmlType::IQ2XS,
            &raw,
            m,
            n,
            k,
            false,
            1e-3,
        );
    }

    // IQ2_S: 82 B/blk
    {
        let mut raw = vec![0u8; n * nb * 82];
        for r in 0..n {
            for b in 0..nb {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb + b) * 82;
                let d_bits = f32_to_f16_bits(0.038 + (r as f32) * 0.01);
                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..64 {
                    raw[off + 2 + j] = if r == n - 1 && j < 32 {
                        0xFF
                    } else {
                        ((r * 41 + b * 17 + j * 13) & 0xFF) as u8
                    };
                }
                for j in 0..8 {
                    raw[off + 66 + j] = if r == n - 1 {
                        0xFF
                    } else {
                        ((r * 23 + b * 7 + j * 5) & 0xFF) as u8
                    };
                    raw[off + 74 + j] = ((r * 19 + j * 3) & 0xFF) as u8;
                }
            }
        }
        run_case(
            "synth_iq2_s_bias",
            ctx.infer.linear_iq2_s,
            GgmlType::IQ2S,
            &raw,
            m,
            n,
            k,
            true,
            1e-3,
        );
        run_case(
            "synth_iq2_s_nobias",
            ctx.infer.linear_iq2_s,
            GgmlType::IQ2S,
            &raw,
            m,
            n,
            k,
            false,
            1e-3,
        );
    }

    // IQ3_S: 110 B/blk
    {
        let mut raw = vec![0u8; n * nb * 110];
        for r in 0..n {
            for b in 0..nb {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb + b) * 110;
                let d_bits = f32_to_f16_bits(0.015 + (r as f32) * 0.005);
                raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..64 {
                    raw[off + 2 + j] = if r == n - 1 {
                        0xFF
                    } else {
                        ((r * 37 + b * 19 + j * 11) & 0xFF) as u8
                    };
                }
                for j in 0..8 {
                    raw[off + 66 + j] = if r == n - 1 {
                        0xFF
                    } else {
                        ((r * 29 + b * 5 + j * 17) & 0xFF) as u8
                    };
                }
                for j in 0..32 {
                    raw[off + 74 + j] = ((r * 43 + b * 13 + j * 7) & 0xFF) as u8;
                }
                for j in 0..4 {
                    raw[off + 106 + j] = ((r * 7 + b * 3 + j * 5) & 0xFF) as u8;
                }
            }
        }
        run_case(
            "synth_iq3_s_bias",
            ctx.infer.linear_iq3_s,
            GgmlType::IQ3S,
            &raw,
            m,
            n,
            k,
            true,
            1e-3,
        );
        run_case(
            "synth_iq3_s_nobias",
            ctx.infer.linear_iq3_s,
            GgmlType::IQ3S,
            &raw,
            m,
            n,
            k,
            false,
            1e-3,
        );
    }

    // Q3_K: 110 B/blk (covers negative and positive unpacked scales relative to 32)
    {
        let mut raw = vec![0u8; n * nb * 110];
        for r in 0..n {
            for b in 0..nb {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb + b) * 110;
                for j in 0..32 {
                    raw[off + j] = ((r * 31 + b * 11 + j * 7) & 0xFF) as u8;
                }
                for j in 0..64 {
                    raw[off + 32 + j] = ((r * 19 + b * 23 + j * 13) & 0xFF) as u8;
                }
                for j in 0..12 {
                    raw[off + 96 + j] = if r == n - 1 {
                        0xFF
                    } else {
                        ((r * 59 + b * 17 + j * 29) & 0xFF) as u8
                    };
                }
                let d_bits = f32_to_f16_bits(0.012 + (r as f32) * 0.004);
                raw[off + 108..off + 110].copy_from_slice(&d_bits.to_le_bytes());
            }
        }
        run_case(
            "synth_q3_k_bias",
            ctx.infer.linear_q3_k,
            GgmlType::Q3K,
            &raw,
            m,
            n,
            k,
            true,
            1e-3,
        );
        run_case(
            "synth_q3_k_nobias",
            ctx.infer.linear_q3_k,
            GgmlType::Q3K,
            &raw,
            m,
            n,
            k,
            false,
            1e-3,
        );
    }

    // 2. Real Inkling 2 Mini checkpoint tensors (4 rows / expert slice per quant type)
    let inkling_path = "/home/noorm/models/inkling/Inkling-2-Mini-UD-Q3_K_XL.gguf";
    if Path::new(inkling_path).exists() {
        let gguf = GgufFile::open(inkling_path).expect("open Inkling GGUF");
        for &(ty, handle, label) in &[
            (GgmlType::IQ2XS, ctx.infer.linear_iq2_xs, "inkling_iq2_xs"),
            (GgmlType::IQ2S, ctx.infer.linear_iq2_s, "inkling_iq2_s"),
            (GgmlType::IQ3S, ctx.infer.linear_iq3_s, "inkling_iq3_s"),
            (GgmlType::Q3K, ctx.infer.linear_q3_k, "inkling_q3_k"),
        ] {
            if let Some(info) = gguf
                .tensors
                .iter()
                .find(|t| t.ggml_type == ty && t.dims[0] % 256 == 0)
            {
                let tk = info.dims[0] as usize;
                let tn = (info.dims[1] as usize).min(4);
                let row_bytes = ty.tensor_byte_len(tk).unwrap();
                let bytes = gguf.tensor_bytes(info).unwrap();
                run_case(
                    label,
                    handle,
                    ty,
                    &bytes[..tn * row_bytes],
                    2,
                    tn,
                    tk,
                    false,
                    2e-3,
                );
            }
        }
    }
}

#[test]
fn adversarial_guarded_nvfp4_and_iq4nl_lut16() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let run_guarded = |label: &str,
                       handle: KernelHandle,
                       ggml_type: GgmlType,
                       raw: &[u8],
                       m: usize,
                       n: usize,
                       k: usize,
                       use_bias: bool| {
        let row_bytes = ggml_type.tensor_byte_len(k).unwrap();
        assert_eq!(raw.len(), n * row_bytes);

        let mut deq_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_row(
                ggml_type,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_w[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 2.0) * 0.25).collect();

        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for r in 0..n {
                let mut acc = if use_bias { bias[r] } else { 0.0f32 };
                for c in 0..k {
                    acc += deq_w[r * k + c] * x[tok * k + c];
                }
                cpu_y[tok * n + r] = acc;
            }
        }

        let mut d_w = DeviceBuf::alloc(raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(bias.len() * 4).unwrap();
        let d_y = GuardedDeviceBuf::alloc(cpu_y.len() * 4);
        d_w.copy_from_host(raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        if use_bias {
            d_b.copy_from_host(to_bytes(&bias)).unwrap();
        }

        let waves_per_wg = 4u32;
        launch(
            &ctx,
            &stream,
            handle,
            [(n as u32).div_ceil(waves_per_wg), m as u32, 1],
            [ctx.wave_size * waves_per_wg, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_y.assert_guards_intact(label);
        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y));
        for (idx, (&a, &b)) in cpu_y.iter().zip(&gpu_y).enumerate() {
            let diff = (a - b).abs();
            let tol = 1e-3 + 2e-4 * a.abs();
            assert!(
                diff < tol,
                "{label} mismatch at {idx}: cpu={a} gpu={b} diff={diff} tol={tol}"
            );
        }
    };

    // Test both inactive-source-lane shapes (k=256 => nb=4/8 < 16) and full-wave k=2048.
    for &(m, n, k) in &[(3usize, 5usize, 256usize), (3usize, 5usize, 2048usize)] {
        // NVFP4 (36 B/blk per 64 elems): cover all 16 E2M1 codes + subnormal/normal UE4M3 scales
        let nb4 = k / 64;
        let mut raw_nvfp4 = vec![0u8; n * nb4 * 36];
        for r in 0..n {
            for b in 0..nb4 {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb4 + b) * 36;
                for s in 0..4 {
                    raw_nvfp4[off + s] = (((r * 13 + b * 7 + s * 17) % 120) + 1) as u8;
                }
                for j in 0..32 {
                    let lo = ((r + b + j) & 15) as u8;
                    let hi = ((r * 3 + b * 5 + j) & 15) as u8;
                    raw_nvfp4[off + 4 + j] = lo | (hi << 4);
                }
            }
        }
        run_guarded(
            &format!("nvfp4_k{k}_bias"),
            ctx.infer.linear_nvfp4,
            GgmlType::NVFP4,
            &raw_nvfp4,
            m,
            n,
            k,
            true,
        );
        run_guarded(
            &format!("nvfp4_k{k}_nobias"),
            ctx.infer.linear_nvfp4,
            GgmlType::NVFP4,
            &raw_nvfp4,
            m,
            n,
            k,
            false,
        );

        // IQ4_NL (18 B/blk per 32 elems): cover all 16 non-uniform codebook indices
        let nb_nl = k / 32;
        let mut raw_iq4nl = vec![0u8; n * nb_nl * 18];
        for r in 0..n {
            for b in 0..nb_nl {
                if r == 0 && b == 0 {
                    continue;
                }
                let off = (r * nb_nl + b) * 18;
                let d_bits = f32_to_f16_bits(if r % 2 == 0 { 0.025 } else { -0.02 });
                raw_iq4nl[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r + b + j) & 15) as u8;
                    let hi = ((15 - ((r + j) & 15)) & 15) as u8;
                    raw_iq4nl[off + 2 + j] = lo | (hi << 4);
                }
            }
        }
        run_guarded(
            &format!("iq4nl_k{k}_bias"),
            ctx.infer.linear_iq4nl,
            GgmlType::IQ4NL,
            &raw_iq4nl,
            m,
            n,
            k,
            true,
        );
        run_guarded(
            &format!("iq4nl_k{k}_nobias"),
            ctx.infer.linear_iq4nl,
            GgmlType::IQ4NL,
            &raw_iq4nl,
            m,
            n,
            k,
            false,
        );
    }

    // Real checkpoint slices for NVFP4 & IQ4_NL if Inkling GGUF is present
    let inkling_path = "/home/noorm/models/inkling/Inkling-2-Mini-UD-Q3_K_XL.gguf";
    if Path::new(inkling_path).exists() {
        let gguf = GgufFile::open(inkling_path).expect("open Inkling GGUF");
        for &(ty, handle, label) in &[
            (GgmlType::NVFP4, ctx.infer.linear_nvfp4, "inkling_nvfp4"),
            (GgmlType::IQ4NL, ctx.infer.linear_iq4nl, "inkling_iq4nl"),
        ] {
            if let Some(info) = gguf
                .tensors
                .iter()
                .find(|t| t.ggml_type == ty && t.dims[0] % 64 == 0)
            {
                let tk = info.dims[0] as usize;
                let tn = (info.dims[1] as usize).min(4);
                let row_bytes = ty.tensor_byte_len(tk).unwrap();
                let bytes = gguf.tensor_bytes(info).unwrap();
                run_guarded(
                    label,
                    handle,
                    ty,
                    &bytes[..tn * row_bytes],
                    2,
                    tn,
                    tk,
                    false,
                );
            }
        }
    }
}

#[test]
fn probe_l3_lu_vs_nt_infinity_cache() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let l3_probe = ctx.gate_module.resolve(names::L3_PROBE_HT).unwrap();
    let stream_nt = ctx.gate_module.resolve(names::STREAM_BW_NT).unwrap();
    let stream_lu = ctx.gate_module.resolve(names::STREAM_BW_LU).unwrap();

    // 24 MiB hot buffer fits cleanly in the 64 MB L3 Infinity Cache; 128 MiB cold stream exceeds it.
    let hot_vec4: usize = (24 * 1024 * 1024) / 16;
    let cold_vec4: usize = (128 * 1024 * 1024) / 16;
    let grid_x: u32 = 256;
    let block_x: u32 = 256;
    let waves = (grid_x * block_x) / ctx.wave_size;

    let mut d_hot = DeviceBuf::alloc(hot_vec4 * 16).unwrap();
    let mut d_cold = DeviceBuf::alloc(cold_vec4 * 16).unwrap();
    let d_out = DeviceBuf::alloc(waves as usize * 16).unwrap();
    let hot_host = vec![0x0102_0304u32; (hot_vec4 * 16) / 4];
    d_hot.copy_from_host(to_bytes(&hot_host)).unwrap();
    d_cold.zero_async(&stream).unwrap();
    stream.synchronize().unwrap();

    let run_l3 = |iters: u32| -> f64 {
        let mut p_hot = d_hot.as_ptr();
        let mut n4 = hot_vec4 as u32;
        let mut p_out = d_out.as_ptr();
        let mut it = iters;
        let mut args = [
            (&mut p_hot as *mut *mut c_void) as *mut c_void,
            (&mut n4 as *mut u32) as *mut c_void,
            (&mut p_out as *mut *mut c_void) as *mut c_void,
            (&mut it as *mut u32) as *mut c_void,
        ];
        // Warm hot buffer into L3/L2 first
        unsafe {
            ctx.gate_module
                .launch_handle(
                    l3_probe,
                    [grid_x, 1, 1],
                    [block_x, 1, 1],
                    0,
                    &stream,
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        unsafe {
            ctx.gate_module
                .launch_handle(
                    l3_probe,
                    [grid_x, 1, 1],
                    [block_x, 1, 1],
                    0,
                    &stream,
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let secs = t0.elapsed().as_secs_f64();
        ((hot_vec4 * 16) as f64 * iters as f64) / (secs * 1e9)
    };

    let run_cold = |handle: KernelHandle| {
        let mut p_in = d_cold.as_ptr();
        let mut p_out = d_out.as_ptr();
        let mut n4 = cold_vec4 as u32;
        let mut args = [
            (&mut p_in as *mut *mut c_void) as *mut c_void,
            (&mut p_out as *mut *mut c_void) as *mut c_void,
            (&mut n4 as *mut u32) as *mut c_void,
        ];
        unsafe {
            ctx.gate_module
                .launch_handle(
                    handle,
                    [grid_x, 1, 1],
                    [block_x, 1, 1],
                    0,
                    &stream,
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
    };

    let l3_base = run_l3(12);
    // Warm L3 again, stream 128 MiB with TH_LOAD_NT, then measure L3 on a single pass (no pre-warm)
    let _ = run_l3(2);
    run_cold(stream_nt);
    let mut p_hot = d_hot.as_ptr();
    let mut n4 = hot_vec4 as u32;
    let mut p_out = d_out.as_ptr();
    let mut it = 1u32;
    let mut args = [
        (&mut p_hot as *mut *mut c_void) as *mut c_void,
        (&mut n4 as *mut u32) as *mut c_void,
        (&mut p_out as *mut *mut c_void) as *mut c_void,
        (&mut it as *mut u32) as *mut c_void,
    ];
    let t_nt = Instant::now();
    unsafe {
        ctx.gate_module
            .launch_handle(
                l3_probe,
                [grid_x, 1, 1],
                [block_x, 1, 1],
                0,
                &stream,
                &mut args,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let l3_after_nt = (hot_vec4 * 16) as f64 / (t_nt.elapsed().as_secs_f64() * 1e9);

    let _ = run_l3(2);
    run_cold(stream_lu);
    let t_lu = Instant::now();
    unsafe {
        ctx.gate_module
            .launch_handle(
                l3_probe,
                [grid_x, 1, 1],
                [block_x, 1, 1],
                0,
                &stream,
                &mut args,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let l3_after_lu = (hot_vec4 * 16) as f64 / (t_lu.elapsed().as_secs_f64() * 1e9);

    eprintln!(
        "[probe_l3] baseline={l3_base:.2} GB/s | after_th_nt={l3_after_nt:.2} GB/s | after_th_lu={l3_after_lu:.2} GB/s"
    );
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 { 1.0 } else { 0.0 }
    } else {
        (dot / denom) as f32
    }
}

fn f32_to_ocp_e4m3(x: f32) -> u8 {
    let u = x.to_bits();
    let sign = ((u >> 24) & 0x80) as u8;
    let ax = u & 0x7FFF_FFFF;
    if ax > 0x7F80_0000 {
        return sign | 0x7F;
    }
    if ax >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    let exp = ((ax >> 23) as i32) - 127;
    let mant = ax & 0x007F_FFFF;
    if exp < -9 {
        return sign;
    }
    if exp < -6 {
        let sig = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let mut m = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) != 0) {
            m += 1;
        }
        return if m >= 8 {
            sign | 0x08
        } else {
            sign | (m as u8)
        };
    }
    let mut e4 = exp + 7;
    let mut m3 = mant >> 20;
    let rem = mant & 0xF_FFFF;
    if rem > 0x8_0000 || (rem == 0x8_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4 += 1;
        }
    }
    if e4 > 15 || (e4 == 15 && m3 >= 7) {
        sign | 0x7E
    } else {
        sign | ((e4 as u8) << 3) | (m3 as u8)
    }
}

fn ocp_e4m3_to_f32(v: u8) -> f32 {
    let sign = ((v & 0x80) as u32) << 24;
    let e = ((v >> 3) & 0x0F) as u32;
    let m = (v & 0x07) as u32;
    if e == 15 && m == 7 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if e == 0 {
        if m == 0 {
            return f32::from_bits(sign);
        }
        let mag = (m as f32) * (1.0 / 512.0);
        return if (v & 0x80) != 0 { -mag } else { mag };
    }
    f32::from_bits(sign | ((e + 120) << 23) | (m << 20))
}

#[test]
fn wmma_probe_fp8_exact_layout() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let Some(handle) = ctx.infer.wmma_probe_fp8 else {
        return;
    };
    let stream = HipStream::new().expect("HipStream::new");

    let vals = [
        -7.0f32, -4.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    ];
    let mut a_f32 = vec![0.0f32; 256];
    let mut b_f32 = vec![0.0f32; 256];
    let mut a_fp8 = vec![0u8; 256];
    let mut b_fp8 = vec![0u8; 256];
    for r in 0..16 {
        for k in 0..16 {
            let av = vals[(r * 7 + k * 3) % vals.len()];
            let bv = vals[(r * 5 + k * 11) % vals.len()];
            let ab = f32_to_ocp_e4m3(av);
            let bb = f32_to_ocp_e4m3(bv);
            assert_eq!(ocp_e4m3_to_f32(ab), av);
            assert_eq!(ocp_e4m3_to_f32(bb), bv);
            a_f32[r * 16 + k] = av;
            b_f32[r * 16 + k] = bv;
            a_fp8[r * 16 + k] = ab;
            b_fp8[r * 16 + k] = bb;
        }
    }

    let mut d_a = GuardedDeviceBuf::alloc(256);
    let mut d_b = GuardedDeviceBuf::alloc(256);
    let d_c = GuardedDeviceBuf::alloc(256 * 4);
    d_a.copy_from_host(&a_fp8);
    d_b.copy_from_host(&b_fp8);

    launch(
        &ctx,
        &stream,
        handle,
        [1, 1, 1],
        [32, 1, 1],
        vec![
            ArgVal::Ptr(d_a.as_ptr()),
            ArgVal::Ptr(d_b.as_ptr()),
            ArgVal::Ptr(d_c.as_ptr()),
        ],
    );
    stream.synchronize().unwrap();

    d_a.assert_guards_intact("wmma_probe_fp8 a");
    d_b.assert_guards_intact("wmma_probe_fp8 b");
    d_c.assert_guards_intact("wmma_probe_fp8 c");

    let mut out_c = vec![0.0f32; 256];
    d_c.copy_to_host(to_bytes_mut(&mut out_c));
    for lane in 0..32usize {
        let out_n = lane & 15;
        let m_base = (lane >> 4) * 8;
        for i in 0..8usize {
            let out_m = m_base + i;
            let mut expected = 0.0f32;
            for k in 0..16usize {
                expected += a_f32[out_m * 16 + k] * b_f32[out_n * 16 + k];
            }
            let got = out_c[lane * 8 + i];
            assert_eq!(
                got, expected,
                "wmma_probe_fp8 mismatch at lane={lane} i={i} (m={out_m}, n={out_n}): got={got} expected={expected}"
            );
        }
    }
}

#[test]
fn gemm_wmma_q4_k_fp8_adversarial_and_bench() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let (Some(wide_h), Some(narrow_h), Some(fp16_wide_h)) = (
        ctx.infer.gemm_wmma_q4_k_fp8,
        ctx.infer.gemm_wmma_narrow_q4_k_fp8,
        ctx.infer.gemm_wmma_q4_k,
    ) else {
        return;
    };
    let stream = HipStream::new().expect("HipStream::new");

    let build_hostile_q4k = |n: usize, k: usize| -> (Vec<u8>, Vec<f32>) {
        assert_eq!(k % 256, 0);
        let nb = k / 256;
        let mut raw = vec![0u8; n * nb * 144];
        for row in 0..n {
            for b in 0..nb {
                // Leave row 0 blk 0 all zeros on purpose
                if row == 0 && b == 0 && n > 1 {
                    continue;
                }
                let off = (row * nb + b) * 144;
                // Mix tiny superblocks (1e-4) and larger ones
                let base_d = if (row + b) % 5 == 0 {
                    1e-4f32
                } else {
                    0.015 + ((row + b) % 4) as f32 * 0.008
                };
                let base_dmin = if (row + b) % 5 == 0 {
                    5e-5f32
                } else {
                    0.008 + ((row * 3 + b) % 4) as f32 * 0.004
                };
                raw[off..off + 2].copy_from_slice(&f32_to_f16_bits(base_d).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(base_dmin).to_le_bytes());
                for j in 0..12 {
                    raw[off + 4 + j] = (((row * 7 + b * 11 + j * 5) % 63) + 1) as u8;
                }
                for j in 0..128 {
                    let lo = ((row + b * 3 + j) % 16) as u8;
                    let hi = ((row * 5 + b + j * 7) % 16) as u8;
                    raw[off + 16 + j] = lo | (hi << 4);
                }
            }
        }
        let mut deq = vec![0.0f32; n * k];
        for row in 0..n {
            dequant_row(
                GgmlType::Q4K,
                &raw[row * nb * 144..(row + 1) * nb * 144],
                &mut deq[row * k..(row + 1) * k],
            )
            .unwrap();
        }
        (raw, deq)
    };

    let run_gemm_case = |label: &str,
                         handle: KernelHandle,
                         tile_n: u32,
                         tile_m: u32,
                         m: usize,
                         n: usize,
                         k: usize,
                         w_raw: &[u8],
                         w_deq: &[f32],
                         x: &[f32],
                         use_bias: bool| {
        let bias: Vec<f32> = (0..n)
            .map(|i| (((i * 13 + 7) % 41) as f32 - 20.0) * 0.025)
            .collect();
        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for row in 0..n {
                let mut acc = if use_bias { bias[row] } else { 0.0 };
                for c in 0..k {
                    acc += w_deq[row * k + c] * x[tok * k + c];
                }
                cpu_y[tok * n + row] = acc;
            }
        }

        let mut d_w = GuardedDeviceBuf::alloc(w_raw.len());
        let mut d_x = GuardedDeviceBuf::alloc(x.len() * 4);
        let mut d_b = GuardedDeviceBuf::alloc(bias.len() * 4);
        let d_y = GuardedDeviceBuf::alloc(cpu_y.len() * 4);
        d_w.copy_from_host(w_raw);
        d_x.copy_from_host(to_bytes(x));
        d_b.copy_from_host(to_bytes(&bias));

        launch(
            &ctx,
            &stream,
            handle,
            [(n as u32).div_ceil(tile_n), (m as u32).div_ceil(tile_m), 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_w.assert_guards_intact(label);
        d_x.assert_guards_intact(label);
        d_b.assert_guards_intact(label);
        d_y.assert_guards_intact(label);

        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y));
        assert!(
            gpu_y.iter().all(|v| v.is_finite()),
            "{label}: non-finite output"
        );
        let cos = cosine_sim(&cpu_y, &gpu_y);
        assert!(
            cos >= 0.997,
            "{label} cosine too low: {cos} (m={m}, n={n}, k={k}, bias={use_bias})"
        );
    };

    for &(m, n, k) in &[(1usize, 19usize, 256usize), (17, 19, 256), (65, 131, 512)] {
        let (w_raw, w_deq) = build_hostile_q4k(n, k);
        // Hostile activation outlier (100.0) in first 64-K tile and tiny (0.01) in next
        let x: Vec<f32> = (0..m * k)
            .map(|idx| {
                let c = idx % k;
                let base = (((idx * 17 + 9) % 37) as f32 - 18.0) * 0.04;
                if c < 64 {
                    if c == 13 { 100.0 } else { base }
                } else {
                    base * 0.01
                }
            })
            .collect();
        run_gemm_case(
            "fp8_wide_bias",
            wide_h,
            128,
            64,
            m,
            n,
            k,
            &w_raw,
            &w_deq,
            &x,
            true,
        );
        run_gemm_case(
            "fp8_wide_nobias",
            wide_h,
            128,
            64,
            m,
            n,
            k,
            &w_raw,
            &w_deq,
            &x,
            false,
        );
        run_gemm_case(
            "fp8_narrow_bias",
            narrow_h,
            64,
            32,
            m,
            n,
            k,
            &w_raw,
            &w_deq,
            &x,
            true,
        );
        run_gemm_case(
            "fp8_narrow_nobias",
            narrow_h,
            64,
            32,
            m,
            n,
            k,
            &w_raw,
            &w_deq,
            &x,
            false,
        );
    }

    // Degenerate zero dimensions must be safe no-ops
    for (handle, label) in [(wide_h, "wide_zero"), (narrow_h, "narrow_zero")] {
        let (w_raw, _) = build_hostile_q4k(64, 256);
        let mut d_w = GuardedDeviceBuf::alloc(w_raw.len());
        let mut d_x = GuardedDeviceBuf::alloc(256 * 4);
        let mut d_y = GuardedDeviceBuf::alloc(64 * 4);
        d_w.copy_from_host(&w_raw);
        let x_init = vec![1.0f32; 256];
        d_x.copy_from_host(to_bytes(&x_init));
        let sentinel = vec![77.5f32; 64];
        for &(m, n, k) in &[(0u32, 64u32, 256u32), (16, 0, 256), (16, 64, 0)] {
            d_y.copy_from_host(to_bytes(&sentinel));
            launch(
                &ctx,
                &stream,
                handle,
                [1, 1, 1],
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(d_w.as_ptr()),
                    ArgVal::Ptr(d_x.as_ptr()),
                    ArgVal::Ptr(ptr::null_mut()),
                    ArgVal::Ptr(d_y.as_ptr()),
                    ArgVal::U32(m),
                    ArgVal::U32(n),
                    ArgVal::U32(k),
                ],
            );
            stream.synchronize().unwrap();
            d_y.assert_guards_intact(label);
            let mut got = vec![0.0f32; 64];
            d_y.copy_to_host(to_bytes_mut(&mut got));
            assert_eq!(got, sentinel);
        }
    }

    // Real Q4_K weights slice from local model if present
    let q4k_model_path = [
        "/home/noorm/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "/home/noorm/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    ]
    .iter()
    .find(|p| Path::new(p).exists());
    if let Some(path) = q4k_model_path {
        let gguf = GgufFile::open(path).expect("open local q4k gguf");
        if let Some(t_info) = gguf.tensors.iter().find(|t| {
            t.ggml_type == GgmlType::Q4K
                && t.dims.len() == 2
                && t.dims[0] >= 1024
                && t.dims[1] >= 256
        }) {
            let t_name = &t_info.name;
            let full_k = t_info.dims[0] as usize;
            let n = (t_info.dims[1] as usize).min(256);
            let raw_all = gguf.tensor_bytes(t_info).unwrap();
            let nb = full_k / 256;
            let row_bytes = nb * 144;
            let w_raw = &raw_all[..n * row_bytes];
            let mut w_deq = vec![0.0f32; n * full_k];
            for row in 0..n {
                dequant_row(
                    GgmlType::Q4K,
                    &w_raw[row * row_bytes..(row + 1) * row_bytes],
                    &mut w_deq[row * full_k..(row + 1) * full_k],
                )
                .unwrap();
            }
            let m = 64usize;
            let x: Vec<f32> = (0..m * full_k)
                .map(|i| (((i * 29 + 3) % 53) as f32 - 26.0) * 0.03)
                .collect();
            run_gemm_case(
                &format!("real_{t_name}_wide"),
                wide_h,
                128,
                64,
                m,
                n,
                full_k,
                w_raw,
                &w_deq,
                &x,
                false,
            );
            run_gemm_case(
                &format!("real_{t_name}_narrow"),
                narrow_h,
                64,
                32,
                m,
                n,
                full_k,
                w_raw,
                &w_deq,
                &x,
                false,
            );
        }
    }

    // Event-timed microbenchmark comparing FP16 WMMA vs FP8 Double-K WMMA on realistic shapes (~25 MB VRAM)
    let bench_n = 4096usize;
    let bench_k = 4096usize;
    let max_m = 256usize;
    let nb = bench_k / 256;
    let mut w_bench = vec![0u8; bench_n * nb * 144];
    for (idx, byte) in w_bench.iter_mut().enumerate() {
        *byte = ((idx * 17 + 3) & 0xFF) as u8;
    }
    let x_bench: Vec<f32> = (0..max_m * bench_k)
        .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let mut d_w = DeviceBuf::alloc(w_bench.len()).unwrap();
    let mut d_x = DeviceBuf::alloc(x_bench.len() * 4).unwrap();
    let d_y = DeviceBuf::alloc(max_m * bench_n * 4).unwrap();
    d_w.copy_from_host(&w_bench).unwrap();
    d_x.copy_from_host(to_bytes(&x_bench)).unwrap();
    stream.synchronize().unwrap();

    for &m in &[128usize, 256usize] {
        let time_kernel = |handle: KernelHandle| -> f32 {
            let grid = [(bench_n as u32).div_ceil(128), (m as u32).div_ceil(64), 1];
            let block = [256, 1, 1];
            for _ in 0..10 {
                launch(
                    &ctx,
                    &stream,
                    handle,
                    grid,
                    block,
                    vec![
                        ArgVal::Ptr(d_w.as_ptr()),
                        ArgVal::Ptr(d_x.as_ptr()),
                        ArgVal::Ptr(ptr::null_mut()),
                        ArgVal::Ptr(d_y.as_ptr()),
                        ArgVal::U32(m as u32),
                        ArgVal::U32(bench_n as u32),
                        ArgVal::U32(bench_k as u32),
                    ],
                );
            }
            stream.synchronize().unwrap();
            let ev0 = HipEvent::new().unwrap();
            let ev1 = HipEvent::new().unwrap();
            ev0.record(&stream).unwrap();
            for _ in 0..20 {
                launch(
                    &ctx,
                    &stream,
                    handle,
                    grid,
                    block,
                    vec![
                        ArgVal::Ptr(d_w.as_ptr()),
                        ArgVal::Ptr(d_x.as_ptr()),
                        ArgVal::Ptr(ptr::null_mut()),
                        ArgVal::Ptr(d_y.as_ptr()),
                        ArgVal::U32(m as u32),
                        ArgVal::U32(bench_n as u32),
                        ArgVal::U32(bench_k as u32),
                    ],
                );
            }
            ev1.record(&stream).unwrap();
            ev1.synchronize().unwrap();
            HipEvent::elapsed_ms(&ev0, &ev1).unwrap() / 20.0
        };
        let fp16_ms = time_kernel(fp16_wide_h);
        let fp8_ms = time_kernel(wide_h);
        let fp16_tflops =
            (2.0 * m as f64 * bench_n as f64 * bench_k as f64) / (fp16_ms as f64 * 1e9);
        let fp8_tflops = (2.0 * m as f64 * bench_n as f64 * bench_k as f64) / (fp8_ms as f64 * 1e9);
        eprintln!(
            "[wmma_q4k_bench m={m} n={bench_n} k={bench_k}] fp16={fp16_ms:.3}ms ({fp16_tflops:.2} TFLOPS) | fp8={fp8_ms:.3}ms ({fp8_tflops:.2} TFLOPS) | speedup={:.2}x",
            fp16_ms / fp8_ms
        );
    }
}

#[test]
fn kv_cache_fp8_adversarial() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let freq_base = 1_000_000.0f32;
    let eps = 1e-6f32;

    // 1. Test kv_cache_append_fp8 -> gqa_attn_fp8 with extreme head-magnitude imbalance
    for &(head_dim, start_pos, m) in &[
        (128usize, 0u32, 1usize),
        (128, 64, 7),
        (64, 0, 1),
        (64, 64, 7),
        (96, 0, 1),
        (96, 64, 7),
    ] {
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let total_kv = start_pos as usize + m;

        // Seed history [0..start_pos) + new tokens [start_pos..start_pos + m)
        let mut q = vec![0.0f32; m * n_heads * head_dim];
        let mut hist_k = vec![0.0f32; total_kv * n_kv_heads * head_dim];
        let mut hist_v = vec![0.0f32; total_kv * n_kv_heads * head_dim];
        let kv_group = n_heads / n_kv_heads;
        for tok in 0..m {
            for h in 0..n_heads {
                // Pair inverse Q magnitude with KV head scale so kvh=0 (200.0) & kvh=1 (1e-3)
                // keep O(1..10) softmax logits while stress-testing dynamic FP8 head scaling.
                let kvh = h / kv_group;
                let mag = if kvh == 0 { 0.01 } else { 2000.0 };
                for d in 0..head_dim {
                    q[(tok * n_heads + h) * head_dim + d] =
                        mag * ((((tok * 13 + h * 7 + d * 3) % 29) as f32) - 14.0) * 0.04;
                }
            }
        }
        for t in 0..total_kv {
            for kvh in 0..n_kv_heads {
                // Head 0 huge (200.0), Head 1 tiny (1e-3), varying by token too
                let scale_k = if kvh == 0 { 200.0 } else { 1e-3 };
                let scale_v = if t % 3 == 0 { 150.0 } else { 2e-3 };
                for d in 0..head_dim {
                    let off = (t * n_kv_heads + kvh) * head_dim + d;
                    hist_k[off] =
                        scale_k * ((((t * 11 + kvh * 5 + d * 7) % 23) as f32) - 11.0) * 0.08;
                    hist_v[off] =
                        scale_v * ((((t * 17 + kvh * 3 + d * 9) % 31) as f32) - 15.0) * 0.06;
                }
            }
        }

        let kv_slots = total_kv * n_kv_heads;
        let mut d_q = GuardedDeviceBuf::alloc(q.len() * 4);
        let d_kc = GuardedDeviceBuf::alloc(kv_slots * head_dim);
        let d_vc = GuardedDeviceBuf::alloc(kv_slots * head_dim);
        let d_ks = GuardedDeviceBuf::alloc(kv_slots * 4);
        let d_vs = GuardedDeviceBuf::alloc(kv_slots * 4);
        let mut d_pos = GuardedDeviceBuf::alloc(4);
        let d_out = GuardedDeviceBuf::alloc(q.len() * 4);
        d_q.copy_from_host(to_bytes(&q));

        // Populate prefix [0..start_pos) if any via pos=0 append, then append [start_pos..start_pos+m)
        if start_pos > 0 {
            let prefix_len = start_pos as usize * n_kv_heads * head_dim;
            let mut d_pk = GuardedDeviceBuf::alloc(prefix_len * 4);
            let mut d_pv = GuardedDeviceBuf::alloc(prefix_len * 4);
            d_pk.copy_from_host(to_bytes(&hist_k[..prefix_len]));
            d_pv.copy_from_host(to_bytes(&hist_v[..prefix_len]));
            d_pos.copy_from_host(&0u32.to_le_bytes());
            launch(
                &ctx,
                &stream,
                ctx.infer.kv_cache_append_fp8,
                [start_pos, n_kv_heads as u32, 1],
                [ctx.wave_size, 1, 1],
                vec![
                    ArgVal::Ptr(d_pk.as_ptr()),
                    ArgVal::Ptr(d_pv.as_ptr()),
                    ArgVal::Ptr(d_kc.as_ptr()),
                    ArgVal::Ptr(d_vc.as_ptr()),
                    ArgVal::Ptr(d_ks.as_ptr()),
                    ArgVal::Ptr(d_vs.as_ptr()),
                    ArgVal::Ptr(d_pos.as_ptr()),
                    ArgVal::U32(start_pos),
                    ArgVal::U32(n_kv_heads as u32),
                    ArgVal::U32(head_dim as u32),
                ],
            );
            stream.synchronize().unwrap();
            d_pk.assert_guards_intact("append_fp8 prefix k");
            d_pv.assert_guards_intact("append_fp8 prefix v");
        }

        let new_off = start_pos as usize * n_kv_heads * head_dim;
        let mut d_nk = GuardedDeviceBuf::alloc(m * n_kv_heads * head_dim * 4);
        let mut d_nv = GuardedDeviceBuf::alloc(m * n_kv_heads * head_dim * 4);
        d_nk.copy_from_host(to_bytes(&hist_k[new_off..]));
        d_nv.copy_from_host(to_bytes(&hist_v[new_off..]));
        d_pos.copy_from_host(&start_pos.to_le_bytes());
        launch(
            &ctx,
            &stream,
            ctx.infer.kv_cache_append_fp8,
            [m as u32, n_kv_heads as u32, 1],
            [ctx.wave_size, 1, 1],
            vec![
                ArgVal::Ptr(d_nk.as_ptr()),
                ArgVal::Ptr(d_nv.as_ptr()),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_ks.as_ptr()),
                ArgVal::Ptr(d_vs.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.gqa_attn_fp8,
            [n_heads as u32, m as u32, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_ks.as_ptr()),
                ArgVal::Ptr(d_vs.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_kc.assert_guards_intact("gqa_fp8 kc");
        d_vc.assert_guards_intact("gqa_fp8 vc");
        d_ks.assert_guards_intact("gqa_fp8 ks");
        d_vs.assert_guards_intact("gqa_fp8 vs");
        d_out.assert_guards_intact("gqa_fp8 out");

        let mut gpu_out = vec![0.0f32; q.len()];
        d_out.copy_to_host(to_bytes_mut(&mut gpu_out));
        assert!(
            gpu_out.iter().all(|v| v.is_finite()),
            "gqa_attn_fp8 non-finite output"
        );

        // CPU FP32 reference AND exact OCP E4M3 quantized CPU oracle
        let quantize_head_ocp_e4m3 = |src: &[f32]| -> Vec<f32> {
            let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax <= 0.0 {
                return vec![0.0; src.len()];
            }
            let inv = 440.0f32 / amax;
            let s = amax * (1.0f32 / 440.0f32);
            src.iter()
                .map(|&v| ocp_e4m3_to_f32(f32_to_ocp_e4m3(v * inv)) * s)
                .collect()
        };
        let mut qk_e4m3 = vec![0.0f32; hist_k.len()];
        let mut qv_e4m3 = vec![0.0f32; hist_v.len()];
        for slot in 0..kv_slots {
            let off = slot * head_dim;
            qk_e4m3[off..off + head_dim]
                .copy_from_slice(&quantize_head_ocp_e4m3(&hist_k[off..off + head_dim]));
            qv_e4m3[off..off + head_dim]
                .copy_from_slice(&quantize_head_ocp_e4m3(&hist_v[off..off + head_dim]));
        }

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let run_cpu_attn = |k_buf: &[f32], v_buf: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; q.len()];
            for tok in 0..m {
                let valid_kv = start_pos as usize + tok + 1;
                for h in 0..n_heads {
                    let kvh = h / kv_group;
                    let qs = &q[(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(valid_kv);
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..valid_kv {
                        let off = (t * n_kv_heads + kvh) * head_dim;
                        let dot: f32 = (0..head_dim).map(|d| qs[d] * k_buf[off + d]).sum();
                        let s = dot * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut l_sum = 0.0f32;
                    let dst = &mut out
                        [(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                    for (t, &s) in scores.iter().enumerate() {
                        let w = (s - max_s).exp();
                        l_sum += w;
                        let off = (t * n_kv_heads + kvh) * head_dim;
                        for d in 0..head_dim {
                            dst[d] += w * v_buf[off + d];
                        }
                    }
                    for v in dst.iter_mut() {
                        *v /= l_sum;
                    }
                }
            }
            out
        };
        let cpu_out = run_cpu_attn(&hist_k, &hist_v);
        let q_cpu_out = run_cpu_attn(&qk_e4m3, &qv_e4m3);
        let cos_fp32 = cosine_sim(&cpu_out, &gpu_out);
        assert!(
            cos_fp32 >= 0.995,
            "append+gqa_fp8 cosine vs fp32 too low ({cos_fp32}) at head_dim={head_dim} start_pos={start_pos} m={m}"
        );
        let cos_q = cosine_sim(&q_cpu_out, &gpu_out);
        let mut max_rel_q = 0.0f32;
        for (&a, &b) in q_cpu_out.iter().zip(&gpu_out) {
            let rel = (a - b).abs() / a.abs().max(1e-3);
            max_rel_q = max_rel_q.max(rel);
        }
        assert!(
            cos_q >= 0.9999 && max_rel_q < 1e-3,
            "append+gqa_fp8 quantized oracle mismatch (cos={cos_q}, max_rel={max_rel_q}) at head_dim={head_dim} start_pos={start_pos} m={m}"
        );
    }

    // 2. Test qk_norm_rope_kv_fp8 (with and without norm weights) -> gqa_attn_fp8
    for &(head_dim, use_norm) in &[
        (128usize, true),
        (128, false),
        (64, true),
        (64, false),
        (96, true),
        (96, false),
    ] {
        let m = 4usize;
        let start_pos = 19u32;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let q_init: Vec<f32> = (0..m * n_heads * head_dim)
            .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.08)
            .collect();
        let k_in: Vec<f32> = (0..m * n_kv_heads * head_dim)
            .map(|i| {
                let kvh = (i / head_dim) % n_kv_heads;
                let amp = if kvh == 0 { 12.0 } else { 0.02 };
                amp * ((((i * 17 + 3) % 31) as f32) - 15.0) * 0.05
            })
            .collect();
        let v_in: Vec<f32> = (0..m * n_kv_heads * head_dim)
            .map(|i| (((i * 19 + 5) % 29) as f32 - 14.0) * 0.15)
            .collect();
        let qw: Vec<f32> = (0..head_dim).map(|i| 0.8 + i as f32 * 0.003).collect();
        let kw: Vec<f32> = (0..head_dim).map(|i| 1.2 - i as f32 * 0.004).collect();

        // Populate KV cache [0..start_pos + m) by running pos=0..start_pos with small synthetic KV, then qk_norm_rope_kv_fp8 at start_pos
        let total_kv = start_pos as usize + m;
        let mut cpu_q = q_init.clone();
        let mut cpu_kc = vec![0.0f32; total_kv * n_kv_heads * head_dim];
        let mut cpu_vc = vec![0.0f32; total_kv * n_kv_heads * head_dim];
        let pre_k: Vec<f32> = (0..start_pos as usize * n_kv_heads * head_dim)
            .map(|i| (((i * 7 + 1) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let pre_v: Vec<f32> = (0..start_pos as usize * n_kv_heads * head_dim)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        cpu_kc[..pre_k.len()].copy_from_slice(&pre_k);
        cpu_vc[..pre_v.len()].copy_from_slice(&pre_v);

        let half = head_dim / 2;
        for tok in 0..m {
            let p = start_pos as f64 + tok as f64;
            for h in 0..n_heads {
                let off = (tok * n_heads + h) * head_dim;
                let s = &mut cpu_q[off..off + head_dim];
                let ss: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = 1.0 / (ss / head_dim as f64 + eps as f64).sqrt();
                for i in 0..half {
                    let x0 = if use_norm {
                        s[i] as f64 * inv * qw[i] as f64
                    } else {
                        s[i] as f64
                    };
                    let x1 = if use_norm {
                        s[i + half] as f64 * inv * qw[i + half] as f64
                    } else {
                        s[i + half] as f64
                    };
                    let inv_freq = (freq_base as f64).powf(-2.0 * i as f64 / head_dim as f64);
                    let (sv, cv) = (p * inv_freq).sin_cos();
                    s[i] = (x0 * cv - x1 * sv) as f32;
                    s[i + half] = (x0 * sv + x1 * cv) as f32;
                }
            }
            for kvh in 0..n_kv_heads {
                let in_off = (tok * n_kv_heads + kvh) * head_dim;
                let dst_off = ((start_pos as usize + tok) * n_kv_heads + kvh) * head_dim;
                let ks = &k_in[in_off..in_off + head_dim];
                let ss: f64 = ks.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = 1.0 / (ss / head_dim as f64 + eps as f64).sqrt();
                for i in 0..half {
                    let x0 = if use_norm {
                        ks[i] as f64 * inv * kw[i] as f64
                    } else {
                        ks[i] as f64
                    };
                    let x1 = if use_norm {
                        ks[i + half] as f64 * inv * kw[i + half] as f64
                    } else {
                        ks[i + half] as f64
                    };
                    let inv_freq = (freq_base as f64).powf(-2.0 * i as f64 / head_dim as f64);
                    let (sv, cv) = (p * inv_freq).sin_cos();
                    cpu_kc[dst_off + i] = (x0 * cv - x1 * sv) as f32;
                    cpu_kc[dst_off + i + half] = (x0 * sv + x1 * cv) as f32;
                }
                cpu_vc[dst_off..dst_off + head_dim]
                    .copy_from_slice(&v_in[in_off..in_off + head_dim]);
            }
        }

        let kv_slots = total_kv * n_kv_heads;
        let mut d_q = GuardedDeviceBuf::alloc(q_init.len() * 4);
        let mut d_kin = GuardedDeviceBuf::alloc(k_in.len() * 4);
        let mut d_vin = GuardedDeviceBuf::alloc(v_in.len() * 4);
        let mut d_qw = GuardedDeviceBuf::alloc(qw.len() * 4);
        let mut d_kw = GuardedDeviceBuf::alloc(kw.len() * 4);
        let d_kc = GuardedDeviceBuf::alloc(kv_slots * head_dim);
        let d_vc = GuardedDeviceBuf::alloc(kv_slots * head_dim);
        let d_ks = GuardedDeviceBuf::alloc(kv_slots * 4);
        let d_vs = GuardedDeviceBuf::alloc(kv_slots * 4);
        let mut d_pos = GuardedDeviceBuf::alloc(4);
        let mut d_pk = GuardedDeviceBuf::alloc(pre_k.len() * 4);
        let mut d_pv = GuardedDeviceBuf::alloc(pre_v.len() * 4);
        let d_out = GuardedDeviceBuf::alloc(q_init.len() * 4);

        d_q.copy_from_host(to_bytes(&q_init));
        d_kin.copy_from_host(to_bytes(&k_in));
        d_vin.copy_from_host(to_bytes(&v_in));
        d_qw.copy_from_host(to_bytes(&qw));
        d_kw.copy_from_host(to_bytes(&kw));
        d_pk.copy_from_host(to_bytes(&pre_k));
        d_pv.copy_from_host(to_bytes(&pre_v));

        d_pos.copy_from_host(&0u32.to_le_bytes());
        launch(
            &ctx,
            &stream,
            ctx.infer.kv_cache_append_fp8,
            [start_pos, n_kv_heads as u32, 1],
            [ctx.wave_size, 1, 1],
            vec![
                ArgVal::Ptr(d_pk.as_ptr()),
                ArgVal::Ptr(d_pv.as_ptr()),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_ks.as_ptr()),
                ArgVal::Ptr(d_vs.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(start_pos),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
            ],
        );
        stream.synchronize().unwrap();

        d_pos.copy_from_host(&start_pos.to_le_bytes());
        launch(
            &ctx,
            &stream,
            ctx.infer.qk_norm_rope_kv_fp8,
            [m as u32, (n_heads + n_kv_heads) as u32, 1],
            [ctx.wave_size, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_kin.as_ptr()),
                ArgVal::Ptr(d_vin.as_ptr()),
                ArgVal::Ptr(if use_norm {
                    d_qw.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(if use_norm {
                    d_kw.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_ks.as_ptr()),
                ArgVal::Ptr(d_vs.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::F32(freq_base),
                ArgVal::F32(eps),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.gqa_attn_fp8,
            [n_heads as u32, m as u32, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_kc.as_ptr()),
                ArgVal::Ptr(d_vc.as_ptr()),
                ArgVal::Ptr(d_ks.as_ptr()),
                ArgVal::Ptr(d_vs.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(n_kv_heads as u32),
                ArgVal::U32(head_dim as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_q.assert_guards_intact("qk_rope_fp8 q");
        d_kc.assert_guards_intact("qk_rope_fp8 kc");
        d_vc.assert_guards_intact("qk_rope_fp8 vc");
        d_ks.assert_guards_intact("qk_rope_fp8 ks");
        d_vs.assert_guards_intact("qk_rope_fp8 vs");
        d_out.assert_guards_intact("qk_rope_fp8 out");

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let kv_group = n_heads / n_kv_heads;
        let mut cpu_out = vec![0.0f32; q_init.len()];
        for tok in 0..m {
            let valid_kv = start_pos as usize + tok + 1;
            for h in 0..n_heads {
                let kvh = h / kv_group;
                let qs = &cpu_q[(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                let mut scores = Vec::with_capacity(valid_kv);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..valid_kv {
                    let off = (t * n_kv_heads + kvh) * head_dim;
                    let dot: f32 = (0..head_dim).map(|d| qs[d] * cpu_kc[off + d]).sum();
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut l_sum = 0.0f32;
                let dst = &mut cpu_out
                    [(tok * n_heads + h) * head_dim..(tok * n_heads + h + 1) * head_dim];
                for (t, &s) in scores.iter().enumerate() {
                    let w = (s - max_s).exp();
                    l_sum += w;
                    let off = (t * n_kv_heads + kvh) * head_dim;
                    for d in 0..head_dim {
                        dst[d] += w * cpu_vc[off + d];
                    }
                }
                for v in dst.iter_mut() {
                    *v /= l_sum;
                }
            }
        }
        let mut gpu_out = vec![0.0f32; q_init.len()];
        d_out.copy_to_host(to_bytes_mut(&mut gpu_out));
        let cos = cosine_sim(&cpu_out, &gpu_out);
        assert!(
            cos >= 0.995,
            "qk_norm_rope_kv_fp8+gqa cosine too low ({cos}) at head_dim={head_dim} use_norm={use_norm}"
        );
    }
}

#[test]
fn adversarial_gated_delta_net_step() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let handle = ctx.infer.gated_delta_net_step_f32;

    let cpu_gdn_step = |q: &[f32],
                        k: &[f32],
                        v: &[f32],
                        alpha: &[f32],
                        beta: &[f32],
                        state: &mut [f32],
                        m: usize,
                        n_heads: usize,
                        d_k: usize,
                        d_v: usize|
     -> Vec<f32> {
        let mut out = vec![0.0f32; m * n_heads * d_v];
        for t in 0..m {
            for h in 0..n_heads {
                let a = alpha[t * n_heads + h] as f64;
                let b = beta[t * n_heads + h] as f64;
                let k_off = (t * n_heads + h) * d_k;
                let v_off = (t * n_heads + h) * d_v;
                let st_off = h * d_k * d_v;
                for j in 0..d_v {
                    let mut v_hat = 0.0f64;
                    for i in 0..d_k {
                        v_hat += (k[k_off + i] as f64) * (a * (state[st_off + i * d_v + j] as f64));
                    }
                    let delta = b * ((v[v_off + j] as f64) - v_hat);
                    let mut oj = 0.0f64;
                    for i in 0..d_k {
                        let s_new = a * (state[st_off + i * d_v + j] as f64)
                            + (k[k_off + i] as f64) * delta;
                        state[st_off + i * d_v + j] = s_new as f32;
                        oj += (q[k_off + i] as f64) * s_new;
                    }
                    out[v_off + j] = oj as f32;
                }
            }
        }
        out
    };

    let run_gdn = |m: usize,
                   n_heads: usize,
                   d_k: usize,
                   d_v: usize,
                   q: &[f32],
                   k: &[f32],
                   v: &[f32],
                   alpha: &[f32],
                   beta: &[f32],
                   init_state: &[f32]|
     -> (Vec<f32>, Vec<f32>) {
        let mut d_q = GuardedDeviceBuf::alloc(q.len().max(1) * 4);
        let mut d_k_buf = GuardedDeviceBuf::alloc(k.len().max(1) * 4);
        let mut d_v_buf = GuardedDeviceBuf::alloc(v.len().max(1) * 4);
        let mut d_a = GuardedDeviceBuf::alloc(alpha.len().max(1) * 4);
        let mut d_b = GuardedDeviceBuf::alloc(beta.len().max(1) * 4);
        let mut d_s = GuardedDeviceBuf::alloc(init_state.len() * 4);
        let mut d_out = GuardedDeviceBuf::alloc(v.len().max(1) * 4);
        if !q.is_empty() {
            d_q.copy_from_host(to_bytes(q));
            d_k_buf.copy_from_host(to_bytes(k));
            d_v_buf.copy_from_host(to_bytes(v));
            d_a.copy_from_host(to_bytes(alpha));
            d_b.copy_from_host(to_bytes(beta));
        } else {
            d_q.copy_from_host(&[0u8; 4]);
            d_k_buf.copy_from_host(&[0u8; 4]);
            d_v_buf.copy_from_host(&[0u8; 4]);
            d_a.copy_from_host(&[0u8; 4]);
            d_b.copy_from_host(&[0u8; 4]);
            d_out.copy_from_host(&123.25f32.to_le_bytes());
        }
        d_s.copy_from_host(to_bytes(init_state));
        launch(
            &ctx,
            &stream,
            handle,
            [n_heads as u32, 1, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_k_buf.as_ptr()),
                ArgVal::Ptr(d_v_buf.as_ptr()),
                ArgVal::Ptr(d_a.as_ptr()),
                ArgVal::Ptr(d_b.as_ptr()),
                ArgVal::Ptr(d_s.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(d_k as u32),
                ArgVal::U32(d_v as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_q.assert_guards_intact("gdn q");
        d_k_buf.assert_guards_intact("gdn k");
        d_v_buf.assert_guards_intact("gdn v");
        d_a.assert_guards_intact("gdn alpha");
        d_b.assert_guards_intact("gdn beta");
        d_s.assert_guards_intact("gdn state");
        d_out.assert_guards_intact("gdn out");
        let mut st_out = vec![0.0f32; init_state.len()];
        d_s.copy_to_host(to_bytes_mut(&mut st_out));
        let mut y_out = vec![0.0f32; v.len().max(1)];
        d_out.copy_to_host(to_bytes_mut(&mut y_out));
        if v.is_empty() {
            assert_eq!(y_out[0], 123.25f32, "m=0 must leave out untouched");
            y_out.clear();
        }
        (st_out, y_out)
    };

    // 1. Standard shapes & d_v = 160 (non-multiple of blockDim = 128)
    for &(m, n_heads, d_k, d_v) in &[(1usize, 3usize, 64usize, 64usize), (7, 4, 128, 160)] {
        let q: Vec<f32> = (0..m * n_heads * d_k)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let k: Vec<f32> = (0..m * n_heads * d_k)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..m * n_heads * d_v)
            .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.04)
            .collect();
        let alpha: Vec<f32> = (0..m * n_heads)
            .map(|i| 0.7 + ((i % 5) as f32) * 0.05)
            .collect();
        let beta: Vec<f32> = (0..m * n_heads)
            .map(|i| 0.2 + ((i % 7) as f32) * 0.08)
            .collect();
        let init_state: Vec<f32> = (0..n_heads * d_k * d_v)
            .map(|i| (((i * 11 + 1) % 19) as f32 - 9.0) * 0.02)
            .collect();

        let mut cpu_st = init_state.clone();
        let cpu_out = cpu_gdn_step(&q, &k, &v, &alpha, &beta, &mut cpu_st, m, n_heads, d_k, d_v);
        let (gpu_st, gpu_out) =
            run_gdn(m, n_heads, d_k, d_v, &q, &k, &v, &alpha, &beta, &init_state);

        let max_o = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_s = cpu_st
            .iter()
            .zip(&gpu_st)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_o < 1e-4 && max_s < 1e-4,
            "gdn parity failed (m={m}, d_k={d_k}, d_v={d_v}): max_o={max_o}, max_s={max_s}"
        );

        // Sequential equivalence invariant: running 7 steps of m=1 == chunked m=7
        if m == 7 {
            let mut seq_st = init_state.clone();
            let mut seq_out = Vec::with_capacity(gpu_out.len());
            for t in 0..m {
                let ko = t * n_heads * d_k..(t + 1) * n_heads * d_k;
                let vo = t * n_heads * d_v..(t + 1) * n_heads * d_v;
                let ho = t * n_heads..(t + 1) * n_heads;
                let (ns, yo) = run_gdn(
                    1,
                    n_heads,
                    d_k,
                    d_v,
                    &q[ko.clone()],
                    &k[ko],
                    &v[vo],
                    &alpha[ho.clone()],
                    &beta[ho],
                    &seq_st,
                );
                seq_st = ns;
                seq_out.extend_from_slice(&yo);
            }
            let seq_diff = gpu_out
                .iter()
                .zip(&seq_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                seq_diff < 1e-4,
                "chunked m=7 vs sequential m=1 diverged: {seq_diff}"
            );
        }
    }

    // 2. Algebraic invariants: alpha=0 wipes prior state (depends only on new outer(k, beta*v));
    //    beta=0 leaves state purely scaled by alpha.
    {
        let (m, n_heads, d_k, d_v) = (1usize, 2usize, 64usize, 64usize);
        let q: Vec<f32> = vec![0.25; n_heads * d_k];
        let k: Vec<f32> = (0..n_heads * d_k).map(|i| (i % 7) as f32 * 0.1).collect();
        let v: Vec<f32> = (0..n_heads * d_v).map(|i| (i % 11) as f32 * 0.1).collect();
        let init_state: Vec<f32> = (0..n_heads * d_k * d_v)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.2)
            .collect();

        let (st_wipe, _) = run_gdn(
            m,
            n_heads,
            d_k,
            d_v,
            &q,
            &k,
            &v,
            &vec![0.0; n_heads],
            &vec![0.5; n_heads],
            &init_state,
        );
        let (st_from_zero, _) = run_gdn(
            m,
            n_heads,
            d_k,
            d_v,
            &q,
            &k,
            &v,
            &vec![0.0; n_heads],
            &vec![0.5; n_heads],
            &vec![0.0; init_state.len()],
        );
        let wipe_diff = st_wipe
            .iter()
            .zip(&st_from_zero)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(wipe_diff < 1e-6, "alpha=0 state wipe failed: {wipe_diff}");

        let (st_decay, _) = run_gdn(
            m,
            n_heads,
            d_k,
            d_v,
            &q,
            &k,
            &v,
            &vec![0.75; n_heads],
            &vec![0.0; n_heads],
            &init_state,
        );
        let decay_diff = st_decay
            .iter()
            .zip(&init_state)
            .map(|(g, s)| (g - 0.75 * s).abs())
            .fold(0.0f32, f32::max);
        assert!(decay_diff < 1e-5, "beta=0 pure decay failed: {decay_diff}");

        // m = 0 safe no-op
        let (st_noop, _) = run_gdn(0, n_heads, d_k, d_v, &[], &[], &[], &[], &[], &init_state);
        assert_eq!(st_noop, init_state);
    }
}

#[test]
fn adversarial_gemv_q4_k_decode_and_bench() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let build_q4k = |n: usize, k: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let nb = k / 256;
        let mut raw = vec![0u8; n * nb * 144];
        for row in 0..n {
            for b in 0..nb {
                if row == 0 && b == 0 && n > 1 {
                    continue;
                }
                let off = (row * nb + b) * 144;
                raw[off..off + 2].copy_from_slice(
                    &f32_to_f16_bits(0.02 + ((row + b + seed) % 5) as f32 * 0.004).to_le_bytes(),
                );
                raw[off + 2..off + 4].copy_from_slice(
                    &f32_to_f16_bits(0.01 + ((row * 3 + b + seed) % 4) as f32 * 0.003)
                        .to_le_bytes(),
                );
                for j in 0..12 {
                    raw[off + 4 + j] = (((row * 7 + b * 5 + j + seed) % 63) + 1) as u8;
                }
                for j in 0..128 {
                    let lo = ((row + b + j * 3 + seed) % 16) as u8;
                    let hi = ((row * 5 + b + j * 7 + seed) % 16) as u8;
                    raw[off + 16 + j] = lo | (hi << 4);
                }
            }
        }
        let mut deq = vec![0.0f32; n * k];
        for row in 0..n {
            dequant_row(
                GgmlType::Q4K,
                &raw[row * nb * 144..(row + 1) * nb * 144],
                &mut deq[row * k..(row + 1) * k],
            )
            .unwrap();
        }
        (raw, deq)
    };

    for &(n, k) in &[
        (1usize, 256usize),
        (7, 512),
        (13, 512),
        (19, 1024),
        (65, 1024),
    ] {
        let (wg_raw, wg_deq) = build_q4k(n, k, 1);
        let (wu_raw, wu_deq) = build_q4k(n, k, 7);
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 19 + 3) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let bias: Vec<f32> = (0..n)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.02)
            .collect();

        let mut d_wg = GuardedDeviceBuf::alloc(wg_raw.len());
        let mut d_wu = GuardedDeviceBuf::alloc(wu_raw.len());
        let mut d_x = GuardedDeviceBuf::alloc(x.len() * 4);
        let mut d_b = GuardedDeviceBuf::alloc(bias.len() * 4);
        let d_y = GuardedDeviceBuf::alloc(n * 4);
        d_wg.copy_from_host(&wg_raw);
        d_wu.copy_from_host(&wu_raw);
        d_x.copy_from_host(to_bytes(&x));
        d_b.copy_from_host(to_bytes(&bias));

        // 1. gemv_q4_k_r4_f32 and gemv_q4_k_r8_f32 (bias & no-bias)
        for (handle, rows, label) in [
            (ctx.infer.gemv_q4_k_r4_f32, 4u32, "gemv_q4_k_r4"),
            (ctx.infer.gemv_q4_k_r8_f32, 8u32, "gemv_q4_k_r8"),
        ] {
            for use_bias in [true, false] {
                let mut cpu_y = vec![0.0f32; n];
                for row in 0..n {
                    let mut acc = if use_bias { bias[row] } else { 0.0 };
                    for c in 0..k {
                        acc += wg_deq[row * k + c] * x[c];
                    }
                    cpu_y[row] = acc;
                }
                launch(
                    &ctx,
                    &stream,
                    handle,
                    [(n as u32).div_ceil(rows), 1, 1],
                    [128, 1, 1],
                    vec![
                        ArgVal::Ptr(d_wg.as_ptr()),
                        ArgVal::Ptr(d_x.as_ptr()),
                        ArgVal::Ptr(if use_bias {
                            d_b.as_ptr()
                        } else {
                            ptr::null_mut()
                        }),
                        ArgVal::Ptr(d_y.as_ptr()),
                        ArgVal::U32(n as u32),
                        ArgVal::U32(k as u32),
                    ],
                );
                stream.synchronize().unwrap();
                d_y.assert_guards_intact(label);
                let mut gpu_y = vec![0.0f32; n];
                d_y.copy_to_host(to_bytes_mut(&mut gpu_y));
                let max_diff = cpu_y
                    .iter()
                    .zip(&gpu_y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-3,
                    "{label} parity failed (n={n}, k={k}, bias={use_bias}): max_diff={max_diff}"
                );
            }
        }

        // 2. Fused 4-wave x 2-row gemv_q4_k_gate_up_silu_f32
        let mut cpu_gu = vec![0.0f32; n];
        for row in 0..n {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..k {
                g += wg_deq[row * k + c] * x[c];
                u += wu_deq[row * k + c] * x[c];
            }
            cpu_gu[row] = (g / (1.0 + (-g).exp())) * u;
        }
        let waves_per_wg = 128u32 / ctx.wave_size;
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q4_k_gate_up_silu_f32,
            [(n as u32).div_ceil(waves_per_wg), 1, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_wg.as_ptr()),
                ArgVal::Ptr(d_wu.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        d_wg.assert_guards_intact("gate_up wg");
        d_wu.assert_guards_intact("gate_up wu");
        d_y.assert_guards_intact("gate_up y");
        let mut gpu_gu = vec![0.0f32; n];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_gu));
        let mut max_gu = 0.0f32;
        let mut max_rel = 0.0f32;
        for (&a, &b) in cpu_gu.iter().zip(&gpu_gu) {
            let diff = (a - b).abs();
            max_gu = max_gu.max(diff);
            max_rel = max_rel.max(diff / a.abs().max(1.0));
        }
        assert!(
            max_gu < 1e-3 || max_rel < 2e-4,
            "gemv_q4_k_gate_up_silu_f32 failed (n={n}, k={k}): max_diff={max_gu} max_rel={max_rel}"
        );
    }

    // 3. Qwen3-8B FFN decode bandwidth microbenchmark (~56 MB VRAM)
    let (n_ff, k_emb) = (12288usize, 4096usize);
    let nb = k_emb / 256;
    let w_bytes = n_ff * nb * 144;
    let mut d_wg = DeviceBuf::alloc(w_bytes).unwrap();
    let mut d_wu = DeviceBuf::alloc(w_bytes).unwrap();
    let mut d_x = DeviceBuf::alloc(k_emb * 4).unwrap();
    let mut d_xg = DeviceBuf::alloc(n_ff * 4).unwrap();
    let d_g = DeviceBuf::alloc(n_ff * 4).unwrap();
    let d_u = DeviceBuf::alloc(n_ff * 4).unwrap();
    let d_down = DeviceBuf::alloc(k_emb * 4).unwrap();
    d_wg.zero_async(&stream).unwrap();
    d_wu.zero_async(&stream).unwrap();
    d_x.zero_async(&stream).unwrap();
    d_xg.zero_async(&stream).unwrap();
    stream.synchronize().unwrap();

    let waves_per_wg = 128u32 / ctx.wave_size;
    let fused_grid = [(n_ff as u32).div_ceil(waves_per_wg), 1, 1];
    let r4_grid = [(n_ff as u32).div_ceil(4), 1, 1];
    let silu_grid = [((n_ff as u32) / 4).div_ceil(256), 1, 1];
    let down_grid = [(k_emb as u32).div_ceil(4), 1, 1];

    let time_fn = |f: &dyn Fn()| -> f32 {
        for _ in 0..8 {
            f();
        }
        stream.synchronize().unwrap();
        let e0 = HipEvent::new().unwrap();
        let e1 = HipEvent::new().unwrap();
        e0.record(&stream).unwrap();
        for _ in 0..32 {
            f();
        }
        e1.record(&stream).unwrap();
        e1.synchronize().unwrap();
        HipEvent::elapsed_ms(&e0, &e1).unwrap() / 32.0
    };

    let ms_fused = time_fn(&|| {
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q4_k_gate_up_silu_f32,
            fused_grid,
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_wg.as_ptr()),
                ArgVal::Ptr(d_wu.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(d_g.as_ptr()),
                ArgVal::U32(n_ff as u32),
                ArgVal::U32(k_emb as u32),
            ],
        );
    });
    let ms_unfused = time_fn(&|| {
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q4_k_r4_f32,
            r4_grid,
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_wg.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(ptr::null_mut()),
                ArgVal::Ptr(d_g.as_ptr()),
                ArgVal::U32(n_ff as u32),
                ArgVal::U32(k_emb as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q4_k_r4_f32,
            r4_grid,
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_wu.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(ptr::null_mut()),
                ArgVal::Ptr(d_u.as_ptr()),
                ArgVal::U32(n_ff as u32),
                ArgVal::U32(k_emb as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.silu_mul_f32,
            silu_grid,
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_g.as_ptr()),
                ArgVal::Ptr(d_u.as_ptr()),
                ArgVal::Ptr(d_g.as_ptr()),
                ArgVal::U32(n_ff as u32),
            ],
        );
    });
    let ms_down = time_fn(&|| {
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q4_k_r4_f32,
            down_grid,
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_wg.as_ptr()),
                ArgVal::Ptr(d_xg.as_ptr()),
                ArgVal::Ptr(ptr::null_mut()),
                ArgVal::Ptr(d_down.as_ptr()),
                ArgVal::U32(k_emb as u32),
                ArgVal::U32(n_ff as u32),
            ],
        );
    });
    let fused_gbps = (w_bytes as f64 * 2.0) / (ms_fused as f64 * 1e6);
    let unfused_gbps = (w_bytes as f64 * 2.0) / (ms_unfused as f64 * 1e6);
    let down_gbps = (w_bytes as f64) / (ms_down as f64 * 1e6);
    eprintln!(
        "[decode_q4k_bw 8B_FFN] fused_gu={ms_fused:.3}ms ({fused_gbps:.1} GB/s) vs 2xr4+silu={ms_unfused:.3}ms ({unfused_gbps:.1} GB/s) | down_r4={ms_down:.3}ms ({down_gbps:.1} GB/s)"
    );
}

/// Q5_K is the head's encoding (`output.weight`) and three of the attention projections, so
/// its GEMV is on the per-token critical path. The case matrix attacks the layout: a
/// super-block is four 32-byte nibble groups with a scale/min pair each plus a high-bit
/// plane, and the kernel indexes those by *sub-block* (lane -> 32-element sub-block) rather
/// than by super-block. A mapping bug moves elements between sub-blocks, which a single
/// all-ones row cannot see, so the patterns below vary every field independently.
#[test]
fn adversarial_linear_q5_k_parity() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let run_case = |label: &str, raw: &[u8], m: usize, n: usize, k: usize, use_bias: bool| {
        let row_bytes = GgmlType::Q5K.tensor_byte_len(k).unwrap();
        assert_eq!(raw.len(), n * row_bytes);
        let mut deq_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_row(
                GgmlType::Q5K,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_w[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 29 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 1.0) * 0.05).collect();
        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for r in 0..n {
                let mut acc = if use_bias { bias[r] } else { 0.0 };
                for c in 0..k {
                    acc += deq_w[r * k + c] * x[tok * k + c];
                }
                cpu_y[tok * n + r] = acc;
            }
        }

        let mut d_w = DeviceBuf::alloc(raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(bias.len() * 4).unwrap();
        let d_y = DeviceBuf::alloc(cpu_y.len() * 4).unwrap();
        d_w.copy_from_host(raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        if use_bias {
            d_b.copy_from_host(to_bytes(&bias)).unwrap();
        }
        let waves_per_wg = 8u32;
        launch(
            &ctx,
            &stream,
            ctx.infer.linear_q5_k,
            [(n as u32).div_ceil(waves_per_wg), m as u32, 1],
            [ctx.wave_size * waves_per_wg, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        let mut max_diff = 0.0f32;
        let mut max_rel = 0.0f32;
        for (&a, &b) in cpu_y.iter().zip(&gpu_y) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            max_rel = max_rel.max(d / a.abs().max(1.0));
        }
        assert!(
            max_diff < 2e-3 || max_rel < 2e-5,
            "{label} parity failed (m={m}, n={n}, k={k}, bias={use_bias}): max_diff={max_diff} max_rel={max_rel}"
        );
    };

    // Synthetic super-blocks: every field independent, plus a zero block and a block with
    // every high bit set and all scales at their maxima.
    let build = |n: usize, k: usize| -> Vec<u8> {
        let nb = k / 256;
        let mut raw = vec![0u8; n * nb * 176];
        for r in 0..n {
            for b in 0..nb {
                let off = (r * nb + b) * 176;
                if r == 0 && b == 0 {
                    continue; // all-zero super-block: d = dmin = scales = 0
                }
                let d = if r % 2 == 0 { 0.031_f32 } else { -0.017 };
                raw[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                let dmin = if b % 2 == 0 { 0.021_f32 } else { -0.013 };
                raw[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
                for s in 0..12 {
                    raw[off + 4 + s] = ((r * 37 + b * 17 + s * 11) & 0xFF) as u8;
                }
                for s in 0..32 {
                    raw[off + 16 + s] = if r == n - 1 {
                        0xFF
                    } else {
                        ((r * 53 + b * 29 + s * 7) & 0xFF) as u8
                    };
                }
                for s in 0..128 {
                    raw[off + 48 + s] = ((r * 71 + b * 41 + s * 13) & 0xFF) as u8;
                }
            }
        }
        raw
    };

    // The model's real width (2304 = 9 super-blocks, i.e. 72 sub-blocks over 32 lanes) and
    // the small boundaries around one super-block.
    for &(m, n, k) in &[
        (1usize, 3usize, 256usize),
        (2, 4, 512),
        (3, 5, 1024),
        (1, 3, 2304),
        (2, 2, 2304),
    ] {
        let raw = build(n, k);
        run_case("synth_q5_k_bias", &raw, m, n, k, true);
        run_case("synth_q5_k_nobias", &raw, m, n, k, false);
    }
}

/// BF16 is used for `attn_sink_proj` and the K/V convolution projections. The conversion is
/// exact (the low 16 mantissa bits are zero), so the only error is the summation order.
#[test]
fn adversarial_linear_bf16_parity() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &(m, n, k) in &[(1usize, 3usize, 7usize), (3, 5, 33), (2, 24, 2304)] {
        let w: Vec<u16> = (0..n * k)
            .map(|i| {
                let v = (((i * 7 + 3) % 41) as f32 - 20.0) * 0.011;
                f32_to_f16_bits(v)
            })
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let mut cpu_y = vec![0.0f32; m * n];
        for tok in 0..m {
            for r in 0..n {
                let mut acc = 0.0f32;
                for c in 0..k {
                    // BF16 -> f32 is the u16 bit pattern shifted into the exponent.
                    let wf = f32::from_bits((w[r * k + c] as u32) << 16);
                    acc += wf * x[tok * k + c];
                }
                cpu_y[tok * n + r] = acc;
            }
        }
        let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut d_w = DeviceBuf::alloc(w_bytes.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
        let d_y = DeviceBuf::alloc(cpu_y.len() * 4).unwrap();
        d_w.copy_from_host(&w_bytes).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        let waves_per_wg = 8u32;
        launch(
            &ctx,
            &stream,
            ctx.infer.linear_bf16,
            [(n as u32).div_ceil(waves_per_wg), m as u32, 1],
            [ctx.wave_size * waves_per_wg, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(ptr::null_mut()),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(m as u32),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; cpu_y.len()];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        for (&a, &b) in cpu_y.iter().zip(&gpu_y) {
            assert!(
                (a - b).abs() <= 1e-3 * a.abs().max(1.0),
                "principal bf16 mismatch m={m} n={n} k={k}: cpu={a} gpu={b}"
            );
        }
    }
}

/// The logit softcap is the last op before the argmax, so it is oracle-checked against
/// `inkling2_head::softcap` including the disabling cases (cap 0 and negative).
#[test]
fn adversarial_inkling2_softcap() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &cap in &[30.0f32, 4.0, 25.0, 0.0, -3.0, 1e-3] {
        for &n in &[1usize, 7, 300, 200_058] {
            let vals: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + 11) % 4001) as f32 - 2000.0) * 0.05)
                .collect();
            let mut gpu = vals.clone();
            let mut d = DeviceBuf::alloc(n * 4).unwrap();
            d.copy_from_host(to_bytes(&gpu)).unwrap();
            launch(
                &ctx,
                &stream,
                ctx.infer.inkling2_softcap_f32,
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(d.as_ptr()),
                    ArgVal::U32(n as u32),
                    ArgVal::F32(cap),
                ],
            );
            stream.synchronize().unwrap();
            d.copy_to_host(to_bytes_mut(&mut gpu)).unwrap();
            for (i, (&a, &b)) in vals.iter().zip(&gpu).enumerate() {
                let want = scoria_engine::inkling2_head::softcap(a, cap);
                assert!(
                    (want - b).abs() <= 1e-5,
                    "softcap mismatch cap={cap} n={n} at {i}: cpu={want} gpu={b}"
                );
            }
        }
    }
}

/// Synthetic NVFP4 expert-major slab: `experts` matrices of `rows x k`, each super-block a
/// ue4m3 row scale plus packed E2M1 nibbles. Every field varies with (row, block, sub, j) so
/// a lane-mapping or scale-index bug cannot hide.
fn synth_nvfp4(experts: usize, rows: usize, k: usize) -> Vec<u8> {
    assert_eq!(k % 64, 0);
    let nb = k / 64;
    let mut raw = vec![0u8; experts * rows * nb * 36];
    for e in 0..experts {
        for r in 0..rows {
            for b in 0..nb {
                let off = ((e * rows + r) * nb + b) * 36;
                for s in 0..4 {
                    // 0x38 == 1.0 in this encoding (exp 7, mant 0); the rest are distinct
                    // scales so a wrong sub-block index is visible.
                    raw[off + s] = 0x38 + ((r * 3 + b * 5 + s) % 8) as u8;
                }
                for s in 0..4 {
                    for j in 0..8 {
                        let lo = ((r * 7 + b * 3 + s * 5 + j) & 0xF) as u8;
                        let hi = ((r * 11 + b * 13 + s * 17 + j * 3) & 0xF) as u8;
                        raw[off + 4 + s * 8 + j] = lo | (hi << 4);
                    }
                }
            }
        }
    }
    raw
}

/// The whole indirect MoE against a CPU reference: router (ids + weights, including the
/// noaux-tc bias and the stable tie-break), bucketing, fused gate_up + softcapped SwiGLU,
/// down, and the slot-ordered weighted reduce.
#[test]
fn adversarial_moe_indirect_nvfp4_matches_cpu() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    let n_experts = 4usize;
    let m = 5usize;
    let top_k = 3usize;
    // Both operand widths must be whole NVFP4 super-blocks (64 elements). `k = 2304` is the
    // model's width: 144 sixteen-element sub-blocks over 32 lanes is 4.5 iterations, so the
    // last iteration is partial and a lane that masks wrongly loses its earlier sums.
    let ff = 128usize;
    let k = 2304usize;
    let gate_cap = 30.0f32;
    let up_cap = 4.0f32;
    let scale = 2.5f32;

    let gu = synth_nvfp4(n_experts, 2 * ff, k);
    let dn = synth_nvfp4(n_experts, k, ff);
    let outer: Vec<f32> = (0..n_experts).map(|e| 0.5 + 0.25 * e as f32).collect();
    let router_w: Vec<f32> = (0..n_experts * k)
        .map(|i| (((i * 37 + 11) % 53) as f32 - 26.0) * 0.01)
        .collect();
    // A bias that reorders the selection, which is the whole point of noaux-tc.
    let score_bias: Vec<f32> = vec![0.0, 0.45, -0.3, 0.2];
    let x: Vec<f32> = (0..m * k)
        .map(|i| (((i * 29 + 7) % 61) as f32 - 30.0) * 0.02)
        .collect();

    // ---- CPU reference ------------------------------------------------------------------
    let mut routes = Vec::new();
    for p in 0..m {
        let scores: Vec<f32> = (0..n_experts)
            .map(|e| {
                let dot: f32 = (0..k).map(|c| router_w[e * k + c] * x[p * k + c]).sum();
                1.0 / (1.0 + (-dot).exp())
            })
            .collect();
        let mut order: Vec<usize> = (0..n_experts).collect();
        order.sort_by(|&a, &b| {
            (scores[b] + score_bias[b])
                .total_cmp(&(scores[a] + score_bias[a]))
                .then(a.cmp(&b))
        });
        let indices = order[..top_k].to_vec();
        let picked: Vec<f32> = indices.iter().map(|&i| scores[i]).collect();
        let sum: f32 = picked.iter().sum::<f32>() + 1e-20;
        let weights: Vec<f32> = picked.iter().map(|w| w / sum * scale).collect();
        routes.push((indices, weights));
    }

    let mut deq_gu = vec![0f32; n_experts * 2 * ff * k];
    for e in 0..n_experts {
        for r in 0..2 * ff {
            let src = &gu[(e * 2 * ff + r) * (k / 64) * 36..(e * 2 * ff + r + 1) * (k / 64) * 36];
            scoria_gguf::dequant::dequant_row(
                GgmlType::NVFP4,
                src,
                &mut deq_gu[(e * 2 * ff + r) * k..(e * 2 * ff + r + 1) * k],
            )
            .unwrap();
        }
    }
    let mut deq_dn = vec![0f32; n_experts * k * ff];
    for e in 0..n_experts {
        for r in 0..k {
            let src = &dn[(e * k + r) * (ff / 64) * 36..(e * k + r + 1) * (ff / 64) * 36];
            scoria_gguf::dequant::dequant_row(
                GgmlType::NVFP4,
                src,
                &mut deq_dn[(e * k + r) * ff..(e * k + r + 1) * ff],
            )
            .unwrap();
        }
    }
    let mut want = vec![0f32; m * k];
    for p in 0..m {
        let (indices, weights) = &routes[p];
        let mut act = vec![0f32; top_k * ff];
        for (slot, &e) in indices.iter().enumerate() {
            for r in 0..ff {
                let g: f32 = (0..k)
                    .map(|c| deq_gu[(e * 2 * ff + r) * k + c] * x[p * k + c])
                    .sum();
                let u: f32 = (0..k)
                    .map(|c| deq_gu[(e * 2 * ff + ff + r) * k + c] * x[p * k + c])
                    .sum();
                act[slot * ff + r] = scoria_engine::inkling2_moe::softcap(g * outer[e], gate_cap)
                    * (1.0 / (1.0 + (-(g * outer[e])).exp()))
                    * scoria_engine::inkling2_moe::softcap(u * outer[e], up_cap);
            }
        }
        for (slot, &e) in indices.iter().enumerate() {
            for i in 0..k {
                let d: f32 = (0..ff)
                    .map(|c| deq_dn[(e * k + i) * ff + c] * act[slot * ff + c])
                    .sum();
                want[p * k + i] += weights[slot] * d * outer[e];
            }
        }
    }

    // ---- device ------------------------------------------------------------------------
    let mut d_gu = DeviceBuf::alloc(gu.len()).unwrap();
    let mut d_dn = DeviceBuf::alloc(dn.len()).unwrap();
    let mut d_rw = DeviceBuf::alloc(router_w.len() * 4).unwrap();
    let mut d_bias = DeviceBuf::alloc(n_experts * 4).unwrap();
    let mut d_outer = DeviceBuf::alloc(n_experts * 4).unwrap();
    let mut d_x = DeviceBuf::alloc(x.len() * 4).unwrap();
    let d_ids = DeviceBuf::alloc(m * top_k * 4).unwrap();
    let d_wts = DeviceBuf::alloc(m * top_k * 4).unwrap();
    let mut d_count = DeviceBuf::alloc(n_experts * 4).unwrap();
    let d_pos = DeviceBuf::alloc(n_experts * m * 4).unwrap();
    let d_awt = DeviceBuf::alloc(n_experts * m * 4).unwrap();
    let d_aof = DeviceBuf::alloc(m * top_k * 4).unwrap();
    let d_act = DeviceBuf::alloc(n_experts * m * ff * 4).unwrap();
    let d_down = DeviceBuf::alloc(n_experts * m * k * 4).unwrap();
    let d_out = DeviceBuf::alloc(m * k * 4).unwrap();
    d_gu.copy_from_host(&gu).unwrap();
    d_dn.copy_from_host(&dn).unwrap();
    d_rw.copy_from_host(to_bytes(&router_w)).unwrap();
    d_bias.copy_from_host(to_bytes(&score_bias)).unwrap();
    d_outer.copy_from_host(to_bytes(&outer)).unwrap();
    d_x.copy_from_host(to_bytes(&x)).unwrap();
    d_count.zero_async(&stream).unwrap();

    let mt = 2u32;

    let rpw = 256u32 / ctx.wave_size.max(1);
    launch_smem(
        &ctx,
        &stream,
        ctx.infer.inkling2_router_topk_f32,
        [1, m as u32, 1],
        [n_experts as u32, 1, 1],
        (n_experts * 4) as u32,
        vec![
            ArgVal::Ptr(d_rw.as_ptr()),
            ArgVal::Ptr(d_bias.as_ptr()),
            ArgVal::Ptr(d_x.as_ptr()),
            ArgVal::Ptr(d_ids.as_ptr()),
            ArgVal::Ptr(d_wts.as_ptr()),
            ArgVal::U32(n_experts as u32),
            ArgVal::U32(k as u32),
            ArgVal::U32(top_k as u32),
            ArgVal::F32(scale),
            ArgVal::U32(0),
        ],
    );
    launch(
        &ctx,
        &stream,
        ctx.infer.inkling2_moe_bucket_u32,
        [1, 1, 1],
        [64, 1, 1],
        vec![
            ArgVal::Ptr(d_ids.as_ptr()),
            ArgVal::Ptr(d_wts.as_ptr()),
            ArgVal::Ptr(d_count.as_ptr()),
            ArgVal::Ptr(d_pos.as_ptr()),
            ArgVal::Ptr(d_awt.as_ptr()),
            ArgVal::Ptr(d_aof.as_ptr()),
            ArgVal::U32(m as u32),
            ArgVal::U32(n_experts as u32),
            ArgVal::U32(top_k as u32),
        ],
    );
    launch(
        &ctx,
        &stream,
        ctx.infer.moe_gate_up_nvfp4,
        [
            (ff as u32).div_ceil(rpw),
            (m as u32).div_ceil(mt),
            n_experts as u32,
        ],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_gu.as_ptr()),
            ArgVal::Ptr(d_x.as_ptr()),
            ArgVal::Ptr(d_count.as_ptr()),
            ArgVal::Ptr(d_pos.as_ptr()),
            ArgVal::Ptr(d_outer.as_ptr()),
            ArgVal::Ptr(d_act.as_ptr()),
            ArgVal::U32(m as u32),
            ArgVal::U32(ff as u32),
            ArgVal::U32(k as u32),
            ArgVal::U32(mt),
            ArgVal::F32(gate_cap),
            ArgVal::F32(up_cap),
            ArgVal::Ptr(ptr::null_mut()),
            ArgVal::U32(top_k as u32),
        ],
    );
    launch(
        &ctx,
        &stream,
        ctx.infer.moe_down_nvfp4,
        [
            (k as u32).div_ceil(rpw),
            (m as u32).div_ceil(mt),
            n_experts as u32,
        ],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_dn.as_ptr()),
            ArgVal::Ptr(d_act.as_ptr()),
            ArgVal::Ptr(d_count.as_ptr()),
            ArgVal::Ptr(d_outer.as_ptr()),
            ArgVal::Ptr(d_down.as_ptr()),
            ArgVal::U32(m as u32),
            ArgVal::U32(k as u32),
            ArgVal::U32(ff as u32),
            ArgVal::U32(mt),
            ArgVal::Ptr(ptr::null_mut()),
            ArgVal::U32(top_k as u32),
        ],
    );
    launch(
        &ctx,
        &stream,
        ctx.infer.inkling2_moe_reduce_f32,
        [(k as u32).div_ceil(256), m as u32, 1],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_down.as_ptr()),
            ArgVal::Ptr(d_wts.as_ptr()),
            ArgVal::Ptr(d_aof.as_ptr()),
            ArgVal::Ptr(d_out.as_ptr()),
            ArgVal::U32(m as u32),
            ArgVal::U32(k as u32),
            ArgVal::U32(top_k as u32),
        ],
    );
    stream.synchronize().unwrap();

    // ---- compare -----------------------------------------------------------------------
    let mut got_ids = vec![0u32; m * top_k];
    let mut got_wts = vec![0f32; m * top_k];
    d_ids.copy_to_host(to_bytes_mut(&mut got_ids)).unwrap();
    d_wts.copy_to_host(to_bytes_mut(&mut got_wts)).unwrap();
    for p in 0..m {
        let (indices, weights) = &routes[p];
        for slot in 0..top_k {
            assert_eq!(
                got_ids[p * top_k + slot] as usize,
                indices[slot],
                "router id p={p} slot={slot}"
            );
            assert!(
                (got_wts[p * top_k + slot] - weights[slot]).abs() <= 1e-5,
                "router weight p={p} slot={slot}: {} vs {}",
                got_wts[p * top_k + slot],
                weights[slot]
            );
        }
    }

    let mut got = vec![0f32; m * k];
    d_out.copy_to_host(to_bytes_mut(&mut got)).unwrap();
    let mut worst = 0f32;
    for (a, b) in want.iter().zip(&got) {
        worst = worst.max((a - b).abs());
    }
    let mag = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        worst <= 1e-3 * mag.max(1.0),
        "indirect MoE parity: worst |diff| {worst} against magnitude {mag}"
    );
}

/// The relative-position bias kernel against `inkling2_attn::relative_bias`: full history,
/// a ring, and distances past the relative extent (where the bias is zero). The position is
/// read from device memory, which is what lets a captured graph replay the same launch.
#[test]
fn adversarial_inkling2_rel_bias_matches_the_host_reference() {
    use scoria_engine::inkling2_attn::relative_bias;
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &(n_heads, pos, visible, capacity) in &[
        (4usize, 10usize, 11usize, 0usize),
        (4, 40, 16, 16),
        (24, 7, 8, 0),
        (4, 1100, 1101, 0),
    ] {
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let first = pos + 1 - visible;
        let rel: Vec<f32> = (0..n_heads * d_rel)
            .map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let proj: Vec<f32> = (0..rel_extent * d_rel)
            .map(|i| (((i * 13 + 9) % 31) as f32 - 15.0) * 0.01)
            .collect();

        let pos_k: Vec<usize> = (first..=pos).collect();
        let mut want = vec![0f32; n_heads * visible];
        relative_bias(
            &rel, n_heads, d_rel, &proj, rel_extent, pos, &pos_k, &mut want,
        );

        let mut d_rel_v = DeviceBuf::alloc(rel.len() * 4).unwrap();
        let mut d_proj = DeviceBuf::alloc(proj.len() * 4).unwrap();
        let d_bias = DeviceBuf::alloc(n_heads * visible * 4).unwrap();
        // The position is read from device memory now.
        let mut d_pos = DeviceBuf::alloc(4).unwrap();
        d_rel_v.copy_from_host(to_bytes(&rel)).unwrap();
        d_proj.copy_from_host(to_bytes(&proj)).unwrap();
        d_pos.copy_from_host(to_bytes(&[pos as u32])).unwrap();
        launch(
            &ctx,
            &stream,
            ctx.infer.inkling2_rel_bias_f32,
            [n_heads as u32, 1, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_rel_v.as_ptr()),
                ArgVal::Ptr(d_proj.as_ptr()),
                ArgVal::Ptr(d_bias.as_ptr()),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(d_rel as u32),
                ArgVal::U32(rel_extent as u32),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(capacity as u32),
                ArgVal::U32(0),
                ArgVal::U32(visible as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut got = vec![0f32; n_heads * visible];
        d_bias.copy_to_host(to_bytes_mut(&mut got)).unwrap();
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "rel_bias at {i} (pos={pos}, cap={capacity}, visible={visible}): {a} vs {b}"
            );
        }
    }
}

/// The position-parallel (`grid.y = position`) attention chain against the host references:
/// a chunk of `m` positions must produce what `m` sequential CPU steps produce, including the
/// convolution cache carried across them.
#[test]
fn adversarial_inkling2_chunk_attention_kernels() {
    use scoria_engine::inkling2_attn::{
        decode_head_in_cache, relative_bias, scaled_l2_clip, short_conv1d_4tap,
        short_conv1d_4tap_dynamic,
    };
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let m = 4usize;
    let n_heads = 4usize;
    let head_dim = 128usize;
    let kv_heads = 2usize;
    let kv_dim = kv_heads * head_dim;
    let d_rel = 16usize;
    let rel_extent = 1024usize;

    // 1. Q and relative-state preparation.
    let (clip, alpha, floor) = (22.0f32, 0.05f32, 8u32);
    let q0: Vec<f32> = (0..m * n_heads * head_dim)
        .map(|i| (((i * 13 + 7) % 71) as f32 - 35.0) * 0.02)
        .collect();
    let scale: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| 0.5 + ((i * 7) % 11) as f32 * 0.1)
        .collect();
    let mut want = q0.clone();
    for p in 0..m {
        let tau = 1.0 + alpha * (((p as f32 + 1.0) / floor as f32).max(1.0)).ln();
        for h in 0..n_heads {
            let base = (p * n_heads + h) * head_dim;
            scaled_l2_clip(
                &mut want[base..base + head_dim],
                &scale[h * head_dim..(h + 1) * head_dim],
                clip,
            );
            for v in want[base..base + head_dim].iter_mut() {
                *v *= tau;
            }
        }
    }
    let mut d_q = DeviceBuf::alloc(q0.len() * 4).unwrap();
    let mut d_s = DeviceBuf::alloc(scale.len() * 4).unwrap();
    d_q.copy_from_host(to_bytes(&q0)).unwrap();
    d_s.copy_from_host(to_bytes(&scale)).unwrap();
    launch(
        &ctx,
        &stream,
        ctx.infer.q_prep_chunk_f32,
        [n_heads as u32, m as u32, 1],
        [32, 1, 1],
        vec![
            ArgVal::Ptr(d_q.as_ptr()),
            ArgVal::Ptr(d_s.as_ptr()),
            ArgVal::U32(n_heads as u32),
            ArgVal::U32(head_dim as u32),
            ArgVal::F32(clip),
            ArgVal::U32(0),
            ArgVal::F32(alpha),
            ArgVal::U32(floor),
        ],
    );
    stream.synchronize().unwrap();
    let mut got = vec![0f32; q0.len()];
    d_q.copy_to_host(to_bytes_mut(&mut got)).unwrap();
    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!((a - b).abs() <= 1e-5, "q_prep_chunk at {i}: {a} vs {b}");
    }

    // 2. Static and dynamic convolutions across the chunk, with the cache image compared.
    for dyn_mode in [false, true] {
        let channels = kvdim_or(kv_dim, dyn_mode);
        let x0: Vec<f32> = (0..m * channels)
            .map(|i| (((i * 17 + 5) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let sw: Vec<f32> = (0..channels * 4)
            .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.01)
            .collect();
        let heads = channels / head_dim;
        let dyn_w: Vec<f32> = (0..m * heads * 4)
            .map(|i| (((i * 11 + 2) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let cache0: Vec<f32> = (0..3 * channels)
            .map(|i| (((i * 5 + 3) % 17) as f32 - 8.0) * 0.03)
            .collect();

        let mut want_x = x0.clone();
        let mut want_cache = cache0.clone();
        for p in 0..m {
            let slice = &mut want_x[p * channels..(p + 1) * channels];
            if dyn_mode {
                short_conv1d_4tap_dynamic(
                    slice,
                    &sw,
                    &dyn_w[p * heads * 4..(p + 1) * heads * 4],
                    &mut want_cache,
                    channels,
                    head_dim,
                );
            } else {
                short_conv1d_4tap(slice, &sw, &mut want_cache, channels);
            }
        }

        let mut d_x = DeviceBuf::alloc(x0.len() * 4).unwrap();
        let mut d_sw = DeviceBuf::alloc(sw.len() * 4).unwrap();
        let mut d_dyn = DeviceBuf::alloc(dyn_w.len() * 4).unwrap();
        let mut d_cache = DeviceBuf::alloc(cache0.len() * 4).unwrap();
        d_x.copy_from_host(to_bytes(&x0)).unwrap();
        d_sw.copy_from_host(to_bytes(&sw)).unwrap();
        d_dyn.copy_from_host(to_bytes(&dyn_w)).unwrap();
        d_cache.copy_from_host(to_bytes(&cache0)).unwrap();
        let grid = [(channels as u32).div_ceil(256), 1, 1];
        if dyn_mode {
            launch(
                &ctx,
                &stream,
                ctx.infer.conv4_dyn_chunk_f32,
                grid,
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(d_x.as_ptr()),
                    ArgVal::Ptr(d_sw.as_ptr()),
                    ArgVal::Ptr(d_dyn.as_ptr()),
                    ArgVal::Ptr(d_cache.as_ptr()),
                    ArgVal::U32(channels as u32),
                    ArgVal::U32(head_dim as u32),
                    ArgVal::U32(m as u32),
                ],
            );
        } else {
            launch(
                &ctx,
                &stream,
                ctx.infer.conv4_chunk_f32,
                grid,
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(d_x.as_ptr()),
                    ArgVal::Ptr(d_sw.as_ptr()),
                    ArgVal::Ptr(d_cache.as_ptr()),
                    ArgVal::U32(channels as u32),
                    ArgVal::U32(m as u32),
                ],
            );
        }
        stream.synchronize().unwrap();
        let mut got_x = vec![0f32; x0.len()];
        let mut got_cache = vec![0f32; cache0.len()];
        d_x.copy_to_host(to_bytes_mut(&mut got_x)).unwrap();
        d_cache.copy_to_host(to_bytes_mut(&mut got_cache)).unwrap();
        for (i, (a, b)) in want_x.iter().zip(&got_x).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "conv chunk (dyn={dyn_mode}) at {i}: {a} vs {b}"
            );
        }
        for (i, (a, b)) in want_cache.iter().zip(&got_cache).enumerate() {
            assert_eq!(a, b, "conv chunk cache (dyn={dyn_mode}) at {i}");
        }
    }

    // 3. Bias and ring attention for the chunk, against the host pair per position.
    let q_attn: Vec<f32> = (0..m * n_heads * head_dim)
        .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.02)
        .collect();
    let rel: Vec<f32> = (0..m * n_heads * d_rel)
        .map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.02)
        .collect();
    let proj: Vec<f32> = (0..rel_extent * d_rel)
        .map(|i| (((i * 13 + 9) % 31) as f32 - 15.0) * 0.01)
        .collect();
    // One sink per position: `attn_decode_ring_chunk` must index it by position, and a shared
    // vector would hide exactly that bug.
    let sink: Vec<f32> = (0..m * n_heads)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.17 - 0.6)
        .collect();
    let pos0 = 5u32;
    let capacity = 8usize;
    let window = 8u32;
    let nk_stride = 8usize;
    let mut k_cache = vec![0f32; capacity * kv_dim];
    let mut v_cache = vec![0f32; capacity * kv_dim];
    for t in 0..(pos0 as usize + m) {
        let slot = t % capacity;
        for i in 0..kv_dim {
            k_cache[slot * kv_dim + i] = (((t * 31 + i * 7 + 3) % 53) as f32 - 26.0) * 0.02;
            v_cache[slot * kv_dim + i] = (((t * 17 + i * 11 + 5) % 41) as f32 - 20.0) * 0.03;
        }
    }
    let mut want_bias = vec![0f32; m * n_heads * nk_stride];
    let mut want_attn = vec![0f32; m * n_heads * head_dim];
    for p in 0..m {
        let kv_pos = pos0 as usize + p;
        let first = (kv_pos + 1).saturating_sub(window as usize);
        let n_k = kv_pos + 1 - first;
        let pos_k: Vec<usize> = (first..=kv_pos).collect();
        let mut row = vec![0f32; n_heads * n_k];
        relative_bias(
            &rel[p * n_heads * d_rel..(p + 1) * n_heads * d_rel],
            n_heads,
            d_rel,
            &proj,
            rel_extent,
            kv_pos,
            &pos_k,
            &mut row,
        );
        for h in 0..n_heads {
            let dst = ((p * n_heads) + h) * nk_stride;
            want_bias[dst..dst + n_k].copy_from_slice(&row[h * n_k..(h + 1) * n_k]);
            let kvh = h / (n_heads / kv_heads);
            let slots: Vec<usize> = pos_k.iter().map(|&t| t % capacity).collect();
            let out = decode_head_in_cache(
                &q_attn[(p * n_heads + h) * head_dim..(p * n_heads + h + 1) * head_dim],
                &k_cache,
                &v_cache,
                &slots,
                kv_heads,
                kvh,
                &row[h * n_k..(h + 1) * n_k],
                sink[p * n_heads + h],
            );
            want_attn[(p * n_heads + h) * head_dim..(p * n_heads + h + 1) * head_dim]
                .copy_from_slice(&out);
        }
    }

    let mut d_relv = DeviceBuf::alloc(rel.len() * 4).unwrap();
    let mut d_proj = DeviceBuf::alloc(proj.len() * 4).unwrap();
    let mut d_bias = DeviceBuf::alloc(want_bias.len() * 4).unwrap();
    // Entries past each row's `n_k` are never written by the kernel, so the buffer must start
    // zeroed for the comparison to mean "wrote the first n_k and nothing beyond".
    d_bias.zero_async(&stream).unwrap();
    let mut d_k = DeviceBuf::alloc(k_cache.len() * 4).unwrap();
    let mut d_v = DeviceBuf::alloc(v_cache.len() * 4).unwrap();
    let mut d_q = DeviceBuf::alloc(q_attn.len() * 4).unwrap();
    let mut d_sink = DeviceBuf::alloc(sink.len() * 4).unwrap();
    let d_out = DeviceBuf::alloc(want_attn.len() * 4).unwrap();
    d_relv.copy_from_host(to_bytes(&rel)).unwrap();
    d_proj.copy_from_host(to_bytes(&proj)).unwrap();
    d_k.copy_from_host(to_bytes(&k_cache)).unwrap();
    d_v.copy_from_host(to_bytes(&v_cache)).unwrap();
    d_q.copy_from_host(to_bytes(&q_attn)).unwrap();
    d_sink.copy_from_host(to_bytes(&sink)).unwrap();
    launch(
        &ctx,
        &stream,
        ctx.infer.rel_bias_chunk_f32,
        [n_heads as u32, m as u32, 1],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_relv.as_ptr()),
            ArgVal::Ptr(d_proj.as_ptr()),
            ArgVal::Ptr(d_bias.as_ptr()),
            ArgVal::U32(n_heads as u32),
            ArgVal::U32(d_rel as u32),
            ArgVal::U32(rel_extent as u32),
            ArgVal::U32(pos0),
            ArgVal::U32(m as u32),
            ArgVal::U32(capacity as u32),
            ArgVal::U32(window),
            ArgVal::U32(nk_stride as u32),
        ],
    );
    launch(
        &ctx,
        &stream,
        ctx.infer.attn_decode_ring_chunk_f32,
        [n_heads as u32, m as u32, 1],
        [32, 1, 1],
        vec![
            ArgVal::Ptr(d_q.as_ptr()),
            ArgVal::Ptr(d_k.as_ptr()),
            ArgVal::Ptr(d_v.as_ptr()),
            ArgVal::Ptr(d_bias.as_ptr()),
            ArgVal::Ptr(d_sink.as_ptr()),
            ArgVal::Ptr(d_out.as_ptr()),
            ArgVal::U32(pos0),
            ArgVal::U32(n_heads as u32),
            ArgVal::U32(kv_heads as u32),
            ArgVal::U32(head_dim as u32),
            ArgVal::U32(window),
            ArgVal::U32(capacity as u32),
            ArgVal::U32(nk_stride as u32),
            ArgVal::U32(m as u32),
        ],
    );
    stream.synchronize().unwrap();
    let mut got_bias = vec![0f32; want_bias.len()];
    d_bias.copy_to_host(to_bytes_mut(&mut got_bias)).unwrap();
    for (i, (a, b)) in want_bias.iter().zip(&got_bias).enumerate() {
        assert!((a - b).abs() <= 1e-5, "rel_bias_chunk at {i}: {a} vs {b}");
    }
    let mut got_attn = vec![0f32; want_attn.len()];
    d_out.copy_to_host(to_bytes_mut(&mut got_attn)).unwrap();
    for (i, (a, b)) in want_attn.iter().zip(&got_attn).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * a.abs().max(1.0),
            "attn chunk at {i}: {a} vs {b}"
        );
    }
}

/// `channels` for the two convolution cases: the KV width either way, so the dynamic variant
/// exercises the per-head taps.
fn kvdim_or(kv_dim: usize, _dyn: bool) -> usize {
    kv_dim
}

/// The device block-residual attention against `inkling2_model::block_attention` (the oracle):
/// `n_q` queries over the block snapshots plus the partial vector, each RMS-normalised, with a
/// non-causal softmax and a convex combination.
#[test]
fn adversarial_inkling2_block_attention() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let eps = 1e-6f32;
    for &(n_q, n_blocks, n_embd) in &[(1usize, 0usize, 64usize), (3, 4, 1024), (4, 3, 2304)] {
        let blocks: Vec<f32> = (0..n_blocks * n_embd)
            .map(|i| (((i * 13 + 5) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let partial: Vec<f32> = (0..n_embd)
            .map(|i| (((i * 29 + 7) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let queries: Vec<f32> = (0..n_q * n_embd)
            .map(|i| (((i * 17 + 3) % 43) as f32 - 21.0) * 0.02)
            .collect();
        // Reference: the same arithmetic in Rust, transcribed from `block_attention`.
        let mut want = vec![0f32; n_q * n_embd];
        {
            let mut stacked: Vec<Vec<f32>> = (0..n_blocks)
                .map(|b| blocks[b * n_embd..(b + 1) * n_embd].to_vec())
                .collect();
            stacked.push(partial.clone());
            for v in stacked.iter_mut() {
                scoria_engine::inkling2_attn::unweighted_rmsnorm(v, eps);
            }
            let scale = (n_embd as f32).sqrt().recip();
            for qi in 0..n_q {
                let q = &queries[qi * n_embd..(qi + 1) * n_embd];
                let mut w: Vec<f32> = stacked
                    .iter()
                    .map(|v| q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() * scale)
                    .collect();
                let mx = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in w.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let inv = 1.0 / sum;
                for v in w.iter_mut() {
                    *v *= inv;
                }
                for (b, v) in stacked.iter().enumerate() {
                    for (o, vi) in want[qi * n_embd..(qi + 1) * n_embd].iter_mut().zip(v) {
                        *o += w[b] * vi;
                    }
                }
            }
        }

        let mut d_q = DeviceBuf::alloc(queries.len() * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(blocks.len().max(4) * 4).unwrap();
        let mut d_p = DeviceBuf::alloc(partial.len() * 4).unwrap();
        let d_o = DeviceBuf::alloc(want.len() * 4).unwrap();
        d_q.copy_from_host(to_bytes(&queries)).unwrap();
        if !blocks.is_empty() {
            d_b.copy_from_host(to_bytes(&blocks)).unwrap();
        }
        d_p.copy_from_host(to_bytes(&partial)).unwrap();
        launch(
            &ctx,
            &stream,
            ctx.infer.block_attn_f32,
            [n_q as u32, 1, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_b.as_ptr()),
                ArgVal::Ptr(d_p.as_ptr()),
                ArgVal::Ptr(d_o.as_ptr()),
                ArgVal::U32(n_q as u32),
                ArgVal::U32(n_blocks as u32),
                ArgVal::U32(n_embd as u32),
                ArgVal::F32(eps),
            ],
        );
        stream.synchronize().unwrap();
        let mut got = vec![0f32; want.len()];
        d_o.copy_to_host(to_bytes_mut(&mut got)).unwrap();
        // A convex combination of unit-RMS vectors: compare against the magnitude, not 1e-5 of
        // an absolute value that can be ~1.
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * a.abs().max(1.0),
                "block_attn (n_q={n_q}, blocks={n_blocks}, embd={n_embd}) at {i}: {a} vs {b}"
            );
        }
    }
}

/// `embed_lookup_q5_k` against the CPU dequantiser on real `token_embd` rows. The embedding is
/// Q5_K in this checkpoint, so a captured decode needs this lookup to build its input row on
/// the card; the 32-byte high-bit plane and the packed 6-bit scale/min pairs are exactly what a
/// transcription gets wrong.
#[test]
fn adversarial_embed_lookup_q5_k() {
    let gguf = std::path::Path::new("/home/noorm/models/inkling/Inkling-2-Mini-UD-Q3_K_XL.gguf");
    if !gguf.exists() {
        eprintln!("skipping: checkpoint not present");
        return;
    }
    let file = GgufFile::open(gguf).expect("checkpoint");
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let info = file.tensor("token_embd.weight").expect("token_embd");
    assert_eq!(info.ggml_type, GgmlType::Q5K, "embedding must be Q5_K");
    let n_embd = info.dims[0] as usize;
    let rows = info.n_elements().unwrap() / n_embd;
    let row_bytes = info.ggml_type.tensor_byte_len(n_embd).unwrap();
    let bytes = file.tensor_bytes(info).unwrap();

    // A spread of rows including the first, the last and some in between.
    let ids: Vec<u32> = [0usize, 1, 7, rows / 3, rows / 2, rows - 2, rows - 1]
        .iter()
        .map(|&r| r as u32)
        .collect();
    let mut want = vec![0f32; ids.len() * n_embd];
    for (i, &id) in ids.iter().enumerate() {
        scoria_gguf::dequant::dequant_row(
            GgmlType::Q5K,
            &bytes[id as usize * row_bytes..(id as usize + 1) * row_bytes],
            &mut want[i * n_embd..(i + 1) * n_embd],
        )
        .unwrap();
    }

    let mut d_table = DeviceBuf::alloc(bytes.len()).unwrap();
    let mut d_ids = DeviceBuf::alloc(ids.len() * 4).unwrap();
    let d_out = DeviceBuf::alloc(want.len() * 4).unwrap();
    d_table.copy_from_host(bytes).unwrap();
    d_ids.copy_from_host(to_bytes(&ids)).unwrap();
    launch(
        &ctx,
        &stream,
        ctx.infer.embed_q5_k,
        [ids.len() as u32, 1, 1],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(d_table.as_ptr()),
            ArgVal::Ptr(d_ids.as_ptr()),
            ArgVal::Ptr(d_out.as_ptr()),
            ArgVal::U32(ids.len() as u32),
            ArgVal::U32(n_embd as u32),
        ],
    );
    stream.synchronize().unwrap();
    let mut got = vec![0f32; want.len()];
    d_out.copy_to_host(to_bytes_mut(&mut got)).unwrap();
    for (i, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(1.0),
            "embed_lookup_q5_k at {i}: {a} vs {b}"
        );
    }
}

/// The fused MoE epilogue against the three host steps it replaces: the slot-ordered weighted
/// reduce, `short_conv1d_4tap` (with its cache carried across the chunk), and the residual add.
#[test]
fn adversarial_inkling2_moe_reduce_postconv() {
    use scoria_engine::inkling2_attn::short_conv1d_4tap;
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &(n_embd, top_k, m, boundary, bucketed) in &[
        (64usize, 3usize, 1usize, 0u32, false),
        (64, 4, 5, 0, true),
        (256, 8, 3, 1, false),
    ] {
        let n_assign = if bucketed {
            n_embd.min(8) * m
        } else {
            m * top_k
        };
        let n_assign = n_assign.max(m * top_k);
        let down: Vec<f32> = (0..n_assign * n_embd)
            .map(|i| (((i * 17 + 5) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let weights: Vec<f32> = (0..m * top_k)
            .map(|i| 0.3 + ((i * 13) % 7) as f32 * 0.1)
            .collect();
        // Identity mapping unless the bucketed form is under test, in which case a permutation.
        let assign_of: Vec<u32> = (0..(m * top_k) as u32)
            .map(|i| {
                if bucketed {
                    (n_assign as u32 - 1) - (i % n_assign as u32)
                } else {
                    i
                }
            })
            .collect();
        let residual: Vec<f32> = (0..m * n_embd)
            .map(|i| (((i * 29 + 7) % 37) as f32 - 18.0) * 0.01)
            .collect();
        let post_w: Vec<f32> = (0..n_embd * 4)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.01)
            .collect();
        let cache0: Vec<f32> = (0..3 * n_embd)
            .map(|i| (((i * 5 + 1) % 17) as f32 - 8.0) * 0.02)
            .collect();

        // Reference: reduce, then the convolution (cache carried), then the residual.
        let mut want = vec![0f32; m * n_embd];
        let mut want_cache = cache0.clone();
        for p in 0..m {
            for i in 0..n_embd {
                let mut acc = 0.0f32;
                for slot in 0..top_k {
                    let idx = p * top_k + slot;
                    let a = assign_of[idx] as usize;
                    acc += weights[idx] * down[a * n_embd + i];
                }
                want[p * n_embd + i] = acc;
            }
            let slice = &mut want[p * n_embd..(p + 1) * n_embd];
            short_conv1d_4tap(slice, &post_w, &mut want_cache, n_embd);
            for i in 0..n_embd {
                let res = if boundary != 0 {
                    0.0
                } else {
                    residual[p * n_embd + i]
                };
                want[p * n_embd + i] += res;
            }
        }

        let mut d_down = DeviceBuf::alloc(down.len() * 4).unwrap();
        let mut d_w = DeviceBuf::alloc(weights.len() * 4).unwrap();
        let mut d_aof = DeviceBuf::alloc(assign_of.len() * 4).unwrap();
        let mut d_res = DeviceBuf::alloc(residual.len() * 4).unwrap();
        let mut d_pw = DeviceBuf::alloc(post_w.len() * 4).unwrap();
        let mut d_cache = DeviceBuf::alloc(cache0.len() * 4).unwrap();
        let d_out = DeviceBuf::alloc(want.len() * 4).unwrap();
        d_down.copy_from_host(to_bytes(&down)).unwrap();
        d_w.copy_from_host(to_bytes(&weights)).unwrap();
        d_aof.copy_from_host(to_bytes(&assign_of)).unwrap();
        d_res.copy_from_host(to_bytes(&residual)).unwrap();
        d_pw.copy_from_host(to_bytes(&post_w)).unwrap();
        d_cache.copy_from_host(to_bytes(&cache0)).unwrap();
        launch(
            &ctx,
            &stream,
            ctx.infer.moe_reduce_postconv_f32,
            [(n_embd as u32).div_ceil(256), 1, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(d_down.as_ptr()),
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_aof.as_ptr()),
                ArgVal::Ptr(d_res.as_ptr()),
                ArgVal::Ptr(d_pw.as_ptr()),
                ArgVal::Ptr(d_cache.as_ptr()),
                ArgVal::Ptr(d_out.as_ptr()),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(top_k as u32),
                ArgVal::U32(m as u32),
                ArgVal::U32(boundary),
            ],
        );
        stream.synchronize().unwrap();
        let mut got = vec![0f32; want.len()];
        let mut got_cache = vec![0f32; cache0.len()];
        d_out.copy_to_host(to_bytes_mut(&mut got)).unwrap();
        d_cache.copy_to_host(to_bytes_mut(&mut got_cache)).unwrap();
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * a.abs().max(1.0),
                "reduce_postconv (embd={n_embd}, top_k={top_k}, m={m}, boundary={boundary}) at {i}: {a} vs {b}"
            );
        }
        for (i, (a, b)) in want_cache.iter().zip(&got_cache).enumerate() {
            assert!((a - b).abs() <= 1e-6, "post-conv cache at {i}: {a} vs {b}");
        }
    }
}

/// Split-T decode attention + its merge against `inkling2_attn::decode_head_in_cache`, the CPU
/// reference. The split form must reproduce the same online softmax however the visible range
/// is divided, including when it wraps a ring.
#[test]
fn adversarial_inkling2_attn_split_merge() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let n_heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let kv_dim = kv_heads * head_dim;
    for &(pos, capacity, window, nk_stride, splits) in &[
        (10usize, 0usize, 0u32, 11usize, 1usize),
        (10, 0, 0, 11, 2),
        (40, 16, 16, 16, 4),
        (7, 0, 0, 8, 8),
        (33, 64, 32, 32, 4),
    ] {
        let slots_total = if capacity == 0 { pos + 1 } else { capacity };
        let mut k_cache = vec![0f32; slots_total * kv_dim];
        let mut v_cache = vec![0f32; slots_total * kv_dim];
        for t in 0..=pos {
            let slot = if capacity == 0 { t } else { t % capacity };
            for i in 0..kv_dim {
                k_cache[slot * kv_dim + i] = (((t * 31 + i * 7 + 3) % 53) as f32 - 26.0) * 0.02;
                v_cache[slot * kv_dim + i] = (((t * 17 + i * 11 + 5) % 41) as f32 - 20.0) * 0.03;
            }
        }
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (((i * 19 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let sink: Vec<f32> = (0..n_heads).map(|i| (i as f32 - 2.0) * 0.3).collect();
        let bias: Vec<f32> = (0..n_heads * nk_stride)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let mut d_q = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut d_k = DeviceBuf::alloc(k_cache.len() * 4).unwrap();
        let mut d_v = DeviceBuf::alloc(v_cache.len() * 4).unwrap();
        let mut d_sink = DeviceBuf::alloc(sink.len() * 4).unwrap();
        let mut d_bias = DeviceBuf::alloc(bias.len() * 4).unwrap();
        let mut d_pos = DeviceBuf::alloc(4).unwrap();
        let got_buf = DeviceBuf::alloc(q.len() * 4).unwrap();
        let d_ml = DeviceBuf::alloc(splits * n_heads * 2 * 4).unwrap();
        let d_acc = DeviceBuf::alloc(splits * n_heads * head_dim * 4).unwrap();
        d_q.copy_from_host(to_bytes(&q)).unwrap();
        d_k.copy_from_host(to_bytes(&k_cache)).unwrap();
        d_v.copy_from_host(to_bytes(&v_cache)).unwrap();
        d_sink.copy_from_host(to_bytes(&sink)).unwrap();
        d_bias.copy_from_host(to_bytes(&bias)).unwrap();
        d_pos.copy_from_host(to_bytes(&[pos as u32])).unwrap();

        // Oracle: the CPU reference the kernel is a transcription of.
        let span = if window != 0 {
            window as usize
        } else if capacity != 0 {
            capacity
        } else {
            usize::MAX
        };
        let first = (pos + 1).saturating_sub(span);
        let n_k = (pos + 1 - first).min(nk_stride);
        let slots: Vec<usize> = (first..first + n_k)
            .map(|t| if capacity != 0 { t % capacity } else { t })
            .collect();
        let mut want = vec![0f32; q.len()];
        for h in 0..n_heads {
            let kvh = h / (n_heads / kv_heads);
            let out = scoria_engine::inkling2_attn::decode_head_in_cache(
                &q[h * head_dim..(h + 1) * head_dim],
                &k_cache,
                &v_cache,
                &slots,
                kv_heads,
                kvh,
                &bias[h * nk_stride..h * nk_stride + n_k],
                sink[h],
            );
            want[h * head_dim..(h + 1) * head_dim].copy_from_slice(&out);
        }
        // Split + merge.
        launch(
            &ctx,
            &stream,
            ctx.infer.attn_decode_ring_split_f32,
            [n_heads as u32, splits as u32, 1],
            [32, 1, 1],
            vec![
                ArgVal::Ptr(d_q.as_ptr()),
                ArgVal::Ptr(d_k.as_ptr()),
                ArgVal::Ptr(d_v.as_ptr()),
                ArgVal::Ptr(d_bias.as_ptr()),
                ArgVal::Ptr(d_sink.as_ptr()),
                ArgVal::Ptr(d_ml.as_ptr()),
                ArgVal::Ptr(d_acc.as_ptr()),
                ArgVal::Ptr(d_pos.as_ptr()),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(kv_heads as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::U32(window),
                ArgVal::U32(capacity as u32),
                ArgVal::U32(nk_stride as u32),
                ArgVal::U32(splits as u32),
            ],
        );
        // The merge applies the output gate: a zero gate is sigmoid(0) = 0.5, exactly
        // representable, so the reference is the ungated value halved.
        let mut d_gate = DeviceBuf::alloc(q.len() * 4).unwrap();
        d_gate
            .copy_from_host(to_bytes(&vec![0f32; q.len()]))
            .unwrap();
        launch(
            &ctx,
            &stream,
            ctx.infer.attn_merge_f32,
            [n_heads as u32, 1, 1],
            [32, 1, 1],
            vec![
                ArgVal::Ptr(d_ml.as_ptr()),
                ArgVal::Ptr(d_acc.as_ptr()),
                ArgVal::Ptr(d_gate.as_ptr()),
                ArgVal::Ptr(got_buf.as_ptr()),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::U32(splits as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut got = vec![0f32; q.len()];
        got_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();
        for (i, (a, b)) in want.iter().zip(&got).enumerate() {
            let a = a * 0.5;
            assert!(
                (a - b).abs() <= 1e-5 * a.abs().max(1.0),
                "split/merge (pos={pos}, cap={capacity}, win={window}, splits={splits}) at {i}: {a} vs {b}"
            );
        }
    }
}

/// The two-phase message gate against the scalar definition it replaces: the latent
/// projection `z = down . [rmsnorm(hidden); rmsnorm(message)]` and the elementwise
/// `out = (1 - tanh(forget . z)) * hidden + tanh(gain . z) * message`.
///
/// The shapes attack the boundaries the launcher can produce: `rank = 1` (one block computes
/// the whole projection), `n_embd` smaller than a block (every lane past `n_embd` must not
/// write), `n_embd` not a multiple of 256 (the apply grid's ragged last block), several
/// positions (`m > 1`), and a zero message, which makes its inv norm `1/sqrt(eps)`.
#[test]
fn adversarial_inkling2_msg_gate_two_phase_matches_the_scalar_definition() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    for &(n_embd, rank, m) in &[
        (24usize, 4usize, 1usize),
        (24, 4, 3),
        (64, 1, 2),
        (257, 7, 1),
        (1, 1, 1),
        (300, 64, 2),
    ] {
        let eps = 1e-6f32;
        let total = m * n_embd;
        let hidden: Vec<f32> = (0..total)
            .map(|i| (((i * 37 + 11) % 41) as f32 - 20.0) * 0.13)
            .collect();
        let mut message: Vec<f32> = (0..total)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.07)
            .collect();
        if m == 3 {
            // A zero message exercises `rsqrt(0 + eps)` and the `tanh(gz) * 0 = 0` arm.
            for v in message.iter_mut().take(n_embd) {
                *v = 0.0;
            }
        }
        let down: Vec<f32> = (0..rank * 2 * n_embd)
            .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.011)
            .collect();
        let forget: Vec<f32> = (0..n_embd * rank)
            .map(|i| (((i * 13 + 5) % 47) as f32 - 23.0) * 0.017)
            .collect();
        let gain: Vec<f32> = (0..n_embd * rank)
            .map(|i| (((i * 19 + 9) % 43) as f32 - 21.0) * 0.013)
            .collect();

        let mut down_buf = DeviceBuf::alloc(down.len() * 4).unwrap();
        let mut hidden_buf = DeviceBuf::alloc(total * 4).unwrap();
        let mut message_buf = DeviceBuf::alloc(total * 4).unwrap();
        let mut forget_buf = DeviceBuf::alloc(forget.len() * 4).unwrap();
        let mut gain_buf = DeviceBuf::alloc(gain.len() * 4).unwrap();
        let z_buf = DeviceBuf::alloc(m * rank.max(1) * 4).unwrap();
        let mut out_buf = DeviceBuf::alloc(total * 4).unwrap();
        down_buf.copy_from_host(to_bytes(&down)).unwrap();
        hidden_buf.copy_from_host(to_bytes(&hidden)).unwrap();
        message_buf.copy_from_host(to_bytes(&message)).unwrap();
        forget_buf.copy_from_host(to_bytes(&forget)).unwrap();
        gain_buf.copy_from_host(to_bytes(&gain)).unwrap();
        out_buf
            .copy_from_host(to_bytes(&vec![0f32; total]))
            .unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.msg_gate_z_f32,
            [rank as u32, m as u32, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(down_buf.as_ptr()),
                ArgVal::Ptr(hidden_buf.as_ptr()),
                ArgVal::Ptr(message_buf.as_ptr()),
                ArgVal::Ptr(z_buf.as_ptr()),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(rank as u32),
                ArgVal::F32(eps),
                ArgVal::U32(m as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.msg_gate_apply_f32,
            [(n_embd as u32).div_ceil(256), m as u32, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(forget_buf.as_ptr()),
                ArgVal::Ptr(gain_buf.as_ptr()),
                ArgVal::Ptr(z_buf.as_ptr()),
                ArgVal::Ptr(hidden_buf.as_ptr()),
                ArgVal::Ptr(message_buf.as_ptr()),
                ArgVal::Ptr(out_buf.as_ptr()),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(rank as u32),
                ArgVal::U32(m as u32),
            ],
        );
        stream.synchronize().unwrap();

        let mut got = vec![0f32; total];
        out_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();

        for p in 0..m {
            let h = &hidden[p * n_embd..(p + 1) * n_embd];
            let mm = &message[p * n_embd..(p + 1) * n_embd];
            let inv_h = 1.0 / ((h.iter().map(|v| v * v).sum::<f32>() / n_embd as f32) + eps).sqrt();
            let inv_m =
                1.0 / ((mm.iter().map(|v| v * v).sum::<f32>() / n_embd as f32) + eps).sqrt();
            let z: Vec<f32> = (0..rank)
                .map(|r| {
                    let row = &down[r * 2 * n_embd..(r + 1) * 2 * n_embd];
                    let a: f32 = (0..n_embd).map(|i| row[i] * (h[i] * inv_h)).sum();
                    let b: f32 = (0..n_embd).map(|i| row[n_embd + i] * (mm[i] * inv_m)).sum();
                    a + b
                })
                .collect();
            for i in 0..n_embd {
                let fz: f32 = (0..rank).map(|r| forget[i * rank + r] * z[r]).sum();
                let gz: f32 = (0..rank).map(|r| gain[i * rank + r] * z[r]).sum();
                let want = (1.0 - fz.tanh()) * h[i] + gz.tanh() * mm[i];
                let at = got[p * n_embd + i];
                assert!(
                    (want - at).abs() <= 1e-4 * want.abs().max(1.0),
                    "msg gate (n_embd={n_embd}, rank={rank}, m={m}) at [{p},{i}]: {want} vs {at}"
                );
            }
        }
    }
}

/// The three fused preparation kernels against the scalar definitions they replace, which are
/// the host path's own arithmetic:
///
/// * `inkling2_prep_f32` — `scaled_l2_clip(x * scale, clip) * tau` per head for Q and for the
///   relative state, plus the two dynamic tap projections `w[r] . x_stream` for K and V;
/// * `inkling2_conv4_kv_f32` — the static and dynamic 4-tap causal convolutions over both K and
///   V, including the tap-cache shift (`lag3 <- lag2 <- lag1 <- current`);
/// * `inkling2_kv_finalize_f32` — `l2_clip` for K, `unweighted_rmsnorm` for V, and the append
///   into the ring at the slot the host computed.
///
/// Adversarial shapes: `head_dim` below, equal to and above one wave; `d_rel` not a multiple of
/// the wave; a zero head for both the clip and the RMSNorm; `has_dyn` both ways; a ring that is
/// larger than the appended row so a wrong offset writes somewhere visible.
#[test]
fn adversarial_inkling2_device_prepare_kernels_match_the_host_arithmetic() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    // ---- prep: Q, relative state, dynamic taps -------------------------------------------
    for &(n_heads, head_dim, d_rel, n_embd, n_tap) in &[
        (2usize, 8usize, 4usize, 24usize, 2usize),
        (3, 32, 16, 32, 1),
        (1, 128, 16, 40, 2),
    ] {
        let q_clip = 0.7f32;
        let rel_clip = 0.5f32;
        // The log-scale factor is computed by the kernel from the device position:
        // tau = 1 + alpha * ln(max(1, (pos + 1) / floor)), which is the host formula.
        let pos_dev = 5u32;
        let log_alpha = 0.03f32;
        let log_floor = 4u32;
        let tau = 1.0 + log_alpha * (((pos_dev + 1) as f32 / log_floor as f32).max(1.0)).ln();
        let q_scale: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| 0.5 + ((i * 7) % 11) as f32 * 0.05)
            .collect();
        let rel_scale: Vec<f32> = (0..n_heads * d_rel)
            .map(|i| 0.6 + ((i * 5) % 9) as f32 * 0.04)
            .collect();
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.21)
            .collect();
        let rel: Vec<f32> = (0..n_heads * d_rel)
            .map(|i| (((i * 17 + 5) % 31) as f32 - 15.0) * 0.19)
            .collect();
        let streams: Vec<f32> = (0..3 * n_embd)
            .map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.07)
            .collect();
        let dyn_k: Vec<f32> = (0..n_tap * n_embd)
            .map(|i| (((i * 19 + 7) % 37) as f32 - 18.0) * 0.013)
            .collect();
        let dyn_v: Vec<f32> = (0..n_tap * n_embd)
            .map(|i| (((i * 23 + 2) % 41) as f32 - 20.0) * 0.011)
            .collect();

        let mut q_buf = DeviceBuf::alloc(q.len() * 4).unwrap();
        let mut qs_buf = DeviceBuf::alloc(q_scale.len() * 4).unwrap();
        let mut rel_buf = DeviceBuf::alloc(rel.len() * 4).unwrap();
        let mut rs_buf = DeviceBuf::alloc(rel_scale.len() * 4).unwrap();
        let mut dk_buf = DeviceBuf::alloc(dyn_k.len() * 4).unwrap();
        let mut dv_buf = DeviceBuf::alloc(dyn_v.len() * 4).unwrap();
        let mut x_buf = DeviceBuf::alloc(streams.len() * 4).unwrap();
        let out_buf = DeviceBuf::alloc(2 * n_tap * 4).unwrap();
        let mut pos_buf = DeviceBuf::alloc(4).unwrap();
        q_buf.copy_from_host(to_bytes(&q)).unwrap();
        qs_buf.copy_from_host(to_bytes(&q_scale)).unwrap();
        rel_buf.copy_from_host(to_bytes(&rel)).unwrap();
        rs_buf.copy_from_host(to_bytes(&rel_scale)).unwrap();
        dk_buf.copy_from_host(to_bytes(&dyn_k)).unwrap();
        dv_buf.copy_from_host(to_bytes(&dyn_v)).unwrap();
        x_buf.copy_from_host(to_bytes(&streams)).unwrap();
        pos_buf.copy_from_host(&pos_dev.to_le_bytes()).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.prep_f32,
            [(2 * n_heads + 2 * n_tap) as u32, 1, 1],
            [32, 1, 1],
            vec![
                ArgVal::Ptr(q_buf.as_ptr()),
                ArgVal::Ptr(qs_buf.as_ptr()),
                ArgVal::Ptr(rel_buf.as_ptr()),
                ArgVal::Ptr(rs_buf.as_ptr()),
                ArgVal::Ptr(dk_buf.as_ptr()),
                ArgVal::Ptr(dv_buf.as_ptr()),
                ArgVal::Ptr(x_buf.as_ptr()),
                ArgVal::Ptr(out_buf.as_ptr()),
                ArgVal::U32(n_heads as u32),
                ArgVal::U32(d_rel as u32),
                ArgVal::F32(q_clip),
                ArgVal::F32(rel_clip),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(n_tap as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::Ptr(pos_buf.as_ptr()),
                ArgVal::F32(log_alpha),
                ArgVal::U32(log_floor),
            ],
        );
        stream.synchronize().unwrap();

        let mut got_q = vec![0f32; q.len()];
        let mut got_rel = vec![0f32; rel.len()];
        let mut got_taps = vec![0f32; 2 * n_tap];
        q_buf.copy_to_host(to_bytes_mut(&mut got_q)).unwrap();
        rel_buf.copy_to_host(to_bytes_mut(&mut got_rel)).unwrap();
        out_buf.copy_to_host(to_bytes_mut(&mut got_taps)).unwrap();

        let clipped = |src: &[f32], scale: &[f32], n: usize, clip: f32| -> Vec<f32> {
            let mut v: Vec<f32> = (0..n).map(|d| src[d] * scale[d]).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            let factor = (clip / (norm + 1e-6_f32)).min(1.0) * tau;
            for x in v.iter_mut() {
                *x *= factor;
            }
            v
        };
        for h in 0..n_heads {
            let want = clipped(
                &q[h * head_dim..(h + 1) * head_dim],
                &q_scale[h * head_dim..(h + 1) * head_dim],
                head_dim,
                q_clip,
            );
            for d in 0..head_dim {
                let got = got_q[h * head_dim + d];
                assert!(
                    (want[d] - got).abs() <= 1e-5 * want[d].abs().max(1.0),
                    "prep q (n_heads={n_heads}, head_dim={head_dim}) at [{h},{d}]: {} vs {got}",
                    want[d]
                );
            }
            let want = clipped(
                &rel[h * d_rel..(h + 1) * d_rel],
                &rel_scale[h * d_rel..(h + 1) * d_rel],
                d_rel,
                rel_clip,
            );
            for d in 0..d_rel {
                let got = got_rel[h * d_rel + d];
                assert!(
                    (want[d] - got).abs() <= 1e-5 * want[d].abs().max(1.0),
                    "prep rel (n_heads={n_heads}, d_rel={d_rel}) at [{h},{d}]: {} vs {got}",
                    want[d]
                );
            }
        }
        for is_v in 0..2usize {
            let w = if is_v == 1 { &dyn_v } else { &dyn_k };
            let x = &streams[(1 + is_v) * n_embd..(2 + is_v) * n_embd];
            for r in 0..n_tap {
                let want: f32 = (0..n_embd).map(|i| w[r * n_embd + i] * x[i]).sum();
                let got = got_taps[r + is_v * n_tap];
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "prep dyn tap (is_v={is_v}, r={r}): {want} vs {got}"
                );
            }
        }
    }

    // ---- conv4_kv: static and dynamic taps, both arms, cache shift ------------------------
    for &(channels, head_dim, has_dyn) in
        &[(8usize, 4usize, 0u32), (8, 4, 1), (5, 8, 1), (16, 32, 0)]
    {
        let x: Vec<f32> = (0..2 * channels)
            .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.3)
            .collect();
        let sk: Vec<f32> = (0..channels * 4)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.05)
            .collect();
        let sv: Vec<f32> = (0..channels * 4)
            .map(|i| (((i * 3 + 2) % 11) as f32 - 5.0) * 0.06)
            .collect();
        let n_tap = (channels.div_ceil(head_dim)) * 4;
        let dk: Vec<f32> = (0..n_tap)
            .map(|i| (((i * 9 + 4) % 19) as f32 - 9.0) * 0.03)
            .collect();
        let dv: Vec<f32> = (0..n_tap)
            .map(|i| (((i * 11 + 6) % 23) as f32 - 11.0) * 0.02)
            .collect();
        let cache0: Vec<f32> = (0..3 * channels)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.1)
            .collect();

        let mut x_buf = DeviceBuf::alloc(2 * channels * 4).unwrap();
        let mut sk_buf = DeviceBuf::alloc(sk.len() * 4).unwrap();
        let mut sv_buf = DeviceBuf::alloc(sv.len() * 4).unwrap();
        let mut dk_buf = DeviceBuf::alloc(dk.len() * 4).unwrap();
        let mut dv_buf = DeviceBuf::alloc(dv.len() * 4).unwrap();
        let mut ck_buf = DeviceBuf::alloc(3 * channels * 4).unwrap();
        let mut cv_buf = DeviceBuf::alloc(3 * channels * 4).unwrap();
        x_buf.copy_from_host(to_bytes(&x)).unwrap();
        sk_buf.copy_from_host(to_bytes(&sk)).unwrap();
        sv_buf.copy_from_host(to_bytes(&sv)).unwrap();
        dk_buf.copy_from_host(to_bytes(&dk)).unwrap();
        dv_buf.copy_from_host(to_bytes(&dv)).unwrap();
        ck_buf.copy_from_host(to_bytes(&cache0)).unwrap();
        cv_buf.copy_from_host(to_bytes(&cache0)).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.conv4_kv_f32,
            [(channels as u32).div_ceil(256), 2, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(x_buf.as_ptr()),
                ArgVal::Ptr(sk_buf.as_ptr()),
                ArgVal::Ptr(sv_buf.as_ptr()),
                ArgVal::Ptr(dk_buf.as_ptr()),
                ArgVal::Ptr(dv_buf.as_ptr()),
                ArgVal::Ptr(ck_buf.as_ptr()),
                ArgVal::Ptr(cv_buf.as_ptr()),
                ArgVal::U32(channels as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::U32(has_dyn),
            ],
        );
        stream.synchronize().unwrap();

        let mut got_x = vec![0f32; 2 * channels];
        let mut got_ck = vec![0f32; 3 * channels];
        let mut got_cv = vec![0f32; 3 * channels];
        x_buf.copy_to_host(to_bytes_mut(&mut got_x)).unwrap();
        ck_buf.copy_to_host(to_bytes_mut(&mut got_ck)).unwrap();
        cv_buf.copy_to_host(to_bytes_mut(&mut got_cv)).unwrap();

        for arm in 0..2usize {
            let w = if arm == 1 { &sv } else { &sk };
            let d = if arm == 1 { &dv } else { &dk };
            let scale = if has_dyn == 1 {
                1.0 / 3.0
            } else {
                1.0f32 / 5.0f32.sqrt()
            };
            let cache = &cache0;
            for c in 0..channels {
                let current = x[arm * channels + c];
                let lag1 = cache[c];
                let lag2 = cache[channels + c];
                let lag3 = cache[2 * channels + c];
                let tap = |t: usize| {
                    w[c * 4 + t]
                        + if has_dyn == 1 {
                            d[(c / head_dim) * 4 + t]
                        } else {
                            0.0
                        }
                };
                let acc = tap(0) * lag3 + tap(1) * lag2 + tap(2) * lag1 + tap(3) * current;
                let want = (acc + current) * scale;
                let got = got_x[arm * channels + c];
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "conv4_kv (channels={channels}, head_dim={head_dim}, has_dyn={has_dyn}, arm={arm}) at {c}: {want} vs {got}"
                );
            }
        }
        // Both caches shift identically and land the current value in slot 0.
        for c in 0..channels {
            assert_eq!(got_ck[c], x[c], "K cache slot 0 after {c}");
            assert_eq!(got_ck[channels + c], cache0[c], "K cache lag1 after {c}");
            assert_eq!(
                got_ck[2 * channels + c],
                cache0[channels + c],
                "K cache lag2 after {c}"
            );
            assert_eq!(got_cv[c], x[channels + c], "V cache slot 0 after {c}");
        }
    }

    // ---- kv_finalize: K clip, V RMSNorm, ring append --------------------------------------
    for &(n_kv, head_dim, zero_head, pos_val, sliding_val) in &[
        (2usize, 8usize, 0usize, 2u32, 0u32),
        (3, 32, 1, 2, 0),
        (1, 128, 0, 6, 1), // wrap-around: pos=6, capacity=4 -> slot 2
    ] {
        let clip = 0.6f32;
        let eps = 1e-6f32;
        let kv_dim = n_kv * head_dim;
        let mut x: Vec<f32> = (0..2 * kv_dim)
            .map(|i| (((i * 7 + 2) % 31) as f32 - 15.0) * 0.25)
            .collect();
        if zero_head > 0 {
            for v in x.iter_mut().take(head_dim) {
                *v = 0.0;
            }
            for v in x.iter_mut().skip(kv_dim).take(head_dim) {
                *v = 0.0;
            }
        }
        let capacity = 4usize;
        let slot = if sliding_val != 0 {
            (pos_val as usize) % capacity
        } else {
            pos_val as usize
        };
        let k_off = slot * kv_dim;
        let v_off = capacity * kv_dim + slot * kv_dim;
        let ring_len = 2 * capacity * kv_dim;
        let ring0: Vec<f32> = vec![-7.0; ring_len];

        let mut x_buf = DeviceBuf::alloc(2 * kv_dim * 4).unwrap();
        let mut ring_buf = DeviceBuf::alloc(ring_len * 4).unwrap();
        let mut pos_buf = DeviceBuf::alloc(4).unwrap();
        x_buf.copy_from_host(to_bytes(&x)).unwrap();
        ring_buf.copy_from_host(to_bytes(&ring0)).unwrap();
        pos_buf.copy_from_host(&pos_val.to_le_bytes()).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.kv_finalize_f32,
            [n_kv as u32, 2, 1],
            [32, 1, 1],
            vec![
                ArgVal::Ptr(x_buf.as_ptr()),
                ArgVal::U32(n_kv as u32),
                ArgVal::U32(head_dim as u32),
                ArgVal::F32(clip),
                ArgVal::F32(eps),
                ArgVal::Ptr(ring_buf.as_ptr()),
                ArgVal::Ptr(pos_buf.as_ptr()),
                ArgVal::U32(capacity as u32),
                ArgVal::U32(sliding_val),
            ],
        );
        stream.synchronize().unwrap();

        let mut got_x = vec![0f32; 2 * kv_dim];
        let mut got_ring = vec![0f32; ring_len];
        x_buf.copy_to_host(to_bytes_mut(&mut got_x)).unwrap();
        ring_buf.copy_to_host(to_bytes_mut(&mut got_ring)).unwrap();

        for h in 0..n_kv {
            let k = &x[h * head_dim..(h + 1) * head_dim];
            let norm = k.iter().map(|v| v * v).sum::<f32>().sqrt();
            let factor = (clip / (norm + 1e-6_f32)).min(1.0);
            for d in 0..head_dim {
                let want = k[d] * factor;
                let got = got_x[h * head_dim + d];
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "K clip (n_kv={n_kv}, head_dim={head_dim}) at [{h},{d}]: {want} vs {got}"
                );
                assert_eq!(
                    got_ring[k_off + h * head_dim + d],
                    got,
                    "K append [{h},{d}]"
                );
            }
            let v = &x[kv_dim + h * head_dim..kv_dim + (h + 1) * head_dim];
            let inv = 1.0 / ((v.iter().map(|x| x * x).sum::<f32>() / head_dim as f32) + eps).sqrt();
            for d in 0..head_dim {
                let want = v[d] * inv;
                let got = got_x[kv_dim + h * head_dim + d];
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "V rmsnorm (n_kv={n_kv}, head_dim={head_dim}) at [{h},{d}]: {want} vs {got}"
                );
                assert_eq!(
                    got_ring[v_off + h * head_dim + d],
                    got,
                    "V append [{h},{d}]"
                );
            }
        }
        // Nothing outside the two appended rows may move.
        for (i, value) in got_ring.iter().enumerate() {
            let in_k = i >= k_off && i < k_off + kv_dim;
            let in_v = i >= v_off && i < v_off + kv_dim;
            if !in_k && !in_v {
                assert_eq!(
                    *value, -7.0,
                    "ring byte {i} outside the appended rows changed"
                );
            }
        }
    }
}

/// `inkling2_swiglu_capped_f32` against `inkling2_moe::swiglu_softcapped`: the per-slot scale
/// multiplies both halves *before* the caps, `grid.y` selects the slot, and out-of-range lanes
/// and slots must write nothing.
#[test]
fn adversarial_inkling2_swiglu_capped_matches_the_host_activation() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    for &(ff, n_slots) in &[(1usize, 1usize), (7, 3), (1152, 8)] {
        let gate_cap = 30.0f32;
        let up_cap = 4.0f32;
        let gu: Vec<f32> = (0..n_slots * 2 * ff)
            .map(|i| (((i * 37 + 11) % 61) as f32 - 30.0) * 0.31)
            .collect();
        let scale: Vec<f32> = (0..n_slots).map(|s| 0.5 + (s % 3) as f32 * 0.4).collect();
        let sentinel = -9.5f32;
        let mut out0 = vec![sentinel; n_slots * ff];

        let mut gu_buf = DeviceBuf::alloc(gu.len() * 4).unwrap();
        let mut sc_buf = DeviceBuf::alloc(scale.len() * 4).unwrap();
        let mut out_buf = DeviceBuf::alloc(out0.len() * 4).unwrap();
        gu_buf.copy_from_host(to_bytes(&gu)).unwrap();
        sc_buf.copy_from_host(to_bytes(&scale)).unwrap();
        out_buf.copy_from_host(to_bytes(&out0)).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.swiglu_capped_f32,
            [(ff as u32).div_ceil(256), n_slots as u32, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(gu_buf.as_ptr()),
                ArgVal::Ptr(sc_buf.as_ptr()),
                ArgVal::Ptr(std::ptr::null_mut()),
                ArgVal::Ptr(out_buf.as_ptr()),
                ArgVal::U32(ff as u32),
                ArgVal::U32(n_slots as u32),
                ArgVal::F32(gate_cap),
                ArgVal::F32(up_cap),
            ],
        );
        stream.synchronize().unwrap();
        out_buf.copy_to_host(to_bytes_mut(&mut out0)).unwrap();

        for s in 0..n_slots {
            for i in 0..ff {
                let g = gu[s * 2 * ff + i] * scale[s];
                let u = gu[s * 2 * ff + ff + i] * scale[s];
                // softcap(g) * sigmoid(g) * softcap(u): the sigmoid takes the *raw* gate,
                // exactly `inkling2_moe::swiglu_softcapped`.
                let sg = gate_cap * (g / gate_cap).tanh();
                let su = up_cap * (u / up_cap).tanh();
                let want = sg * (1.0 / (1.0 + (-g).exp())) * su;
                let got = out0[s * ff + i];
                assert!(
                    (want - got).abs() <= 2e-5 * want.abs().max(1.0),
                    "swiglu (ff={ff}, slots={n_slots}) at [{s},{i}]: {want} vs {got}"
                );
            }
        }
    }
}

/// `moe_expert_gemv_indirect` against the `linear_*` kernel for each codec it decodes: same
/// weights, same input, the same arithmetic — the only difference is that the weight pointer
/// is chosen inside the kernel from `ids[grid.y]`.
///
/// The weights are 32 distinct expert slabs of pseudo-random bytes, and the routed ids are a
/// permutation that does not start at zero, so a wrong slab, a wrong row stride or a wrong
/// block size changes the numbers. `x_stride = 0` (gate/up: every slot reads one vector) and
/// `x_stride = k` (down: one input per slot) are both covered, as is the `apply_outer` scale.
#[test]
fn adversarial_moe_expert_gemv_indirect_matches_the_linear_kernels() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    for &(codec, handle, indirect, block_bytes, per) in &[
        (
            1u32,
            ctx.infer.linear_iq4nl,
            ctx.infer.moe_gemv_iq4nl,
            18usize,
            32usize,
        ),
        (
            2,
            ctx.infer.linear_iq2_xs,
            ctx.infer.moe_gemv_iq2_xs,
            74,
            256,
        ),
        (3, ctx.infer.linear_iq2_s, ctx.infer.moe_gemv_iq2_s, 82, 256),
        (
            4,
            ctx.infer.linear_iq3_xxs,
            ctx.infer.moe_gemv_iq3_xxs,
            98,
            256,
        ),
        (
            5,
            ctx.infer.linear_iq3_s,
            ctx.infer.moe_gemv_iq3_s,
            110,
            256,
        ),
        (6, ctx.infer.linear_q3_k, ctx.infer.moe_gemv_q3_k, 110, 256),
        (7, ctx.infer.linear_nvfp4, ctx.infer.moe_gemv_nvfp4, 36, 64),
    ] {
        let n = 5usize; // rows per expert
        let k = 2 * per; // two blocks wide, so a wrong block size shows
        let nb = k / per;
        let slab = n * nb * block_bytes;
        let experts = 4usize;
        // Distinct, non-zero bytes per expert slab (a zero scale would hide a wrong slab).
        let mut w = vec![0u8; experts * slab];
        for (i, byte) in w.iter_mut().enumerate() {
            *byte = (((i * 31 + 7) % 251) as u8).max(3);
        }
        // Give every block a benign scale: random `f16`/`e4m3` bits decode to NaN often
        // enough that both kernels would agree on NaN and the test would prove nothing.
        let set_f16 = |w: &mut [u8], at: usize, bits: u16| {
            w[at] = bits as u8;
            w[at + 1] = (bits >> 8) as u8;
        };
        for e in 0..experts {
            for row in 0..n {
                for b in 0..nb {
                    let blk = e * slab + row * nb * block_bytes + b * block_bytes;
                    match codec {
                        // Q3_K keeps its `d` at the end of the 110-byte block.
                        6 => set_f16(&mut w, blk + 108, 0x2400),
                        // NVFP4 has four e4m3 sub-block scales (0x38 = 1.0, not NaN).
                        7 => {
                            for s in 0..4 {
                                w[blk + s] = 0x38;
                            }
                        }
                        _ => set_f16(&mut w, blk, 0x2400),
                    }
                }
            }
        }
        let x: Vec<f32> = (0..experts * k)
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.017)
            .collect();
        let outer: Vec<f32> = (0..experts).map(|e| 0.5 + e as f32 * 0.31).collect();
        let ids: Vec<u32> = vec![2, 0, 3, 1];
        let top_k = ids.len();

        let mut w_buf = DeviceBuf::alloc(w.len()).unwrap();
        let mut x_buf = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut outer_buf = DeviceBuf::alloc(outer.len() * 4).unwrap();
        let mut ids_buf = DeviceBuf::alloc(ids.len() * 4).unwrap();
        w_buf.copy_from_host(&w).unwrap();
        x_buf.copy_from_host(to_bytes(&x)).unwrap();
        outer_buf.copy_from_host(to_bytes(&outer)).unwrap();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        ids_buf.copy_from_host(&id_bytes).unwrap();

        for &(apply_outer, x_stride) in &[(0u32, 0usize), (1, k), (1, 0)] {
            let mut got = vec![f32::NAN; top_k * n];
            let mut got_buf = DeviceBuf::alloc(top_k * n * 4).unwrap();
            got_buf.copy_from_host(to_bytes(&got)).unwrap();
            launch(
                &ctx,
                &stream,
                indirect,
                [(n as u32).div_ceil(256), 1, top_k as u32],
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(w_buf.as_ptr()),
                    ArgVal::Ptr(ids_buf.as_ptr()),
                    ArgVal::Ptr(x_buf.as_ptr()),
                    ArgVal::Ptr(got_buf.as_ptr()),
                    ArgVal::Ptr(outer_buf.as_ptr()),
                    ArgVal::U32(slab as u32),
                    ArgVal::U32(n as u32),
                    ArgVal::U32(k as u32),
                    ArgVal::U32(top_k as u32),
                    ArgVal::U32(apply_outer),
                    ArgVal::U32(x_stride as u32),
                    ArgVal::U32(1),
                    ArgVal::U32(if x_stride == 0 { k as u32 } else { 0 }),
                ],
            );
            stream.synchronize().unwrap();
            got_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();

            for (slot, &expert) in ids.iter().enumerate() {
                // The reference: the per-format `linear_*` kernel at m=1 on this expert slab.
                let mut want = vec![f32::NAN; n];
                let want_buf = DeviceBuf::alloc(n * 4).unwrap();
                let xoff = if x_stride == 0 { 0 } else { slot * k };
                launch(
                    &ctx,
                    &stream,
                    handle,
                    [(n as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    vec![
                        ArgVal::Ptr(unsafe {
                            (w_buf.as_ptr() as *mut u8).add(expert as usize * slab) as *mut c_void
                        }),
                        ArgVal::Ptr(unsafe {
                            (x_buf.as_ptr() as *mut u8).add(xoff * 4) as *mut c_void
                        }),
                        ArgVal::Ptr(std::ptr::null_mut()),
                        ArgVal::Ptr(want_buf.as_ptr()),
                        ArgVal::U32(1),
                        ArgVal::U32(n as u32),
                        ArgVal::U32(k as u32),
                    ],
                );
                stream.synchronize().unwrap();
                let mut wv = vec![0f32; n];
                want_buf.copy_to_host(to_bytes_mut(&mut wv)).unwrap();
                want.copy_from_slice(&wv);
                for row in 0..n {
                    let scale = if apply_outer == 1 {
                        outer[expert as usize]
                    } else {
                        1.0
                    };
                    let expect = want[row] * scale;
                    let actual = got[slot * n + row];
                    assert!(
                        (expect - actual).abs() <= 1e-4 * expect.abs().max(1.0),
                        "indirect (codec {codec}, apply_outer {apply_outer}, x_stride {x_stride}) \
                         slot {slot} row {row}: {expect} vs {actual}"
                    );
                }
            }
            let _ = (&mut w, &mut got);
        }
    }
}

/// The position dimension of `moe_expert_gemv_indirect`: `grid.y` selects the position,
/// `grid.z` the routed slot, and the ids are the router's `[m][top_k]` layout. Two positions
/// with *different* id rows must read different slabs, and the down form takes one input per
/// (position, slot) via `x_pos_stride`.
#[test]
fn adversarial_moe_expert_gemv_indirect_positions() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let (handle, indirect, block_bytes, per) = (
        ctx.infer.linear_iq2_xs,
        ctx.infer.moe_gemv_iq2_xs,
        74usize,
        256usize,
    );
    let n = 3usize;
    let k = 2 * per;
    let nb = k / per;
    let slab = n * nb * block_bytes;
    let experts = 5usize;
    let mut w = vec![0u8; experts * slab];
    for (i, byte) in w.iter_mut().enumerate() {
        *byte = (((i * 31 + 7) % 251) as u8).max(3);
    }
    for e in 0..experts {
        for row in 0..n {
            for b in 0..nb {
                let blk = e * slab + row * nb * block_bytes + b * block_bytes;
                w[blk] = 0x00;
                w[blk + 1] = 0x24;
            }
        }
    }
    let m = 2usize;
    let top_k = 3usize;
    let ids: Vec<u32> = vec![4, 0, 2, 1, 3, 0];
    let x: Vec<f32> = (0..m * top_k * k)
        .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.017)
        .collect();
    let outer: Vec<f32> = (0..experts).map(|e| 0.5 + e as f32 * 0.31).collect();

    let mut w_buf = DeviceBuf::alloc(w.len()).unwrap();
    let mut x_buf = DeviceBuf::alloc(x.len() * 4).unwrap();
    let mut outer_buf = DeviceBuf::alloc(outer.len() * 4).unwrap();
    let mut ids_buf = DeviceBuf::alloc(ids.len() * 4).unwrap();
    w_buf.copy_from_host(&w).unwrap();
    x_buf.copy_from_host(to_bytes(&x)).unwrap();
    outer_buf.copy_from_host(to_bytes(&outer)).unwrap();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    ids_buf.copy_from_host(&id_bytes).unwrap();
    let mut got = vec![f32::NAN; m * top_k * n];
    let mut got_buf = DeviceBuf::alloc(got.len() * 4).unwrap();
    got_buf.copy_from_host(to_bytes(&got)).unwrap();

    launch(
        &ctx,
        &stream,
        indirect,
        [(n as u32).div_ceil(256), m as u32, top_k as u32],
        [256, 1, 1],
        vec![
            ArgVal::Ptr(w_buf.as_ptr()),
            ArgVal::Ptr(ids_buf.as_ptr()),
            ArgVal::Ptr(x_buf.as_ptr()),
            ArgVal::Ptr(got_buf.as_ptr()),
            ArgVal::Ptr(outer_buf.as_ptr()),
            ArgVal::U32(slab as u32),
            ArgVal::U32(n as u32),
            ArgVal::U32(k as u32),
            ArgVal::U32(top_k as u32),
            ArgVal::U32(1),
            ArgVal::U32(k as u32),
            ArgVal::U32(m as u32),
            // one input per (position, slot): [m][top_k][k]
            ArgVal::U32((top_k * k) as u32),
        ],
    );
    stream.synchronize().unwrap();
    got_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();

    for pos in 0..m {
        for slot in 0..top_k {
            let expert = ids[pos * top_k + slot] as usize;
            let mut want = vec![0f32; n];
            let want_buf = DeviceBuf::alloc(n * 4).unwrap();
            launch(
                &ctx,
                &stream,
                handle,
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                vec![
                    ArgVal::Ptr(unsafe {
                        (w_buf.as_ptr() as *mut u8).add(expert * slab) as *mut c_void
                    }),
                    ArgVal::Ptr(unsafe {
                        (x_buf.as_ptr() as *mut u8).add((pos * top_k + slot) * k * 4) as *mut c_void
                    }),
                    ArgVal::Ptr(std::ptr::null_mut()),
                    ArgVal::Ptr(want_buf.as_ptr()),
                    ArgVal::U32(1),
                    ArgVal::U32(n as u32),
                    ArgVal::U32(k as u32),
                ],
            );
            stream.synchronize().unwrap();
            let mut wv = vec![0f32; n];
            want_buf.copy_to_host(to_bytes_mut(&mut wv)).unwrap();
            want.copy_from_slice(&wv);
            for row in 0..n {
                let expect = want[row] * outer[expert];
                let actual = got[(pos * top_k + slot) * n + row];
                assert!(
                    (expect - actual).abs() <= 1e-4 * expect.abs().max(1.0),
                    "positions pos {pos} slot {slot} row {row}: {expect} vs {actual}"
                );
            }
        }
    }
}

/// `inkling2_rmsnorm_slots_f32` against the host `rmsnorm`: one launch for the three input
/// streams, `w_stride = 0` when they share a norm and `= n_embd` when they do not. The
/// adversarial shapes are an `n_embd` that is not a multiple of four (the scalar path) and a
/// zero vector (whose inverse RMS is `1/sqrt(eps)`).
#[test]
fn adversarial_inkling2_rmsnorm_slots_matches_the_host_norm() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &(n_embd, shared) in &[
        (24usize, true),
        (24, false),
        (7, true),
        (256, false),
        (256, true),
    ] {
        let n_slots = 3usize;
        let eps = 1e-6f32;
        let mut x: Vec<f32> = (0..n_slots * n_embd)
            .map(|i| (((i * 29 + 7) % 43) as f32 - 21.0) * 0.31)
            .collect();
        // A zero slot exercises the eps-only denominator.
        for v in x.iter_mut().take(n_embd) {
            *v = 0.0;
        }
        let w_stride = if shared { 0 } else { n_embd };
        let n_w = if shared { n_embd } else { n_slots * n_embd };
        let w: Vec<f32> = (0..n_w)
            .map(|i| 0.5 + ((i * 11) % 17) as f32 * 0.07)
            .collect();
        let mut got = vec![0f32; x.len()];
        let mut x_buf = DeviceBuf::alloc(x.len() * 4).unwrap();
        let mut w_buf = DeviceBuf::alloc(w.len() * 4).unwrap();
        let mut o_buf = DeviceBuf::alloc(x.len() * 4).unwrap();
        x_buf.copy_from_host(to_bytes(&x)).unwrap();
        w_buf.copy_from_host(to_bytes(&w)).unwrap();
        o_buf.copy_from_host(to_bytes(&got)).unwrap();
        launch(
            &ctx,
            &stream,
            ctx.infer.rmsnorm_slots_f32,
            [n_slots as u32, 1, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(x_buf.as_ptr()),
                ArgVal::Ptr(w_buf.as_ptr()),
                ArgVal::Ptr(o_buf.as_ptr()),
                ArgVal::U32(n_slots as u32),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(w_stride as u32),
                ArgVal::F32(eps),
            ],
        );
        stream.synchronize().unwrap();
        o_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();
        for slot in 0..n_slots {
            let row = &x[slot * n_embd..(slot + 1) * n_embd];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / n_embd as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for d in 0..n_embd {
                let want = row[d] * inv * w[slot * w_stride + d];
                let actual = got[slot * n_embd + d];
                assert!(
                    (want - actual).abs() <= 1e-5 * want.abs().max(1.0),
                    "rmsnorm slots (n_embd={n_embd}, shared={shared}) [{slot},{d}]: {want} vs {actual}"
                );
            }
        }
    }
}

/// The multi-slot message gate: `grid.y` selects the slot and the slot's `down`/`forget`/`gain`
/// come from a device array of pointers. Three slots with *different* weights and ranks that
/// are equal (the launcher's precondition), against the scalar definition, plus a zero message
/// in one slot (whose inverse norm is `1/sqrt(eps)`).
#[test]
fn adversarial_inkling2_msg_gate_multi_slot_matches_the_scalar_definition() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    for &(n_embd, rank, n_slots) in &[(24usize, 4usize, 3usize), (64, 1, 2), (257, 7, 3)] {
        let eps = 1e-6f32;
        let hidden: Vec<f32> = (0..n_slots * n_embd)
            .map(|i| (((i * 37 + 11) % 41) as f32 - 20.0) * 0.13)
            .collect();
        let mut message: Vec<f32> = (0..n_slots * n_embd)
            .map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.07)
            .collect();
        for v in message.iter_mut().take(n_embd) {
            *v = 0.0;
        }
        // Per-slot weights, distinct so a wrong slot pointer changes the result.
        let mut down = Vec::with_capacity(n_slots * rank * 2 * n_embd);
        let mut forget = Vec::with_capacity(n_slots * n_embd * rank);
        let mut gain = Vec::with_capacity(n_slots * n_embd * rank);
        for s in 0..n_slots {
            for i in 0..rank * 2 * n_embd {
                down.push((((i * 29 + 7 + s * 13) % 53) as f32 - 26.0) * 0.011);
            }
            for i in 0..n_embd * rank {
                forget.push((((i * 13 + 5 + s * 7) % 47) as f32 - 23.0) * 0.017);
                gain.push((((i * 19 + 9 + s * 3) % 43) as f32 - 21.0) * 0.013);
            }
        }
        let mut d_bufs: Vec<DeviceBuf> = Vec::new();
        let mut f_bufs: Vec<DeviceBuf> = Vec::new();
        let mut g_bufs: Vec<DeviceBuf> = Vec::new();
        for s in 0..n_slots {
            let mut d = DeviceBuf::alloc(rank * 2 * n_embd * 4).unwrap();
            let mut f = DeviceBuf::alloc(n_embd * rank * 4).unwrap();
            let mut g = DeviceBuf::alloc(n_embd * rank * 4).unwrap();
            d.copy_from_host(to_bytes(
                &down[s * rank * 2 * n_embd..(s + 1) * rank * 2 * n_embd],
            ))
            .unwrap();
            f.copy_from_host(to_bytes(
                &forget[s * n_embd * rank..(s + 1) * n_embd * rank],
            ))
            .unwrap();
            g.copy_from_host(to_bytes(&gain[s * n_embd * rank..(s + 1) * n_embd * rank]))
                .unwrap();
            d_bufs.push(d);
            f_bufs.push(f);
            g_bufs.push(g);
        }
        // The pointer arrays the kernel reads: [down][forget][gain], n_slots u64 each.
        let mut ptrs = Vec::with_capacity(3 * n_slots * 8);
        for b in d_bufs.iter().chain(&f_bufs) {
            ptrs.extend_from_slice(&(b.as_ptr() as u64).to_le_bytes());
        }
        for b in g_bufs.iter() {
            ptrs.extend_from_slice(&(b.as_ptr() as u64).to_le_bytes());
        }
        let mut ptr_buf = DeviceBuf::alloc(ptrs.len()).unwrap();
        ptr_buf.copy_from_host(&ptrs).unwrap();
        let stride = n_slots * 8;
        let mut h_buf = DeviceBuf::alloc(hidden.len() * 4).unwrap();
        let mut m_buf = DeviceBuf::alloc(message.len() * 4).unwrap();
        h_buf.copy_from_host(to_bytes(&hidden)).unwrap();
        m_buf.copy_from_host(to_bytes(&message)).unwrap();
        let z_buf = DeviceBuf::alloc(n_slots * rank * 4).unwrap();
        let mut o_buf = DeviceBuf::alloc(hidden.len() * 4).unwrap();
        o_buf
            .copy_from_host(to_bytes(&vec![0f32; hidden.len()]))
            .unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.msg_gate_z4_f32,
            [rank as u32, n_slots as u32, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(ptr_buf.as_ptr()),
                ArgVal::Ptr(h_buf.as_ptr()),
                ArgVal::Ptr(m_buf.as_ptr()),
                ArgVal::Ptr(z_buf.as_ptr()),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(rank as u32),
                ArgVal::F32(eps),
                ArgVal::U32(n_slots as u32),
            ],
        );
        launch(
            &ctx,
            &stream,
            ctx.infer.msg_gate_apply4_f32,
            [(n_embd as u32).div_ceil(256), n_slots as u32, 1],
            [256, 1, 1],
            vec![
                ArgVal::Ptr(unsafe { (ptr_buf.as_ptr() as *mut u8).add(stride) as *mut c_void }),
                ArgVal::Ptr(unsafe {
                    (ptr_buf.as_ptr() as *mut u8).add(2 * stride) as *mut c_void
                }),
                ArgVal::Ptr(z_buf.as_ptr()),
                ArgVal::Ptr(h_buf.as_ptr()),
                ArgVal::Ptr(m_buf.as_ptr()),
                ArgVal::Ptr(o_buf.as_ptr()),
                ArgVal::U32(n_embd as u32),
                ArgVal::U32(rank as u32),
                ArgVal::U32(n_slots as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut got = vec![0f32; hidden.len()];
        o_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();

        for s in 0..n_slots {
            let h = &hidden[s * n_embd..(s + 1) * n_embd];
            let mm = &message[s * n_embd..(s + 1) * n_embd];
            let inv_h = 1.0 / ((h.iter().map(|v| v * v).sum::<f32>() / n_embd as f32) + eps).sqrt();
            let inv_m =
                1.0 / ((mm.iter().map(|v| v * v).sum::<f32>() / n_embd as f32) + eps).sqrt();
            let dbase = s * rank * 2 * n_embd;
            let z: Vec<f32> = (0..rank)
                .map(|r| {
                    let row = &down[dbase + r * 2 * n_embd..dbase + (r + 1) * 2 * n_embd];
                    let a: f32 = (0..n_embd).map(|i| row[i] * (h[i] * inv_h)).sum();
                    let b: f32 = (0..n_embd).map(|i| row[n_embd + i] * (mm[i] * inv_m)).sum();
                    a + b
                })
                .collect();
            for i in 0..n_embd {
                let fb = s * n_embd * rank + i * rank;
                let fz: f32 = (0..rank).map(|r| forget[fb + r] * z[r]).sum();
                let gz: f32 = (0..rank).map(|r| gain[fb + r] * z[r]).sum();
                let want = (1.0 - fz.tanh()) * h[i] + gz.tanh() * mm[i];
                let actual = got[s * n_embd + i];
                assert!(
                    (want - actual).abs() <= 1e-4 * want.abs().max(1.0),
                    "msg gate slots (n_embd={n_embd}, rank={rank}) [{s},{i}]: {want} vs {actual}"
                );
            }
        }
        let _ = &mut down;
    }
}

/// `gemv_q8_0_f32` against a host Q8_0 encode/decode: the kernel now carries four independent
/// accumulate chains, and the reduction order inside a row changed with it, so the check is
/// against the host dot at a tolerance rather than bit equality. Also prints the one-shot
/// bandwidth of a 7.2 MiB matrix — the probe that judges this kernel, since a repetition
/// benchmark reads the same weights repeatedly and is served from Infinity Cache.
#[test]
fn adversarial_gemv_q8_0_matches_the_host_quantised_dot() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let (n, k) = (8usize, 64usize);
    let nb = k / 32;
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 37 + 11) % 53) as f32 - 26.0) * 0.071)
        .collect();
    let x: Vec<f32> = (0..k)
        .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.031)
        .collect();
    // Host Q8_0 encode: one f16 scale per 32-element block, signed bytes.
    let mut packed = vec![0u8; n * nb * 34];
    let mut deq = vec![0f32; n * k];
    for row in 0..n {
        for b in 0..nb {
            let base = row * k + b * 32;
            let amax = (0..32).map(|j| w[base + j].abs()).fold(0f32, f32::max);
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let d_bits = {
                let f = d;
                let bits = f.to_bits();
                // round-to-nearest f16
                let sign = ((bits >> 16) & 0x8000) as u16;
                let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                let man = ((bits >> 13) & 0x3ff) as u16;
                sign | ((exp.max(0) as u16).min(30) << 10) | man
            };
            let block = row * nb * 34 + b * 34;
            packed[block] = (d_bits & 0xff) as u8;
            packed[block + 1] = (d_bits >> 8) as u8;
            let dq = f16_to_f32(d_bits);
            for j in 0..32 {
                let q = if dq == 0.0 {
                    0i8
                } else {
                    (w[base + j] / dq).round().clamp(-127.0, 127.0) as i8
                };
                packed[block + 2 + j] = q as u8;
                deq[base + j] = q as f32 * dq;
            }
        }
    }
    let mut w_buf = DeviceBuf::alloc(packed.len()).unwrap();
    let mut x_buf = DeviceBuf::alloc(k * 4).unwrap();
    let mut y_buf = DeviceBuf::alloc(n * 4).unwrap();
    w_buf.copy_from_host(&packed).unwrap();
    x_buf.copy_from_host(to_bytes(&x)).unwrap();
    y_buf.copy_from_host(to_bytes(&vec![0f32; n])).unwrap();
    launch(
        &ctx,
        &stream,
        ctx.infer.gemv_q8_0_f32,
        [(n as u32).div_ceil(4), 1, 1],
        [128, 1, 1],
        vec![
            ArgVal::Ptr(w_buf.as_ptr()),
            ArgVal::Ptr(x_buf.as_ptr()),
            ArgVal::Ptr(std::ptr::null_mut()),
            ArgVal::Ptr(y_buf.as_ptr()),
            ArgVal::U32(n as u32),
            ArgVal::U32(k as u32),
        ],
    );
    stream.synchronize().unwrap();
    let mut got = vec![0f32; n];
    y_buf.copy_to_host(to_bytes_mut(&mut got)).unwrap();
    for row in 0..n {
        let want: f32 = (0..k).map(|i| deq[row * k + i] * x[i]).sum();
        assert!(
            (want - got[row]).abs() <= 1e-3 * want.abs().max(1.0),
            "q8_0 gemv row {row}: {want} vs {}",
            got[row]
        );
    }

    // One-shot bandwidth of a 7.2 MiB matrix (weights touched once).
    let (bn, bk) = (3072usize, 2304usize);
    let bnb = bk / 32;
    let bytes = bn * bnb * 34;
    let mut big = DeviceBuf::alloc(bytes).unwrap();
    big.copy_from_host(&vec![0x3cu8; bytes]).unwrap();
    let mut bx = DeviceBuf::alloc(bk * 4).unwrap();
    bx.copy_from_host(&vec![0u8; bk * 4]).unwrap();
    let by = DeviceBuf::alloc(bn * 4).unwrap();
    for _ in 0..3 {
        let mut wp = big.as_ptr();
        let mut xp = bx.as_ptr();
        let mut bias: *mut c_void = std::ptr::null_mut();
        let mut yp = by.as_ptr();
        let mut nn = bn as u32;
        let mut kk = bk as u32;
        let mut args: [*mut c_void; 6] = [
            &mut wp as *mut *mut c_void as *mut c_void,
            &mut xp as *mut *mut c_void as *mut c_void,
            &mut bias as *mut *mut c_void as *mut c_void,
            &mut yp as *mut *mut c_void as *mut c_void,
            &mut nn as *mut u32 as *mut c_void,
            &mut kk as *mut u32 as *mut c_void,
        ];
        stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        unsafe {
            ctx.infer_module
                .launch_handle(
                    ctx.infer.gemv_q8_0_f32,
                    [(bn as u32).div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                    &stream,
                    &mut args,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let s = t.elapsed().as_secs_f64();
        println!(
            "[probe] gemv_q8_0_f32 one-shot 7.2 MiB: {:.1} us, {:.0} GB/s",
            s * 1e6,
            bytes as f64 / s / 1e9
        );
    }
}

#[test]
fn adversarial_moe_nvfp4_decode_matches_cpu() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let n_experts = 4usize;
    let top_k = 3usize;
    let gate_cap = 4.0f32;
    let up_cap = 25.0f32;

    for &(ff, k) in &[
        (1usize, 64usize),
        (15, 64),
        (16, 128),
        (17, 128),
        (31, 64),
        (33, 64),
        (64, 2304),
    ] {
        let mut gu = synth_nvfp4(n_experts, 2 * ff, k);
        // Zero/NaN-encoded scale test on expert 2, row 0, sub-block 1.
        let gu_row_bytes = (k / 64) * 36;
        gu[2 * (2 * ff) * gu_row_bytes + 1] = 0x7F;
        gu[2 * (2 * ff) * gu_row_bytes + 2] = 0x00;

        let n_out = if k == 2304 { 33 } else { k };
        let dn = synth_nvfp4(n_experts, n_out, (ff + 63) & !63);
        let dn_k = (ff + 63) & !63;

        let gu_outer: Vec<f32> = (0..n_experts).map(|e| 0.4 + 0.3 * e as f32).collect();
        let dn_outer: Vec<f32> = (0..n_experts).map(|e| 1.2 - 0.15 * e as f32).collect();
        let ids: Vec<u32> = vec![2, 0, 3];
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.03)
            .collect();

        // CPU reference for gate_up decode.
        let mut cpu_act = vec![0f32; top_k * ff];
        let mut deq_row = vec![0f32; k];
        for (slot, &exp) in ids.iter().enumerate() {
            let e_off = exp as usize * (2 * ff) * gu_row_bytes;
            let sc = gu_outer[exp as usize];
            for r in 0..ff {
                let g_start = e_off + r * gu_row_bytes;
                dequant_row(
                    GgmlType::NVFP4,
                    &gu[g_start..g_start + gu_row_bytes],
                    &mut deq_row,
                )
                .unwrap();
                let g_dot: f32 = deq_row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() * sc;
                let u_start = e_off + (ff + r) * gu_row_bytes;
                dequant_row(
                    GgmlType::NVFP4,
                    &gu[u_start..u_start + gu_row_bytes],
                    &mut deq_row,
                )
                .unwrap();
                let u_dot: f32 = deq_row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() * sc;
                let gc = (g_dot / gate_cap).tanh() * gate_cap;
                let uc = (u_dot / up_cap).tanh() * up_cap;
                cpu_act[slot * ff + r] = gc * (1.0 / (1.0 + (-g_dot).exp())) * uc;
            }
        }

        let mut d_gu = DeviceBuf::alloc(gu.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(k * 4).unwrap();
        let mut d_ids = DeviceBuf::alloc(top_k * 4).unwrap();
        let mut d_gu_outer = DeviceBuf::alloc(n_experts * 4).unwrap();
        let d_act = DeviceBuf::alloc(top_k * ff * 4).unwrap();
        d_gu.copy_from_host(&gu).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        d_ids.copy_from_host(to_bytes(&ids)).unwrap();
        d_gu_outer.copy_from_host(to_bytes(&gu_outer)).unwrap();

        launch(
            &ctx,
            &stream,
            ctx.infer.moe_gate_up_nvfp4_decode,
            [(ff as u32).div_ceil(16), 1, top_k as u32],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_gu.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(d_ids.as_ptr()),
                ArgVal::Ptr(d_gu_outer.as_ptr()),
                ArgVal::Ptr(d_act.as_ptr()),
                ArgVal::U32(ff as u32),
                ArgVal::U32(k as u32),
                ArgVal::F32(gate_cap),
                ArgVal::F32(up_cap),
                ArgVal::U32(top_k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_act = vec![0f32; top_k * ff];
        d_act.copy_to_host(to_bytes_mut(&mut gpu_act)).unwrap();
        for i in 0..cpu_act.len() {
            assert!(
                (cpu_act[i] - gpu_act[i]).abs() <= 1e-4 * cpu_act[i].abs().max(1.0),
                "moe_gate_up_nvfp4_decode mismatch (ff={ff}, k={k}) at {i}: {} vs {}",
                cpu_act[i],
                gpu_act[i]
            );
        }

        // Now test moe_down_nvfp4_decode over `dn_k >= 64` (padded from `ff` or `dn_k == ff`).
        if dn_k == ff {
            let dn_row_bytes = (dn_k / 64) * 36;
            let mut cpu_dn = vec![0f32; top_k * n_out];
            let mut deq_dn = vec![0f32; dn_k];
            for (slot, &exp) in ids.iter().enumerate() {
                let e_off = exp as usize * n_out * dn_row_bytes;
                let sc = dn_outer[exp as usize];
                for r in 0..n_out {
                    let start = e_off + r * dn_row_bytes;
                    dequant_row(
                        GgmlType::NVFP4,
                        &dn[start..start + dn_row_bytes],
                        &mut deq_dn,
                    )
                    .unwrap();
                    let dot: f32 = deq_dn
                        .iter()
                        .zip(&cpu_act[slot * ff..(slot + 1) * ff])
                        .map(|(a, b)| a * b)
                        .sum();
                    cpu_dn[slot * n_out + r] = dot * sc;
                }
            }
            let mut d_dn = DeviceBuf::alloc(dn.len()).unwrap();
            let mut d_dn_outer = DeviceBuf::alloc(n_experts * 4).unwrap();
            let d_down = DeviceBuf::alloc(top_k * n_out * 4).unwrap();
            d_dn.copy_from_host(&dn).unwrap();
            d_dn_outer.copy_from_host(to_bytes(&dn_outer)).unwrap();
            launch(
                &ctx,
                &stream,
                ctx.infer.moe_down_nvfp4_decode,
                [(n_out as u32).div_ceil(32), 1, top_k as u32],
                [128, 1, 1],
                vec![
                    ArgVal::Ptr(d_dn.as_ptr()),
                    ArgVal::Ptr(d_act.as_ptr()),
                    ArgVal::Ptr(d_ids.as_ptr()),
                    ArgVal::Ptr(d_dn_outer.as_ptr()),
                    ArgVal::Ptr(d_down.as_ptr()),
                    ArgVal::U32(n_out as u32),
                    ArgVal::U32(dn_k as u32),
                    ArgVal::U32(top_k as u32),
                ],
            );
            stream.synchronize().unwrap();
            let mut gpu_dn = vec![0f32; top_k * n_out];
            d_down.copy_to_host(to_bytes_mut(&mut gpu_dn)).unwrap();
            for i in 0..cpu_dn.len() {
                assert!(
                    (cpu_dn[i] - gpu_dn[i]).abs() <= 1e-4 * cpu_dn[i].abs().max(1.0),
                    "moe_down_nvfp4_decode mismatch (n_out={n_out}, k={dn_k}) at {i}: {} vs {}",
                    cpu_dn[i],
                    gpu_dn[i]
                );
            }
        }
    }
}

#[test]
fn adversarial_gemv_q5_k_matches_cpu() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");

    for &(n, k, use_bias) in &[
        (1usize, 256usize, false),
        (2, 256, true),
        (31, 512, false),
        (32, 512, true),
        (33, 2304, true),
        (65, 2304, false),
    ] {
        let nb = k / 256;
        let row_bytes = nb * 176;
        let mut raw = vec![0u8; n * row_bytes];
        for r in 0..n {
            for b in 0..nb {
                let off = (r * nb + b) * 176;
                if r == 0 && b == 0 && n > 1 {
                    continue; // all-zero super-block
                }
                let d = if r % 2 == 0 { 0.031_f32 } else { -0.019 };
                let dmin = if b % 2 == 0 { 0.023_f32 } else { -0.011 };
                raw[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
                for s in 0..12 {
                    raw[off + 4 + s] = ((r * 37 + b * 17 + s * 11) & 0xFF) as u8;
                }
                for s in 0..32 {
                    raw[off + 16 + s] = if r == n - 1 {
                        0xFF
                    } else if r % 3 == 1 {
                        0x00
                    } else {
                        ((r * 53 + b * 29 + s * 7) & 0xFF) as u8
                    };
                }
                for s in 0..128 {
                    raw[off + 48 + s] = ((r * 71 + b * 41 + s * 13) & 0xFF) as u8;
                }
            }
        }
        let mut deq_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_row(
                GgmlType::Q5K,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_w[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 29 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 3.0) * 0.05).collect();
        let mut d_w = DeviceBuf::alloc(raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(k * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(n * 4).unwrap();
        let d_y = DeviceBuf::alloc(n * 4).unwrap();
        d_w.copy_from_host(&raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        if use_bias {
            d_b.copy_from_host(to_bytes(&bias)).unwrap();
        }
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q5_k_f32,
            [(n as u32).div_ceil(32), 1, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; n];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        for r in 0..n {
            let mut want = if use_bias { bias[r] } else { 0.0 };
            for c in 0..k {
                want += deq_w[r * k + c] * x[c];
            }
            assert!(
                (want - gpu_y[r]).abs() <= 1e-3 * want.abs().max(1.0),
                "gemv_q5_k_f32 mismatch (n={n}, k={k}, bias={use_bias}) row {r}: {want} vs {}",
                gpu_y[r]
            );
        }
    }
}

#[test]
fn adversarial_gemv_q8_0_r2_matches_cpu() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let stream = HipStream::new().expect("HipStream::new");
    let rows_per_wg = 2 * (128 / ctx.wave_size);

    for &(n, k, use_bias) in &[
        (1usize, 32usize, false),
        (2, 64, true),
        (7, 64, false),
        (8, 2304, true),
        (9, 2304, false),
        (64, 2304, true),
    ] {
        let nb = k / 32;
        let row_bytes = nb * 34;
        let mut raw = vec![0u8; n * row_bytes];
        for r in 0..n {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                let d = if r == 0 && b == 0 {
                    0.0_f32
                } else if (r + b) % 2 == 0 {
                    0.025
                } else {
                    -0.017
                };
                raw[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for j in 0..32 {
                    raw[off + 2 + j] = (((r * 19 + b * 11 + j * 7) % 251) as i32 - 125) as i8 as u8;
                }
            }
        }
        let mut deq_w = vec![0.0f32; n * k];
        for r in 0..n {
            dequant_row(
                GgmlType::Q8_0,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut deq_w[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.031)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 2.0) * 0.04).collect();
        let mut d_w = DeviceBuf::alloc(raw.len()).unwrap();
        let mut d_x = DeviceBuf::alloc(k * 4).unwrap();
        let mut d_b = DeviceBuf::alloc(n * 4).unwrap();
        let d_y = DeviceBuf::alloc(n * 4).unwrap();
        d_w.copy_from_host(&raw).unwrap();
        d_x.copy_from_host(to_bytes(&x)).unwrap();
        if use_bias {
            d_b.copy_from_host(to_bytes(&bias)).unwrap();
        }
        launch(
            &ctx,
            &stream,
            ctx.infer.gemv_q8_0_r2_f32,
            [(n as u32).div_ceil(rows_per_wg), 1, 1],
            [128, 1, 1],
            vec![
                ArgVal::Ptr(d_w.as_ptr()),
                ArgVal::Ptr(d_x.as_ptr()),
                ArgVal::Ptr(if use_bias {
                    d_b.as_ptr()
                } else {
                    ptr::null_mut()
                }),
                ArgVal::Ptr(d_y.as_ptr()),
                ArgVal::U32(n as u32),
                ArgVal::U32(k as u32),
            ],
        );
        stream.synchronize().unwrap();
        let mut gpu_y = vec![0.0f32; n];
        d_y.copy_to_host(to_bytes_mut(&mut gpu_y)).unwrap();
        for r in 0..n {
            let mut want = if use_bias { bias[r] } else { 0.0 };
            for c in 0..k {
                want += deq_w[r * k + c] * x[c];
            }
            assert!(
                (want - gpu_y[r]).abs() <= 1e-3 * want.abs().max(1.0),
                "gemv_q8_0_r2_f32 mismatch (n={n}, k={k}, bias={use_bias}) row {r}: {want} vs {}",
                gpu_y[r]
            );
        }
    }
}
