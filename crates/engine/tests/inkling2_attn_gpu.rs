//! GPU vs CPU parity for the `inkling2_loop` projection post-processing the per-position
//! device visit still launches: `inkling2_conv4_f32` for the output convolution, plus the
//! one-position (`m = 1`) forms of the chunk head kernels it chains with.
//!
//! `AGENTS.md` requires device code to be checked against a CPU reference, so this runs the
//! same inputs through `inkling2_attn::post_qkv` and compares over several decode steps so
//! the convolution caches have to chain exactly like the host ones.

use std::ffi::c_void;

use scoria_engine::EngineContext;
use scoria_hip_rt::DeviceBuf;

fn to_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn from_bytes(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 2e-4 + 2e-3 * w.abs(),
            "{what}: element {i} gpu {g} vs cpu {w}"
        );
    }
}

fn launch(
    ctx: &EngineContext,
    handle: scoria_hip_rt::KernelHandle,
    grid: (u32, u32),
    block: u32,
    args: &mut [*mut c_void],
) {
    let stream = scoria_hip_rt::HipStream::new().unwrap();
    unsafe {
        ctx.infer_module
            .launch_handle(handle, [grid.0, grid.1, 1], [block, 1, 1], 0, &stream, args)
            .unwrap();
    }
    stream.synchronize().unwrap();
}

#[test]
fn gpu_post_qkv_matches_the_cpu_reference_over_chained_steps() {
    let ctx = EngineContext::init(0).expect("GPU required");
    let (heads, head_dim) = (4usize, 128usize);
    let kv_heads = 2usize;
    let kv_dim = kv_heads * head_dim;

    let scale_q: Vec<f32> = (0..heads * head_dim)
        .map(|i| 0.5 + 0.01 * (i % 40) as f32)
        .collect();
    let conv_w_k: Vec<f32> = (0..4 * kv_dim).map(|i| 0.05 * ((i % 7) as f32)).collect();
    let conv_w_v: Vec<f32> = (0..4 * kv_dim).map(|i| 0.03 * ((i % 5) as f32)).collect();

    let mut k_cache_cpu = vec![0f32; 3 * kv_dim];
    let mut v_cache_cpu = vec![0f32; 3 * kv_dim];
    let k_cache_gpu = vec![0f32; 3 * kv_dim];
    let v_cache_gpu = vec![0f32; 3 * kv_dim];

    let mut d_convwk = DeviceBuf::alloc(std::mem::size_of_val(&conv_w_k[..])).unwrap();
    let mut d_convwv = DeviceBuf::alloc(std::mem::size_of_val(&conv_w_v[..])).unwrap();
    let mut d_ck = DeviceBuf::alloc(std::mem::size_of_val(&k_cache_gpu[..])).unwrap();
    let mut d_cv = DeviceBuf::alloc(std::mem::size_of_val(&v_cache_gpu[..])).unwrap();
    let mut d_scale = DeviceBuf::alloc(std::mem::size_of_val(&scale_q[..])).unwrap();
    d_convwk.copy_from_host(to_bytes(&conv_w_k)).unwrap();
    d_convwv.copy_from_host(to_bytes(&conv_w_v)).unwrap();
    d_ck.copy_from_host(to_bytes(&k_cache_gpu)).unwrap();
    d_cv.copy_from_host(to_bytes(&v_cache_gpu)).unwrap();
    d_scale.copy_from_host(to_bytes(&scale_q)).unwrap();

    for step in 0..4usize {
        let q: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i * 17 + step * 5) % 61) as f32 * 0.1 - 3.0)
            .collect();
        let k: Vec<f32> = (0..kv_dim)
            .map(|i| ((i * 11 + step * 3) % 53) as f32 * 0.2 - 5.0)
            .collect();
        let v: Vec<f32> = (0..kv_dim)
            .map(|i| ((i * 7 + step) % 31) as f32 * 0.3 - 4.0)
            .collect();
        let gate: Vec<f32> = (0..heads * head_dim)
            .map(|i| ((i * 3 + step) % 19) as f32 * 0.2 - 2.0)
            .collect();

        let (mut cq, mut ck, mut cv, mut cg) = (q.clone(), k.clone(), v.clone(), gate.clone());
        scoria_engine::inkling2_attn::post_qkv(
            &mut cq,
            &mut ck,
            &mut cv,
            &mut cg,
            &scale_q,
            &conv_w_k,
            &conv_w_v,
            &mut k_cache_cpu,
            &mut v_cache_cpu,
            heads,
            head_dim,
            kv_dim,
            22.627_417,
            1e-6,
        );

        // GPU: upload the raw projections, run conv on k and v, then the head ops.
        let mut d_q = DeviceBuf::alloc(std::mem::size_of_val(&q[..])).unwrap();
        let mut d_k = DeviceBuf::alloc(std::mem::size_of_val(&k[..])).unwrap();
        let mut d_v = DeviceBuf::alloc(std::mem::size_of_val(&v[..])).unwrap();
        let mut d_gate = DeviceBuf::alloc(std::mem::size_of_val(&gate[..])).unwrap();
        let mut d_ones = DeviceBuf::alloc(std::mem::size_of_val(&gate[..])).unwrap();
        d_q.copy_from_host(to_bytes(&q)).unwrap();
        d_k.copy_from_host(to_bytes(&k)).unwrap();
        d_v.copy_from_host(to_bytes(&v)).unwrap();
        d_gate.copy_from_host(to_bytes(&gate)).unwrap();
        d_ones
            .copy_from_host(to_bytes(&vec![1.0f32; gate.len()]))
            .unwrap();

        let wave = ctx.wave_size;
        let kv_dim_u = kv_dim as u32;
        let mut heads_kv = kv_heads as u32;
        let mut hd = head_dim as u32;
        let clip = 22.627_417f32;
        let mut eps = 1e-6f32;
        let mut n_q = (heads * head_dim) as u32;
        let mut m1 = 1u32;

        let (mut pk, mut pwk, mut pck, mut pkd) =
            (d_k.as_ptr(), d_convwk.as_ptr(), d_ck.as_ptr(), kv_dim_u);
        let mut a: [*mut c_void; 4] = [
            &mut pk as *mut *mut c_void as *mut c_void,
            &mut pwk as *mut *mut c_void as *mut c_void,
            &mut pck as *mut *mut c_void as *mut c_void,
            &mut pkd as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.inkling2_conv4_f32,
            ((kv_dim as u32).div_ceil(256), 1),
            256,
            &mut a,
        );

        let (mut pv, mut pwv, mut pcv) = (d_v.as_ptr(), d_convwv.as_ptr(), d_cv.as_ptr());
        let mut a: [*mut c_void; 4] = [
            &mut pv as *mut *mut c_void as *mut c_void,
            &mut pwv as *mut *mut c_void as *mut c_void,
            &mut pcv as *mut *mut c_void as *mut c_void,
            &mut pkd as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.inkling2_conv4_f32,
            ((kv_dim as u32).div_ceil(256), 1),
            256,
            &mut a,
        );

        // Q: scaled clip, one wave per query head.
        let (mut pq, mut ps, mut ph, mut pm) = (d_q.as_ptr(), d_scale.as_ptr(), heads as u32, clip);
        let mut a: [*mut c_void; 6] = [
            &mut pq as *mut *mut c_void as *mut c_void,
            &mut ps as *mut *mut c_void as *mut c_void,
            &mut ph as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut pm as *mut f32 as *mut c_void,
            &mut m1 as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.head_clip_chunk_f32,
            (heads as u32, 1),
            wave,
            &mut a,
        );

        // K: unscaled clip (null scale).
        let mut null = std::ptr::null_mut::<c_void>();
        let mut a: [*mut c_void; 6] = [
            &mut pk as *mut *mut c_void as *mut c_void,
            &mut null as *mut *mut c_void as *mut c_void,
            &mut heads_kv as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut pm as *mut f32 as *mut c_void,
            &mut m1 as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.head_clip_chunk_f32,
            (kv_heads as u32, 1),
            wave,
            &mut a,
        );

        // V: unweighted RMSNorm.
        let mut a: [*mut c_void; 5] = [
            &mut pv as *mut *mut c_void as *mut c_void,
            &mut heads_kv as *mut u32 as *mut c_void,
            &mut hd as *mut u32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut m1 as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.head_rmsnorm_chunk_f32,
            (kv_heads as u32, 1),
            wave,
            &mut a,
        );

        // Gate: `out *= sigmoid(gate)`, so start `out` at one.
        let (mut pones, mut pg) = (d_ones.as_ptr(), d_gate.as_ptr());
        let mut a: [*mut c_void; 4] = [
            &mut pones as *mut *mut c_void as *mut c_void,
            &mut pg as *mut *mut c_void as *mut c_void,
            &mut n_q as *mut u32 as *mut c_void,
            &mut m1 as *mut u32 as *mut c_void,
        ];
        launch(
            &ctx,
            ctx.infer.mul_sigmoid_chunk_f32,
            (n_q.div_ceil(256), 1),
            256,
            &mut a,
        );

        let mut got = vec![0u8; std::mem::size_of_val(&q[..])];
        d_q.copy_to_host(&mut got).unwrap();
        assert_close(&from_bytes(&got), &cq, &format!("q step {step}"));

        let mut got = vec![0u8; std::mem::size_of_val(&k[..])];
        d_k.copy_to_host(&mut got).unwrap();
        assert_close(&from_bytes(&got), &ck, &format!("k step {step}"));

        let mut got = vec![0u8; std::mem::size_of_val(&v[..])];
        d_v.copy_to_host(&mut got).unwrap();
        assert_close(&from_bytes(&got), &cv, &format!("v step {step}"));

        let mut got = vec![0u8; std::mem::size_of_val(&gate[..])];
        d_ones.copy_to_host(&mut got).unwrap();
        assert_close(&from_bytes(&got), &cg, &format!("gate step {step}"));

        // The GPU-side caches must have advanced exactly like the CPU ones.
        let mut ck_gpu = vec![0u8; std::mem::size_of_val(&k_cache_gpu[..])];
        d_ck.copy_to_host(&mut ck_gpu).unwrap();
        assert_close(
            &from_bytes(&ck_gpu),
            &k_cache_cpu,
            &format!("k cache step {step}"),
        );
        let mut cv_gpu = vec![0u8; std::mem::size_of_val(&v_cache_gpu[..])];
        d_cv.copy_to_host(&mut cv_gpu).unwrap();
        assert_close(
            &from_bytes(&cv_gpu),
            &v_cache_cpu,
            &format!("v cache step {step}"),
        );
    }
}
