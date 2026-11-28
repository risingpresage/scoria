//! The attention projections in their **stored** encodings, against the CPU dequantiser, on
//! real checkpoint rows.
//!
//! Phase 2 moved `blk.*.attn_{q,k,v,gate,output,rel,sink_proj}` to the card without
//! dequantising them first, so each projection now runs through the codec kernel that
//! matches its GGML type (Q4_K/Q5_K/Q6_K/Q8_0/BF16). This file is the oracle for that: the
//! same bytes from the same GGUF, dequantised on the host, dotted with the same input.
//!
//! It is not enough to check one type per layer: `attn_q` is Q6_K on layer 0 and Q5_K on
//! layer 20, and `attn_v` is Q8_0 everywhere, so a type/kernel mismatch would show up as a
//! *specific* projection being wrong while the others agree.

use std::ffi::c_void;

use scoria_engine::EngineContext;
use scoria_gguf::{GgmlType, GgufFile};
use scoria_hip_rt::{DeviceBuf, HipStream, KernelHandle};

const GGUF: &str = "/home/noorm/models/inkling/Inkling-2-Mini-UD-Q3_K_XL.gguf";

fn to_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn gemv(
    ctx: &EngineContext,
    handle: KernelHandle,
    w: &[u8],
    x: &[f32],
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut wbuf = DeviceBuf::alloc(w.len()).unwrap();
    wbuf.copy_from_host(w).unwrap();
    let mut xbuf = DeviceBuf::alloc(k * 4).unwrap();
    xbuf.copy_from_host(to_bytes(x)).unwrap();
    let ybuf = DeviceBuf::alloc(n * 4).unwrap();
    let stream = HipStream::new().unwrap();

    let mut m = 1u32;
    let mut nn = n as u32;
    let mut kk = k as u32;
    let waves_per_wg = 256u32 / ctx.wave_size.max(1);
    let (mut pw, mut px) = (wbuf.as_ptr(), xbuf.as_ptr());
    let mut pbias: *mut c_void = std::ptr::null_mut();
    let mut py = ybuf.as_ptr();
    let mut args: [*mut c_void; 7] = [
        &mut pw as *mut *mut c_void as *mut c_void,
        &mut px as *mut *mut c_void as *mut c_void,
        &mut pbias as *mut *mut c_void as *mut c_void,
        &mut py as *mut *mut c_void as *mut c_void,
        &mut m as *mut u32 as *mut c_void,
        &mut nn as *mut u32 as *mut c_void,
        &mut kk as *mut u32 as *mut c_void,
    ];
    let grid_x = (n as u32).div_ceil(waves_per_wg);
    unsafe {
        ctx.infer_module
            .launch_handle(handle, [grid_x, 1, 1], [256, 1, 1], 0, &stream, &mut args)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut out = vec![0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
    ybuf.copy_to_host(bytes).unwrap();
    out
}

fn handle_for(ctx: &EngineContext, ty: GgmlType) -> KernelHandle {
    match ty {
        GgmlType::Q4K => ctx.infer.linear_q4_k,
        GgmlType::Q5K => ctx.infer.linear_q5_k,
        GgmlType::Q6K => ctx.infer.linear_q6_k,
        GgmlType::Q8_0 => ctx.infer.linear_q8_0,
        GgmlType::BF16 => ctx.infer.linear_bf16,
        GgmlType::F32 => ctx.infer.linear_f32,
        other => panic!("no device codec for {other:?}"),
    }
}

fn check(file: &GgufFile, ctx: &EngineContext, name: &str, rows: usize) {
    let info = file
        .tensor(name)
        .unwrap_or_else(|| panic!("{name} present"));
    let k = info.dims[0] as usize;
    let n = info.dims[1] as usize;
    let row_bytes = info.ggml_type.tensor_byte_len(k).unwrap();
    let all = file.tensor_bytes(info).unwrap();
    let rows = rows.min(n);
    let w = &all[..rows * row_bytes];

    let x: Vec<f32> = (0..k)
        .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) * 1e-4)
        .collect();
    let mut want = vec![0f32; rows];
    let mut row = vec![0f32; k];
    for r in 0..rows {
        scoria_gguf::dequant::dequant_row(
            info.ggml_type,
            &w[r * row_bytes..(r + 1) * row_bytes],
            &mut row,
        )
        .unwrap();
        want[r] = row.iter().zip(&x).map(|(a, b)| a * b).sum();
    }
    let got = gemv(ctx, handle_for(ctx, info.ggml_type), w, &x, rows, k);
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{name}: non-finite output"
    );
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(&want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
    assert!(
        scale > 0.0 && worst <= scale * 5e-5,
        "{name} ({:?}, n={rows}, k={k}): worst |diff| {worst} against scale {scale}",
        info.ggml_type
    );
}

#[test]
fn attention_projections_match_the_cpu_dequantiser() {
    let file = GgufFile::open(GGUF).expect("checkpoint");
    let ctx = EngineContext::init(0).expect("HIP context");
    for layer in [0usize, 5, 6, 19, 20, 23] {
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_gate.weight",
            "attn_output.weight",
            "attn_rel.weight",
            "attn_sink_proj.weight",
        ] {
            let name = format!("blk.{layer}.{suffix}");
            check(&file, &ctx, &name, 32);
        }
    }
    // The head, which is the largest single tensor on the decode path.
    check(&file, &ctx, "output.weight", 64);
}
