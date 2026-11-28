use std::ffi::c_void;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use scoria_engine::strata::{StrataConfig, StrataError, StrataTensorStore};
use scoria_engine::{EngineContext, TensorStore, TensorTier};
use scoria_gguf::GgmlType;
use scoria_hip_rt::{DeviceBuf, HipStream};

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn slab_f32_payload(slab_id: usize, len_f32: usize) -> Vec<f32> {
    (0..len_f32)
        .map(|i| (slab_id as f32) * 1000.0 + ((i % 97) as f32) * 0.25)
        .collect()
}

fn as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn as_bytes_mut(slice: &mut [f32]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, std::mem::size_of_val(slice))
    }
}

#[test]
fn strata_tiered_eviction_promotion_prefetch_and_kernel_exec() {
    let ctx = EngineContext::init(0).expect("EngineContext::init(0)");
    let compute_stream = HipStream::new().expect("compute HipStream");
    let copy_stream = HipStream::new().expect("copy HipStream");

    let n_slabs = 8usize;
    let slab_f32 = 16 * 1024usize; // 16384 floats = 64 KiB
    let slab_bytes = slab_f32 * std::mem::size_of::<f32>();

    let path = std::env::temp_dir().join(format!("scoria_strata_test_{}.bin", std::process::id()));
    let _cleanup = TempFileGuard { path: path.clone() };
    {
        let mut f = File::create(&path).expect("create strata backing file");
        for slab_id in 0..n_slabs {
            let vals = slab_f32_payload(slab_id, slab_f32);
            f.write_all(as_bytes(&vals)).expect("write slab payload");
        }
        f.sync_all().expect("sync strata backing file");
    }

    let mut store = StrataTensorStore::new(StrataConfig {
        vram_budget_bytes: 3 * slab_bytes,
        ram_budget_bytes: 3 * slab_bytes,
    });
    let drive_id = store.register_drive(&path).expect("register drive");
    for slab_id in 0..n_slabs {
        store
            .register_nvme_tensor(
                slab_id as u64,
                format!("slab.{slab_id}"),
                drive_id,
                (slab_id * slab_bytes) as u64,
                slab_bytes,
                GgmlType::F32,
                vec![slab_f32 as u64],
            )
            .expect("register nvme tensor");
        assert!(matches!(
            store.tier_of(slab_id as u64),
            Some(TensorTier::NvmeExtent { drive_id: d, .. }) if *d == drive_id
        ));
    }

    // 1. Cold promotes of slabs 0, 1, 2 fill the 3-slot VRAM budget.
    for id in 0..3u64 {
        let buf = store.acquire_vram(id, &compute_stream).expect("acquire");
        let mut got = vec![0.0f32; slab_f32];
        buf.copy_to_host(as_bytes_mut(&mut got)).expect("d2h");
        assert_eq!(got, slab_f32_payload(id as usize, slab_f32));
        assert!(matches!(store.tier_of(id), Some(TensorTier::Vram { .. })));
    }
    assert_eq!(store.stats().nvme_reads, 3);
    assert_eq!(store.stats().vram_bytes_used, 3 * slab_bytes);

    // 2. Pin slab 0, touch slab 0 again so slab 1 is the LRU unpinned victim, then load slab 3.
    store.pin(0).expect("pin slab 0");
    let _ = store.acquire_vram(0, &compute_stream).expect("vram hit 0");
    assert_eq!(store.stats().vram_hits, 1);

    let _ = store
        .acquire_vram(3, &compute_stream)
        .expect("acquire 3 evicts 1");
    assert!(matches!(store.tier_of(0), Some(TensorTier::Vram { .. })));
    assert!(matches!(
        store.tier_of(1),
        Some(TensorTier::PinnedRam { .. })
    ));
    assert!(matches!(store.tier_of(2), Some(TensorTier::Vram { .. })));
    assert!(matches!(store.tier_of(3), Some(TensorTier::Vram { .. })));
    assert_eq!(store.stats().vram_evictions, 1);
    assert_eq!(store.stats().demotions_to_ram, 1);
    assert_eq!(store.stats().ram_bytes_used, slab_bytes);

    // 3. Promoting slab 1 back hits pinned RAM (ram_hits = 1, no new NVMe read).
    let prev_nvme = store.stats().nvme_reads;
    let buf1 = store
        .acquire_vram(1, &compute_stream)
        .expect("promote 1 from ram");
    let mut got1 = vec![0.0f32; slab_f32];
    buf1.copy_to_host(as_bytes_mut(&mut got1)).expect("d2h 1");
    assert_eq!(got1, slab_f32_payload(1, slab_f32));
    assert_eq!(store.stats().ram_hits, 1);
    assert_eq!(store.stats().nvme_reads, prev_nvme);

    // 4. Pinning all 3 resident slabs forces BudgetTooSmall on acquiring another.
    store.pin(1).expect("pin 1");
    store.pin(3).expect("pin 3");
    assert!(matches!(
        store.acquire_vram(4, &compute_stream),
        Err(StrataError::BudgetTooSmall { .. })
    ));
    store.unpin(1).expect("unpin 1");
    store.unpin(3).expect("unpin 3");
    store.unpin(0).expect("unpin 0");

    // 5. Flood through slabs 4..8 to overflow 3-slot pinned RAM back to NVMe and re-read exact data.
    for id in 4..8u64 {
        let _ = store
            .acquire_vram(id, &compute_stream)
            .expect("acquire 4..8");
    }
    assert!(store.stats().ram_evictions >= 1);
    assert!(matches!(
        store.tier_of(0),
        Some(TensorTier::NvmeExtent { .. })
    ));
    let buf0 = store
        .acquire_vram(0, &compute_stream)
        .expect("re-read 0 from nvme");
    let mut got0 = vec![0.0f32; slab_f32];
    buf0.copy_to_host(as_bytes_mut(&mut got0)).expect("d2h 0");
    assert_eq!(got0, slab_f32_payload(0, slab_f32));

    // 6. Async prefetch slab 2 on copy_stream, then acquire and launch a GPU kernel directly on it.
    store
        .prefetch_async(2, &copy_stream)
        .expect("prefetch_async 2");
    assert!(store.stats().prefetches_issued >= 1);
    assert!(matches!(store.tier_of(2), Some(TensorTier::Vram { .. })));

    let dev_slab2 = store
        .acquire_vram(2, &compute_stream)
        .expect("acquire prefetched 2");
    let mut d_acc = DeviceBuf::alloc(slab_bytes).expect("alloc d_acc");
    let init_acc = vec![10.0f32; slab_f32];
    d_acc
        .copy_from_host(unsafe {
            std::slice::from_raw_parts(init_acc.as_ptr() as *const u8, slab_bytes)
        })
        .unwrap();

    let mut p_acc = d_acc.as_ptr();
    let mut p_src = dev_slab2.as_ptr();
    let mut count = slab_f32 as u32;
    let mut args = [
        (&mut p_acc as *mut *mut c_void) as *mut c_void,
        (&mut p_src as *mut *mut c_void) as *mut c_void,
        (&mut count as *mut u32) as *mut c_void,
    ];
    unsafe {
        ctx.infer_module
            .launch_handle(
                ctx.infer.add_inplace_f32,
                [(slab_f32 as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &compute_stream,
                &mut args,
            )
            .expect("launch add_inplace_f32");
    }
    compute_stream.synchronize().unwrap();

    let mut gpu_sum = vec![0.0f32; slab_f32];
    d_acc.copy_to_host(as_bytes_mut(&mut gpu_sum)).unwrap();
    let expected2 = slab_f32_payload(2, slab_f32);
    for (idx, (&g, &e)) in gpu_sum.iter().zip(&expected2).enumerate() {
        assert_eq!(g, e + 10.0, "mismatch at element {idx}");
    }
}
