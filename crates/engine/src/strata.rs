//! Strata: 3-tier tensor paging across VRAM, pinned host RAM, and NVMe files.
//!
//! Keeps hot tensors resident in GPU VRAM, demotes LRU victims to pinned host RAM
//! (`hipHostMalloc`) when the VRAM budget fills, evicts cold pinned-RAM slabs back to
//! their NVMe backing file (`pread`), and supports asynchronous H2D prefetching on a
//! dedicated HIP stream without dangling host pointers.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use scoria_gguf::GgmlType;
use scoria_hip_rt::{DeviceBuf, HipError, HipEvent, HipStream, PinnedBuf};

use crate::{TensorStore, TensorTier};

/// Residency capacity budgets for VRAM and pinned host RAM pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrataConfig {
    pub vram_budget_bytes: usize,
    pub ram_budget_bytes: usize,
}

/// Cumulative residency and migration counters for observability and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StrataStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_reads: u64,
    pub vram_evictions: u64,
    pub ram_evictions: u64,
    pub demotions_to_ram: u64,
    pub prefetches_issued: u64,
    pub vram_bytes_used: usize,
    pub ram_bytes_used: usize,
}

#[derive(Debug)]
pub enum StrataError {
    Hip(HipError),
    Io(std::io::Error),
    UnknownTensor(u64),
    BudgetTooSmall {
        tensor_id: u64,
        needed: usize,
        budget: usize,
    },
    InvalidDrive(u8),
}

impl fmt::Display for StrataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StrataError::Hip(e) => write!(f, "HIP error in Strata: {e}"),
            StrataError::Io(e) => write!(f, "I/O error in Strata: {e}"),
            StrataError::UnknownTensor(id) => write!(f, "unknown tensor id {id}"),
            StrataError::BudgetTooSmall {
                tensor_id,
                needed,
                budget,
            } => write!(
                f,
                "VRAM budget {budget} B too small or pinned for tensor {tensor_id} ({needed} B)"
            ),
            StrataError::InvalidDrive(d) => write!(f, "invalid NVMe drive id {d}"),
        }
    }
}

impl std::error::Error for StrataError {}

impl From<HipError> for StrataError {
    fn from(e: HipError) -> Self {
        Self::Hip(e)
    }
}

impl From<std::io::Error> for StrataError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

struct PendingTransfer {
    event: HipEvent,
    _staging: PinnedBuf,
}

impl Drop for PendingTransfer {
    fn drop(&mut self) {
        // Ensure any in-flight async H2D DMA completes before `_staging` is freed.
        let _ = self.event.synchronize();
    }
}

struct VramEntry {
    buf: DeviceBuf,
    bytes: usize,
    pending: Option<PendingTransfer>,
}

struct RamEntry {
    buf: PinnedBuf,
    bytes: usize,
}

struct TensorRecord {
    _name: String,
    drive_id: u8,
    offset: u64,
    bytes: usize,
    _ggml_type: GgmlType,
    _dims: Vec<u64>,
    tier: TensorTier,
    pinned: bool,
    last_used: u64,
}

/// 3-tier tensor store managing VRAM residency, pinned-RAM spillover, and NVMe reads.
pub struct StrataTensorStore {
    config: StrataConfig,
    drives: Vec<File>,
    records: HashMap<u64, TensorRecord>,
    vram_pool: HashMap<u64, VramEntry>,
    ram_pool: HashMap<u64, RamEntry>,
    tick: u64,
    stats: StrataStats,
}

impl StrataTensorStore {
    pub fn new(config: StrataConfig) -> Self {
        Self {
            config,
            drives: Vec::new(),
            records: HashMap::new(),
            vram_pool: HashMap::new(),
            ram_pool: HashMap::new(),
            tick: 0,
            stats: StrataStats::default(),
        }
    }

    pub fn register_drive(&mut self, path: impl AsRef<Path>) -> std::io::Result<u8> {
        let file = File::open(path)?;
        let id = u8::try_from(self.drives.len())
            .map_err(|_| std::io::Error::other("drive count exceeds u8::MAX"))?;
        self.drives.push(file);
        Ok(id)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_nvme_tensor(
        &mut self,
        id: u64,
        name: impl Into<String>,
        drive_id: u8,
        offset: u64,
        bytes: usize,
        ggml_type: GgmlType,
        dims: Vec<u64>,
    ) -> Result<(), StrataError> {
        if usize::from(drive_id) >= self.drives.len() {
            return Err(StrataError::InvalidDrive(drive_id));
        }
        self.records.insert(
            id,
            TensorRecord {
                _name: name.into(),
                drive_id,
                offset,
                bytes,
                _ggml_type: ggml_type,
                _dims: dims,
                tier: TensorTier::NvmeExtent {
                    drive_id,
                    offset,
                    bytes,
                },
                pinned: false,
                last_used: 0,
            },
        );
        Ok(())
    }

    pub fn pin(&mut self, id: u64) -> Result<(), StrataError> {
        let rec = self
            .records
            .get_mut(&id)
            .ok_or(StrataError::UnknownTensor(id))?;
        rec.pinned = true;
        Ok(())
    }

    pub fn unpin(&mut self, id: u64) -> Result<(), StrataError> {
        let rec = self
            .records
            .get_mut(&id)
            .ok_or(StrataError::UnknownTensor(id))?;
        rec.pinned = false;
        Ok(())
    }

    pub fn stats(&self) -> StrataStats {
        self.stats
    }

    /// Acquires `id` in VRAM, promoting from pinned RAM or NVMe (with LRU eviction) if needed,
    /// and waits on any pending async prefetch before returning the device buffer.
    pub fn acquire_vram(&mut self, id: u64, stream: &HipStream) -> Result<&DeviceBuf, StrataError> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        let rec = self
            .records
            .get_mut(&id)
            .ok_or(StrataError::UnknownTensor(id))?;
        rec.last_used = now;

        if self.vram_pool.contains_key(&id) {
            self.stats.vram_hits += 1;
            let entry = self.vram_pool.get_mut(&id).unwrap();
            if let Some(pending) = entry.pending.take() {
                pending.event.synchronize()?;
            }
            return Ok(&self.vram_pool.get(&id).unwrap().buf);
        }

        let (bytes, drive_id, offset) = (rec.bytes, rec.drive_id, rec.offset);
        self.ensure_vram_room(id, bytes)?;

        let staging = self.stage_to_pinned(id, drive_id, offset, bytes)?;
        let mut dev = DeviceBuf::alloc(bytes)?;
        dev.copy_from_host_async(staging.as_ptr(), bytes, stream)?;
        stream.synchronize()?;
        drop(staging);

        self.vram_pool.insert(
            id,
            VramEntry {
                buf: dev,
                bytes,
                pending: None,
            },
        );
        self.stats.vram_bytes_used += bytes;
        if let Some(rec) = self.records.get_mut(&id) {
            rec.tier = TensorTier::Vram {
                device_offset: 0,
                bytes,
            };
        }
        Ok(&self.vram_pool.get(&id).unwrap().buf)
    }

    /// Issues a non-blocking H2D transfer for `id` on `copy_stream`. Keeps the staging
    /// pinned buffer alive until `acquire_vram` or eviction synchronizes the completion event.
    pub fn prefetch_async(&mut self, id: u64, copy_stream: &HipStream) -> Result<(), StrataError> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        let rec = self
            .records
            .get_mut(&id)
            .ok_or(StrataError::UnknownTensor(id))?;
        rec.last_used = now;

        if self.vram_pool.contains_key(&id) {
            return Ok(());
        }

        let (bytes, drive_id, offset) = (rec.bytes, rec.drive_id, rec.offset);
        self.ensure_vram_room(id, bytes)?;

        let staging = self.stage_to_pinned(id, drive_id, offset, bytes)?;
        let mut dev = DeviceBuf::alloc(bytes)?;
        dev.copy_from_host_async(staging.as_ptr(), bytes, copy_stream)?;
        let event = HipEvent::new()?;
        event.record(copy_stream)?;

        self.vram_pool.insert(
            id,
            VramEntry {
                buf: dev,
                bytes,
                pending: Some(PendingTransfer {
                    event,
                    _staging: staging,
                }),
            },
        );
        self.stats.vram_bytes_used += bytes;
        self.stats.prefetches_issued += 1;
        if let Some(rec) = self.records.get_mut(&id) {
            rec.tier = TensorTier::Vram {
                device_offset: 0,
                bytes,
            };
        }
        Ok(())
    }

    /// Explicitly demotes a VRAM-resident tensor into the pinned-RAM tier (or NVMe if it
    /// cannot fit within `ram_budget_bytes`).
    pub fn demote_to_ram(&mut self, id: u64) -> Result<(), StrataError> {
        if !self.vram_pool.contains_key(&id) {
            if !self.records.contains_key(&id) {
                return Err(StrataError::UnknownTensor(id));
            }
            return Ok(());
        }
        self.evict_vram_entry(id)
    }

    fn stage_to_pinned(
        &mut self,
        id: u64,
        drive_id: u8,
        offset: u64,
        bytes: usize,
    ) -> Result<PinnedBuf, StrataError> {
        if let Some(ram_entry) = self.ram_pool.remove(&id) {
            self.stats.ram_bytes_used -= ram_entry.bytes;
            self.stats.ram_hits += 1;
            return Ok(ram_entry.buf);
        }
        self.stats.nvme_reads += 1;
        let mut pinned = PinnedBuf::alloc(bytes)?;
        let file = self
            .drives
            .get(usize::from(drive_id))
            .ok_or(StrataError::InvalidDrive(drive_id))?;
        file.read_exact_at(pinned.as_mut_slice(), offset)?;
        Ok(pinned)
    }

    fn ensure_vram_room(&mut self, target_id: u64, needed: usize) -> Result<(), StrataError> {
        if needed > self.config.vram_budget_bytes {
            return Err(StrataError::BudgetTooSmall {
                tensor_id: target_id,
                needed,
                budget: self.config.vram_budget_bytes,
            });
        }
        while self.stats.vram_bytes_used + needed > self.config.vram_budget_bytes {
            let victim = self
                .vram_pool
                .keys()
                .filter_map(|&vid| {
                    let rec = self.records.get(&vid)?;
                    if vid == target_id || rec.pinned {
                        None
                    } else {
                        Some((vid, rec.last_used))
                    }
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(vid, _)| vid);
            let Some(victim_id) = victim else {
                return Err(StrataError::BudgetTooSmall {
                    tensor_id: target_id,
                    needed,
                    budget: self.config.vram_budget_bytes,
                });
            };
            self.evict_vram_entry(victim_id)?;
        }
        Ok(())
    }

    fn evict_vram_entry(&mut self, victim_id: u64) -> Result<(), StrataError> {
        let mut entry = self
            .vram_pool
            .remove(&victim_id)
            .ok_or(StrataError::UnknownTensor(victim_id))?;
        if let Some(pending) = entry.pending.take() {
            pending.event.synchronize()?;
        }
        self.stats.vram_bytes_used -= entry.bytes;
        self.stats.vram_evictions += 1;

        if entry.bytes <= self.config.ram_budget_bytes {
            self.ensure_ram_room(entry.bytes)?;
            let mut ram_buf = PinnedBuf::alloc(entry.bytes)?;
            entry.buf.copy_to_host(ram_buf.as_mut_slice())?;
            self.ram_pool.insert(
                victim_id,
                RamEntry {
                    buf: ram_buf,
                    bytes: entry.bytes,
                },
            );
            self.stats.ram_bytes_used += entry.bytes;
            self.stats.demotions_to_ram += 1;
            if let Some(rec) = self.records.get_mut(&victim_id) {
                rec.tier = TensorTier::PinnedRam {
                    host_offset: 0,
                    bytes: entry.bytes,
                };
            }
        } else if let Some(rec) = self.records.get_mut(&victim_id) {
            rec.tier = TensorTier::NvmeExtent {
                drive_id: rec.drive_id,
                offset: rec.offset,
                bytes: rec.bytes,
            };
        }
        Ok(())
    }

    fn ensure_ram_room(&mut self, needed: usize) -> Result<(), StrataError> {
        while self.stats.ram_bytes_used + needed > self.config.ram_budget_bytes {
            let victim = self
                .ram_pool
                .keys()
                .filter_map(|&vid| {
                    let rec = self.records.get(&vid)?;
                    if rec.pinned {
                        None
                    } else {
                        Some((vid, rec.last_used))
                    }
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(vid, _)| vid);
            let Some(victim_id) = victim else {
                break;
            };
            if let Some(rem) = self.ram_pool.remove(&victim_id) {
                self.stats.ram_bytes_used -= rem.bytes;
                self.stats.ram_evictions += 1;
                if let Some(rec) = self.records.get_mut(&victim_id) {
                    rec.tier = TensorTier::NvmeExtent {
                        drive_id: rec.drive_id,
                        offset: rec.offset,
                        bytes: rec.bytes,
                    };
                }
            }
        }
        Ok(())
    }
}

impl TensorStore for StrataTensorStore {
    fn tier_of(&self, tensor_id: u64) -> Option<&TensorTier> {
        self.records.get(&tensor_id).map(|r| &r.tier)
    }
}
