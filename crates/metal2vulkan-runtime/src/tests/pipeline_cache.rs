use super::*;
use ash::vk::Handle;
use std::cell::RefCell;
use std::ffi::c_void;

// One bit per compiled pipeline. A, B and their union all serialize to the same length.
fn payload(entries: u8) -> [u8; 33] {
    let mut data = [0; 33];
    data[0] = 32;
    data[4] = 1;
    data[32] = entries;
    data
}

#[derive(Default)]
struct Driver {
    entries: Vec<u8>,
    destroyed: Vec<vk::PipelineCache>,
    merges: Vec<(vk::PipelineCache, vk::PipelineCache)>,
    exports: usize,
    reject_seed: bool,
    reject_merge: bool,
}

thread_local! {
    static DRIVER: RefCell<Driver> = RefCell::default();
}

unsafe extern "system" fn create(
    _: vk::Device,
    info: *const vk::PipelineCacheCreateInfo<'_>,
    _: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::PipelineCache,
) -> vk::Result {
    DRIVER.with_borrow_mut(|driver| {
        let info = unsafe { &*info };
        let entries = if info.initial_data_size == 0 {
            0
        } else if driver.reject_seed {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        } else {
            let bytes = unsafe {
                std::slice::from_raw_parts(info.p_initial_data.cast::<u8>(), info.initial_data_size)
            };
            bytes[32]
        };
        driver.entries.push(entries);
        unsafe { out.write(vk::PipelineCache::from_raw(driver.entries.len() as u64)) };
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn data(
    _: vk::Device,
    cache: vk::PipelineCache,
    size: *mut usize,
    out: *mut c_void,
) -> vk::Result {
    DRIVER.with_borrow_mut(|driver| {
        let bytes = payload(driver.entries[cache.as_raw() as usize - 1]);
        if !out.is_null() {
            driver.exports += 1;
            unsafe {
                out.cast::<u8>()
                    .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len())
            };
        }
        unsafe { size.write(bytes.len()) };
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn merge(
    _: vk::Device,
    dest: vk::PipelineCache,
    count: u32,
    sources: *const vk::PipelineCache,
) -> vk::Result {
    DRIVER.with_borrow_mut(|driver| {
        for source in unsafe { std::slice::from_raw_parts(sources, count as usize) } {
            driver.merges.push((dest, *source));
            if driver.reject_merge {
                return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
            }
            driver.entries[dest.as_raw() as usize - 1] |=
                driver.entries[source.as_raw() as usize - 1];
        }
        vk::Result::SUCCESS
    })
}

unsafe extern "system" fn release(
    _: vk::Device,
    cache: vk::PipelineCache,
    _: *const vk::AllocationCallbacks<'_>,
) {
    DRIVER.with_borrow_mut(|driver| driver.destroyed.push(cache));
}

fn device() -> ash::Device {
    DRIVER.with_borrow_mut(|driver| *driver = Driver::default());
    // Each command has its Vulkan signature. Only these four are used by Caches.
    unsafe {
        ash::Device::load_with(
            |name| match name.to_bytes() {
                b"vkCreatePipelineCache" => create as *const c_void,
                b"vkGetPipelineCacheData" => data as *const c_void,
                b"vkMergePipelineCaches" => merge as *const c_void,
                b"vkDestroyPipelineCache" => release as *const c_void,
                _ => std::ptr::null(),
            },
            vk::Device::from_raw(1),
        )
    }
}

#[test]
fn startup_merge_preserves_equal_size_entries_and_handles_driver_failure() {
    let dir = std::env::temp_dir().join(format!("m2v-rt-merge-bits-{}", std::process::id()));
    for (reject, close_only, bound) in [
        (false, false, 33),
        (false, true, 33),
        (true, false, 33),
        (false, true, 32),
    ] {
        let device = device();
        let counters = Counters::new();
        let caches = Caches::new(Some(&dir), 4096, &counters);
        let a = payload(1);
        let blob = dir.join(blob_name(&usable_header(&a).unwrap()));
        if blob.exists() {
            fs::remove_file(&blob).unwrap();
        }
        // Publish the empty cache, then model a creation spanning publication of the disk seed.
        unsafe { caches.seed(&device, &counters) };
        let shared = caches.share(&counters);
        let startup = {
            let mut pipelines = lock(&caches.pipelines);
            pipelines.startup_used = true;
            pipelines.current.as_ref().unwrap().0
        };
        write_whole(&blob, &[&frame(&a), &a]).unwrap();
        let seed = unsafe { make_cache(&device, &a) }.unwrap();
        unsafe { caches.take_seeded(&device, seed, &counters) };
        DRIVER.with_borrow_mut(|driver| {
            driver.entries[startup.as_raw() as usize - 1] = 2;
            driver.reject_merge = reject;
        });
        caches.bound.store(bound, Relaxed);
        unsafe { caches.look(&device, &counters) };
        DRIVER.with_borrow(|driver| assert!(driver.merges.is_empty()));
        drop(shared);
        let before = DRIVER.with_borrow(|driver| driver.exports);
        if !close_only {
            unsafe {
                caches.look(&device, &counters);
                caches.last_write(&device, &counters, None);
            }
        }
        unsafe { caches.close(&device, &counters) };
        let written = !reject && bound == 33;
        DRIVER.with_borrow(|driver| {
            assert_eq!(driver.merges, [(seed, startup)]);
            assert_eq!(driver.destroyed, [startup, seed]);
            assert_eq!(driver.exports - before, usize::from(written));
        });
        assert_eq!(
            counters.metrics().pipeline_cache_writes_skipped,
            u64::from(bound < 33)
        );
        drop(caches);

        let next = Caches::new(Some(&dir), 4096, &counters);
        unsafe { next.seed(&device, &counters) };
        let current = lock(&next.pipelines).current.as_ref().unwrap().0;
        let restored = unsafe { device.get_pipeline_cache_data(current) }.unwrap();
        assert_eq!(restored, payload(if written { 3 } else { 1 }));
        unsafe { next.close(&device, &counters) };
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rejected_or_damaged_seed_keeps_the_startup_cache() {
    let dir = std::env::temp_dir().join(format!("m2v-rt-seed-reject-{}", std::process::id()));
    for corrupt in [false, true] {
        let device = device();
        let counters = Counters::new();
        let caches = Caches::new(Some(&dir), 4096, &counters);
        let a = payload(1);
        let blob = dir.join(blob_name(&usable_header(&a).unwrap()));
        let mut header = frame(&a);
        if corrupt {
            header[0] ^= 1;
        }
        write_whole(&blob, &[&header, &a]).unwrap();
        DRIVER.with_borrow_mut(|driver| driver.reject_seed = !corrupt);
        unsafe { caches.seed(&device, &counters) };
        assert!(!blob.exists());
        let current = lock(&caches.pipelines).current.as_ref().unwrap().0;
        assert_eq!(current, vk::PipelineCache::from_raw(1));
        unsafe { caches.close(&device, &counters) };
        DRIVER.with_borrow(|driver| {
            assert!(driver.merges.is_empty());
            assert_eq!(driver.destroyed, [current]);
        });
    }
    fs::remove_dir_all(dir).unwrap();
}
