//! Reading ahead in front of the title's own, unchanged code, at three places.
//!
//! Each only touches the cache: it computes addresses the title is about to use and hints them. No value the title reads, writes or returns changes.
//! Loads made here are loads the title makes itself a little later, under the same conditions, and those of a graph's jobs under the same lock.
//!
//! - [`install_graph`]: the graph of jobs, `+0x560B0` before its lock and `+0x4E53470` (two calls) inside it.
//! - [`install_pose`]: `+0x4DA5991`, the tracks of a later bone.
//! - [`install_heap`]: `+0x4F875E2`, the owner whose pointer is moved after the copy.
use core::arch::naked_asm;
use std::sync::atomic::{AtomicUsize, Ordering};

static BASE: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
fn touch(p: *const u8) {
    // SAFETY: a hint; it never faults, whatever the address.
    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast()) }
}

/// `prefetchw`: the line is about to be written (the title uses the instruction itself, `+0x2628185`, `+0x4E69E49`).
#[inline(always)]
fn touch_to_write(p: *const u8) {
    // SAFETY: a hint; it never faults, whatever the address.
    unsafe {
        core::arch::asm!("prefetchw [{}]", in(reg) p, options(nostack, preserves_flags, readonly))
    }
}

// ---- the graph of jobs -------------------------------------------------------------------------------------------

const LAUNCH: usize = 0x0005_60B0;
const LAUNCH_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const COMPLETE: usize = 0x04E5_3470;
const COMPLETE_CALLS: [(usize, [u8; 5]); 2] = [
    (0x0005_6184, [0xe8, 0xe7, 0xd2, 0xdf, 0x04]),
    (0x0005_6496, [0xe8, 0xd5, 0xcf, 0xdf, 0x04]),
];
const ROW: usize = 0x220;
/// Tasks of one batch looked at (the inline capacity is 0x78; more than a few do not fit the time before the lock).
const TASKS: usize = 8;
const EDGES: usize = 32;

type Launch = unsafe extern "system" fn(*mut u8, *mut *mut u8, u32, u32) -> u64;
type Complete = unsafe extern "system" fn(*mut u8, *mut u8, *mut *mut u8, i32, u32) -> u64;
static LAUNCH_TITLE: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
unsafe fn get<T: Copy>(p: *const u8, at: usize) -> T {
    // SAFETY: the caller's.
    unsafe { p.add(at).cast::<T>().read_unaligned() }
}

/// The row of a job: `0x220` bytes that `+0x4E53AD0` and `+0x4E53EF0` sweep from end to end.
#[inline(always)]
pub(super) unsafe fn touch_row(graph: *const u8, task: u16) {
    // SAFETY: the graph is alive (caller); the row is only hinted.
    let row = unsafe { get::<*const u8>(graph, 0x1aa0) }
        .wrapping_add((task as i16 as i32 as u32 as usize).wrapping_mul(ROW));
    for line in (0..ROW).step_by(64) {
        touch(row.wrapping_add(line));
    }
    touch(row.wrapping_add(ROW - 1));
}

/// Before the graph's lock is asked for. The batch is this thread's own and its tasks are kept by it.
#[inline(always)]
unsafe fn before_lock(batch: *const u8) {
    // SAFETY: the title reads each of these from this batch in this call, whenever one of the two conditions holds.
    unsafe {
        let count = get::<u32>(batch, 4) as usize;
        let done = get::<*const u8>(batch, 0xa88);
        if done.is_null() && count == 0 {
            return;
        }
        let tasks = get::<*const *const u8>(batch, 8);
        let n = count.min(TASKS);
        for i in 0..n {
            let task = tasks.add(i).read();
            touch_to_write(task.wrapping_add(0xa0));
            touch(task.wrapping_add(0xf4));
        }
        if !done.is_null() {
            touch_row(get::<*const u8>(batch, 0xa90), get::<u16>(done, 0xce));
        }
        for i in 0..n {
            // Only hinted: the edges may be looked into under the lock alone.
            touch(get::<*const u8>(tasks.add(i).read(), 0x90));
        }
    }
}

unsafe extern "system" fn launch(
    batch: *mut u8,
    out: *mut *mut u8,
    first: u32,
    second: u32,
) -> u64 {
    // SAFETY: the title's own arguments, passed on as they came.
    unsafe {
        before_lock(batch);
        let title: Launch = std::mem::transmute(LAUNCH_TITLE.load(Ordering::Acquire));
        title(batch, out, first, second)
    }
}

/// Under the graph's lock: the successors whose counters `+0x4E53880` takes down one after the other.
#[inline(always)]
unsafe fn successors(batch: *const u8) {
    // SAFETY: under the lock, the fields and the edges `+0x4E53760` reads next, in the same bounds.
    unsafe {
        let n = (get::<u32>(batch, 4) as usize).min(TASKS);
        if n == 0 {
            return;
        }
        let tasks = get::<*const *const u8>(batch, 8);
        let kinds = get::<*const u8>(batch, 0x3d8);
        for i in 0..n {
            let task = tasks.add(i).read();
            if kinds.add(i).read() == 2 {
                continue;
            }
            let count = (get::<u16>(task, 0x98) as usize).min(EDGES);
            if count == 0 {
                continue;
            }
            let edges = get::<*const *const u8>(task, 0x90);
            let gone = get::<u64>(task, 0xa0);
            for k in 0..count {
                if gone >> k & 1 == 0 {
                    let next = edges.add(k).read();
                    touch_to_write(next.wrapping_add(0xcb));
                    touch(next.wrapping_add(0x80));
                    touch(next.wrapping_add(0xf8));
                }
            }
        }
    }
}

unsafe extern "system" fn complete(
    batch: *mut u8,
    out: *mut u8,
    inline: *mut *mut u8,
    least: i32,
    tag: u32,
) -> u64 {
    // SAFETY: the title's own arguments, passed on as they came.
    unsafe {
        successors(batch);
        let title: Complete = std::mem::transmute(BASE.load(Ordering::Acquire) + COMPLETE);
        title(batch, out, inline, least, tag)
    }
}

// ---- the pose ---------------------------------------------------------------------------------------------------

const POSE_CALL: (usize, [u8; 5]) = (0x04DA_5991, [0xe8, 0xea, 0x00, 0x00, 0x00]);
static GATHER_TITLE: AtomicUsize = AtomicUsize::new(0);

/// In place of the call of `+0x4DA5A80(rcx out, rdx data, r8 tracks, r9 rest)` in `+0x4DA5740`, whose `rdi` counts the
/// bones left in this part, this one among them. The tracks (12 bytes a bone) and the rest pose (0x50) are its arrays.
#[unsafe(naked)]
unsafe extern "system" fn gather() {
    naked_asm!(
        "cmp rdi, {a}",
        "jbe 2f",
        "movzx eax, word ptr [r8 + 12*{a} + 2]",
        "and eax, 0x7fff",
        "prefetcht0 [rdx + rax*4]",
        "movzx eax, word ptr [r8 + 12*{a}]",
        "and eax, 0x7fff",
        "prefetcht0 [rdx + rax*4]",
        "movzx eax, word ptr [r8 + 12*{a} + 4]",
        "and eax, 0x7fff",
        "prefetcht0 [rdx + rax*4]",
        "2:",
        "jmp [rip + {title}]",
        a = const 12, title = sym GATHER_TITLE,
    )
}

// ---- the compacted heap ----------------------------------------------------------------------------------------

const MOVE_CALL: (usize, [u8; 5]) = (0x04F8_75E2, [0xe8, 0x89, 0x8f, 0xfb, 0x00]);
static MOVE_TITLE: AtomicUsize = AtomicUsize::new(0);

/// In place of the call of `memmove(rcx, rdx, r8)` in `+0x4F87510`. A block begins with the address of the pointer to it,
/// which `+0x4F87700` corrects after the copy; the block after it is the next to move.
#[unsafe(naked)]
unsafe extern "system" fn moved() {
    naked_asm!(
        "mov rax, [rdx]",
        "prefetchw [rax]",
        "prefetcht0 [rdx + r8 + 0x10]",
        "jmp [rip + {title}]",
        title = sym MOVE_TITLE,
    )
}

// ---- putting them in --------------------------------------------------------------------------------------------

/// The code each of them reads, writes or stands in for.
const GRAPH_CODE: [(usize, usize, &str); 4] = [
    (
        0x0005_60B0,
        0x0005_69E1,
        "faaef110c9195459e88cbfe9ec8f04508d35c3cb2d4de7c36608e6ed7974407f",
    ),
    (
        0x04E5_3470,
        0x04E5_3757,
        "79bad7dbfdb7967533777f340d206980569023520508e1d6857266bd8a1b5a19",
    ),
    (
        0x04E5_3760,
        0x04E5_3873,
        "b7f811cb4bcaa20224382a7bb17bc87e8b751066ff44026410458eb41b4dc6c3",
    ),
    (
        0x04E5_3880,
        0x04E5_3A10,
        "fd0700bb3ae77a175687724042e755e2fcd3842c0f6dbd9dfb6a0c311bc2e6a0",
    ),
];
const POSE_CODE: [(usize, usize, &str); 2] = [
    (
        0x04DA_5740,
        0x04DA_5A4E,
        "d5088927b2f12c5dcd55fb0ee556e424b0b0097f41f9a36a5de443abaf4722c2",
    ),
    (
        0x04DA_5A50,
        0x04DA_5ADF,
        "d00ef722b4e39a1f3d624555dc8f21243ba6e8123a1cb045dc6d1ac36d786b91",
    ),
];
const HEAP_CODE: [(usize, usize, &str); 1] = [(
    0x04F8_7510,
    0x04F8_78E2,
    "eaa785d63dfc731ba743992d99bb9ab174d106ea00451678a85c6d520bf84386",
)];

fn compared(code: &[(usize, usize, &str)]) -> Result<(), String> {
    if super::image::same(code) {
        Ok(())
    } else {
        Err("instructions differ".into())
    }
}

/// # Safety
/// The title of this build is mapped at `base`; none of its threads runs yet. (So for all of these.)
pub(super) unsafe fn install_graph(base: usize) -> Result<(), String> {
    compared(&GRAPH_CODE)?;
    BASE.store(base, Ordering::Release);
    // SAFETY: the code was just compared, the sites are whole instructions no branch enters inside, and each hook has the function's signature.
    unsafe {
        larp_loader::detour(
            base + LAUNCH,
            &LAUNCH_ENTRY,
            &[],
            launch as *const () as usize,
            &LAUNCH_TITLE,
        )
        .map_err(|e| e.to_string())?;
        COMPLETE_CALLS
            .iter()
            .try_for_each(|(at, old)| {
                larp_loader::call_site(base + at, old, complete as *const () as usize)
            })
            .map_err(|e| e.to_string())
    }
}

/// # Safety
/// See [`install_graph`].
pub(super) unsafe fn install_pose(base: usize) -> Result<(), String> {
    compared(&POSE_CODE)?;
    GATHER_TITLE.store(base + 0x04DA_5A80, Ordering::Release);
    // SAFETY: as above; the hook keeps every register but `rax`, which the function writes first.
    unsafe {
        larp_loader::call_site(
            base + POSE_CALL.0,
            &POSE_CALL.1,
            gather as *const () as usize,
        )
    }
    .map_err(|e| e.to_string())
}

/// # Safety
/// See [`install_graph`].
pub(super) unsafe fn install_heap(base: usize) -> Result<(), String> {
    compared(&HEAP_CODE)?;
    MOVE_TITLE.store(base + 0x05F4_0570, Ordering::Release);
    // SAFETY: as above.
    unsafe {
        larp_loader::call_site(
            base + MOVE_CALL.0,
            &MOVE_CALL.1,
            moved as *const () as usize,
        )
    }
    .map_err(|e| e.to_string())
}
