//! Whether the game's update has time to spare: it stands for the rendering in nearly every frame.
//!
//! A frame is handed over from the update's thread to the one that draws in `t+0x23CF6A0`. The update stamps when it arrived there and when its wait
//! for the thread that draws was over (`QueryPerformanceCounter` into `[t+0xA210D98]` and `[t+0xA210DA0]`): the time between is how long it waited for
//! the rendering. Where that is long in one frame after the other, the update's jobs make no frame shorter by being found sooner, and its workers need
//! not look on for them (`jobs.rs`).
//!
//! Nothing of the title is changed for it. The two stores are compared first, and in another build of the game nothing is read.
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

use super::title_code::{self, Site};

/// Where the update stamps its arrival, and the end of its wait.
const ARRIVED: usize = 0xA21_0D98;
const RELEASED: usize = 0xA21_0DA0;
/// The two stores, `mov [rip+x], rax`.
const STORES: [Site; 2] =
    [Site { at: 0x23C_F6EA, bytes: &[0x48, 0x89, 0x05, 0xA7, 0x16, 0xE4, 0x07] }, Site { at: 0x23C_F76E, bytes: &[0x48, 0x89, 0x05, 0x2B, 0x16, 0xE4, 0x07] }];

/// The update has time to spare once it waited so long (microseconds) in [`MOST`] of the last sixteen frames ...
const LONG: u64 = 3_000;
const MOST: u32 = 14;
/// ... and until it waited less than this in one.
const SHORT: u64 = 1_500;

/// The title's base, once the stores were found where they should be (nought: off).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// Of the clock the stamps are of, in a second.
static HZ: AtomicI64 = AtomicI64::new(0);
static SPARE: AtomicBool = AtomicBool::new(false);
static WAITS: Mutex<Waits> = Mutex::new(Waits::new());

/// Whether the update has time to spare.
#[inline(always)]
pub(crate) fn there_is() -> bool {
    SPARE.load(Relaxed)
}

struct Waits {
    /// When the update arrived for the last frame that was looked at.
    arrived: i64,
    /// Of the last sixteen frames, those it waited long in, the latest lowest.
    long: u16,
    spare: bool,
}

impl Waits {
    const fn new() -> Waits {
        Waits { arrived: 0, long: 0, spare: false }
    }

    /// A frame is over that has these stamps. Whether there is time to spare from now on.
    fn frame(&mut self, arrived: i64, released: i64, hz: i64) -> bool {
        // (The same stamps again: the update did not come by, so nothing is known of this frame.)
        let waited = if arrived == self.arrived { None } else { waited(arrived, released, hz) }.unwrap_or(0);
        self.arrived = arrived;
        self.long = self.long << 1 | u16::from(waited >= LONG);
        self.spare = waited >= SHORT && (self.spare || self.long.count_ones() >= MOST);
        self.spare
    }
}

/// From the two stamps, how long the update waited, in microseconds. `None` where they make no sense: not of the same frame, or not yet written.
fn waited(arrived: i64, released: i64, hz: i64) -> Option<u64> {
    let ticks = released.checked_sub(arrived)?;
    (hz > 0 && arrived > 0 && (0..=hz.saturating_mul(10)).contains(&ticks)).then(|| (i128::from(ticks) * 1_000_000 / i128::from(hz)) as u64)
}

/// The frame heaps turn: the frame before is over. Only on the update's thread, after its wait.
pub(crate) fn turned() {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    // SAFETY: two numbers in the title's image that it writes on this thread, by the stores compared in [`install`].
    let [arrived, released] = [ARRIVED, RELEASED].map(|at| unsafe { ((base + at) as *const i64).read_volatile() });
    let spare = WAITS.lock().unwrap_or_else(PoisonError::into_inner).frame(arrived, released, HZ.load(Relaxed));
    if SPARE.load(Relaxed) != spare {
        SPARE.store(spare, Relaxed);
    }
}

/// # Safety
/// See [`super::install`].
pub(super) unsafe fn install(build: &str, base: usize) {
    if build != super::image::BUILD || !super::enabled("LARP_PC_SLACK_SPIN_OFF") {
        return;
    }
    // SAFETY: by contract.
    if let Err(why) = unsafe { title_code::compare(base, &STORES.each_ref()) } {
        tracing::warn!("the engine: whether the update has time to spare is not known: {why}");
        return;
    }
    let mut hz = 0i64;
    // SAFETY: room for the answer.
    if unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut hz) } != 0 {
        HZ.store(hz, Relaxed);
        BASE.store(base, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HZ: i64 = 10_000_000;

    #[test]
    fn the_stores_write_where_the_stamps_are_read() {
        for (site, to) in STORES.iter().zip([ARRIVED, RELEASED]) {
            assert_eq!(site.bytes[..3], [0x48, 0x89, 0x05]);
            let x = i32::from_le_bytes(site.bytes[3..].try_into().unwrap());
            assert_eq!((site.at + site.bytes.len()).wrapping_add_signed(x as isize), to);
        }
        let image = title_code::image::Image::new(&STORES.each_ref());
        // SAFETY: the image reaches past both.
        unsafe {
            assert_eq!(title_code::compare(image.base, &STORES.each_ref()), Ok(()));
            image.write(STORES[1].at + 3, &[0x2C]);
            assert!(title_code::compare(image.base, &STORES.each_ref()).is_err(), "another build");
        }
    }

    #[test]
    fn the_update_waited_the_difference_of_its_stamps() {
        assert_eq!(waited(5_000_000_000, 5_000_012_345, HZ), Some(1_234));
        assert_eq!(waited(5_000_000_000, 5_000_000_000, HZ), Some(0), "it did not wait");
        assert_eq!(waited(5_000_000_000, 4_999_999_000, HZ), None, "the end before the arrival: not the same frame");
        assert_eq!(waited(5_000_000_000, 5_000_000_000 + 11 * HZ, HZ), None, "longer than ten seconds");
        assert_eq!(waited(0, 12, HZ), None, "not written yet");
    }

    #[test]
    fn time_to_spare_takes_many_long_waits_and_ends_with_one_short_one() {
        let (mut waits, mut now) = (Waits::new(), 0i64);
        let mut frame = |us: i64| {
            now += HZ;
            waits.frame(now, now + us * (HZ / 1_000_000), HZ)
        };
        assert_eq!((0..14).map(|_| frame(4_000)).collect::<Vec<_>>(), [vec![false; 13], vec![true]].concat());
        assert!(frame(2_000) && frame(2_000) && frame(2_000) && frame(2_000), "neither long nor short: it stays");
        assert!(!frame(1_000), "a short one ends it");
        assert!(!frame(4_000), "and it takes many again");
        assert!(!(0..12).any(|_| frame(4_000)));
        assert!(frame(4_000));
        assert!((0..64).all(|n| !frame(if n % 4 == 3 { 2_000 } else { 100 })), "an update that is what frames wait for");
    }

    #[test]
    fn stamps_that_stand_still_are_no_waits() {
        let mut waits = Waits::new();
        for n in 1..=16 {
            waits.frame(n * HZ, n * HZ + HZ / 100, HZ);
        }
        assert!(waits.spare);
        assert!(!waits.frame(16 * HZ, 16 * HZ + HZ / 100, HZ), "the same stamps again");
    }
}
