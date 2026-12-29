//! How much of the card's memory the game may take, and what goes beside it when that is not enough (`docs/PC_RENDER.md`, "A limit for the card's
//! memory").
//!
//! Windows says what it gives us of the card. The player may want the game to stay under less ([`set_most`]). And with [`set_beside`] the textures of the
//! files go into ordinary memory where the card would come nearer than a tenth to that: the card reads them there over the bus, which is slow, but
//! what it draws into and its structures for rays keep their places. (Without it Windows chooses what goes, and brings it back late.)
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// Bytes the player lets the game have (0: what Windows gives).
static MOST: AtomicU64 = AtomicU64::new(0);
static BESIDE: AtomicBool = AtomicBool::new(false);
/// So much stays free under the limit at the least.
const FREE: u64 = 512 << 20;
/// So much of the PC's memory, and of what Windows can promise of it, is left to others.
const OTHERS: u64 = 2 << 30;

/// Published by the files worker from its local DXGI sample, after the player's cap. The other allocators need no driver call or lock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Pressure {
    Normal,
    Small,
    Tight,
}

const SMALL: u64 = 10 << 30;
static PRESSURE: AtomicU8 = AtomicU8::new(Pressure::Normal as u8);
/// What the latest sample left free under the limit (`u64::MAX`: there is no sample), and that sample's limit.
static UNUSED: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_ROOM: AtomicU64 = AtomicU64::new(0);
/// How much has to be left for a buffer's heap to stay on an 8 GB card ([`Falls`]).
static MARGIN: AtomicU64 = AtomicU64::new(Falls::MOST);
static FALLS: Mutex<Falls> = Mutex::new(Falls::new());

/// How far what is left of the card's memory fell within a few seconds, at the most lately: by what the game took, and by what Windows took back of what
/// it gives (on an RTX 3070 that alone is 100 to 340 MiB from one look to the next). So much has to be left when a buffer's heap is to stay on the card:
/// what is put there cannot be taken away again, and trimming needs those seconds to make room. A number of the card's own, measured, in place of one
/// that fits one card: calm memory keeps its buffers until the card is nearly full, restless memory lets them go earlier.
pub(super) struct Falls {
    /// What was left (below nought: what is over), of the last [`Falls::WITHIN`].
    left: VecDeque<(Instant, i64)>,
    /// How far it had fallen at each look, of the last [`Falls::KEPT`].
    fell: VecDeque<(Instant, u64)>,
}

impl Falls {
    /// As long as what is kept with nothing in it stays ([`super::card::is_done_with`]): after that, trimming has given back what it can.
    pub(super) const WITHIN: Duration = Duration::from_secs(5);
    const KEPT: Duration = Duration::from_secs(60);
    /// In-world looks needed after loading settles before leaving [`Falls::MOST`].
    const WARM: Duration = Duration::from_secs(15);
    /// Looks nearer to each other than this count as one.
    const APART: Duration = Duration::from_millis(100);
    /// Not less than one DXGI budget swing after a calm minute, and not more than where the card counts as short.
    pub(super) const LEAST: u64 = 384 << 20;
    pub(super) const MOST: u64 = 768 << 20;

    pub(super) const fn new() -> Self {
        Self { left: VecDeque::new(), fell: VecDeque::new() }
    }

    /// Ignores the gigabyte drops of loading so they do not pin [`Falls::MOST`] for a minute in play.
    pub(super) fn observe(&mut self, now: Instant, left: i64, settled: bool) -> u64 {
        if !settled {
            self.left.clear();
            self.fell.clear();
            return Self::MOST;
        }
        self.look(now, left)
    }

    /// So much is left now (negative when over the limit). How much has to be.
    pub(super) fn look(&mut self, now: Instant, left: i64) -> u64 {
        match self.left.back_mut() {
            Some((at, most)) if now.saturating_duration_since(*at) < Self::APART => *most = (*most).max(left),
            _ => self.left.push_back((now, left)),
        }
        while self.left.front().is_some_and(|&(at, _)| now.saturating_duration_since(at) > Self::WITHIN) {
            self.left.pop_front();
        }
        let most = self.left.iter().map(|&(_, most)| most).max().unwrap_or(left);
        let fell = u64::try_from(i128::from(most) - i128::from(left)).unwrap_or(0);
        match self.fell.back_mut() {
            Some((at, most)) if now.saturating_duration_since(*at) < Self::APART => *most = (*most).max(fell),
            _ => self.fell.push_back((now, fell)),
        }
        while self.fell.front().is_some_and(|&(at, _)| now.saturating_duration_since(at) > Self::KEPT) {
            self.fell.pop_front();
        }
        self.margin()
    }

    /// Before [`Falls::WARM`] of settled looks is there, the most: a game that loads takes gigabytes in seconds.
    fn margin(&self) -> u64 {
        let enough = self.fell.front().zip(self.fell.back()).is_some_and(|(first, last)| last.0.saturating_duration_since(first.0) >= Self::WARM);
        if !enough {
            return Self::MOST;
        }
        self.fell.iter().map(|&(_, fell)| fell).max().unwrap_or(Self::MOST).clamp(Self::LEAST, Self::MOST)
    }
}

/// Use the effective budget, including a player's cap. Zero means DXGI has no sample.
pub(super) fn tuned(room: u64) -> bool {
    (1..=(8 << 30)).contains(&room) && trims().tune_8gb
}

/// What Windows gives the game of a card of 6 GB is 768 MiB less than the card has: 5,152 of an RTX 4050's 5,920 MiB. The game needs 5.0 to 5.6 GiB
/// there, so with the usual margins below that figure its memory was short all the time. v0.7.2 went on to 5.6 GiB by itself, and its long frames became
/// many only from 5.75 GiB on. So such a card counts as one with 5.5 GiB, while Windows gives it what is usual and puts nothing of ours away.
/// `LARP_PC_VRAM_6GB_OPT=0`: what Windows says, with the usual margins.
const SIX_ROOM: u64 = 5632 << 20;
/// Cards of 6 GB by what they say they have. (Something stays for the desktop beside [`SIX_ROOM`].)
const SIX_CARDS: std::ops::RangeInclusive<u64> = 5888 << 20..=6400 << 20;
/// With less than this from Windows others want the card, too.
const SIX_LEAST: u64 = 5 << 30;
/// After Windows put some of ours away its own figure holds for so many milliseconds more.
const SIX_AWAY_MS: u64 = 30_000;

/// Whether nothing of ours lies outside the card (`outside` bytes do), nor did a while ago.
fn calm(outside: u64, now: u64, until: &AtomicU64) -> bool {
    if outside >= super::strayed::WORTH_A_WORD {
        until.store(now + SIX_AWAY_MS, Relaxed);
        return false;
    }
    now >= until.load(Relaxed)
}

/// Whether the renderer's card is one of 6 GB that may go up to [`SIX_ROOM`] now. (Under Wine nobody says what was put away.)
fn six() -> bool {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    static WINE: OnceLock<bool> = OnceLock::new();
    static UNTIL: AtomicU64 = AtomicU64::new(0);
    super::card::get().is_some_and(|card| SIX_CARDS.contains(&card.memory))
        && trims().tune_6gb
        && !*WINE.get_or_init(crate::panels::f1::base::rig::on_wine)
        && calm(super::strayed::bytes(), BEGAN.get_or_init(Instant::now).elapsed().as_millis() as u64, &UNTIL)
}

/// Of `bytes` that Windows gives, what counts as the whole on such a card (`six`), and on any other.
fn raised(bytes: u64, six: bool) -> u64 {
    if six && bytes >= SIX_LEAST { bytes.max(SIX_ROOM) } else { bytes }
}

/// So much of `room` is left free, or memory is short; with generated pictures more, for caches only.
pub(super) fn margin(room: u64, fg: bool) -> u64 {
    margin_of(fg, (SIX_LEAST..=SIX_ROOM).contains(&room) && six())
}

/// (On a card of 6 GB it is short from 5 GiB on, just below what Windows gives.)
fn margin_of(fg: bool, six: bool) -> u64 {
    match (six, fg) {
        (true, false) => 512 << 20,
        (true, true) | (false, false) => 768 << 20,
        (false, true) => 1024 << 20,
    }
}

/// Match card::trim_short's entry margin for burst checks and unused textures.
pub(super) fn headroom(room: u64, fg: bool) -> u64 {
    if tuned(room) {
        margin(room, fg)
    } else if room <= SMALL {
        1536 << 20
    } else {
        1 << 30
    }
}

impl Pressure {
    /// Reuse the worker's short-memory latch so heap release and cache trimming
    /// enter and leave Tight on the same sample, including the 256 MiB exit margin.
    pub(super) fn sample(room: u64, used: u64, was_short: bool, fg: bool) -> (Self, bool) {
        let tuned = tuned(room);
        let short = super::card::trim_short(was_short, used, room, fg, tuned || super::card::adaptive_trim());
        let tight = if tuned { short } else { room.saturating_sub(used) < headroom(room, fg) };
        let pressure = if room == 0 {
            Self::Normal
        } else if tight {
            Self::Tight
        } else if room <= SMALL {
            Self::Small
        } else {
            Self::Normal
        };
        (pressure, short)
    }

    /// What it would be if nothing were scarce.
    pub(super) fn at_ease(room: u64) -> Self {
        if room <= SMALL { Self::Small } else { Self::Normal }
    }

    pub(super) fn publish(self) {
        PRESSURE.store(self as u8, Relaxed);
    }

    /// With what the sample had of the card's memory and how much of it was used, if there was one.
    pub(super) fn publish_sample(self, sample: Option<(u64, u64)>) {
        self.publish();
        let sample = sample.filter(|&(room, _)| room != 0);
        if let Some((room, used)) = sample {
            LAST_ROOM.store(room, Relaxed);
            UNUSED.store(room.saturating_sub(used), Relaxed);
            let left = room.min(i64::MAX as u64) as i64 - used.min(i64::MAX as u64) as i64;
            let settled = super::frames::world_for().is_some_and(|d| d >= Falls::WITHIN) && !tequila_input::on_loading_screen();
            MARGIN.store(FALLS.lock().unwrap_or_else(PoisonError::into_inner).observe(Instant::now(), left, settled), Relaxed);
        } else {
            LAST_ROOM.store(0, Relaxed);
            UNUSED.store(u64::MAX, Relaxed);
        }
    }
}

/// Refreshes [`UNUSED`] from frame-end polling (`[used, room]`) so `short()` and `copies_full()` never skew across worker periods.
pub(super) fn note_memory(memory: Option<[u64; 2]>) {
    if let Some([used, room]) = memory.filter(|&[_, room]| room != 0) {
        LAST_ROOM.store(room, Relaxed);
        UNUSED.store(room.saturating_sub(used), Relaxed);
    } else {
        LAST_ROOM.store(0, Relaxed);
        UNUSED.store(u64::MAX, Relaxed);
    }
}

/// How much of `room` has to stay free for a buffer's heap to stay on a small card: a 6 GB card keeps its own 512/768 MiB rule ([`margin`]),
/// and an 8 GB card keeps how far what was left fell within seconds lately ([`Falls`], 384..768 MiB).
pub(super) fn spill_margin(room: u64) -> u64 {
    if super::card::get().is_some_and(|card| SIX_CARDS.contains(&card.memory)) {
        margin(room, false)
    } else {
        MARGIN.load(Relaxed)
    }
}

/// `LARP_PC_SPACE_SPILL_UNDER_MB`: buffers go beside the card with less than so many MiB left, whatever the card's memory does.
pub(super) fn spill_under(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).and_then(|mb| mb.checked_mul(1 << 20))
}

fn configured_spill_under() -> Option<u64> {
    static UNDER: OnceLock<Option<u64>> = OnceLock::new();
    *UNDER.get_or_init(|| spill_under(std::env::var("LARP_PC_SPACE_SPILL_UNDER_MB").ok().as_deref()))
}

/// Whether `used` bytes (already counting a new heap) leave a small card safe room (`margin`, or the player's `under`).
/// `Some(0)` keeps buffers on the card while a valid sample exists and memory was not refused; `>= 1536 MiB` disables `LocalRoom` loosening.
pub(super) fn buffer_fits(refused: bool, used: u64, room: u64, margin: u64, under: Option<u64>) -> bool {
    !refused && room != 0 && match under {
        Some(0) => true,
        Some(n) if n >= 1536 << 20 => false,
        u => room.saturating_sub(used) >= u.unwrap_or(margin),
    }
}

/// Whether a short card has no safe room left (`refused`, an unknown sample `u64::MAX`, or less free than `under` / `margin`).
pub(super) fn full_at(refused: bool, unused: u64, margin: u64, under: Option<u64>) -> bool {
    refused || match under {
        Some(0) => false,
        Some(n) if n >= 1536 << 20 => true,
        u => unused == u64::MAX || unused < u.unwrap_or(margin),
    }
}

/// Whether [`super::textures`] should drop its copy-destination reserve: stock `short()` on >8 GiB or with spilling / low-VRAM opt off,
/// and only once full on <=8 GiB (`SPILL_UNDER_MB=0` still keeps the measured `margin` floor for committed textures).
pub(super) fn copies_full() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| super::dlss_inputs::says("LARP_PC_SPACE_SPILL") && super::dlss_inputs::says("LARP_PC_LOW_VRAM_OPT"));
    let capacity = super::card::get().map_or(0, |card| of(card.memory));
    if super::card::refused() {
        return true;
    }
    if !super::card::short() {
        return false;
    }
    if !on || !(1..=(8 << 30)).contains(&capacity) || super::strayed::bytes() >= super::strayed::WORTH_A_WORD {
        return true;
    }
    let (unused, room) = (UNUSED.load(Relaxed), LAST_ROOM.load(Relaxed));
    full_at(false, unused, spill_margin(room), configured_spill_under().filter(|&u| u != 0))
}

pub(super) fn pressure() -> Pressure {
    match PRESSURE.load(Relaxed) {
        _ if super::card::short() => Pressure::Tight,
        p if p == Pressure::Tight as u8 => Pressure::Tight,
        p if p == Pressure::Small as u8 => Pressure::Small,
        _ => Pressure::Normal,
    }
}

pub(super) struct Trims {
    pub tune_6gb: bool,
    pub tune_8gb: bool,
    pub cache: bool,
    pub burst: bool,
    pub heaps: bool,
    pub compact: bool,
    pub space: bool,
    pub targets: bool,
}

pub(super) fn trims() -> &'static Trims {
    static TRIMS: OnceLock<Trims> = OnceLock::new();
    TRIMS.get_or_init(|| {
        let on = |name| !std::env::var(name).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        Trims {
            tune_6gb: on("LARP_PC_VRAM_6GB_OPT"),
            tune_8gb: on("LARP_PC_8GB_TUNE"),
            cache: on("LARP_PC_VRAM_CACHE"),
            burst: on("LARP_PC_VRAM_BURST"),
            heaps: on("LARP_PC_VRAM_HEAPS"),
            compact: on("LARP_PC_VRAM_COMPACT"),
            space: on("LARP_PC_VRAM_SPACE"),
            targets: on("LARP_PC_VRAM_TARGETS"),
        }
    })
}

/// The game is to stay under so many MiB of the card's memory; none: under what Windows gives it. Counts at once.
pub(crate) fn set_most(mib: Option<u64>) {
    let bytes = mib.unwrap_or(0) << 20;
    if MOST.swap(bytes, Relaxed) != bytes {
        tracing::info!("PC renderer: the card's memory: {}", mib.map_or("as much as Windows gives".into(), |mib| format!("{mib} MiB at the most")));
    }
}

/// Textures of the files go into ordinary memory when the card's comes near its limit. Counts at once.
pub(crate) fn set_beside(on: bool) {
    if BESIDE.swap(on, Relaxed) != on {
        tracing::info!("PC renderer: textures go beside the card when its memory comes near the limit: {}", if on { "yes" } else { "no" });
    }
}

pub(crate) fn beside() -> bool {
    BESIDE.load(Relaxed)
}

/// Of so many bytes that there are, those the game may have.
pub(crate) fn of(bytes: u64) -> u64 {
    let whole = raised(bytes, six());
    if whole > bytes {
        static SAID: Once = Once::new();
        SAID.call_once(|| {
            tracing::info!("PC renderer: a card of 6 GB: Windows gives {} MiB, the game goes by {} (LARP_PC_VRAM_6GB_OPT=0: by what Windows gives)", bytes >> 20, whole >> 20);
        });
    }
    capped(whole)
}

fn capped(bytes: u64) -> u64 {
    match MOST.load(Relaxed) {
        0 => bytes,
        most => bytes.min(most),
    }
}

/// What is left until textures go beside the card (below nought: what is over), with `used` bytes of a limit of `room`.
pub(super) fn left([used, room]: [u64; 2]) -> i64 {
    spill_at(room) as i64 - used as i64
}

fn spill_at(room: u64) -> u64 {
    room.saturating_sub((room / 10).max(FREE))
}

/// Show a separate target only when a cap or the texture placement policy sets one.
pub(super) fn target(budget: u64, room: u64, spill: bool) -> Option<u64> {
    if spill { Some(spill_at(room)) } else { (room < budget).then_some(room) }
}

/// Memory of the PC's own that only the card uses.
pub(super) fn ordinary() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    }
}

/// How much of the PC's memory is left, and of what Windows can promise of it: the less of both.
pub(crate) fn ordinary_left() -> Option<u64> {
    // SAFETY: a plain question with a structure that says how large it is.
    let said = unsafe {
        let mut all: MEMORYSTATUSEX = std::mem::zeroed();
        all.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut all) != 0).then_some(all)
    };
    said.map(|all| all.ullAvailPhys.min(all.ullAvailPageFile))
}

/// Whether the PC has so many bytes of its memory for the card, with enough left for everybody else.
pub(super) fn ordinary_has(bytes: u64) -> bool {
    ordinary_left().is_some_and(|left| left >= bytes + OTHERS)
}

/// A mapped system heap consumes both Windows commit and the adapter's non-local budget.
/// Only ask on the slow path for a new heap. An unknown budget is no reason to risk paging.
pub(super) fn room_for_tiles(bytes: u64) -> bool {
    ordinary_has(bytes) && super::card::groups().is_some_and(|[_, non_local]| fits_beside(non_local, bytes))
}

fn fits_beside([budget, used]: [u64; 2], bytes: u64) -> bool {
    budget.saturating_sub(used).saturating_sub(FREE) >= bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_margin_is_how_far_the_card_s_memory_fell_within_seconds_lately() {
        const MIB: i64 = 1 << 20;
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut falls = Falls::new();
        // Loading drops gigabytes; once the world settles, those falls must not linger for a minute.
        assert_eq!(falls.observe(at(0), 5300 * MIB, false), Falls::MOST);
        assert_eq!(falls.observe(at(4_000), 1300 * MIB, false), Falls::MOST);
        assert!(falls.left.is_empty() && falls.fell.is_empty());
        // Until 15 s of settled looks is there: the most.
        assert_eq!(falls.observe(at(10_000), 900 * MIB, true), Falls::MOST);
        assert_eq!(falls.observe(at(20_000), 900 * MIB, true), Falls::MOST);
        // Calm memory stops at the floor (384 MiB), never decaying to 64 MiB.
        for s in 21..=40 {
            assert_eq!(falls.observe(at(s * 1000), 900 * MIB, true) == Falls::LEAST, s >= 25, "{s}");
        }
        // It falls by 450 MiB within two seconds: that much has to be left from now on, for a minute.
        assert_eq!(falls.look(at(41_000), 675 * MIB), Falls::LEAST);
        assert_eq!(falls.look(at(42_000), 450 * MIB), 450 << 20);
        // A slow fall is none: 100 MiB every six seconds is never more than that in five.
        for (n, s) in (48..=90).step_by(6).enumerate() {
            assert_eq!(falls.look(at(s * 1000), (1500 - 100 * n as i64) * MIB), 450 << 20, "{s}");
        }
        // Memory that comes back is no fall, and after a minute the old one is forgotten.
        assert_eq!(falls.look(at(100_000), 900 * MIB), 450 << 20);
        assert_eq!(falls.look(at(102_500), 900 * MIB), Falls::LEAST);
        // Over-budget falls (negative left) are measured in full instead of saturating at nought.
        assert_eq!(falls.look(at(110_000), 200 * MIB), Falls::LEAST);
        assert_eq!(falls.look(at(112_000), -300 * MIB), 500 << 20);
        assert_eq!(falls.look(at(120_000), -50 * MIB), 500 << 20);
        assert_eq!(falls.look(at(123_000), -600 * MIB), 550 << 20);
        for s in (130..=190).step_by(5) {
            falls.look(at(s * 1000), 900 * MIB);
        }
        assert_eq!(falls.look(at(191_000), 900 * MIB), Falls::LEAST);
        // Never more than where the card counts as short, and two looks at once are one.
        assert_eq!(falls.look(at(192_000), 0), Falls::MOST);
        // Another loading screen clears history again.
        assert_eq!(falls.observe(at(193_000), -500 * MIB, false), Falls::MOST);
        assert!(falls.left.is_empty() && falls.fell.is_empty());
        let mut twice = Falls::new();
        twice.look(at(0), 500 * MIB);
        twice.look(at(50), 400 * MIB);
        assert_eq!((twice.left.len(), twice.fell.len()), (1, 1));
        // Unknown headroom fails closed to full unless spilling was explicitly set to 0.
        assert!(full_at(false, u64::MAX, Falls::LEAST, None));
        assert!(full_at(false, u64::MAX, Falls::LEAST, Some(4096 << 20)));
        assert!(full_at(false, 2000 << 20, Falls::LEAST, Some(4096 << 20)));
        assert!(!full_at(false, u64::MAX, Falls::MOST, Some(0)));
        assert!(full_at(true, u64::MAX, Falls::MOST, Some(0)));
        // buffer_fits honors margin, refusal, missing sample (room == 0), 0, and >=1536 MiB.
        assert!(!buffer_fits(false, 0, 0, Falls::LEAST, Some(0)));
        assert!(buffer_fits(false, 7000 << 20, 7000 << 20, Falls::MOST, Some(0)));
        assert!(!buffer_fits(true, 1000 << 20, 7000 << 20, Falls::LEAST, Some(0)));
        assert!(buffer_fits(false, 6616 << 20, 7000 << 20, Falls::LEAST, None));
        assert!(!buffer_fits(false, (6616 << 20) + 1, 7000 << 20, Falls::LEAST, None));
        assert!(!buffer_fits(false, 5000 << 20, 7000 << 20, Falls::LEAST, Some(4096 << 20)));
    }

    #[test]
    fn mapped_tiles_leave_room_in_the_non_local_budget_too() {
        const HEAP: u64 = 4 << 20;
        assert!(fits_beside([FREE + 2 * HEAP, HEAP], HEAP));
        assert!(!fits_beside([FREE + 2 * HEAP, HEAP + 1], HEAP));
        assert!(!fits_beside([0, 0], HEAP));
        assert!(!fits_beside([HEAP, 2 * HEAP], HEAP));
    }

    #[test]
    fn effective_budget_and_actual_headroom_both_count() {
        use Pressure::*;
        const GIB: u64 = 1 << 30;
        let pressure = |room, used, was_short| Pressure::sample(room, used, was_short, false).0;
        assert_eq!(pressure(0, GIB, true), Normal);
        assert_eq!(pressure(8 * GIB, 5 * GIB, false), Small);
        assert_eq!(pressure(8 * GIB, 9 * GIB, false), Tight);
        assert!(!tuned(0));
        assert!(!tuned(8 * GIB + 1));
        assert_eq!(pressure(10 * GIB, 10 * GIB - (1536 << 20), true), Small);
        assert_eq!(pressure(10 * GIB, 9 * GIB, false), Tight);
        for room in [12 * GIB, 16 * GIB, 24 * GIB] {
            assert_eq!(pressure(room, room - GIB, true), Normal);
            assert_eq!(pressure(room, room - GIB + 1, false), Tight);
        }
    }

    #[test]
    fn capped_eight_gib_budgets_recover_only_after_the_exit_margin() {
        use Pressure::*;
        const MIB: u64 = 1 << 20;
        for room in [7400 * MIB, 8 << 30] {
            for (fg, enter) in [(false, 768 * MIB), (true, 1024 * MIB)] {
                let mut short = false;
                let mut sample = |free| {
                    let (pressure, next) = Pressure::sample(room, room - free, short, fg);
                    short = next;
                    pressure
                };
                if !trims().tune_8gb {
                    assert_eq!(headroom(room, fg), 1536 * MIB);
                    assert_eq!(sample(1077 * MIB), Tight);
                    assert_eq!(sample(1536 * MIB), Small);
                    continue;
                }
                assert_eq!(headroom(room, fg), enter);
                assert_eq!(sample(1077 * MIB), Small);
                assert_eq!(sample(enter), Small);
                assert_eq!(sample(enter - 1), Tight);
                assert_eq!(sample(enter), Tight);
                assert_eq!(sample(enter + 256 * MIB - 1), Tight);
                assert_eq!(sample(enter + 256 * MIB), Small);
                assert_eq!(sample(enter + 1), Small);
            }
        }
    }

    #[test]
    fn only_a_calm_card_of_6_gb_counts_as_one_with_5632_mib() {
        const MIB: u64 = 1 << 20;
        // RTX 4050, RTX 3050 6 GB, GTX 1060; and none of 4, 8 and more.
        assert!([5920, 5996, 6144].iter().all(|mib| SIX_CARDS.contains(&(mib * MIB))));
        assert!([4096, 5120, 7899, 8188, 12_282, 16_048].iter().all(|mib| !SIX_CARDS.contains(&(mib * MIB))));
        assert_eq!(raised(5152 * MIB, true), 5632 * MIB);
        // What the card has, more from Windows, less because others want it, and no answer: as they are.
        for mib in [5920, 5700, 5119, 3000, 0] {
            assert_eq!(raised(mib * MIB, true), mib * MIB);
        }
        for mib in [5152, 7131, 7400, 11_147, 15_000] {
            assert_eq!(raised(mib * MIB, false), mib * MIB);
        }
    }

    #[test]
    fn a_card_of_6_gb_is_short_from_5_gib_on_and_others_as_before() {
        const MIB: u64 = 1 << 20;
        let line = |given: u64, six, fg| (raised(given * MIB, six) - margin_of(fg, six)) / MIB;
        assert_eq!([line(5152, false, false), line(5152, false, true)], [4384, 4128], "before");
        assert_eq!([line(5152, true, false), line(5152, true, true)], [5120, 4864]);
        // (The tests' card may be one of 6 GB, but none of these is its room.)
        for room in [4096, 7131, 8192, 12_288, 24_576] {
            assert_eq!([false, true].map(|fg| margin(room * MIB, fg)), [768 * MIB, 1024 * MIB]);
        }
    }

    #[test]
    fn what_windows_puts_away_ends_it_for_a_while() {
        let until = AtomicU64::new(0);
        let away = super::super::strayed::WORTH_A_WORD;
        assert!(calm(0, 0, &until) && calm(away - 1, 1000, &until));
        assert!(!calm(away, 2000, &until) && !calm(away, 5000, &until));
        assert!(!calm(0, 5000 + SIX_AWAY_MS - 1, &until) && calm(0, 5000 + SIX_AWAY_MS, &until));
    }

    #[test]
    fn the_panel_distinguishes_the_cap_and_spill_point_from_the_budget() {
        const GB: u64 = 1 << 30;
        assert_eq!(target(12 * GB, 12 * GB, false), None);
        assert_eq!(target(12 * GB, 10 * GB, false), Some(10 * GB));
        assert_eq!(target(12 * GB, 10 * GB, true), Some(9 * GB));
        assert_eq!(target(4 * GB, 4 * GB, true), Some(4 * GB - FREE));
    }

    #[test]
    fn a_tenth_stays_free_and_half_a_gigabyte_at_the_least() {
        const GIB: u64 = 1 << 30;
        assert_eq!(left([4 * GIB, 10 * GIB]), 5 * GIB as i64);
        assert_eq!(left([4 * GIB, 4 * GIB]), -(FREE as i64));
        assert_eq!(left([GIB, 0]), -(GIB as i64));
    }
}
