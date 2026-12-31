//! The walk of the collision trees, done by the threads that wait for it.
//!
//! Once a frame the update's tick starts the collision wave (`+0x444E0E0`) and sleeps at `+0x444E67E` until one worker has walked the trees against each
//! other (`+0x340B00`). Here the tick walks, too, and whoever of the wave has nothing left to do helps.
//!
//! - [`walk`]: the walk itself (the call at `+0x51F7114`), in pieces that others may take, with the bodies of the next pairs read ahead. The pairs come
//!   out in the title's own order: every piece keeps what it found, and only the thread that began the walk hands it on, piece by piece.
//! - [`settle`]: the tick helps instead of sleeping (`+0x444E67E`), and before it joins the wave it does what a worker of the wave does last, so that no
//!   pair it found stays behind ([`finish`], `+0x444E7A0`).
//! - [`linger`]: a worker of the wave that waits for new pairs (`+0x340E8B`) helps the walk meanwhile.
//! - [`alone`]: the wave's last job (`+0x44413C0`), one job the tick starts and waits for at once, is done by the tick itself (`+0x444E7D5`).
//!
//! No worker is woken for any of it: all helpers are on a processor already. On an RTX 3070 with a Ryzen 7 5800X the tick's wait went from 325 to 151
//! microseconds a frame in the city.
//!
//! The walk is PengVIn 0.3.3's (`title/native_jobs/body/trees.rs`, `trees/wave.rs`), GPL-3.0-or-later. Ours: the title's TLS slot, no job engine under it
//! (`fan`/`ready`), the title's limit of 1,024 inner parts kept to the letter ([`Work::inner`]), the last job, the installation.
use std::alloc::{Layout, alloc_zeroed};
use std::arch::asm;
use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch, _rdtsc};
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence,
};

const WORLD: usize = 0xabb_f348;
const BODIES: usize = 0x28;
const TREES: usize = 0x1_41a8;
const LEAVES: usize = 0x68;
const LEAF: usize = 0x50;
const ID: usize = 0x10;
const CHILD: usize = 0x20;
const SHELL: usize = 0x38;

/// The title's list of inner parts holds so many; what comes after is dropped (`cmp r9, 3FFh`, three times in `+0x4E99940`).
const PARTS: usize = 1024;
/// So many new pairs, and the title wakes one more worker for them.
const WAKE: u32 = 5;
const ARENAS: usize = 2;
/// Threads that may walk at a time, the owner among them: with six, large walks were slower than with three.
const CREW: usize = 4;
/// Pieces a walk may be cut into.
const MOST: usize = 128;
/// Nodes between two looks at who waits for work.
const GLANCE: u32 = 8;
/// How long a helper waits for another piece (ticks of the time stamp counter; about 8 us).
const PATIENCE: u64 = 30_000;
/// How long the tick waits, with nothing to help with, before it sleeps as the title does (about 80 us).
const TICK_PATIENCE: u64 = 300_000;
const END: u32 = u32::MAX;

/// Words of the title's TLS block a worker of the wave counts up while it is in it (`+0x51F6E7C`..), and the byte it sets.
const INSIDE: [usize; 3] = [0x13a4, 0x1370, 0x12e8];
const MARKED: usize = 0x1389;
/// Which pool the thread is of (0 and 1: a worker), its flags, its heap and its scope.
const KIND: usize = 0x534;
const FLAGS: usize = 0x12d8;
const HEAP: usize = 0x13a8;
const SCOPE: usize = 0x1400;
const OWN_HEAP: usize = 0xaad_45b0;
const OWN_SCOPE: usize = 0x909_0628;
/// The control bits of MXCSR.
const CONTROL: u32 = 0xffc0;

/// The wave's context: `[[title + STEP] + CONTEXT]`; turns at the old pairs, and what is not done yet.
const STEP: usize = 0xa95_dee0;
const CONTEXT: usize = 0x2_0ec8;
const TURNS: usize = 0x78;
const DUE: usize = 0xc0e8;
/// What [`DUE`] is when the tick waits and nothing is left.
const SETTLED: u32 = 0x8000_0000;
/// A job set's number of jobs: a join of none returns at once (`cmp dword [rcx+698h], 0`).
const JOBS: usize = 0x698;

static BASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static TLS_SLOT: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct Node {
    low: [f32; 4],
    high: [f32; 4],
    _parent: usize,
    live: u8,
    missed: u8,
    _flags: [u8; 6],
    first: *mut Node,
    second: *mut Node,
}
type Branch = [*mut Node; 2];
#[repr(C)]
struct Ring {
    room: u32,
    head: AtomicU32,
    tail: AtomicU32,
    _rest: u32,
    turns: *mut AtomicU32,
    items: *mut u32,
}
#[repr(C)]
struct Marks {
    _room: u64,
    tags: *mut u32,
    _bodies: u64,
}
#[repr(C)]
struct Parts {
    fresh: *mut Ring,
    marks: *mut Marks,
    list: [Branch; PARTS],
    count: i32,
    _rest: u32,
    crew: usize,
    found: *mut u32,
}
#[repr(C)]
struct Search {
    met: *mut Ring,
    fresh: *mut Ring,
    crew: usize,
    found: *mut u32,
    parts: Parts,
}
const _: () = {
    assert!(std::mem::offset_of!(Node, live) == 0x28 && std::mem::offset_of!(Node, missed) == 0x29);
    assert!(
        std::mem::offset_of!(Node, first) == 0x30 && std::mem::offset_of!(Node, second) == 0x38
    );
    assert!(std::mem::offset_of!(Ring, turns) == 0x10 && std::mem::offset_of!(Ring, items) == 0x18);
    assert!(
        std::mem::offset_of!(Search, parts) == 0x20 && std::mem::offset_of!(Parts, list) == 0x10
    );
    assert!(
        std::mem::offset_of!(Parts, count) == 0x4010
            && std::mem::offset_of!(Parts, crew) == 0x4018
            && std::mem::offset_of!(Parts, found) == 0x4020
    );
};

type WalkFn = unsafe extern "system" fn(*mut Search, *mut Node, *mut Node);
type Touch =
    unsafe extern "system" fn(*mut Node, *mut Node, *mut Marks, *mut Ring, *mut Parts) -> u8;
type Mark = unsafe extern "system" fn(*mut Marks, u32);
type Rouse = unsafe extern "system" fn(usize);
type Nested = unsafe extern "system" fn(*mut Node, *mut Node, *mut Parts);
type OnContext = unsafe extern "system" fn(*mut u8);
type Wait = unsafe extern "system" fn(usize) -> u32;
type Linger = unsafe extern "system" fn(*mut u32, u32, u32) -> u8;
type Launch = unsafe extern "system" fn(*mut u8, *mut u8);

struct Functions {
    world: usize,
    walk: WalkFn,
    touch: Touch,
    mark: Mark,
    rouse: Rouse,
    nested: Nested,
    search: OnContext,
    shift: OnContext,
    wait: Wait,
    join: OnContext,
    linger: Linger,
    launch: Launch,
}
static TITLE: OnceLock<Functions> = OnceLock::new();

#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's.
    unsafe { (at as *const T).read_unaligned() }
}
#[inline(always)]
fn fetch(at: usize) {
    // SAFETY: a hint; it never faults, whatever the address.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(at as *const i8) }
}

/// This thread's static TLS block of the title. (The title is mapped as a library: its block is not the thread's first.)
#[inline(always)]
fn block() -> *mut u8 {
    // SAFETY: every thread that runs title code has the block; the slot was set before any did.
    unsafe {
        let blocks: *const *mut u8;
        asm!("mov {}, gs:[0x58]", out(reg) blocks, options(nostack, readonly, preserves_flags));
        blocks.add(TLS_SLOT.load(Ordering::Relaxed)).read()
    }
}

/// What a worker says of itself while it is in the wave.
struct Inside(u8);
impl Inside {
    unsafe fn enter() -> Self {
        let block = block();
        // SAFETY: this thread's own block.
        unsafe {
            for at in INSIDE {
                let depth = block.add(at).cast::<u16>();
                depth.write_unaligned(depth.read_unaligned().wrapping_add(1));
            }
            Self(block.add(MARKED).replace(1))
        }
    }
    unsafe fn leave(self) {
        let block = block();
        // SAFETY: as above.
        unsafe {
            for at in INSIDE {
                let depth = block.add(at).cast::<u16>();
                depth.write_unaligned(depth.read_unaligned().wrapping_sub(1));
            }
            block.add(MARKED).write(self.0);
        }
    }
}

impl Ring {
    /// As the title puts a pair in (`+0x559A1C7`, `+0x5B7F8`).
    unsafe fn push(ring: *const Self, item: u32) -> bool {
        // SAFETY: a live ring of the title's.
        unsafe {
            let ring = &*ring;
            let mask = ring.room - 1;
            let mut at = ring.tail.load(Ordering::Acquire);
            loop {
                if at.wrapping_sub(ring.head.load(Ordering::Acquire)) >= ring.room {
                    return false;
                }
                let turn = &*ring.turns.add((at & mask) as usize);
                if turn.load(Ordering::Acquire) != at {
                    at = ring.tail.load(Ordering::Acquire);
                    continue;
                }
                match ring.tail.compare_exchange_weak(
                    at,
                    at.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        ring.items.add((at & mask) as usize).write(item);
                        turn.store(at.wrapping_add(1), Ordering::Release);
                        return true;
                    }
                    Err(now) => at = now,
                }
            }
        }
    }
}

/// Where the title's own test of a pair (`+0x4E99940`) puts what it finds: a ring for one pair, tags nobody reads, a list of parts.
#[repr(C)]
struct Desk {
    parts: Parts,
    fresh: Ring,
    marks: Marks,
    turns: [AtomicU32; 2],
    items: [u32; 2],
}
impl Desk {
    unsafe fn prepare(desk: *mut Self, tags: *mut u32) {
        // SAFETY: zeroed room for a desk that nobody else has yet.
        unsafe {
            (*desk).turns[1].store(1, Ordering::Relaxed);
            (&raw mut (*desk).fresh).write(Ring {
                room: 2,
                head: AtomicU32::new(0),
                tail: AtomicU32::new(0),
                _rest: 0,
                turns: (&raw mut (*desk).turns).cast(),
                items: (&raw mut (*desk).items).cast(),
            });
            (*desk).marks.tags = tags;
            (*desk).parts.fresh = &raw mut (*desk).fresh;
            (*desk).parts.marks = &raw mut (*desk).marks;
        }
    }
    #[inline(always)]
    unsafe fn touch(
        desk: *mut Self,
        title: &Functions,
        [a, b]: Branch,
        fresh: &mut Vec<u32>,
        parts: &mut Vec<Branch>,
    ) {
        // SAFETY: a desk is one thread's at a time ([`Seat`]); the nodes are leaves of trees nobody changes now.
        unsafe {
            let ring = &raw mut (*desk).fresh;
            (title.touch)(a, b, &raw mut (*desk).marks, ring, &raw mut (*desk).parts);
            if (*ring).tail.load(Ordering::Relaxed) != 0 {
                fresh.push((&raw const (*desk).items[0]).read_volatile());
                (*ring).tail.store(0, Ordering::Relaxed);
                (*desk).turns[0].store(0, Ordering::Relaxed);
            }
            let count = (&raw const (*desk).parts.count).read_volatile();
            if count > 0 {
                for at in 0..count as usize {
                    parts.push((&raw const (*desk).parts.list[at]).read_volatile());
                }
                (*desk).parts.count = 0;
            }
        }
    }
}

/// An inner part to walk after the trees: the two nodes, where its new pairs end in [`Piece::inner`], and the most parts that waited while it was walked.
#[derive(Clone, Copy)]
struct Part {
    whole: Branch,
    end: u32,
    peak: u32,
}

struct Piece {
    ready: AtomicBool,
    done: AtomicBool,
    next: u32,
    stack: Vec<Branch>,
    met: Vec<u32>,
    fresh: Vec<u32>,
    parts: Vec<Part>,
    inner: Vec<u32>,
}
impl Piece {
    fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
            done: AtomicBool::new(false),
            next: END,
            stack: Vec::with_capacity(256),
            met: Vec::with_capacity(512),
            fresh: Vec::with_capacity(64),
            parts: Vec::with_capacity(128),
            inner: Vec::with_capacity(64),
        }
    }
    fn clear(&mut self) {
        *self.ready.get_mut() = false;
        *self.done.get_mut() = false;
        self.next = END;
        self.stack.clear();
        self.met.clear();
        self.fresh.clear();
        self.parts.clear();
        self.inner.clear();
    }
}

const LINE: usize = 8;
/// The pairs found last wait here, in their order, while what the test will read comes near.
struct Line {
    pairs: [Branch; LINE],
    first: usize,
    count: usize,
}
impl Line {
    const fn new() -> Self {
        Self {
            pairs: [[std::ptr::null_mut(); 2]; LINE],
            first: 0,
            count: 0,
        }
    }
    #[inline(always)]
    fn ahead(&self, back: usize) -> Option<Branch> {
        (self.count > back).then(|| self.pairs[(self.first + self.count - 1 - back) % LINE])
    }
    #[inline(always)]
    unsafe fn push(&mut self, ground: &Ground, pair: Branch) -> Option<Branch> {
        // SAFETY: leaves of the trees, and what the title's test reads of them a moment later.
        unsafe {
            ground.near(pair);
            if let Some(pair) = self.ahead(1) {
                ground.bodies(pair);
            }
            if let Some(pair) = self.ahead(3) {
                ground.shells(pair);
            }
        }
        let ripe = if self.count == LINE { self.pop() } else { None };
        self.pairs[(self.first + self.count) % LINE] = pair;
        self.count += 1;
        ripe
    }
    #[inline(always)]
    fn pop(&mut self) -> Option<Branch> {
        if self.count == 0 {
            return None;
        }
        let pair = self.pairs[self.first];
        self.first = (self.first + 1) % LINE;
        self.count -= 1;
        Some(pair)
    }
}

/// The tables of bodies and of leaves: they stay where they are while the wave runs.
#[derive(Clone, Copy)]
struct Ground {
    bodies: usize,
    leaves: usize,
}
impl Ground {
    #[inline(always)]
    unsafe fn near(&self, pair: Branch) {
        for node in pair {
            // SAFETY: a leaf of the tree.
            let body = unsafe { (*node).first.addr() } & 0xffff;
            fetch(self.bodies + body * 16);
            fetch(self.leaves + body * LEAF);
            fetch(self.leaves + body * LEAF + 0x40);
        }
    }
    #[inline(always)]
    unsafe fn bodies(&self, pair: Branch) {
        for node in pair {
            // SAFETY: as above; the table has an entry for each body in a tree.
            let body: usize = unsafe { read(self.bodies + ((*node).first.addr() & 0xffff) * 16) };
            fetch(body);
            fetch(body.wrapping_add(SHELL));
        }
    }
    #[inline(always)]
    unsafe fn shells(&self, pair: Branch) {
        for node in pair {
            // SAFETY: `+0x4E99940` reads the shell of each body in a leaf without a look at the body's address: it is a body.
            unsafe {
                let body: usize = read(self.bodies + ((*node).first.addr() & 0xffff) * 16);
                if body == 0 {
                    continue;
                }
                let shell: usize = read(body + SHELL);
                if shell != 0 {
                    fetch(shell + 0x88);
                    fetch(shell + 0xa8);
                }
                let child: usize = read(body + CHILD);
                if child != 0 {
                    fetch(child + 0x26e);
                }
            }
        }
    }
}

struct Hands {
    parts: Vec<Branch>,
    todo: Vec<Branch>,
    stack: Vec<Branch>,
    nested: Vec<Branch>,
}
impl Hands {
    fn new() -> Self {
        Self {
            parts: Vec::with_capacity(64),
            todo: Vec::with_capacity(64),
            stack: Vec::with_capacity(256),
            nested: Vec::with_capacity(64),
        }
    }
}

struct Arena {
    busy: AtomicBool,
    seats: AtomicU32,
    guests: AtomicU32,
    work: AtomicPtr<Work<'static>>,
    desks: *mut Desk,
    hands: Box<[UnsafeCell<Hands>]>,
    pieces: Box<[UnsafeCell<Piece>]>,
}
// SAFETY: desks and hands go with a seat, pieces with who claimed them; the rest is atomic.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}
static SPACE: OnceLock<[Arena; ARENAS]> = OnceLock::new();

impl Arena {
    fn new() -> Self {
        // SAFETY: zeroed is a valid desk but for what `prepare` writes.
        let desks = unsafe {
            let tags = alloc_zeroed(Layout::new::<[u32; 1 << 16]>()).cast();
            let desks = alloc_zeroed(Layout::new::<[Desk; CREW]>()).cast::<Desk>();
            for at in 0..CREW {
                Desk::prepare(desks.add(at), tags);
            }
            desks
        };
        Self {
            busy: AtomicBool::new(false),
            seats: AtomicU32::new((1 << CREW) - 1),
            guests: AtomicU32::new(0),
            work: AtomicPtr::new(std::ptr::null_mut()),
            desks,
            hands: (0..CREW).map(|_| UnsafeCell::new(Hands::new())).collect(),
            pieces: (0..MOST).map(|_| UnsafeCell::new(Piece::new())).collect(),
        }
    }
    fn take() -> Option<Held> {
        SPACE.get()?.iter().find_map(|arena| {
            (!arena.busy.load(Ordering::Relaxed) && !arena.busy.swap(true, Ordering::Acquire))
                .then_some(Held(arena))
        })
    }
    fn sit(&self) -> Option<Seat<'_>> {
        let mut free = self.seats.load(Ordering::Relaxed);
        while free != 0 {
            match self.seats.compare_exchange_weak(
                free,
                free & (free - 1),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Seat(self, free.trailing_zeros() as usize)),
                Err(now) => free = now,
            }
        }
        None
    }
    /// Helps with the walk that is on here, if there is one.
    unsafe fn visit(&self) -> bool {
        if self.work.load(Ordering::Relaxed).is_null() || self.seats.load(Ordering::Relaxed) == 0 {
            return false;
        }
        self.guests.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let work = self.work.load(Ordering::SeqCst);
        // SAFETY: whoever began the walk takes `work` away and then waits until there is no guest.
        let helped = !work.is_null() && unsafe { (*work).help() };
        self.guests.fetch_sub(1, Ordering::Release);
        helped
    }
}

struct Seat<'a>(&'a Arena, usize);
impl Seat<'_> {
    fn desk(&self) -> *mut Desk {
        self.0.desks.wrapping_add(self.1)
    }
    #[expect(clippy::mut_from_ref)]
    unsafe fn hands(&self) -> &mut Hands {
        // SAFETY: the seat is one thread's.
        unsafe { &mut *self.0.hands[self.1].get() }
    }
}
impl Drop for Seat<'_> {
    fn drop(&mut self) {
        self.0.seats.fetch_or(1 << self.1, Ordering::Release);
    }
}
struct Held(&'static Arena);
impl Held {
    fn piece(&self, at: u32) -> *mut Piece {
        self.0.pieces[at as usize].get()
    }
}
impl Drop for Held {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

/// Helps with the walks that are on. Whether there was something to do.
///
/// # Safety
/// On a thread of the title's.
pub(super) unsafe fn lend_hand() -> bool {
    let mut helped = false;
    for arena in SPACE.get().into_iter().flatten() {
        // SAFETY: by contract.
        helped |= unsafe { arena.visit() };
    }
    helped
}

#[inline(always)]
unsafe fn meet(a: *const Node, b: *const Node) -> bool {
    // SAFETY: two nodes of the trees.
    let (a, b) = unsafe { (&*a, &*b) };
    // As the title: `cmpleps` twice, three lanes, false where a number is none.
    a.low[0] <= b.high[0]
        && b.low[0] <= a.high[0]
        && a.low[1] <= b.high[1]
        && b.low[1] <= a.high[1]
        && a.low[2] <= b.high[2]
        && b.low[2] <= a.high[2]
}
#[inline(always)]
fn near(node: *mut Node) {
    fetch(node.addr());
    fetch(node.addr() + 0x38);
}
#[inline(always)]
unsafe fn pile<const N: usize>(stack: &mut Vec<Branch>, more: [Branch; N]) {
    let count = stack.len();
    if stack.capacity() - count < N {
        stack.reserve(64);
    }
    // SAFETY: there is room for them.
    unsafe {
        stack
            .as_mut_ptr()
            .add(count)
            .cast::<[Branch; N]>()
            .write(more);
        stack.set_len(count + N);
    }
}
/// One step of `+0x559A040` and `+0x4E99720`: whether two leaves meet. Pushed in the title's order, so popped in it.
#[inline(always)]
unsafe fn visit([a, b]: Branch, stack: &mut Vec<Branch>) -> bool {
    // SAFETY: nodes of trees nobody changes while the wave runs.
    unsafe {
        if (*a).live == 0 && (*b).live != 1 {
            return false;
        }
        let (a0, a1) = ((*a).first, (*a).second);
        if a == b {
            if a1.is_null() {
                return true;
            }
            near(a0);
            near(a1);
            pile(stack, [[a0, a0], [a1, a1], [a0, a1]]);
            return false;
        }
        if !meet(a, b) {
            return false;
        }
        let (b0, b1) = ((*b).first, (*b).second);
        match (a1.is_null(), b1.is_null()) {
            (true, true) => return true,
            (true, false) => {
                near(b0);
                near(b1);
                pile(stack, [[a, b0], [a, b1]]);
            }
            (false, true) => {
                near(a0);
                near(a1);
                pile(stack, [[a0, b], [a1, b]]);
            }
            (false, false) => {
                near(a0);
                near(a1);
                near(b0);
                near(b1);
                pile(stack, [[a0, b0], [a1, b0], [a0, b1], [a1, b1]]);
            }
        }
        false
    }
}

struct Work<'a> {
    title: &'static Functions,
    ground: Ground,
    space: &'a Held,
    search: *mut Search,
    made: AtomicU32,
    taken: AtomicU32,
    left: AtomicU32,
    idle: AtomicI32,
    cursor: UnsafeCell<u32>,
}
// SAFETY: `cursor` and `search` are only the owner's.
unsafe impl Sync for Work<'_> {}

impl Work<'_> {
    fn wanted(&self) -> bool {
        let waiting =
            self.made.load(Ordering::Relaxed) as i32 - self.taken.load(Ordering::Relaxed) as i32;
        self.idle.load(Ordering::Relaxed) > waiting.max(0)
    }
    /// The lower half of the stack, which would be walked last, becomes a piece that comes right after this one.
    unsafe fn give(&self, piece: &mut Piece) {
        let at = self.made.load(Ordering::Relaxed);
        if at as usize >= MOST
            || self
                .made
                .compare_exchange(at, at + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        self.left.fetch_add(1, Ordering::Relaxed);
        let half = piece.stack.len() / 2;
        // SAFETY: the number was just taken; nobody looks into the piece before it is ready.
        unsafe {
            let other = &mut *self.space.piece(at);
            other.stack.extend_from_slice(&piece.stack[..half]);
            other.next = piece.next;
            other.ready.store(true, Ordering::Release);
        }
        piece.stack.drain(..half);
        piece.next = at;
    }
    /// An inner part, as the loop at `+0x340B2A` walks it: the last one that came is next. Returns the most that waited at one time.
    unsafe fn part(&self, seat: &Seat, whole: Branch, inner: &mut Vec<u32>) -> u32 {
        let desk = seat.desk();
        // SAFETY: the seat is this thread's.
        let hands = unsafe { seat.hands() };
        let (todo, stack, nested) = (&mut hands.todo, &mut hands.stack, &mut hands.nested);
        let mut line = Line::new();
        let mut peak = 0;
        todo.push(whole);
        while let Some(whole) = todo.pop() {
            stack.push(whole);
            loop {
                let ripe = match stack.pop() {
                    // SAFETY: nodes of the bodies' own trees.
                    Some(branch) => unsafe {
                        if !visit(branch, stack) {
                            continue;
                        }
                        line.push(&self.ground, branch)
                    },
                    None => match line.pop() {
                        None => break,
                        ripe => ripe,
                    },
                };
                if let Some(pair) = ripe {
                    // SAFETY: as above.
                    unsafe { Desk::touch(desk, self.title, pair, inner, nested) };
                }
            }
            peak = peak.max(todo.len() + nested.len());
            todo.append(nested);
        }
        peak as u32
    }
    #[inline(always)]
    unsafe fn pair_up(&self, seat: &Seat, pair: Branch, piece: &mut Piece) {
        // SAFETY: two leaves that meet; seat and piece are this thread's.
        unsafe {
            let [a, b] = pair;
            let ids = ((*b).first.addr() as u32) << 16 | (*a).first.addr() as u32 & 0xffff;
            let mut parts = std::mem::take(&mut seat.hands().parts);
            Desk::touch(seat.desk(), self.title, pair, &mut piece.fresh, &mut parts);
            piece.met.push(ids);
            for whole in parts.drain(..) {
                let peak = self.part(seat, whole, &mut piece.inner);
                piece.parts.push(Part {
                    whole,
                    end: piece.inner.len() as u32,
                    peak,
                });
            }
            seat.hands().parts = parts;
        }
    }
    unsafe fn roam(&self, seat: &Seat, piece: &mut Piece) {
        let mut line = Line::new();
        let mut seen = 0u32;
        while let Some(branch) = piece.stack.pop() {
            // SAFETY: nodes of the trees.
            unsafe {
                if visit(branch, &mut piece.stack)
                    && let Some(pair) = line.push(&self.ground, branch)
                {
                    self.pair_up(seat, pair, piece);
                }
                seen += 1;
                if seen % GLANCE == 0 && piece.stack.len() > 1 && self.wanted() {
                    self.give(piece);
                }
            }
        }
        while let Some(pair) = line.pop() {
            // SAFETY: as above.
            unsafe { self.pair_up(seat, pair, piece) };
        }
    }
    fn claim(&self) -> Option<u32> {
        let at = self.taken.load(Ordering::Relaxed);
        // SAFETY: `ready` may be looked at by anyone.
        if at >= self.made.load(Ordering::Acquire).min(MOST as u32)
            || !unsafe { &*(&raw const (*self.space.piece(at)).ready) }.load(Ordering::Acquire)
        {
            return None;
        }
        self.taken
            .compare_exchange(at, at + 1, Ordering::AcqRel, Ordering::Relaxed)
            .ok()
    }
    unsafe fn finish(&self, at: u32) {
        // SAFETY: as above.
        unsafe { &*(&raw const (*self.space.piece(at)).done) }.store(true, Ordering::Release);
        self.left.fetch_sub(1, Ordering::AcqRel);
    }
    unsafe fn help(&self) -> bool {
        // SAFETY: a guest ([`Arena::visit`]) with a seat of its own.
        self.space
            .0
            .sit()
            .is_some_and(|seat| unsafe { self.labour(&seat, false) })
    }
    unsafe fn labour(&self, seat: &Seat, owner: bool) -> bool {
        let mut helped = false;
        // SAFETY: pieces are claimed before they are walked; only the owner settles.
        unsafe {
            let inside = Inside::enter();
            loop {
                if let Some(at) = self.claim() {
                    self.roam(seat, &mut *self.space.piece(at));
                    self.finish(at);
                    helped = true;
                    if owner {
                        self.settle();
                    }
                    continue;
                }
                if self.left.load(Ordering::Acquire) == 0 {
                    break;
                }
                self.idle.fetch_add(1, Ordering::Relaxed);
                let since = _rdtsc();
                let more = loop {
                    if self.left.load(Ordering::Acquire) == 0 {
                        break false;
                    }
                    if self.taken.load(Ordering::Relaxed) < self.made.load(Ordering::Acquire) {
                        break true;
                    }
                    if owner {
                        self.settle();
                    } else if _rdtsc().wrapping_sub(since) > PATIENCE {
                        break false;
                    }
                    std::hint::spin_loop();
                };
                self.idle.fetch_sub(1, Ordering::Relaxed);
                if !more {
                    break;
                }
            }
            inside.leave();
        }
        helped
    }

    unsafe fn id(&self, body: u32) -> u32 {
        // SAFETY: the body of a leaf.
        unsafe { read(read::<usize>(self.ground.bodies + (body as usize & 0xffff) * 16) + ID) }
    }
    /// There was no room for the pair: both leaves are looked at again in the next frame (`+0x559A3C3`).
    unsafe fn missed(&self, body: u32) {
        // SAFETY: the leaf the title's table names for the body.
        unsafe {
            let leaf: *mut Node = read(self.ground.leaves + (body as usize & 0xffff) * LEAF);
            (*leaf).missed = (*leaf).live;
        }
    }
    /// New pairs, as `+0x5B7F8` and its callers hand them on.
    unsafe fn announce(&self, pairs: &[u32]) {
        // SAFETY: only the owner, with the title's own rings and marks.
        unsafe {
            let search = self.search;
            let marks = (*search).parts.marks;
            for &pair in pairs {
                if !Ring::push((*search).fresh, pair) {
                    continue;
                }
                let [one, other] = [self.id(pair), self.id(pair >> 16)];
                (self.title.mark)(marks, one);
                if one != other {
                    (self.title.mark)(marks, other);
                }
                let found = (*search).found;
                *found += 1;
                if *found >= WAKE && (*search).crew != 0 {
                    (self.title.rouse)((*search).crew);
                    *found = 0;
                }
            }
        }
    }
    /// Hands on what the next pieces in the title's order found, as far as they are done.
    unsafe fn settle(&self) {
        let cursor = self.cursor.get();
        // SAFETY: only the owner; a piece that is done is nobody's any more.
        unsafe {
            while *cursor != END {
                let piece = self.space.piece(*cursor);
                if !(*(&raw const (*piece).done)).load(Ordering::Acquire) {
                    return;
                }
                let piece = &*piece;
                self.announce(&piece.fresh);
                for &pair in &piece.met {
                    if !Ring::push((*self.search).met, pair) {
                        self.missed(pair);
                        self.missed(pair >> 16);
                    }
                }
                *cursor = piece.next;
            }
        }
    }
    /// The inner parts after the trees: the last one found first, no more than the title's list holds.
    unsafe fn inner(&self) {
        // SAFETY: only the owner, all pieces are done.
        unsafe {
            self.settle();
            let mut spans: Vec<(Part, &[u32])> = Vec::new();
            let mut at = 0;
            while at != END && spans.len() < PARTS {
                let piece = &*self.space.piece(at);
                let mut from = 0;
                for &part in &piece.parts {
                    spans.push((part, &piece.inner[from as usize..part.end as usize]));
                    from = part.end;
                }
                at = piece.next;
            }
            spans.truncate(PARTS);
            for (before, (part, span)) in spans.into_iter().enumerate().rev() {
                if before + part.peak as usize <= PARTS {
                    self.announce(span);
                    continue;
                }
                // The title's list, with `before` parts still in it, would have been full on the way and dropped some: let the title do this one.
                let parts = &raw mut (*self.search).parts;
                (&raw mut (*parts).list[before]).write_volatile(part.whole);
                (&raw mut (*parts).count).write_volatile(before as i32 + 1);
                loop {
                    let left = (&raw const (*parts).count).read_volatile() - 1;
                    if left < before as i32 {
                        break;
                    }
                    (&raw mut (*parts).count).write_volatile(left);
                    let [a, b] = (&raw const (*parts).list[left as usize]).read_volatile();
                    (self.title.nested)(a, b, parts);
                }
                (&raw mut (*parts).count).write_volatile(0);
            }
        }
    }
}

unsafe extern "system" fn walk(search: *mut Search, a: *mut Node, b: *mut Node) {
    // SAFETY: set before the call was changed.
    let title = unsafe { TITLE.get().unwrap_unchecked() };
    remember_crewman();
    let space = (!a.is_null() && !b.is_null()).then(Arena::take).flatten();
    // SAFETY: in place of the title's walk, with its arguments, where it was called; the arena is ours until `space` goes.
    unsafe {
        let Some(space) = space else {
            return (title.walk)(search, a, b);
        };
        let arena = space.0;
        let Some(seat) = arena.sit() else {
            return (title.walk)(search, a, b);
        };
        let world: usize = read(title.world);
        let ground = Ground {
            bodies: read(world + BODIES),
            leaves: read(read::<usize>(world + TREES) + LEAVES),
        };
        let work = Work {
            title,
            ground,
            space: &space,
            search,
            made: AtomicU32::new(1),
            taken: AtomicU32::new(1),
            left: AtomicU32::new(1),
            idle: AtomicI32::new(0),
            cursor: UnsafeCell::new(0),
        };
        (*space.piece(0)).stack.push([a, b]);
        arena
            .work
            .store((&raw const work).cast_mut().cast(), Ordering::SeqCst);
        work.roam(&seat, &mut *space.piece(0));
        work.finish(0);
        work.labour(&seat, true);
        arena.work.store(std::ptr::null_mut(), Ordering::SeqCst);
        fence(Ordering::SeqCst);
        while arena.guests.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        work.inner();
        let made = (work.made.load(Ordering::Relaxed) as usize).min(MOST);
        for at in 0..made {
            (*space.piece(at as u32)).clear();
        }
    }
}

// ---- the tick ------------------------------------------------------------------------------------------------------

/// The flags and the float mode of a worker of the wave (nought: none was seen yet).
static CREWMAN: AtomicU64 = AtomicU64::new(0);
fn float_mode() -> u32 {
    let mut mode = 0u32;
    // SAFETY: this thread's own register.
    unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut mode, options(nostack, preserves_flags)) };
    mode & CONTROL
}
fn set_float_mode(mode: u32) {
    // SAFETY: control bits read from a thread of the title's; no sticky flag set.
    unsafe { asm!("ldmxcsr [{}]", in(reg) &raw const mode, options(nostack, preserves_flags)) };
}
fn remember_crewman() {
    if CREWMAN.load(Ordering::Relaxed) == 0 {
        let at = block().addr();
        // SAFETY: this thread's block.
        let (kind, flags) = unsafe { (read::<u32>(at + KIND), read::<u32>(at + FLAGS)) };
        if kind < 2 {
            CREWMAN.store(
                u64::from(flags) << 32 | u64::from(float_mode()),
                Ordering::Relaxed,
            );
        }
    }
}
/// `work` on the tick as a worker of the wave would do it: with a worker's flags and float mode, and only where the tick's heap and scope are the usual ones.
unsafe fn as_crewman(base: usize, work: impl FnOnce()) -> bool {
    let crewman = CREWMAN.load(Ordering::Relaxed);
    let block = block();
    // SAFETY: this thread's block, two words of the image.
    unsafe {
        let at = |mark: usize| block.addr() + mark;
        let heap: usize = read(at(HEAP));
        if crewman == 0
            || read::<u32>(at(KIND)) < 2
            || read::<usize>(at(SCOPE)) != base + OWN_SCOPE
            || heap != 0 && heap != read::<usize>(base + OWN_HEAP)
        {
            return false;
        }
        let flags = block.add(FLAGS).cast::<u32>();
        let own = (flags.read_unaligned(), float_mode());
        flags.write_unaligned((crewman >> 32) as u32);
        set_float_mode(crewman as u32);
        work();
        set_float_mode(own.1);
        flags.write_unaligned(own.0);
    }
    true
}
unsafe fn context(base: usize) -> *mut u8 {
    // SAFETY: the wave that runs now has one.
    unsafe { read(read::<usize>(base + STEP) + CONTEXT) }
}

/// In place of the tick's sleep until the walk is over (`+0x444E67E`).
unsafe extern "system" fn settle(event: usize) -> u32 {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: as the workers of the wave, beside them: every turn and tree is claimed by a count in the context.
    unsafe {
        let title = TITLE.get().unwrap_unchecked();
        as_crewman(base, || {
            let context = context(base);
            let inside = Inside::enter();
            // A worker's own search: a turn at the old pairs, then the trees nobody walks yet.
            (title.search)(context);
            // Every turn has to be taken before the wave is over; those of workers that have not come yet are the tick's.
            while (*context.add(TURNS).cast::<AtomicI32>()).load(Ordering::Relaxed) > 0 {
                (title.search)(context);
            }
            inside.leave();
            let due = &*context.add(DUE).cast::<AtomicU32>();
            let mut since = _rdtsc();
            while due.load(Ordering::Acquire) != SETTLED {
                if lend_hand() {
                    since = _rdtsc();
                } else if _rdtsc().wrapping_sub(since) > TICK_PATIENCE {
                    break;
                }
                std::hint::spin_loop();
            }
        });
        // (The event was or will be set by whoever is last: the wait takes it, as before.)
        (title.wait)(event)
    }
}

/// In place of the tick's join of the wave (`+0x444E7A0`): the tick's own shift first, so that pairs it announced after the last worker left are made.
unsafe extern "system" fn finish(jobs: *mut u8) {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: a worker's whole job (`+0x51F6E60`), which may run any number of times: all it does is claimed by counts.
    unsafe {
        let title = TITLE.get().unwrap_unchecked();
        as_crewman(base, || {
            let marked = block().add(MARKED);
            let was = marked.read();
            (title.shift)(context(base));
            marked.write(was);
        });
        (title.join)(jobs)
    }
}

/// In place of a worker's short wait for new pairs (`+0x340E8B`).
unsafe extern "system" fn linger(spent: *mut u32, step: u32, most: u32) -> u8 {
    // SAFETY: a worker of the wave.
    unsafe {
        if lend_hand() {
            return 1;
        }
        (TITLE.get().unwrap_unchecked().linger)(spent, step, most)
    }
}

/// In place of the start of a job set of one job that the tick joins in its next instruction but one (`+0x444E7D5`).
unsafe extern "system" fn alone(jobs: *mut u8, context: *mut u8) {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the set was made two instructions before and nobody else knows it; its one job is a function of the context.
    unsafe {
        let title = TITLE.get().unwrap_unchecked();
        let count = jobs.add(JOBS).cast::<u32>();
        let job: usize = read(jobs.addr());
        if count.read_unaligned() == 1
            && job == base + 0x444_13c0
            && as_crewman(base, || {
                std::mem::transmute::<usize, OnContext>(job)(context)
            })
        {
            // The join of a set without jobs returns at once.
            count.write_unaligned(0);
            return;
        }
        (title.launch)(jobs, context)
    }
}

// ---- putting it in -------------------------------------------------------------------------------------------------

/// All the code this stands in for or relies on, as in this build; `(start, end)` pairs leave out what the loader rewrites (`gs:[58h]`).
const CODE: [(usize, usize, &str); 25] = [
    (
        0x51f7060,
        0x51f7153,
        "1735f715cd8d52ae36b291c57d4e16c0623bbc9e54ecf9c7d7c57463a72e70d4",
    ),
    (
        0x340b00,
        0x340b59,
        "6c06892c756768d03df3de267ba7117207f4ca9e925e681a92225dc7036e1620",
    ),
    (
        0x559a040,
        0x559a3fb,
        "0183c61514b4fa8873f947e766a0503314aa662535ee8c3813db503a068b0af8",
    ),
    (
        0x4e99720,
        0x4e9993f,
        "a862de697962f10d8ea0e5dd678ecaa9903098252b91ae4fbfe0682018c932f5",
    ),
    (
        0x4e99940,
        0x4e99be4,
        "5565e12eb5476b25dcf92845d34229bdd03f18ff0a0e03cc4dd042fcaed71379",
    ),
    (
        0x5b720,
        0x5b8b2,
        "75a41a1b8c6dd770c5959e6d0af98dc0f5f668ad81ff8a8aeef66a03568b8075",
    ),
    (
        0x5068250,
        0x506827a,
        "5a93e9c3dcd7f7e9c4fb9265425bcfe1c9eaf446242c7286db36b7594296eb45",
    ),
    (
        0x1a1980,
        0x1a19cb,
        "052a3ef64b2a76b3c56e37a0486ee1c715491a7e728950fd616c50e9ddf8113f",
    ),
    (
        0x50f6b70,
        0x50f6bab,
        "5d088e4e9f6898c136e3a49d79921e110f5ba0a975b7e0f8fa8ea5a201118b22",
    ),
    (
        0x444e0e0,
        0x444ea1a,
        "06cba6e26b3bd9dadbe8ec80ddb16a550b464521f25ca3bc3411f777ec4347af",
    ),
    (
        0x51f6e60,
        0x51f6e66,
        "f66cd1c11b5a3cd775838060b59ad9ad32ab5b989b885dc10615c1ae28800a22",
    ),
    (
        0x51f6e6f,
        0x51f6ee8,
        "c740e8760ffe3a7d45fdc384b5d152946da7d575a78724297d60e7e9e94a41ee",
    ),
    (
        0x51f6f30,
        0x51f7054,
        "4a36ff6f3683fb990a1d8e26fd5a0694e793c2c50c103f3f4d440cfb015c1965",
    ),
    (
        0x51f7160,
        0x51f7166,
        "f66cd1c11b5a3cd775838060b59ad9ad32ab5b989b885dc10615c1ae28800a22",
    ),
    (
        0x51f716f,
        0x51f71b0,
        "b9a90296c751b00b6b4a8f52f6118713bc1d3ce2658c86817d15728d6d3807f2",
    ),
    (
        0x3408b0,
        0x340af3,
        "70fe2b5eff45722b34556bd33cb5115f18dd0f1a38443aeb3986c90f05bce129",
    ),
    (
        0x1784d0,
        0x1784dc,
        "f2d8c121916e97a50b3edf98220341a048773fd027cfa420615938b0017faaf7",
    ),
    (
        0x340b60,
        0x340ed1,
        "8f737592fea69c0afb2d6a607d06febb6625396ed50e446b612b743e6e3959fa",
    ),
    (
        0x4daa230,
        0x4daa2ab,
        "6f90a255d8f3e427d5291c185d342d0b6b383342c7256287cb3264a00677ec14",
    ),
    (
        0x44413c0,
        0x4441472,
        "2010a0e88dbde14fd1d142c3054712ace38faeb34ca40c2cb2568088e0343f56",
    ),
    (
        0x4896330,
        0x4896381,
        "e3cd17f85f25e097d33f5b1a8100938dc91964634d9f0cdd6a3a8e7b04e45140",
    ),
    (
        0x48fef0,
        0x48ff66,
        "aa8eed09b75857db33e00c2dc173e7aec9c07ad5899c3a6e80d54ba004fc5520",
    ),
    (
        0x5030d30,
        0x5030d64,
        "d8ed31a88d9be7be95a3dff121070ffc3d397743141d1a4d7eb9de3ae52b2803",
    ),
    (
        0x5030cb0,
        0x5030cc3,
        "e2a9eb17fb6ea12fcaad7d0b03ee06e3d1e248edd4ef56852b963b21be98e039",
    ),
    (
        0x5030cd0,
        0x5030cef,
        "d83c61465eed17ea2a49a9124742ff21aee10bdd484c23e56f2e7562ba4af3c3",
    ),
];
/// The calls that are changed, and where each goes.
const CALLS: [(usize, usize); 5] = [
    (0x51f_7114, 0x34_0b00),
    (0x444_e67e, 0x17_84d0),
    (0x444_e7a0, 0x503_0d30),
    (0x34_0e8b, 0x4da_a230),
    (0x444_e7d5, 0x4da_4020),
];

/// Puts all five in, or none where any of the code is another.
///
/// # Safety
/// The title of this build is mapped at `base`; none of its threads runs yet.
pub(super) unsafe fn install(base: usize) -> Result<(), String> {
    let slot = larp_loader::title_tls_index().ok_or("the title's TLS index is not known")?;
    if !super::image::same(&CODE) {
        return Err("instructions differ".into());
    }
    BASE.store(base, Ordering::Relaxed);
    TLS_SLOT.store(slot as usize, Ordering::Relaxed);
    // SAFETY: the functions at these addresses, compared above, have these signatures.
    let functions = unsafe {
        Functions {
            world: base + WORLD,
            walk: std::mem::transmute::<usize, WalkFn>(base + 0x34_0b00),
            touch: std::mem::transmute::<usize, Touch>(base + 0x4e9_9940),
            mark: std::mem::transmute::<usize, Mark>(base + 0x506_8250),
            rouse: std::mem::transmute::<usize, Rouse>(base + 0x50f_6b70),
            nested: std::mem::transmute::<usize, Nested>(base + 0x4e9_9720),
            search: std::mem::transmute::<usize, OnContext>(base + 0x51f_7060),
            shift: std::mem::transmute::<usize, OnContext>(base + 0x51f_6e60),
            wait: std::mem::transmute::<usize, Wait>(base + 0x17_84d0),
            join: std::mem::transmute::<usize, OnContext>(base + 0x503_0d30),
            linger: std::mem::transmute::<usize, Linger>(base + 0x4da_a230),
            launch: std::mem::transmute::<usize, Launch>(base + 0x4da_4020),
        }
    };
    TITLE.set(functions).map_err(|_| "it is there already")?;
    SPACE.get_or_init(|| std::array::from_fn(|_| Arena::new()));
    let hooks = [
        walk as *const () as usize,
        settle as *const () as usize,
        finish as *const () as usize,
        linger as *const () as usize,
        alone as *const () as usize,
    ];
    // (From the last: `finish` goes in before `settle`, and alone it does no harm. So does each of the others without those before it.)
    for ((at, target), hook) in CALLS.into_iter().zip(hooks).rev() {
        let [a, b, c, d] = (target as i32 - at as i32 - 5).to_le_bytes();
        // SAFETY: the call was compared with the code above; each hook has the signature of what it stands in for; no title thread runs yet.
        unsafe { larp_loader::call_site(base + at, &[0xe8, a, b, c, d], hook) }
            .map_err(|e| format!("+{at:#x}: {e}"))?;
    }
    Ok(())
}
