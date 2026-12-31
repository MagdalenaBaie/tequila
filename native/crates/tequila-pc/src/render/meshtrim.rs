//! Leaves out what a mesh program hands on and its pixel program never reads.
//!
//! The card keeps room for all a mesh program declares, for every vertex and primitive it may give out, from the start of a group until its
//! triangles are set up. That store is small: with 128 vertices a pair of texture clusters holds one group at a time at 48 components and more,
//! two at 32, three at 24 ([`groups`]), and the rest of its lanes stay empty meanwhile. The title's mesh programs write what any of their pixel
//! programs reads, and the driver keeps room for what this one does not.
//!
//! This edits the finished containers: the stores of such outputs go, the outputs behind them get their new numbers, and the tables that describe
//! the interface follow. On translated meshes, shader_opt then drops unused arithmetic. Unknown layouts keep the old trim. (The classic
//! version has the same in `larp-gpu/src/pipeline/meshtrim.rs`, where it is off by itself.)

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::{Arc, LazyLock, OnceLock, PoisonError, RwLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::fast::Map;

mod shader_opt;

/// (It changes finished programs as this does.)
#[path = "untraced_rays_opt.rs"]
pub(super) mod untraced_rays_opt;

/// Pairs that hold fewer groups at a time than this take part. `LARP_MESH_TRIM`: those below [`ENOUGH`] unset or with `1`, none with `0`, every
/// pair that gets more of them with `all`. NVIDIA only: [`groups`] was measured there.
fn below() -> u32 {
    static BELOW: OnceLock<u32> = OnceLock::new();
    *BELOW.get_or_init(|| wanted("LARP_MESH_TRIM"))
}

fn wanted(switch: &str) -> u32 {
    let nvidia = super::card::get().is_none_or(|c| c.vendor == 0x10de);
    if nvidia { asked(&std::env::var(switch).unwrap_or_default()) } else { 0 }
}

fn asked(value: &str) -> u32 {
    match value.trim() {
        "0" | "off" | "false" => 0,
        "all" => u32::MAX,
        _ => ENOUGH,
    }
}

/// `LARP_PC_RENDER_MESH_VERTICES=1`, to measure: every mesh program says that it gives out as many primitives as it has vertices (and draws
/// nonsense), so that the counts of a listing tell how many vertices the groups have.
fn says_vertices() -> bool {
    static SAYS: OnceLock<bool> = OnceLock::new();
    *SAYS.get_or_init(|| std::env::var("LARP_PC_RENDER_MESH_VERTICES").is_ok_and(|v| v.trim() == "1"))
}

/// `LARP_PC_MESHTRIM_ALL`: trim unused mesh outputs (and compact OSG1/ISG1 register
/// holes) even when SM group occupancy stays equal (`after_groups == before_groups`).
/// Default ON on NVIDIA when trimming is enabled; `=0` restores strict `after > before`.
fn trim_all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| below() != 0 && asked_trim_all(&std::env::var("LARP_PC_MESHTRIM_ALL").unwrap_or_default()))
}

fn asked_trim_all(value: &str) -> bool {
    !matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

/// Pipelines made with fewer outputs.
static TRIMMED: AtomicU64 = AtomicU64::new(0);
/// Mesh programs without a pixel program behind them: looked at, rewritten, and the pipelines made with the rewritten and with the usual one.
static DEPTH_CHECKED: AtomicU64 = AtomicU64::new(0);
static DEPTH_REWRITTEN: AtomicU64 = AtomicU64::new(0);
static DEPTH_STATES: AtomicU64 = AtomicU64::new(0);
static DEPTH_RETRIES: AtomicU64 = AtomicU64::new(0);

/// Whether mesh programs without a pixel program behind them take part ([`position_only`]).
pub(super) fn depth_allowed() -> bool {
    below() != 0 && !says_vertices()
}

/// The program with its positions alone, for a pipeline without a pixel program. To be asked once for each program of a pack: it counts them, also where
/// nothing comes of it, apart from the pipelines made of them. Neither number says that a draw was sent.
pub(super) fn depth_program(mesh: &[u8]) -> Option<Vec<u8>> {
    DEPTH_CHECKED.fetch_add(1, Relaxed);
    let result = position_only(mesh)?;
    DEPTH_REWRITTEN.fetch_add(1, Relaxed);
    Some(result)
}

/// A pipeline was made: with the rewritten program, or with the usual one because the driver refused that.
pub(super) fn depth_state(used: bool) {
    (if used { &DEPTH_STATES } else { &DEPTH_RETRIES }).fetch_add(1, Relaxed);
}

/// How many pipelines took part, for the log.
pub(super) fn line() -> String {
    let mut line = format!("{} mesh pipelines without outputs that nothing reads", TRIMMED.load(Relaxed));
    let checked = DEPTH_CHECKED.load(Relaxed);
    if checked != 0 {
        let [rewritten, states, retries] = [&DEPTH_REWRITTEN, &DEPTH_STATES, &DEPTH_RETRIES].map(|n| n.load(Relaxed));
        line.push_str(&format!(", ms_only={rewritten}/{checked} ms_only_states={states} ms_only_fallback={retries}"));
    }
    line
}

/// Two in five of the title's mesh pipelines hold eight groups (a position, a texture coordinate, a colour): most of what `all` compiles anew.
const ENOUGH: u32 = 8;

/// How many groups a pair of texture clusters holds at a time. From a GPU trace on an RTX 4080:
/// the groups in flight stood at this number under five programs of 9 to 50 components.
fn groups(vertices: u32, primitives: u32, components: u32) -> u32 {
    49152 / (vertices * components * 4 + primitives * 3).max(1)
}

type Marks = ([u8; 16], [u8; 16]);
type RewriteKey = (Marks, u32, bool, bool);
type Pair = [Vec<u8>; 2];
type Rewrite = Option<Arc<Pair>>;

fn marks(mesh: &[u8], pixel: &[u8]) -> Option<Marks> {
    // Just as for pipeline names, an absent/unsigned digest is not an identity.
    fn mark(code: &[u8]) -> Option<[u8; 16]> {
        let digest = *code.strip_prefix(b"DXBC")?.first_chunk::<16>()?;
        (digest != [0; 16]).then_some(digest)
    }
    Some((mark(mesh)?, mark(pixel)?))
}

#[derive(Default)]
struct Analysis {
    room: OnceLock<Option<u32>>,
    may: OnceLock<bool>,
}

#[derive(Default)]
struct Rewrites {
    by_key: Map<RewriteKey, Arc<OnceLock<Rewrite>>>,
    finished: VecDeque<(RewriteKey, usize)>,
    bytes: usize,
}

#[derive(Default)]
struct Cache {
    analysis: RwLock<Map<Marks, Arc<Analysis>>>,
    rewrites: RwLock<Rewrites>,
}

static CACHE: LazyLock<Cache> = LazyLock::new(Cache::default);
const PAIRS: usize = 32_768;
const REWRITE_BYTES: usize = 32 << 20;

impl Cache {
    fn analysis(&self, key: Marks) -> Arc<Analysis> {
        if let Some(a) = self.analysis.read().unwrap_or_else(PoisonError::into_inner).get(&key) {
            return a.clone();
        }
        let mut all = self.analysis.write().unwrap_or_else(PoisonError::into_inner);
        if all.len() >= PAIRS {
            all.clear();
        }
        all.entry(key).or_default().clone()
    }

    fn rewrite(&self, mesh: &[u8], pixel: &[u8], below: u32, vertices: bool, all_unused: bool) -> Rewrite {
        let make = || rewrite(mesh, pixel, below, vertices, all_unused).map(Arc::new);
        let Some(pair) = marks(mesh, pixel) else { return make() };
        let key = (pair, below, vertices, all_unused);
        let cached = self.rewrites.read().unwrap_or_else(PoisonError::into_inner).by_key.get(&key).cloned();
        let cell = cached.unwrap_or_else(|| self.rewrites.write().unwrap_or_else(PoisonError::into_inner).by_key.entry(key).or_default().clone());
        cell.get_or_init(|| {
            // Only this pair waits for the bitcode reader. Charge capacity,
            // including spare bytes, and evict only completed entries.
            let result = make();
            let bytes = result.as_ref().map_or(0, |pair| pair.iter().map(Vec::capacity).sum());
            let mut all = self.rewrites.write().unwrap_or_else(PoisonError::into_inner);
            all.finished.push_back((key, bytes));
            all.bytes += bytes;
            while all.bytes > REWRITE_BYTES || all.finished.len() > PAIRS {
                let Some((old, size)) = all.finished.pop_front() else {
                    // Nothing completed is left, so no bytes are either.
                    tracing::warn!(bytes = all.bytes, "PC renderer: the count of rewritten programs' bytes was off");
                    all.bytes = 0;
                    break;
                };
                all.by_key.remove(&old);
                all.bytes -= size;
            }
            result
        }).clone()
    }
}

fn analysis(mesh: &[u8], pixel: &[u8]) -> Option<Arc<Analysis>> {
    if !super::prepare::fast() {
        return None;
    }
    Some(CACHE.analysis(marks(mesh, pixel)?))
}

/// How many groups the card holds at a time of a pair whose unread outputs are left out; `None` where the two do not read.
pub(super) fn room(mesh: &[u8], pixel: &[u8]) -> Option<u32> {
    let get = || room_of(mesh, pixel);
    analysis(mesh, pixel).map_or_else(get, |a| *a.room.get_or_init(get))
}

fn room_of(mesh: &[u8], pixel: &[u8]) -> Option<u32> {
    let (mesh, pixel) = (Container::parse(mesh)?, Container::parse(pixel)?);
    let (outputs, inputs) = (rows(part(&mesh, OSG1)?)?, rows(part(&pixel, ISG1)?)?);
    let (read, holds) = reads(&mesh, &outputs, &Pixel::new(&pixel, &inputs))?;
    Some(holds(&mut read.iter().map(|r| r.1)))
}

fn wanted_pack(switch: &str) -> u32 {
    let nvidia = super::card::get().is_none_or(|c| c.vendor == 0x10de);
    if nvidia { asked_pack(&std::env::var(switch).unwrap_or_default()) } else { 0 }
}

fn asked_pack(value: &str) -> u32 {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => ENOUGH,
        "all" => u32::MAX,
        _ => 0,
    }
}

/// Whether a pair has so little room that its packed form is worth a look. `LARP_MESH_PACK` is off by default (`1`/`on`/`true` enables below [`ENOUGH`], `all` enables every pair).
pub(super) fn packs(mesh: &[u8], pixel: &[u8]) -> bool {
    static BELOW: OnceLock<u32> = OnceLock::new();
    let below = *BELOW.get_or_init(|| wanted_pack("LARP_MESH_PACK"));
    below != 0 && !says_vertices() && room(mesh, pixel).is_some_and(|room| room < below)
}

/// Part of the name of what the driver made of such a pair: another number when something here changes what comes out.
pub(super) fn version() -> &'static [u8] {
    if says_vertices() {
        b"as many primitives as vertices 1"
    } else if trim_all() {
        shader_opt::version_all(shader_opt::enabled())
    } else {
        shader_opt::version(shader_opt::enabled())
    }
}

/// Whether such a pair takes part, from what the two say of themselves.
pub(super) fn may(mesh: &[u8], pixel: &[u8]) -> bool {
    let may = || {
        let (mesh, pixel) = (Container::parse(mesh)?, Container::parse(pixel)?);
        let (outputs, inputs) = (rows(part(&mesh, OSG1)?)?, rows(part(&pixel, ISG1)?)?);
        gain(&mesh, &outputs, &Pixel::new(&pixel, &inputs), below(), trim_all()).map(|_| ())
    };
    let get = || says_vertices() || below() != 0 && may().is_some();
    analysis(mesh, pixel).map_or_else(get, |a| *a.may.get_or_init(get))
}

/// A driver call borrows both containers until it returns, even after eviction.
pub(super) enum Trimmed {
    Owned(Pair),
    Shared(Arc<Pair>),
}

impl std::ops::Deref for Trimmed {
    type Target = Pair;

    fn deref(&self) -> &Pair {
        match self {
            Self::Owned(pair) => pair,
            Self::Shared(pair) => pair,
        }
    }
}

pub(super) fn trim(mesh: &[u8], pixel: &[u8]) -> Option<Trimmed> {
    let (below, vertices, all_unused) = (below(), says_vertices(), trim_all());
    let result = if super::prepare::fast() {
        Trimmed::Shared(CACHE.rewrite(mesh, pixel, below, vertices, all_unused)?)
    } else {
        Trimmed::Owned(rewrite(mesh, pixel, below, vertices, all_unused)?)
    };
    if !vertices {
        TRIMMED.fetch_add(1, Relaxed);
    }
    Some(result)
}

fn rewrite(mesh: &[u8], pixel: &[u8], below: u32, vertices: bool, all_unused: bool) -> Option<Pair> {
    if vertices {
        return Some([vertices_said(mesh)?, pixel.to_vec()]);
    }
    if below == 0 {
        return None;
    }
    trimmed_with(mesh, pixel, below, all_unused)
}

/// The program with its number of vertices for that of its primitives ([`says_vertices`]).
fn vertices_said(mesh: &[u8]) -> Option<Vec<u8>> {
    let mesh = Container::parse(mesh)?;
    let dxil = part(&mesh, DXIL)?;
    let rows = rows(part(&mesh, OSG1)?)?;
    let program = Program::read(&mesh, 1, &rows)?;
    let module = &program.module;
    let (mut values, mut functions, mut edits) = (0u64, Map::default(), Edits::default());
    for (i, item) in module.items.iter().enumerate() {
        match (item.block, module.record(i)) {
            (SYMBOLS, [1, value, name @ ..]) => _ = functions.entry(*value).or_insert_with(|| name.iter().map(|&c| char::from(c as u8)).collect::<String>()),
            (MODULE, [7..=9 | 14, ..]) => values += 1,
            _ => {}
        }
    }
    let counts = functions.iter().find(|(_, name)| name.starts_with("dx.op.setMeshOutputCounts")).map(|(&value, _)| value).filter(|&v| v < values)?;
    // (The one call of three operands whose function lies as far back as this one from a value that can be: its opcode tells it from others.)
    for &Call { item, next, .. } in &program.calls {
        let r = module.record(item);
        if next.checked_sub(r[4]) == Some(counts) {
            let mut call = r.to_vec();
            call[7] = call[6];
            edits.insert(item, vec![call]);
        }
    }
    let code = module.with(&edits)?;
    let mut out = dxil[..24].to_vec();
    put(&mut out, 4, ((24 + code.len()) / 4) as u32);
    put(&mut out, 20, code.len() as u32);
    out.extend(code);
    let parts: Vec<_> = mesh.parts.iter().map(|p| (p.fourcc, if p.fourcc == DXIL { Cow::Owned(std::mem::take(&mut out)) } else { Cow::Borrowed(p.data) })).collect();
    Some(whole(&parts))
}

/// Only the columns are shared across pairs. The parsed module borrows this pair's inputs
/// and lives until the rewrite is done, even when the columns needed the bitcode reader first.
struct Pixel<'a> {
    container: &'a Container<'a>,
    inputs: &'a [Row<'a>],
    parsed: OnceCell<Option<Program<'a>>>,
}

impl<'a> Pixel<'a> {
    fn new(container: &'a Container<'a>, inputs: &'a [Row<'a>]) -> Self {
        Self { container, inputs, parsed: OnceCell::new() }
    }

    fn program(&self) -> Option<&Program<'a>> {
        self.parsed.get_or_init(|| Program::read(self.container, 0, self.inputs)).as_ref()
    }
}

/// The columns the pixel program reads of each input. The signature says so of all but those it weighs itself, if Microsoft's compiler made it: that
/// notes only what it has weighed. Then the program tells.
fn taken(pixel: &Pixel) -> Vec<u8> {
    const WEIGHTS: u32 = 23;
    type Columns = Arc<OnceLock<Option<Vec<u8>>>>;
    static BY_PIXEL: LazyLock<RwLock<Map<[u8; 16], Columns>>> = LazyLock::new(RwLock::default);
    let inputs = pixel.inputs;
    let open = |i: &Row| i.system() == 0 && i.used() == 0;
    if !inputs.iter().any(|i| i.system() == WEIGHTS) || !inputs.iter().any(open) {
        return inputs.iter().map(Row::used).collect();
    }
    let told = || {
        let program = pixel.program()?;
        let mut taken: Vec<u8> = inputs.iter().map(Row::used).collect();
        for u in &program.uses {
            let row = program.elements[u.element].1;
            taken[row] |= 1 << (inputs[row].first() + u.column);
        }
        Some(taken)
    };
    let mark = pixel.container.raw.get(4..).and_then(|r| r.first_chunk::<16>()).copied();
    if mark.is_none() {
        tracing::warn!("PC renderer: a pixel program without a digest: what it reads is not kept");
    }
    let told = if let Some(mark) = mark.filter(|m| *m != [0; 16]) {
        let cached = BY_PIXEL.read().unwrap_or_else(PoisonError::into_inner).get(&mark).cloned();
        let cell = cached.unwrap_or_else(|| BY_PIXEL.write().unwrap_or_else(PoisonError::into_inner).entry(mark).or_default().clone());
        cell.get_or_init(told).clone()
    } else {
        told()
    };
    // (One that does not read: all of it, then.)
    told.unwrap_or_else(|| inputs.iter().map(Row::mask).collect())
}

/// The pixel program's input for each of the mesh program's outputs, and the columns it reads of it.
type Read = Vec<(Option<usize>, u8)>;

/// What the pixel program reads, and how many groups with any `kept` columns the card holds.
#[allow(clippy::type_complexity)]
fn reads(mesh: &Container, outputs: &[Row], pixel: &Pixel) -> Option<(Read, impl Fn(&mut dyn Iterator<Item = u8>) -> u32 + use<>)> {
    let primitive = part(mesh, PSG1).map_or(Some(Vec::new()), rows)?;
    let maxima = word(part(mesh, PSV0)?, 4 + 12)?;
    let (vertices, primitives) = (maxima & 0xffff, maxima >> 16);

    let inputs = pixel.inputs;
    let taken = taken(pixel);
    let read: Read = outputs
        .iter()
        .map(|out| {
            let input = inputs.iter().position(|i| i.same(out));
            // (Behind a mesh program a value is found by its name: `super::values`.)
            let fits = |i: &usize| inputs[*i].system() == 0 && inputs[*i].mask().count_ones() == out.mask().count_ones();
            if out.system() != 0 || primitive.iter().any(|p| p.same(out)) || !input.iter().all(fits) {
                (None, out.mask())
            } else {
                (input, input.map_or(0, |i| taken[i] >> inputs[i].first() << out.first()))
            }
        })
        .collect();
    Some((read, move |kept: &mut dyn Iterator<Item = u8>| groups(vertices, primitives, kept.map(u8::count_ones).sum())))
}

/// [`reads`], and how many groups it holds of the pair as it is. `None`: those are enough, or leaving out what is not read brings no improvement.
#[allow(clippy::type_complexity)]
fn gain(mesh: &Container, outputs: &[Row], pixel: &Pixel, below: u32, all_unused: bool) -> Option<(Read, u32, impl Fn(&mut dyn Iterator<Item = u8>) -> u32 + use<>)> {
    let (read, holds) = reads(mesh, outputs, pixel)?;
    let before = holds(&mut outputs.iter().map(Row::mask));
    let after = holds(&mut read.iter().map(|r| r.1));
    let before_comps: u32 = outputs.iter().map(|r| r.mask().count_ones()).sum();
    let read_comps: u32 = read.iter().map(|r| r.1.count_ones()).sum();
    let improves = after > before || (all_unused && after == before && read_comps < before_comps);
    if before >= below || !improves {
        return None;
    }
    Some((read, before, holds))
}

#[cfg(test)]
fn trimmed(mesh: &[u8], pixel: &[u8], below: u32) -> Option<[Vec<u8>; 2]> {
    trimmed_with(mesh, pixel, below, false)
}

fn trimmed_with(mesh: &[u8], pixel: &[u8], below: u32, all_unused: bool) -> Option<[Vec<u8>; 2]> {
    let (mesh, pixel) = (Container::parse(mesh)?, Container::parse(pixel)?);
    let (outputs, inputs) = (rows(part(&mesh, OSG1)?)?, rows(part(&pixel, ISG1)?)?);
    let pixel = Pixel::new(&pixel, &inputs);
    let (read, before, holds) = gain(&mesh, &outputs, &pixel, below, all_unused)?;
    let (m, p) = (Program::read(&mesh, 1, &outputs)?, pixel.program()?);
    let mut keep = Vec::with_capacity(outputs.len());
    for (out, &(input, mut kept)) in outputs.iter().zip(&read) {
        // The new columns are named by constants the programs have: one more until they do.
        while kept != 0 && !(m.can_keep(out, kept) && input.is_none_or(|i| p.can_keep(&inputs[i], moved(kept, out, &inputs[i])))) {
            let more = out.mask() & !kept;
            kept |= more & more.wrapping_neg();
        }
        keep.push(kept);
    }
    // A function declared and never called is no valid DXIL: one output of its type stays.
    // Stable order preserves the first store on ties as well as the order of the functions.
    let mut stores: Vec<_> = m.uses.iter().map(|u| (u.function, m.elements[u.element].1)).collect();
    stores.sort_by_key(|s| s.0);
    for stored in stores.chunk_by(|a, b| a.0 == b.0) {
        if stored.iter().all(|&(_, row)| keep[row] == 0) {
            let &(_, row) = stored.iter().min_by_key(|&&(_, row)| outputs[row].mask().count_ones())?;
            keep[row] = outputs[row].mask();
        }
    }
    let after = holds(&mut keep.iter().copied());
    let before_comps: u32 = outputs.iter().map(|r| r.mask().count_ones()).sum();
    let kept_comps: u32 = keep.iter().map(|m| m.count_ones()).sum();
    let improves = after > before || (all_unused && after == before && kept_comps < before_comps);
    if !improves {
        return None;
    }
    let mut keep_inputs: Vec<u8> = inputs.iter().map(Row::mask).collect();
    for (row, (&(input, _), &kept)) in read.iter().zip(&keep).enumerate() {
        if let Some(input) = input {
            keep_inputs[input] = moved(kept, &outputs[row], &inputs[input]);
        }
    }
    Some([m.without(&keep, all_unused)?, p.without(&keep_inputs, all_unused)?])
}

/// The mesh program with nothing but its positions, for a pipeline without a pixel program: nobody takes what else it hands on. Only programs laid out
/// as those of depth passes are (shader model 6.6, 128 vertices and primitives, no values of primitives, one register each) take part. No pixel program
/// is made up, no name that is not known goes through, and no system value or value of a primitive is ever taken away.
///
/// The edit removes non-position `storeVertexOutput` calls and runs `shader_opt` dead-ALU/load elimination. All surviving non-removable calls and
/// element-0 `SV_Position` stores are verified in exact order against the original program.
fn position_only(bytes: &[u8]) -> Option<Vec<u8>> {
    let mesh = Container::parse(bytes)?;
    if word(part(&mesh, DXIL)?, 0)? != 0xD_0066
        || word(part(&mesh, PSV0)?, 16)? != (128 | 128 << 16)
        || !part(&mesh, PSG1).map_or(Some(Vec::new()), rows)?.is_empty()
    {
        return None;
    }
    let outputs = rows(part(&mesh, OSG1)?)?;
    let (position, rest) = outputs.split_first()?;
    if rest.is_empty()
        || rest.len() > 7
        || !position.name.eq_ignore_ascii_case(b"SV_Position")
        || (position.system(), position.index(), position.mask()) != (1, 0, 15)
        || !outputs.iter().enumerate().all(|(i, row)| row.register() == Some(i) && row.at(0) == 0 && row.at(16) == 3 && row.used() == 0)
        || !rest.iter().all(|r| r.system() == 0 && (r.name.eq_ignore_ascii_case(b"TEXCOORD") || r.name.eq_ignore_ascii_case(b"COLOR")))
    {
        return None;
    }
    let original = Program::read(&mesh, 1, &outputs)?;
    // The position stays element nought, so none of its operands changes. A function of a type that is declared and never called is no valid DXIL.
    if !original.elements.iter().enumerate().all(|(i, &(_, row))| i == row)
        || !original.uses.iter().all(|u| original.uses.iter().any(|v| v.element == 0 && v.function == u.function))
    {
        return None;
    }
    let mut keep = vec![0; outputs.len()];
    keep[0] = 15;
    let changed = original.without(&keep, false)?;
    let result = Container::parse(&changed)?;
    let rewritten = rows(part(&result, OSG1)?)?;
    let [single] = &rewritten[..] else { return None };
    if single.name != position.name || single.bytes[..4] != position.bytes[..4] || single.bytes[8..] != position.bytes[8..] {
        return None;
    }
    let after = Program::read(&result, 1, &rewritten)?;
    // Verify element-0 SV_Position uses survive in exact column order.
    let expected_pos = original.uses.iter().filter(|u| u.element == 0).map(|u| (0usize, u.column));
    if !expected_pos.eq(after.uses.iter().map(|u| (u.element, u.column))) {
        return None;
    }
    let mut removed = original.uses.iter().filter(|u| u.element != 0).map(|u| u.item).peekable();
    let kept_orig: Vec<&Call> = original.calls.iter().filter(|c| removed.next_if_eq(&c.item).is_none()).collect();
    if removed.next().is_some() {
        return None;
    }
    // Fast path: if shader_opt did not compact instructions, verify word-for-word call equality.
    if kept_orig.len() == after.calls.len()
        && kept_orig.iter().zip(&after.calls).all(|(o, a)| original.module.record(o.item) == after.module.record(a.item))
    {
        return Some(changed);
    }
    // Compacted path: verify every surviving call matches in symbol order and only pure removable calls were dropped.
    let mut ai = 0usize;
    for oc in kept_orig {
        let orig_name = original.call_name(oc)?;
        if let Some(ac) = after.calls.get(ai) && after.call_name(ac) == Some(orig_name) {
            ai += 1;
        } else if !(oc.makes && shader_opt::may_eliminate_call(orig_name)) {
            return None;
        }
    }
    (ai == after.calls.len()).then_some(changed)
}

fn word(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn put(data: &mut [u8], at: usize, value: u32) {
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn part<'a>(container: &Container<'a>, name: Name) -> Option<&'a [u8]> {
    Some(container.part(name)?.data)
}

/// Columns of one row as those of another that has as many.
fn moved(columns: u8, from: &Row, to: &Row) -> u8 {
    columns >> from.first() << to.first()
}

/// The columns `bits` in the numbering of the columns `kept`.
fn gather(bits: u8, kept: u8) -> u8 {
    let columns = (0..8).filter(|c| kept >> c & 1 != 0);
    columns.enumerate().fold(0, |out, (to, from)| out | (bits >> from & 1) << to)
}

/// The strings of `table` at the places `used`, in their order, and where they start now.
fn strings(table: &[u8], used: impl Iterator<Item = u32>, start: usize) -> Option<(Vec<u8>, BTreeMap<u32, u32>)> {
    let mut places: BTreeMap<u32, u32> = used.map(|at| (at, 0)).collect();
    let mut out = Vec::new();
    for (&from, to) in &mut places {
        *to = (start + out.len()) as u32;
        let text = table.get(from as usize..)?;
        out.extend_from_slice(&text[..=text.iter().position(|&b| b == 0)?]);
    }
    Some((out, places))
}

/// The strings of `table` at the places `used`, in first-seen order (matching DXIL's
/// `DxilSignatureWriter` canonical string table layout), and where they start now.
fn strings_in_order(table: &[u8], used: impl Iterator<Item = u32>, start: usize) -> Option<(Vec<u8>, Map<u32, u32>)> {
    let mut places: Map<u32, u32> = Map::default();
    let mut out = Vec::new();
    for from in used {
        if places.contains_key(&from) {
            continue;
        }
        places.insert(from, (start + out.len()) as u32);
        let text = table.get(from as usize..)?;
        out.extend_from_slice(&text[..=text.iter().position(|&b| b == 0)?]);
    }
    Some((out, places))
}

/// A row of a signature part: an element of one register.
struct Row<'a> {
    bytes: &'a [u8; 32],
    name: &'a [u8],
}

fn rows(part: &[u8]) -> Option<Vec<Row<'_>>> {
    let row = |i: usize| {
        let bytes: &[u8; 32] = part.get(8 + 32 * i..40 + 32 * i)?.try_into().ok()?;
        let name = part.get(word(bytes, 4)? as usize..)?;
        let name = &name[..name.iter().position(|&b| b == 0)?];
        Some(Row { bytes, name }).filter(|r| (1..16).contains(&r.mask()) && r.narrowed(r.mask()) == r.mask())
    };
    (word(part, 4)? == 8).then(|| (0..word(part, 0)? as usize).map(row).collect())?
}

impl Row<'_> {
    fn at(&self, at: usize) -> u32 {
        word(self.bytes, at).unwrap_or_default()
    }

    fn index(&self) -> u32 {
        self.at(8)
    }

    fn same(&self, other: &Self) -> bool {
        self.name.eq_ignore_ascii_case(other.name) && self.index() == other.index()
    }

    /// The system value, 0 for one of the program's own.
    fn system(&self) -> u32 {
        self.at(12)
    }

    /// The register, none for a system value kept elsewhere.
    fn register(&self) -> Option<usize> {
        Some(self.at(20) as usize).filter(|&r| r < 256)
    }

    fn mask(&self) -> u8 {
        self.bytes[24]
    }

    /// Of an input, the columns the program reads.
    fn used(&self) -> u8 {
        self.bytes[25] & self.mask()
    }

    fn first(&self) -> u32 {
        self.mask().trailing_zeros()
    }

    /// The columns that `kept` of them are in the end.
    fn narrowed(&self, kept: u8) -> u8 {
        ((1 << kept.count_ones()) - 1) << self.first()
    }
}

/// Bits of LLVM bitcode, read.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    fast: bool,
}

impl Bits<'_> {
    /// `width` is 32 at most.
    #[inline(always)]
    fn fixed(&mut self, width: u32) -> Option<u64> {
        let data = self.data.get(self.at / 8..)?;
        let bytes = if self.fast && let Some(full) = data.first_chunk::<8>() {
            *full
        } else {
            let mut tail = [0; 8];
            let n = data.len().min(8);
            tail[..n].copy_from_slice(&data[..n]);
            tail
        };
        let value = u64::from_le_bytes(bytes) >> (self.at % 8) & ((1 << width) - 1);
        self.at += width as usize;
        (self.at <= self.data.len() * 8).then_some(value)
    }

    #[inline(always)]
    fn vbr(&mut self, width: u32) -> Option<u64> {
        // Plain LLVM records use groups of five bits and a continuation bit.
        // Read the common short distances together, leaving long values and
        // the end of a block to the checked reader below.
        if self.fast && width == 6 && let Some(bytes) = self.data.get(self.at / 8..)?.first_chunk() {
            let bits = u32::from_le_bytes(*bytes) >> (self.at % 8);
            if bits & 32 == 0 {
                self.at += 6;
                return Some(u64::from(bits & 31));
            }
            let two = bits & 31 | (bits >> 1) & (31 << 5);
            if bits & (32 << 6) == 0 {
                self.at += 12;
                return Some(u64::from(two));
            }
            if bits & (32 << 12) == 0 {
                self.at += 18;
                return Some(u64::from(two | (bits >> 2) & (31 << 10)));
            }
        }
        let more = 1 << width.checked_sub(1)?;
        let (mut value, mut shift) = (0, 0);
        loop {
            let chunk = self.fixed(width)?;
            value |= (chunk & (more - 1)).checked_shl(shift)?;
            if chunk & more == 0 {
                return Some(value);
            }
            shift += width - 1;
        }
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(32);
    }

    fn abbreviation(&mut self) -> Option<Vec<Op>> {
        let mut ops = Vec::new();
        for _ in 0..self.vbr(5)? {
            ops.push(if self.fixed(1)? != 0 {
                Op::Literal(self.vbr(8)?)
            } else {
                match self.fixed(3)? {
                    1 => Op::Fixed(self.vbr(5)? as u32),
                    2 => Op::Vbr(self.vbr(5)? as u32),
                    3 => Op::Array,
                    4 => Op::Character,
                    _ => return None,
                }
            });
        }
        let known = |op: &Op| !matches!(op, Op::Fixed(33..) | Op::Vbr(0 | 33..));
        ops.iter().all(known).then_some(ops)
    }

    fn operand(&mut self, op: &Op) -> Option<u64> {
        match *op {
            Op::Literal(value) => Some(value),
            Op::Fixed(width) => self.fixed(width),
            Op::Vbr(width) => self.vbr(width),
            Op::Character => {
                let set = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
                Some(set[self.fixed(6)? as usize].into())
            }
            Op::Array => None,
        }
    }

    /// Appends the record's code and operands to `out`.
    fn record(&mut self, abbreviation: Option<&[Op]>, out: &mut Vec<u64>) -> Option<()> {
        let Some(ops) = abbreviation else {
            out.push(self.vbr(6)?);
            for _ in 0..self.vbr(6)? {
                out.push(self.vbr(6)?);
            }
            return Some(());
        };
        let mut ops = ops.iter();
        while let Some(op) = ops.next() {
            if let Op::Array = op {
                let each = ops.next()?;
                for _ in 0..self.vbr(6)? {
                    out.push(self.operand(each)?);
                }
            } else {
                out.push(self.operand(op)?);
            }
        }
        Some(())
    }
}

/// An operand of an abbreviation.
#[derive(Clone)]
enum Op {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Character,
}

/// Bits of LLVM bitcode, written.
#[derive(Default)]
struct Out {
    bytes: Vec<u8>,
    held: u64,
    count: u32,
}

impl Out {
    fn fixed(&mut self, value: u64, width: u32) {
        self.held |= value << self.count;
        self.count += width;
        if self.count >= 32 {
            self.bytes.extend_from_slice(&(self.held as u32).to_le_bytes());
            self.held >>= 32;
            self.count -= 32;
        }
    }

    fn vbr(&mut self, mut value: u64, width: u32) {
        let more = 1 << (width - 1);
        while value >= more {
            self.fixed(value & (more - 1) | more, width);
            value >>= width - 1;
        }
        self.fixed(value, width);
    }

    fn align(&mut self) {
        if self.count != 0 {
            self.fixed(0, 32 - self.count);
        }
    }

    fn copy(&mut self, data: &[u8], bits: &Range<usize>) {
        let mut from = Bits { data, at: bits.start, fast: shader_opt::enabled() };
        while from.at < bits.end {
            let width = (bits.end - from.at).min(32) as u32;
            self.fixed(from.fixed(width).unwrap_or_default(), width);
        }
    }

    /// `record` is the code and the operands.
    fn record(&mut self, record: &[u64], width: u32) {
        self.fixed(3, width);
        self.vbr(record[0], 6);
        self.vbr(record.len() as u64 - 1, 6);
        for &operand in &record[1..] {
            self.vbr(operand, 6);
        }
    }
}

// The blocks of a module.
const INFO: u32 = 0;
const MODULE: u32 = 8;
const CONSTANTS: u32 = 11;
const FUNCTION: u32 = 12;
const SYMBOLS: u32 = 14;
const METADATA: u32 = 15;
const ATTACHMENTS: u32 = 16;
const TYPES: u32 = 17;

enum What {
    Enter,
    Leave,
    /// Its place in [`Module::records`].
    Record(Range<usize>),
    /// Nothing that matters here.
    Other,
}

struct Item {
    what: What,
    /// The block it stands in, or the one entered.
    block: u32,
    /// Of the abbreviation numbers around it.
    width: u32,
    bits: Range<usize>,
}

/// The bitcode as a list, in its order.
struct Module<'a> {
    data: &'a [u8],
    items: Vec<Item>,
    records: Vec<u64>,
}

/// What stands in the place of an item: records, each its code and operands.
type Edits = Map<usize, Vec<Vec<u64>>>;

impl<'a> Module<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        struct Open {
            block: u32,
            width: u32,
            end: usize,
            abbreviations: Vec<Vec<Op>>,
        }
        let mut bits = Bits { data, at: 0, fast: shader_opt::enabled() };
        if bits.fixed(32)? != 0xdec0_4342 {
            return None;
        }
        let (mut items, mut records) = (Vec::with_capacity(data.len() / 8), Vec::with_capacity(data.len() / 2));
        // The abbreviations an info block gives to the blocks of a kind.
        let mut shared: Map<u32, Vec<Vec<Op>>> = Map::default();
        let mut about = 0;
        let mut open: Vec<Open> = Vec::new();
        loop {
            let from = bits.at;
            let (block, width) = open.last().map_or((INFO, 2), |o| (o.block, o.width));
            let what = match bits.fixed(width)? {
                0 => {
                    bits.align();
                    if open.pop()?.end != bits.at {
                        return None;
                    }
                    What::Leave
                }
                1 => {
                    let (block, inner) = (bits.vbr(8)? as u32, bits.vbr(4)? as u32);
                    let header = from..bits.at;
                    bits.align();
                    let end = bits.fixed(32)? as usize * 32 + bits.at;
                    let known = matches!(block, INFO | MODULE..=FUNCTION | SYMBOLS..=TYPES);
                    if !known || !(2..=32).contains(&inner) || open.is_empty() != (block == MODULE) {
                        return None;
                    }
                    let abbreviations = shared.get(&block).cloned().unwrap_or_default();
                    open.push(Open { block, width: inner, end, abbreviations });
                    items.push(Item { what: What::Enter, block, width, bits: header });
                    continue;
                }
                2 => {
                    let abbreviation = bits.abbreviation()?;
                    match block {
                        INFO => shared.entry(about).or_default().push(abbreviation),
                        _ => open.last_mut()?.abbreviations.push(abbreviation),
                    }
                    What::Other
                }
                number => {
                    let first = records.len();
                    let abbreviations = &open.last()?.abbreviations;
                    let abbreviation = match number {
                        3 => None,
                        n => Some(&abbreviations.get(n as usize - 4)?[..]),
                    };
                    bits.record(abbreviation, &mut records)?;
                    if block == INFO {
                        if let [1, block] = records[first..] {
                            about = block as u32;
                        }
                        What::Other
                    } else {
                        What::Record(first..records.len())
                    }
                }
            };
            items.push(Item { what, block, width, bits: from..bits.at });
            if open.is_empty() {
                return (bits.at == data.len() * 8).then_some(Self { data, items, records });
            }
        }
    }

    /// The code and the operands of the record `item`.
    fn record(&self, item: usize) -> &[u64] {
        match &self.items[item].what {
            What::Record(place) => &self.records[place.clone()],
            _ => &[],
        }
    }

    fn with(&self, edits: &Edits) -> Option<Vec<u8>> {
        self.write(edits, None)
    }

    fn write(&self, edits: &Edits, body: Option<&shader_opt::Body>) -> Option<Vec<u8>> {
        let mut out = Out { bytes: Vec::with_capacity(self.data.len()), ..Out::default() };
        let mut lengths = Vec::new();
        out.fixed(0xdec0_4342, 32);
        for (i, item) in self.items.iter().enumerate() {
            if let Some(body) = body && body.range.contains(&i) {
                if i == body.range.start {
                    body.write(self, edits, &mut out)?;
                }
                continue;
            }
            match (&item.what, edits.get(&i)) {
                (What::Enter, _) => {
                    out.copy(self.data, &item.bits);
                    out.align();
                    lengths.push(out.bytes.len());
                    out.fixed(0, 32);
                }
                (What::Leave, _) => {
                    out.fixed(0, item.width);
                    out.align();
                    let at = lengths.pop()?;
                    let words = (out.bytes.len() - at) / 4 - 1;
                    put(&mut out.bytes, at, words as u32);
                }
                (_, Some(records)) => records.iter().for_each(|r| out.record(r, item.width)),
                _ => out.copy(self.data, &item.bits),
            }
        }
        Some(out.bytes)
    }
}

/// A call that names an element of the signature.
struct Use {
    item: usize,
    /// Its number among the instructions.
    instruction: u64,
    /// The number of the value made next: operands count back from it.
    next: u64,
    function: u64,
    element: usize,
    column: u32,
}

struct Call {
    item: usize,
    instruction: u64,
    next: u64,
    makes: bool,
    arithmetic: bool,
}

/// A program, seen from one of its signatures.
struct Program<'a> {
    container: &'a Container<'a>,
    /// 0: its inputs, 1: its outputs.
    side: usize,
    rows: &'a [Row<'a>],
    module: Module<'a>,
    /// The records of the types' number, of the types and of the numbered metadata.
    type_count: usize,
    types: Vec<usize>,
    metadata: Vec<usize>,
    /// The record of each metadata name's content.
    named: Map<Vec<u64>, usize>,
    /// Type and record of each constant.
    constants: Map<u64, (u64, usize)>,
    /// The constants outside of the function, by width and value.
    shared: Map<(u64, i64), u64>,
    /// The metadata and the row of each element, by its number.
    elements: Vec<(u64, usize)>,
    uses: Vec<Use>,
    /// Every call: its record and the number of the value made next.
    calls: Vec<Call>,
    /// Module-level function symbols by value ID.
    functions: Map<u64, String>,
    /// Items inside the function and the first number available to it.
    body: Range<usize>,
    first: u64,
    /// The entry's metadata and that of its signatures.
    entry: u64,
    signatures: u64,
}

impl<'a> Program<'a> {
    fn read(container: &'a Container<'a>, side: usize, rows: &'a [Row<'a>]) -> Option<Self> {
        let dxil = part(container, DXIL)?;
        if word(dxil, 16)? != 16 || word(dxil, 20)? as usize + 24 != dxil.len() {
            return None;
        }
        let module = Module::parse(&dxil[24..])?;
        let mut p = Self {
            container,
            side,
            rows,
            module,
            type_count: 0,
            types: Vec::new(),
            metadata: Vec::new(),
            named: Map::default(),
            constants: Map::default(),
            shared: Map::default(),
            elements: Vec::with_capacity(rows.len()),
            uses: Vec::with_capacity(rows.len()),
            calls: Vec::new(),
            functions: Map::default(),
            body: 0..0,
            first: 0,
            entry: 0,
            signatures: 0,
        };
        p.scan()?;
        p.find_elements()?;
        Some(p)
    }

    /// Counts the values, types, metadata and instructions as a reader of the module does.
    fn scan(&mut self) -> Option<()> {
        let module = &self.module;
        let mut functions: Map<u64, String> = Map::default();
        let mut calls = Vec::new();
        let (mut values, mut kind, mut name, mut instruction) = (0, 0, &[][..], 0);
        // The values of the function, which start with those of the module.
        let (mut inside, mut own, mut bodies) = (false, 0, 0);
        for (i, item) in module.items.iter().enumerate() {
            if let (What::Enter | What::Leave, FUNCTION) = (&item.what, item.block) {
                inside = matches!(item.what, What::Enter);
                if inside {
                    self.body.start = i + 1;
                    self.first = values;
                } else {
                    self.body.end = i;
                }
                own = values;
                bodies += usize::from(inside);
            }
            let r = module.record(i);
            let next = if inside { &mut own } else { &mut values };
            match (item.block, r) {
                (_, []) => {}
                (TYPES, [1, _]) => self.type_count = i,
                // The name of the structure that follows.
                (TYPES, [19, ..]) => {}
                (TYPES, _) => self.types.push(i),
                // Operands that count back from the next value.
                (MODULE, [1, version @ ..]) if version != [1] => return None,
                (MODULE, [7 | 9 | 14, ..]) => *next += 1,
                (MODULE, [8, kind, _, declared, ..]) => {
                    // A function with a body takes nothing: its values start with its constants.
                    if *declared == 0 && module.record(*self.types.get(*kind as usize)?).len() != 3 {
                        return None;
                    }
                    *next += 1;
                }
                (CONSTANTS, [1, of]) => kind = *of,
                (CONSTANTS, r) => {
                    self.constants.insert(*next, (kind, i));
                    if let (false, [7, width], Some(value)) =
                        (inside, module.record(*self.types.get(kind as usize)?), integer(r))
                    {
                        self.shared.entry((*width, value)).or_insert(*next);
                    }
                    *next += 1;
                }
                (METADATA, _) if inside => return None,
                (METADATA, [1 | 2 | 3 | 5, ..]) => self.metadata.push(i),
                (METADATA, [4, text @ ..]) => name = text,
                (METADATA, [10, ..]) => _ = self.named.insert(name.to_vec(), i),
                (METADATA, [6, ..]) => {}
                (METADATA, _) => return None,
                (SYMBOLS, [1, value, text @ ..]) if !inside => {
                    functions.insert(*value, text.iter().map(|&c| char::from(c as u8)).collect());
                }
                // The number of blocks, and places in a source.
                (FUNCTION, [1 | 33 | 35, ..]) => {}
                (FUNCTION, [code, ..]) => {
                    let makes = match (code, r) {
                        (34, [_, _, flags, of, _, ..]) if flags >> 15 & 1 != 0 && flags >> 17 & 1 == 0 => {
                            let &[21, _, returns, ..] = module.record(*self.types.get(*of as usize)?) else { return None };
                            let makes = module.record(*self.types.get(returns as usize)?) != [2];
                            calls.push(Call { item: i, instruction, next: *next, makes, arithmetic: false });
                            makes
                        }
                        (2 | 3 | 16 | 19 | 20 | 26 | 28 | 29 | 38 | 43 | 46, _) => true,
                        (10 | 11 | 12 | 44, _) => false,
                        _ => return None,
                    };
                    *next += u64::from(makes);
                    instruction += 1;
                }
                _ => {}
            }
        }
        let named: &[&str] = match self.side {
            0 => &["loadInput", "evalSnapped", "evalSampleIndex", "evalCentroid", "attributeAtVertex"],
            _ => &["storeVertexOutput"],
        };
        for call in &mut calls {
            let Call { item, instruction, next, .. } = *call;
            let r = module.record(item);
            let function = next.checked_sub(r[4])?;
            let Some(name) = functions.get(&function) else { continue };
            call.arithmetic = self.side == 1 && shader_opt::arithmetic(name);
            if name.split('.').nth(2).is_some_and(|op| named.contains(&op)) {
                let operand = |at: usize| self.integer(next.checked_sub(*r.get(at)?)?);
                let (element, column) = (operand(6)?.try_into().ok()?, operand(8)?.try_into().ok()?);
                self.uses.push(Use { item, instruction, next, function, element, column });
            }
        }
        self.calls = calls;
        self.functions = functions;
        (bodies == 1).then_some(())
    }

    fn call_name(&self, call: &Call) -> Option<&str> {
        let r = self.module.record(call.item);
        let function = call.next.checked_sub(*r.get(4)?)?;
        self.functions.get(&function).map(String::as_str)
    }

    fn find_elements(&mut self) -> Option<()> {
        let &[10, entry] = self.module.record(*self.named.get(&text("dx.entryPoints"))?) else { return None };
        self.entry = entry + 1;
        self.signatures = *self.meta(self.entry)?.get(3)?;
        let list = match *self.meta(self.signatures)?.get(1 + self.side)? {
            0 => Vec::new(),
            list => self.meta(list)?[1..].to_vec(),
        };
        for (number, element) in list.into_iter().enumerate() {
            let &[_, id, name, _, _, indices, _, _, _, _, _, _] = self.meta(element)? else { return None };
            let ([1, name @ ..], &[_, index]) = (self.meta(name)?, self.meta(indices)?) else { return None };
            let index = self.meta_integer(index)?;
            let row = self.rows.iter().position(|r| {
                i64::from(r.index()) == index && r.name.iter().map(|&b| u64::from(b)).eq(name.iter().copied())
            })?;
            if self.meta_integer(id)? != number as i64 {
                return None;
            }
            self.elements.push((element, row));
        }
        let known = |u: &Use| self.elements.get(u.element).is_some_and(|e| u.column < self.rows[e.1].mask().count_ones());
        (self.elements.len() == self.rows.len() && self.uses.iter().all(known)).then_some(())
    }

    fn integer(&self, value: u64) -> Option<i64> {
        integer(self.module.record(self.constants.get(&value)?.1))
    }

    /// The metadata record that `reference`, its number and one, names.
    fn meta(&self, reference: u64) -> Option<&[u64]> {
        Some(self.module.record(*self.metadata.get(reference.checked_sub(1)? as usize)?))
    }

    fn meta_integer(&self, reference: u64) -> Option<i64> {
        match *self.meta(reference)? {
            [2, _, value] => self.integer(value),
            _ => None,
        }
    }

    /// A metadata record for a constant of the module.
    fn meta_constant(&self, width: u64, value: u32) -> Option<Vec<u64>> {
        let value = *self.shared.get(&(width, value.into()))?;
        Some(vec![2, self.constants.get(&value)?.0, value])
    }

    /// Of an output the columns the program writes, of an input those it reads.
    fn used(&self, row: &Row) -> u8 {
        if self.side == 0 { row.used() } else { !row.bytes[25] & row.mask() }
    }

    /// Whether the module has the constants that name the columns `kept` of `row`.
    fn can_keep(&self, row: &Row, kept: u8) -> bool {
        let has = |width, value: u32| self.shared.contains_key(&(width, value.into()));
        let count = kept.count_ones();
        kept == row.mask()
            || has(8, count)
                && has(32, gather(self.used(row), kept).into())
                && (kept == row.narrowed(kept) || (0..count).all(|c| has(8, c)))
    }

    /// Compact register numbers densely when whole rows are dropped and every
    /// element is a single-row register with the needed i32 constants in `shared`.
    fn registers(&self, keep: &[u8], compact: bool) -> Vec<Option<usize>> {
        let orig: Vec<Option<usize>> = self.rows.iter().map(Row::register).collect();
        if !compact || !keep.iter().any(|&k| k == 0) {
            return orig;
        }
        let mut used = BTreeSet::new();
        for &(reference, row) in &self.elements {
            if keep[row] == 0 {
                continue;
            }
            let Some(reg) = orig[row] else { continue };
            let Some(el) = self.meta(reference) else { return orig };
            if el.len() < 12
                || self.meta_integer(el[7]) != Some(1)
                || self.meta_integer(el[9]) != Some(reg as i64)
            {
                return orig;
            }
            used.insert(reg);
        }
        let remap: Map<usize, usize> = used.into_iter().enumerate().map(|(new, old)| (old, new)).collect();
        if remap.iter().all(|(&old, &new)| old == new) {
            return orig;
        }
        if remap.iter().any(|(&old, &new)| old != new && !self.shared.contains_key(&(32, new as i64))) {
            return orig;
        }
        orig.into_iter()
            .zip(keep)
            .map(|(reg, &k)| if k == 0 { None } else { reg.map(|r| remap[&r]) })
            .collect()
    }

    /// The columns of the packed signature with `keep` of each row and `regs` register assignment.
    fn columns(&self, keep: &[u8], regs: &[Option<usize>]) -> usize {
        let rows = self.rows.iter().zip(keep).zip(regs).filter(|&((_, &kept), _)| kept != 0);
        let end = |((r, &kept), &reg): ((&Row, &u8), &Option<usize>)| Some(reg? * 4 + 8 - r.narrowed(kept).leading_zeros() as usize);
        rows.filter_map(end).max().unwrap_or(0)
    }

    /// `table`, which has `each` entries for a column of the packed signature, for its `columns`
    /// columns with `keep` of each row and `regs` register assignment.
    fn moved<T: Copy + Default>(&self, keep: &[u8], regs: &[Option<usize>], table: &[T], each: usize, columns: usize) -> Option<Vec<T>> {
        let mut new = vec![T::default(); each * columns];
        for ((row, &kept), &dst_reg) in self.rows.iter().zip(keep).zip(regs) {
            if kept == 0 {
                continue;
            }
            let (Some(src_reg), Some(dst_reg)) = (row.register(), dst_reg) else { continue };
            let from = (0..4).filter(|c| kept >> c & 1 != 0);
            for (to, from) in from.enumerate() {
                let (to, from) = (dst_reg * 4 + row.first() as usize + to, src_reg * 4 + from);
                new.get_mut(each * to..each * (to + 1))?.copy_from_slice(table.get(each * from..each * (from + 1))?);
            }
        }
        Some(new)
    }

    /// The container with the columns `keep` of each row of the signature.
    fn without(&self, keep: &[u8], compact: bool) -> Option<Vec<u8>> {
        let regs = self.registers(keep, compact);
        if self.rows.iter().map(Row::mask).eq(keep.iter().copied())
            && self.rows.iter().map(Row::register).eq(regs.iter().copied())
        {
            return Some(self.container.raw.to_vec());
        }
        let mut dxil = part(self.container, DXIL)?[..24].to_vec();
        let edits = self.edits(keep, &regs)?;
        let code = if self.side == 1 && shader_opt::enabled() {
            shader_opt::eliminate(self, &edits).or_else(|| self.module.with(&edits))?
        } else {
            self.module.with(&edits)?
        };
        put(&mut dxil, 4, ((24 + code.len()) / 4) as u32);
        put(&mut dxil, 20, code.len() as u32);
        dxil.extend(code);
        let signature = [ISG1, OSG1][self.side];
        let mut parts = Vec::with_capacity(self.container.parts.len());
        for p in &self.container.parts {
            parts.push((p.fourcc, match p.fourcc {
                DXIL => Cow::Owned(std::mem::take(&mut dxil)),
                PSV0 => Cow::Owned(self.validation(p.data, keep, &regs)?),
                // None, as in every translation.
                HASH => Cow::Owned(vec![0; p.data.len()]),
                name if name == signature => Cow::Owned(self.signature(p.data, keep, &regs)?),
                _ => Cow::Borrowed(p.data),
            }));
        }
        Some(whole(&parts))
    }

    /// The changes to the bitcode.
    fn edits(&self, keep: &[u8], regs: &[Option<usize>]) -> Option<Edits> {
        let mut edits = Edits::default();
        // The new number of each element.
        let numbers: Vec<usize> = self
            .elements
            .iter()
            .scan(0, |n, e| Some(std::mem::replace(n, *n + usize::from(keep[e.1] != 0))))
            .collect();
        let mut gone = Vec::new();
        for u in &self.uses {
            let row = self.elements[u.element].1;
            let (kept, place) = (keep[row], 1 << (self.rows[row].first() + u.column));
            if kept & place == 0 {
                // The signature does not list this read.
                if self.side == 0 {
                    return None;
                }
                gone.push(u.instruction);
                edits.insert(u.item, Vec::new());
                continue;
            }
            let mut call = self.module.record(u.item).to_vec();
            let (number, column) = (numbers[u.element], (kept & (place - 1)).count_ones());
            if number != u.element {
                call[6] = u.next - self.shared.get(&(32, number as i64))?;
            }
            if column != u.column {
                call[8] = u.next - self.shared.get(&(8, column.into()))?;
            }
            if (number, column) != (u.element, u.column) {
                edits.insert(u.item, vec![call]);
            }
        }
        // What is attached to an instruction names it by its number.
        for (i, item) in self.module.items.iter().enumerate() {
            let r = self.module.record(i);
            if item.block == ATTACHMENTS && r.len() % 2 == 0 && !r.is_empty() {
                let new = match gone.binary_search(&r[1]) {
                    Ok(_) => Vec::new(),
                    Err(before) => vec![[&[r[0], r[1] - before as u64], &r[2..]].concat()],
                };
                edits.insert(i, new);
            }
        }
        self.edit_view_state(keep, regs, &mut edits)?;

        // The elements that change, their list and what leads to it are written anew behind the
        // old ones, which nothing names any more.
        let mut new: Vec<Vec<u64>> = Vec::new();
        let mut add = |record: Vec<u64>| {
            new.push(record);
            (self.metadata.len() + new.len()) as u64
        };
        let mut list = vec![3];
        for (old, &(reference, row_idx)) in self.elements.iter().enumerate() {
            let (row, kept) = (&self.rows[row_idx], keep[row_idx]);
            if kept == 0 {
                continue;
            }
            let mut element = self.meta(reference)?.to_vec();
            let reg_changed = regs[row_idx] != row.register();
            if numbers[old] != old {
                element[1] = add(self.meta_constant(32, numbers[old] as u32)?);
            }
            if reg_changed {
                element[9] = add(self.meta_constant(32, regs[row_idx]? as u32)?);
            }
            if kept != row.mask() {
                element[8] = add(self.meta_constant(8, kept.count_ones())?);
                if element[11] != 0 {
                    // Tag 3, the columns used.
                    let &[code, tag, _] = self.meta(element[11])? else { return None };
                    if self.meta_integer(tag)? != 3 {
                        return None;
                    }
                    let used = add(self.meta_constant(32, gather(self.used(row), kept).into())?);
                    element[11] = add(vec![code, tag, used]);
                }
            }
            list.push(if numbers[old] == old && kept == row.mask() && !reg_changed { reference } else { add(element) });
        }
        let mut signatures = self.meta(self.signatures)?.to_vec();
        signatures[1 + self.side] = if list.len() == 1 { 0 } else { add(list) };
        let mut entry = self.meta(self.entry)?.to_vec();
        entry[3] = add(signatures);
        let entry = add(entry);
        edits.insert(*self.named.get(&text("dx.entryPoints"))?, vec![vec![10, entry - 1]]);
        self.append(&mut edits, *self.metadata.last()?, new);
        Some(edits)
    }

    /// Puts `new` behind the record `item`.
    fn append(&self, edits: &mut Edits, item: usize, new: Vec<Vec<u64>>) {
        edits.entry(item).or_insert_with(|| vec![self.module.record(item).to_vec()]).extend(new);
    }

    /// The array that says which outputs depend on which inputs: how many columns there are of
    /// both, then a set of outputs for each input. It gets a length of its own, and so a type.
    fn edit_view_state(&self, keep: &[u8], regs: &[Option<usize>], edits: &mut Edits) -> Option<()> {
        let Some(&named) = self.named.get(&text("dx.viewIdState")) else { return Some(()) };
        let &[_, node] = self.module.record(named) else { return None };
        let &[_, reference] = self.meta(node + 1)? else { return None };
        let &[2, kind, value] = self.meta(reference)? else { return None };
        let &[11, length, of] = self.module.record(*self.types.get(kind as usize)?) else { return None };
        let constant = self.constants.get(&value)?.1;
        let old: Vec<u64> = match self.module.record(constant) {
            [2] => vec![0; length as usize],
            [22, words @ ..] => words.to_vec(),
            [7, values @ ..] => values.iter().map(|&v| Some(self.integer(v)? as u32 as u64)).collect::<Option<_>>()?,
            _ => return None,
        };
        let columns = self.columns(keep, regs);
        let new = match (&old[..], self.side) {
            ([0, _, rest @ ..], 1) => [&[0, columns as u64][..], rest].concat(),
            ([inputs, outputs, table @ ..], 0) => {
                let each = outputs.div_ceil(32) as usize;
                if table.len() != *inputs as usize * each {
                    return None;
                }
                [vec![columns as u64, *outputs], self.moved(keep, regs, table, each, columns)?].concat()
            }
            _ => return None,
        };
        let array = [11, new.len() as u64, of];
        let number = self.types.iter().position(|&t| self.module.record(t) == array).unwrap_or(self.types.len()) as u64;
        if number == self.types.len() as u64 {
            edits.insert(self.type_count, vec![vec![1, number + 1]]);
            self.append(edits, *self.types.last()?, vec![array.to_vec()]);
        }
        edits.insert(constant, vec![vec![1, number], [vec![22], new].concat(), vec![1, kind]]);
        edits.insert(self.metadata[reference as usize - 1], vec![vec![2, number, value]]);
        Some(())
    }

    /// The signature part.
    fn signature(&self, old: &[u8], keep: &[u8], regs: &[Option<usize>]) -> Option<Vec<u8>> {
        let kept: Vec<_> = self.rows.iter().zip(keep).zip(regs).filter(|&((_, &kept), _)| kept != 0).collect();
        let (mut names, places) = strings_in_order(old, kept.iter().map(|((r, _), _)| r.at(4)), 8 + 32 * kept.len())?;
        // The SDK's compiler fills up the last word (its table for validation is longer, too).
        if word(part(self.container, PSV0)?, 0)? >= 52 {
            names.resize(names.len().next_multiple_of(4), 0);
        }
        let mut out = [(kept.len() as u32).to_le_bytes(), 8u32.to_le_bytes()].concat();
        for ((row, &kept), &dst_reg) in kept {
            let mut bytes = *row.bytes;
            put(&mut bytes, 4, *places.get(&row.at(4))?);
            if let Some(reg) = dst_reg {
                put(&mut bytes, 20, reg as u32);
            }
            if kept != row.mask() {
                let used = gather(self.used(row), kept) << row.first();
                bytes[24] = row.narrowed(kept);
                bytes[25] = if self.side == 0 { used } else { !used & 15 };
            }
            out.extend_from_slice(&bytes);
        }
        out.extend(names);
        Some(out)
    }

    /// The part with what the runtime checks a pipeline by.
    fn validation(&self, old: &[u8], keep: &[u8], regs: &[Option<usize>]) -> Option<Vec<u8>> {
        let size = word(old, 0)? as usize;
        let mut info = old.get(4..4 + size)?.to_vec();
        // From version 1 on; no use of the view's number.
        if size < 36 || info[25] != 0 {
            return None;
        }
        let mut at = 4 + size;
        let mut take = |n: usize| {
            at += n;
            old.get(at - n..at)
        };
        let count = word(take(4)?, 0)? as usize;
        let mut resources = (count as u32).to_le_bytes().to_vec();
        if count != 0 {
            let each = take(4)?;
            resources.extend_from_slice(each);
            resources.extend_from_slice(take(count * word(each, 0)? as usize)?);
        }
        let length = word(take(4)?, 0)? as usize;
        let texts = take(length)?;
        let length = word(take(4)?, 0)? as usize;
        let indices = take(4 * length)?;
        let counts = [info[28], info[29], info[30]].map(usize::from);
        let count: usize = counts.iter().sum();
        if count != 0 && word(take(4)?, 0)? != 16 {
            return None;
        }
        let first = counts[0] * self.side;
        let mut elements = Vec::with_capacity(count);
        for (i, element) in take(16 * count)?.chunks_exact(16).enumerate() {
            let mut element = element.to_vec();
            if (first..first + counts[self.side]).contains(&i) {
                let row_idx = self.elements.get(i - first)?.1;
                let kept = keep[row_idx];
                if kept == 0 {
                    continue;
                }
                element[10] = element[10] & 0xf0 | kept.count_ones() as u8;
                if let Some(reg) = regs[row_idx] {
                    element[9] = reg as u8;
                }
            }
            elements.push(element);
        }
        let registers = |keep: &[u8]| self.columns(keep, regs).div_ceil(4);
        let vectors = usize::from(info[31 + self.side]);
        let each = (usize::from(info[32]) * 4).div_ceil(32) * 4;
        let table = &old[at..];
        // A mesh program has no inputs its outputs could depend on.
        let inputs = if self.side == 0 { vectors } else { 0 };
        if table.len() != inputs * 4 * each || self.side == 1 && info[31] != 0 {
            return None;
        }
        let table = if self.side == 0 { self.moved(keep, regs, table, each, registers(keep) * 4)? } else { Vec::new() };
        info[31 + self.side] = registers(keep) as u8;
        info[28 + self.side] = keep.iter().filter(|&&kept| kept != 0).count() as u8;

        // The names and lists of indices still in use, in their order.
        let entry = if size >= 52 { word(&info, 48)? } else { 0 };
        let used = elements.iter().map_while(|e| word(e, 0)).chain([0, entry]);
        let (mut texts, places) = strings(texts, used, 0)?;
        texts.resize(texts.len().next_multiple_of(4), 0);
        if size >= 52 {
            put(&mut info, 48, places[&entry]);
        }
        let mut lists: BTreeMap<(u32, u8), u32> = elements.iter().map_while(|e| Some(((word(e, 4)?, e[8]), 0))).collect();
        let mut new = Vec::new();
        for (&(from, rows), to) in &mut lists {
            *to = new.len() as u32 / 4;
            new.extend_from_slice(indices.get(from as usize * 4..(from as usize + usize::from(rows)) * 4)?);
        }
        for e in &mut elements {
            let list = lists[&(word(e, 4)?, e[8])];
            let name = places[&word(e, 0)?];
            put(e, 0, name);
            put(e, 4, list);
        }
        let mut out = old[..4].to_vec();
        out.extend(info);
        out.extend(resources);
        out.extend((texts.len() as u32).to_le_bytes());
        out.extend(texts);
        out.extend((new.len() as u32 / 4).to_le_bytes());
        out.extend(new);
        if !elements.is_empty() {
            out.extend(16u32.to_le_bytes());
            out.extend(elements.concat());
        }
        out.extend(table);
        Some(out)
    }
}

/// A container of `parts`.
fn whole(parts: &[(Name, Cow<'_, [u8]>)]) -> Vec<u8> {
    let mut out = b"DXBC".to_vec();
    out.extend([0; 16]);
    // The version, the size, the number of parts.
    for word in [1, 0, parts.len() as u32] {
        out.extend(word.to_le_bytes());
    }
    let mut at = 32 + 4 * parts.len();
    for (_, data) in parts {
        out.extend((at as u32).to_le_bytes());
        at += 8 + data.len();
    }
    put(&mut out, 24, at as u32);
    for (name, data) in parts {
        out.extend(name);
        out.extend((data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    let digest = digest(&out);
    out[4..20].copy_from_slice(&digest);
    out
}

/// The value of an integer constant's record.
fn integer(record: &[u64]) -> Option<i64> {
    match *record {
        [2] => Some(0),
        [4, value] => Some((value >> 1) as i64 * if value & 1 == 0 { 1 } else { -1 }),
        _ => None,
    }
}

fn text(text: &str) -> Vec<u64> {
    text.bytes().map(u64::from).collect()
}

type Name = [u8; 4];
const DXIL: Name = *b"DXIL";
const PSV0: Name = *b"PSV0";
const ISG1: Name = *b"ISG1";
const OSG1: Name = *b"OSG1";
const PSG1: Name = *b"PSG1";
const HASH: Name = *b"HASH";

struct Part<'a> {
    fourcc: Name,
    data: &'a [u8],
    #[cfg(test)]
    offset: usize,
}

/// A container: its parts, in their order.
struct Container<'a> {
    raw: &'a [u8],
    parts: Vec<Part<'a>>,
}

impl<'a> Container<'a> {
    fn parse(raw: &'a [u8]) -> Option<Self> {
        if raw.get(..4)? != b"DXBC" || word(raw, 24)? as usize != raw.len() {
            return None;
        }
        let part = |i: usize| {
            let offset = word(raw, 32 + 4 * i)? as usize;
            let len = word(raw, offset + 4)? as usize;
            Some(Part {
                fourcc: raw.get(offset..offset + 4)?.try_into().ok()?,
                data: raw.get(offset + 8..(offset + 8).checked_add(len)?)?,
                #[cfg(test)]
                offset,
            })
        };
        let parts = (0..word(raw, 28)? as usize).map(part).collect::<Option<_>>()?;
        Some(Self { raw, parts })
    }

    fn part(&self, name: Name) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| p.fourcc == name)
    }
}

/// The sum D3D12 looks at, of a whole container.
fn digest(container: &[u8]) -> [u8; 16] {
    hash(container.get(20..).unwrap_or_default())
}

const MD5_K: [u32; 64] = [
    0xd76a_a478, 0xe8c7_b756, 0x2420_70db, 0xc1bd_ceee,
    0xf57c_0faf, 0x4787_c62a, 0xa830_4613, 0xfd46_9501,
    0x6980_98d8, 0x8b44_f7af, 0xffff_5bb1, 0x895c_d7be,
    0x6b90_1122, 0xfd98_7193, 0xa679_438e, 0x49b4_0821,
    0xf61e_2562, 0xc040_b340, 0x265e_5a51, 0xe9b6_c7aa,
    0xd62f_105d, 0x0244_1453, 0xd8a1_e681, 0xe7d3_fbc8,
    0x21e1_cde6, 0xc337_07d6, 0xf4d5_0d87, 0x455a_14ed,
    0xa9e3_e905, 0xfcef_a3f8, 0x676f_02d9, 0x8d2a_4c8a,
    0xfffa_3942, 0x8771_f681, 0x6d9d_6122, 0xfde5_380c,
    0xa4be_ea44, 0x4bde_cfa9, 0xf6bb_4b60, 0xbebf_bc70,
    0x289b_7ec6, 0xeaa1_27fa, 0xd4ef_3085, 0x0488_1d05,
    0xd9d4_d039, 0xe6db_99e5, 0x1fa2_7cf8, 0xc4ac_5665,
    0xf429_2244, 0x432a_ff97, 0xab94_23a7, 0xfc93_a039,
    0x655b_59c3, 0x8f0c_cc92, 0xffef_f47d, 0x8584_5dd1,
    0x6fa8_7e4f, 0xfe2c_e6e0, 0xa301_4314, 0x4e08_11a1,
    0xf753_7e82, 0xbd3a_f235, 0x2ad7_d2bb, 0xeb86_d391,
];

/// The container hash D3D12 checks: MD5 whose last block carries the bit
/// count first and `2 × bytes + 1` last instead of standard padding.
fn hash(data: &[u8]) -> [u8; 16] {
    let len = data.len();
    let left = len % 64;
    let mut tail = [0u8; 128];
    let tail_len = if left < 56 {
        tail[..4].copy_from_slice(&((len as u32) << 3).to_le_bytes());
        tail[4..4 + left].copy_from_slice(&data[len - left..]);
        tail[4 + left] = 0x80;
        tail[60..64].copy_from_slice(&(((len as u32) << 1) | 1).to_le_bytes());
        64
    } else {
        tail[..left].copy_from_slice(&data[len - left..]);
        tail[left] = 0x80;
        tail[64..68].copy_from_slice(&((len as u32) << 3).to_le_bytes());
        tail[124..128].copy_from_slice(&(((len as u32) << 1) | 1).to_le_bytes());
        128
    };
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    for block in data[..len - left]
        .as_chunks::<64>()
        .0
        .iter()
        .chain(tail[..tail_len].as_chunks::<64>().0)
    {
        md5_block(&mut state, block);
    }
    let mut out = [0; 16];
    for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        o.copy_from_slice(&s.to_le_bytes());
    }
    out
}

#[inline]
fn md5_block(state: &mut [u32; 4], block: &[u8; 64]) {
    const S0: [u32; 4] = [7, 12, 17, 22];
    const S1: [u32; 4] = [5, 9, 14, 20];
    const S2: [u32; 4] = [4, 11, 16, 23];
    const S3: [u32; 4] = [6, 10, 15, 21];

    let mut x = [0u32; 16];
    for (dst, chunk) in x.iter_mut().zip(block.as_chunks::<4>().0) {
        *dst = u32::from_le_bytes(*chunk);
    }
    let [mut a, mut b, mut c, mut d] = *state;

    for i in 0..16 {
        let f = (b & c) | (!b & d);
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[i])
            .rotate_left(S0[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 16..32 {
        let f = (d & b) | (!d & c);
        let g = (5 * i + 1) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S1[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 32..48 {
        let f = b ^ c ^ d;
        let g = (3 * i + 5) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S2[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }
    for i in 48..64 {
        let f = c ^ (b | !d);
        let g = (7 * i) & 15;
        let r = a
            .wrapping_add(f)
            .wrapping_add(MD5_K[i])
            .wrapping_add(x[g])
            .rotate_left(S3[i & 3]);
        (a, b, c, d) = (d, b.wrapping_add(r), b, c);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    enum Node {
        Block(u32, Vec<Node>),
        Record(Vec<u64>),
        /// Values and their widths.
        Fields(Vec<(u64, u32)>),
    }
    use Node::*;

    fn write(out: &mut Out, nodes: &[Node], width: u32) {
        for node in nodes {
            match node {
                Record(record) => out.record(record, width),
                Fields(fields) => fields.iter().for_each(|&(value, width)| out.fixed(value, width)),
                Block(number, inner) => {
                    out.fixed(1, width);
                    out.vbr(u64::from(*number), 8);
                    out.vbr(4, 4);
                    out.align();
                    let at = out.bytes.len();
                    out.fixed(0, 32);
                    write(out, inner, 4);
                    out.fixed(0, 4);
                    out.align();
                    let words = (out.bytes.len() - at) / 4 - 1;
                    put(&mut out.bytes, at, words as u32);
                }
            }
        }
    }

    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn named(code: u64, name: &str) -> Vec<u64> {
        [vec![code], text(name)].concat()
    }

    /// Name, index, system value, register, columns, those used.
    type Element = (&'static str, u32, u32, u32, u8, u8);

    /// The names of `elements`, each once, and where each one's starts.
    fn names(elements: &[Element], start: usize) -> (Vec<u8>, Vec<u32>) {
        let mut names: Vec<u8> = Vec::new();
        let place = |e: &Element| {
            let name = [e.0.as_bytes(), &[0]].concat();
            let at = names.windows(name.len()).position(|w| w == name).unwrap_or(names.len());
            if at == names.len() {
                names.extend(name);
            }
            (start + at) as u32
        };
        let places = elements.iter().map(place).collect();
        (names, places)
    }

    /// A program that writes (`side` 1) or reads (0) the used columns of `elements`, for 128
    /// vertices and primitives. Its last instruction has metadata attached. `more` stands behind
    /// the other blocks.
    fn program(side: usize, elements: &[Element], more: Vec<Node>) -> Vec<u8> {
        program_with(side, elements, more, |_| {})
    }

    fn program_with(side: usize, elements: &[Element], more: Vec<Node>, edit: impl FnOnce(&mut Vec<Node>)) -> Vec<u8> {
        let packed = elements.iter().map(|e| e.3 * 4 + 8 - e.4.leading_zeros()).max().unwrap();
        let registers = packed.div_ceil(4);
        // Which of the pixel program's four outputs column n goes into: the low bits of n.
        let table: Vec<u32> = (0..packed).map(|n| n % 16).collect();
        let state = if side == 1 { vec![0, packed, 0] } else { [&[packed, 4][..], &table].concat() };

        // The values: two functions, the i32 0 to 40 from 2 on and 171, the i8 0 to 4 from 44
        // on, a float, the array. Those of the function start at 51.
        let number = |n: u64| Record(if n == 0 { vec![2] } else { vec![4, n * 2] });
        let mut constants = vec![Record(vec![1, 1])];
        constants.extend((0..=40).chain([171]).map(number));
        constants.push(Record(vec![1, 2]));
        constants.extend((0..=4).map(number));
        let array = [vec![7], state.iter().map(|&n| u64::from(n) + 2).collect()].concat();
        constants.extend([vec![1, 3], vec![6, 0], vec![1, 7], array].map(Record));

        let mut metadata: Vec<Node> = Vec::new();
        let mut add = |record: Vec<u64>| {
            metadata.push(Record(record));
            metadata.len() as u64
        };
        let mut list = vec![3];
        for (i, &(name, index, system, register, mask, used)) in elements.iter().enumerate() {
            let first = mask.trailing_zeros();
            let [id, index, rows, register, tag, used] =
                [i as u32, index, 1, register, 3, (used >> first).into()].map(|n| add(vec![2, 1, u64::from(n) + 2]));
            let [kind, columns, first] =
                [system.min(3), mask.count_ones(), first].map(|n| add(vec![2, 2, u64::from(n) + 44]));
            let (name, index, usage) = (add(named(1, name)), add(vec![3, index]), add(vec![3, tag, used]));
            list.push(add(vec![3, id, name, kind, kind, index, kind, rows, columns, register, first, usage]));
        }
        let list = add(list);
        let signatures = add(if side == 1 { vec![3, 0, list, 0] } else { vec![3, list, 0, 0] });
        let (main, name) = (add(vec![2, 4, 0]), add(named(1, "main")));
        let entry = add(vec![3, main, name, signatures, 0, 0]);
        let state_value = add(vec![2, 7, 50]);
        let state_node = add(vec![3, state_value]);
        for (name, node) in [("dx.entryPoints", entry), ("dx.viewIdState", state_node)] {
            metadata.extend([named(4, name), vec![10, node - 1]].map(Record));
        }

        let (mut next, mut body) = (51, vec![Record(vec![1, 1])]);
        for (i, &(_, _, _, _, mask, used)) in elements.iter().enumerate() {
            for column in (0..4).filter(|c| used >> c & 1 != 0) {
                let column = u64::from(column - mask.trailing_zeros());
                // The type, the function, the operation, the element, the row, the column.
                let mut call = vec![34, 0, 1 << 15, 5, next - 1, next - 43, next - 2 - i as u64, next - 2, next - 44 - column];
                call.extend(if side == 1 { vec![next - 49, next - 2] } else { vec![next - 2] });
                body.push(Record(call));
                next += 1 - side as u64;
            }
        }
        let calls = body.len() as u64 - 1;
        body.extend([Record(vec![10]), Block(ATTACHMENTS, vec![Record(vec![11, calls, 0, 0])])]);
        edit(&mut body);
        let (op, returns) = if side == 1 { ("dx.op.storeVertexOutput.f32", 0) } else { ("dx.op.loadInput.f32", 3) };
        let types = [
            vec![1, 8], vec![2], vec![7, 32], vec![7, 8], vec![3], vec![21, 0, 0], vec![21, 0, returns, 1, 1, 1, 2],
            vec![16], vec![11, state.len() as u64, 1],
        ];
        let mut module = vec![
            Record(vec![1, 1]),
            Block(TYPES, types.map(Record).into()),
            Record(vec![8, 4, 0, 0, 0]),
            Record(vec![8, 5, 0, 1, 0]),
            Block(CONSTANTS, constants),
            Block(METADATA, metadata),
            Block(SYMBOLS, [[vec![1, 0], text("main")].concat(), [vec![1, 1], text(op)].concat()].map(Record).into()),
            Block(FUNCTION, body),
        ];
        module.extend(more);
        let mut code = Out::default();
        code.fixed(0xdec0_4342, 32);
        write(&mut code, &[Block(MODULE, module)], 2);
        let size = code.bytes.len() as u32;
        let dxil = [words(&[0x6_0066, 6 + size / 4, 0x4c49_5844, 0x106, 16, size]), code.bytes].concat();

        let (text, places) = names(elements, 8 + 32 * elements.len());
        let mut signature = words(&[elements.len() as u32, 8]);
        for (&(_, index, system, register, mask, used), name) in elements.iter().zip(places) {
            signature.extend(words(&[0, name, index, system, 3, register]));
            signature.extend([mask, if side == 1 { !used & 15 } else { used }, 0, 0, 0, 0, 0, 0]);
        }
        signature.extend(text);

        let mut validation = words(&[48, 0, 0, 0, 128 | 128 << 16, 0, 0]);
        let (count, registers) = (elements.len() as u8, registers as u8);
        let counts = if side == 1 { [0, count, 0, 0, registers] } else { [count, 0, 0, registers, 1] };
        validation.extend([&[0; 4][..], &counts, &[0; 15]].concat());
        let (mut text, places) = names(elements, 1);
        text.insert(0, 0);
        text.resize(text.len().next_multiple_of(4), 0);
        let mut indices: Vec<u32> = elements.iter().map(|e| e.1).collect();
        indices.sort_unstable();
        indices.dedup();
        validation.extend([words(&[0, text.len() as u32]), text, words(&[indices.len() as u32])].concat());
        validation.extend(words(&indices));
        validation.extend(words(&[16]));
        for (&(_, index, _, register, mask, _), name) in elements.iter().zip(places) {
            let columns = (mask.trailing_zeros() << 4 | mask.count_ones() | 0x40) as u8;
            validation.extend(words(&[name, indices.partition_point(|&i| i < index) as u32]));
            validation.extend([1, register as u8, columns, 0, 3, 2, 0, 0]);
        }
        if side == 0 {
            validation.extend(words(&table));
            validation.resize(validation.len() + (usize::from(registers) * 4 - table.len()) * 4, 0);
        }
        whole(&[
            ([ISG1, OSG1][side], signature.into()),
            (PSV0, validation.into()),
            (DXIL, dxil.into()),
        ])
    }

    fn depth_layout(elements: &[Element], primitive: Option<&[u8]>) -> Vec<u8> {
        let bytes = program(1, elements, vec![]);
        let mesh = Container::parse(&bytes).unwrap();
        let mut dxil = part(&mesh, DXIL).unwrap().to_vec();
        put(&mut dxil, 0, 0xD_0066);
        let mut parts = vec![(OSG1, Cow::Borrowed(part(&mesh, OSG1).unwrap()))];
        if let Some(primitive) = primitive {
            parts.push((PSG1, Cow::Borrowed(primitive)));
        }
        parts.push((PSV0, Cow::Borrowed(part(&mesh, PSV0).unwrap())));
        parts.push((DXIL, Cow::Owned(dxil)));
        whole(&parts)
    }

    /// A mesh program as [`position_only`] takes them.
    pub(in super::super) fn depth_sample() -> Vec<u8> {
        depth_layout(&OUTPUTS[..3], Some(&words(&[0, 8])))
    }

    #[test]
    fn ms_only_keeps_the_position_and_declines_unknown_interfaces() {
        let src = depth_sample();
        let changed = depth_program(&src).unwrap();
        assert_ne!(src[4..20], changed[4..20]);
        assert_eq!(changed[4..20], digest(&changed));
        let after = Container::parse(&changed).unwrap();
        let signature = rows(part(&after, OSG1).unwrap()).unwrap();
        assert_eq!(signature.len(), 1);
        assert_eq!(signature[0].name, b"SV_Position");
        assert_eq!(Program::read(&after, 1, &signature).unwrap().uses.len(), 4);
        assert_eq!(interface(&changed, 1), interface(&depth_layout(&OUTPUTS[..1], Some(&words(&[0, 8]))), 1));
        assert!(position_only(&changed).is_none());
        assert!(position_only(&src[..src.len() - 1]).is_none());
        // Absent PSG1 (as emitted by DXC for embedded native meshes) is accepted too.
        let no_psg1 = depth_layout(&OUTPUTS[..3], None);
        let no_psg1_changed = position_only(&no_psg1).unwrap();
        assert_eq!(rows(part(&Container::parse(&no_psg1_changed).unwrap(), OSG1).unwrap()).unwrap().len(), 1);
        // Dead arithmetic in a depth-only mesh is compacted by shader_opt and still passes position_only verification.
        let arith_mesh = {
            let bytes = arithmetic_mesh(true, true);
            let mesh = Container::parse(&bytes).unwrap();
            let mut dxil = part(&mesh, DXIL).unwrap().to_vec();
            put(&mut dxil, 0, 0xD_0066);
            whole(&[(OSG1, part(&mesh, OSG1).unwrap().into()), (PSV0, part(&mesh, PSV0).unwrap().into()), (DXIL, dxil.into())])
        };
        let arith_pos = position_only(&arith_mesh).unwrap();
        assert!(arith_pos.len() < arith_mesh.len());
        let empty = words(&[0, 8]);
        for extra in [OUTPUTS[5], ("SV_ClipDistance", 0, 2, 1, 15, 15), ("COLOR", 0, 0, 2, 15, 15)] {
            assert!(position_only(&depth_layout(&[OUTPUTS[0], extra], Some(&empty))).is_none());
        }
        let other = Container::parse(&src).unwrap();
        assert!(position_only(&depth_layout(&OUTPUTS[..3], Some(part(&other, OSG1).unwrap()))).is_none());
        // Another shader model.
        assert!(position_only(&program(1, &OUTPUTS[..3], Vec::new())).is_none());
        for used in [true, false] {
            depth_state(used);
        }
        assert!(line().contains(" ms_only_states="));
        assert_eq!(depth_allowed(), below() != 0 && !says_vertices());
    }

    /// What `reference` says, with all it leads to.
    fn told(p: &Program, reference: u64) -> String {
        match p.meta(reference) {
            None => "none".to_owned(),
            Some([1, name @ ..]) => format!("{name:?}"),
            Some(&[2, kind, value]) => format!("{:?} {:?}", p.module.record(p.types[kind as usize]), p.integer(value)),
            Some(node) => node[1..].iter().map(|&r| format!("({})", told(p, r))).collect(),
        }
    }

    /// All that a container says of one side of its interface.
    #[derive(Debug, PartialEq)]
    struct Interface {
        entry: String,
        view_state: Vec<i64>,
        uses: Vec<(usize, u32)>,
        attached: Vec<u64>,
        signature: Vec<u8>,
        validation: Vec<u8>,
    }

    fn interface(bytes: &[u8], side: usize) -> Interface {
        let container = Container::parse(bytes).unwrap();
        assert_eq!(bytes[4..20], digest(bytes));
        let [signature, validation] =
            [[ISG1, OSG1][side], PSV0].map(|name| part(&container, name).unwrap());
        let rows = rows(signature).unwrap();
        let p = Program::read(&container, side, &rows).unwrap();
        let node = p.module.record(p.named[&text("dx.viewIdState")])[1] + 1;
        let &[2, kind, value] = p.meta(p.meta(node).unwrap()[1]).unwrap() else { panic!() };
        let view_state: Vec<i64> = match p.module.record(p.constants[&value].1) {
            [7, values @ ..] => values.iter().map(|&v| p.integer(v).unwrap()).collect(),
            [22, values @ ..] => values.iter().map(|&v| v as i64).collect(),
            other => panic!("{other:?}"),
        };
        assert_eq!(p.module.record(p.types[kind as usize]), [11, view_state.len() as u64, 1]);
        let attached = |i: &usize| p.module.items[*i].block == ATTACHMENTS && !p.module.record(*i).is_empty();
        Interface {
            entry: told(&p, p.entry),
            view_state,
            uses: p.uses.iter().map(|u| (u.element, u.column)).collect(),
            attached: p.module.record((0..p.module.items.len()).find(attached).unwrap()).to_vec(),
            signature: signature.to_vec(),
            validation: validation.to_vec(),
        }
    }

    /// 32 components: two groups at a time.
    const OUTPUTS: [Element; 9] = [
        ("SV_Position", 0, 1, 0, 0b1111, 0b1111),
        ("TEXCOORD", 0, 0, 1, 0b1111, 0b1111),
        ("TEXCOORD", 1, 0, 2, 0b1111, 0b1111),
        ("TEXCOORD", 2, 0, 3, 0b0111, 0b0111),
        ("TEXCOORD", 3, 0, 3, 0b1000, 0b1000),
        ("NORMAL", 0, 0, 4, 0b1111, 0b1111),
        ("NORMAL", 1, 0, 5, 0b1111, 0b0111),
        ("COLOR", 0, 0, 6, 0b1111, 0b1111),
        ("COLOR", 1, 0, 7, 0b1111, 0b1111),
    ];
    /// The columns a pixel program reads of each.
    const READ: [u8; 9] = [0b0011, 0b0101, 0, 0b0010, 0b1000, 0b0111, 0, 0b0001, 0];

    fn inputs(read: [u8; 9]) -> [Element; 9] {
        std::array::from_fn(|i| {
            let (name, index, system, register, mask, _) = OUTPUTS[i];
            (name, index, system, register, mask, read[i])
        })
    }

    #[test]
    fn simultaneous_rewrites_share_bit_exact_containers_and_negative_results() {
        let (mesh, pixel) = (program(1, &OUTPUTS, Vec::new()), program(0, &inputs(READ), Vec::new()));
        let cache = Cache::default();
        let expected = trimmed(&mesh, &pixel, ENOUGH).unwrap();
        let get = || cache.rewrite(&mesh, &pixel, ENOUGH, false, false).unwrap();
        let pairs = std::thread::scope(|s| {
            let runs: Vec<_> = (0..16).map(|_| s.spawn(get)).collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(*pairs[0], expected);
        assert!(pairs.iter().all(|p| Arc::ptr_eq(p, &pairs[0])));
        for _ in 0..2 {
            assert!(cache.rewrite(&mesh, &pixel, 0, false, false).is_none());
            assert_eq!(cache.rewrite(&mesh, &pixel, ENOUGH, true, false).as_deref(), rewrite(&mesh, &pixel, ENOUGH, true, false).as_ref());
        }
        assert_eq!(cache.rewrites.read().unwrap().finished.len(), 3);
        let mut unsigned = mesh.clone();
        unsigned[4..20].fill(0);
        assert!(marks(&unsigned, &pixel).is_none());
        assert_eq!(cache.rewrite(&unsigned, &pixel, ENOUGH, false, false).as_deref(), trimmed(&unsigned, &pixel, ENOUGH).as_ref());
    }

    #[test]
    fn weighted_inputs_match_an_uncached_rewrite_across_workers() {
        let mesh = program(1, &OUTPUTS, Vec::new());
        let elements = [&inputs(READ)[..], &[("SV_Barycentrics", 0, 23, 9, 0b0111, 0b0001)]].concat();
        let mut pixel = program(0, &elements, Vec::new());
        let at = Container::parse(&pixel).unwrap().part(ISG1).unwrap().offset;
        pixel[at + 16 + 32 + 25] = 0; // The bitcode still reads two columns here.
        pixel[4..20].fill(0); // No digest, so even the column cache is bypassed.
        let expected = trimmed(&mesh, &pixel, ENOUGH).unwrap();
        let mark = digest(&pixel);
        pixel[4..20].copy_from_slice(&mark);
        let cache = Cache::default();
        let start = std::sync::Barrier::new(22);
        std::thread::scope(|s| {
            for _ in 0..22 {
                s.spawn(|| {
                    start.wait();
                    // All workers consult the same column cache, then the same rewrite cache.
                    assert_eq!(trimmed(&mesh, &pixel, ENOUGH).as_ref(), Some(&expected));
                    for _ in 0..4 {
                        assert_eq!(cache.rewrite(&mesh, &pixel, ENOUGH, false, false).as_deref(), Some(&expected));
                    }
                });
            }
        });
        assert_eq!(cache.rewrites.read().unwrap().finished.len(), 1);
    }

    #[test]
    fn fast_bit_reader_matches_every_alignment_and_truncated_tail() {
        let values = [0, 1, 31, 32, 1023, 1024, 32767, 32768, u32::MAX as u64, u64::MAX];
        for start in 0..8 {
            let mut out = Out::default();
            out.fixed(0, start);
            for v in values {
                out.vbr(v, 6);
            }
            out.align();
            for end in 0..=out.bytes.len() {
                let data = &out.bytes[..end];
                let mut fast = Bits { data, at: start as usize, fast: true };
                let mut old = Bits { fast: false, ..fast };
                for v in values {
                    let read = fast.vbr(6);
                    assert_eq!(read, old.vbr(6));
                    assert_eq!(fast.at, old.at);
                    if let Some(read) = read {
                        assert_eq!(read, v);
                    } else {
                        assert!(end < out.bytes.len());
                        break;
                    }
                }
            }
        }
    }

    // A value shared by live and dead outputs, two bitcasts used only
    // by the middle row, then a live add. The flags must survive exactly.
    fn arithmetic_mesh(dead: bool, attached: bool) -> Vec<u8> {
        program_with(1, &OUTPUTS[..3], vec![], |body| {
            if !attached {
                body.pop();
            }
            let mut ops = vec![Record(vec![2, 2, 2, 2, 31])]; // 51 = mul(49, 49)
            if dead {
                ops.extend([Record(vec![3, 1, 1, 11]), Record(vec![3, 1, 3, 11])]);
            }
            let add = 51 + ops.len() as u64;
            ops.push(Record(vec![2, add - 51, add - 49, 0, 31]));
            for line in body.iter_mut() {
                if let Record(r) = line && r[0] == 34 {
                    let middle = r[6] == 51 - 3;
                    for operand in &mut r[4..] {
                        *operand += ops.len() as u64;
                    }
                    r[9] = if dead && middle { 2 } else if middle { add + 1 - 51 } else { 1 };
                }
            }
            body.splice(1..1, ops);
        })
    }

    #[test]
    fn dead_mesh_math_matches_a_translation_without_the_unused_chain() {
        let mesh = arithmetic_mesh(true, false);
        let clean = arithmetic_mesh(false, false);
        let pixel = program(0, &inputs([15, 0, 15, 0, 0, 0, 0, 0, 0])[..3], vec![]);
        let [new, ps] = trimmed(&mesh, &pixel, ENOUGH).unwrap();
        let [expected, expected_ps] = trimmed(&clean, &pixel, ENOUGH).unwrap();
        assert_eq!(ps, expected_ps);
        assert_eq!(new[4..20], digest(&new));
        let code = |data: &[u8], opt: bool| {
            let container = Container::parse(data).unwrap();
            let rows = rows(part(&container, OSG1).unwrap()).unwrap();
            let m = Program::read(&container, 1, &rows).unwrap();
            let regs = m.registers(&[15, 0, 15], false);
            let edits = m.edits(&[15, 0, 15], &regs).unwrap();
            if opt { shader_opt::eliminate(&m, &edits) } else { m.module.with(&edits) }
        };
        let before = code(&mesh, false).unwrap();
        let after = code(&mesh, true).unwrap();
        assert!(after.len() < before.len());
        assert_eq!(after, code(&clean, false).unwrap());
        assert_eq!(new == expected, shader_opt::enabled());
        let actual = Container::parse(&new).unwrap();
        assert_eq!(&part(&actual, DXIL).unwrap()[24..], if shader_opt::enabled() { after } else { before });
        // Instruction attachments now succeed and remap their instruction index past both
        // removed stores (4) and eliminated dead instructions (2): 12 -> 6.
        let attached_opt = code(&arithmetic_mesh(true, true), true).unwrap();
        let attached_mod = Module::parse(&attached_opt).unwrap();
        let att_rec = (0..attached_mod.items.len())
            .find(|&i| attached_mod.items[i].block == ATTACHMENTS && !attached_mod.record(i).is_empty())
            .map(|i| attached_mod.record(i).to_vec())
            .unwrap();
        assert_eq!(att_rec, vec![11, 6, 0, 0]);
    }

    #[test]
    fn dead_mesh_math_renumbers_loop_back_edges_without_touching_blocks() {
        let apply = |records: Vec<Vec<u64>>| {
            let mesh = program_with(1, &OUTPUTS[..1], vec![], |body| {
                *body = records.into_iter().map(Record).collect();
            });
            let container = Container::parse(&mesh).unwrap();
            let rows = rows(part(&container, OSG1).unwrap()).unwrap();
            let m = Program::read(&container, 1, &rows).unwrap();
            let bytes = shader_opt::eliminate(&m, &Edits::default())?;
            let module = Module::parse(&bytes).unwrap();
            Some(m.body.clone().take_while(|&i| !module.record(i).is_empty()).map(|i| module.record(i).to_vec()).collect::<Vec<_>>())
        };
        let original = vec![
            vec![1, 3], vec![11, 1],
            vec![16, 1, 98, 0, 5, 1], // 51 = phi(2, 53)
            vec![2, 1, 49, 0],         // 52, dead
            vec![2, 2, 50, 0],         // 53 = add(51, 3)
            vec![28, 1, 12, 36],       // 54 = icmp(53, 42)
            vec![11, 1, 2, 1], vec![10],
        ];
        assert_eq!(apply(original.clone()).unwrap(), vec![
            vec![1, 3], vec![11, 1], vec![16, 1, 98, 0, 3, 1],
            vec![2, 1, 49, 0], vec![28, 1, 11, 36], vec![11, 1, 2, 1], vec![10],
        ]);
        // Volatile load (code 20, isVolatile=1) is preserved as a root while dead math (52) still drops.
        let mut with_vol_load = original.clone();
        with_vol_load[2] = vec![20, 1, 1, 3, 1];
        let after_vol = apply(with_vol_load).unwrap();
        assert_eq!(after_vol[2], vec![20, 1, 1, 3, 1]);
        assert_eq!(after_vol.len(), original.len() - 1);
        for bad in [vec![16, 1, 98, 0, 99, 1], vec![28, 99, 1, 36], vec![38, 1, 1, 0, 0, 6, 1]] {
            let mut unknown = original.clone();
            unknown[2] = bad;
            assert!(apply(unknown).is_none());
        }
    }

    #[test]
    fn shader_opt_handles_local_consts_and_dead_readonly_loads() {
        // Test local CONSTANTS block inside FUNCTION + fcmp with fast-math flags (len 5) + dead non-volatile load/GEP.
        let mesh = program_with(1, &OUTPUTS[..3], vec![], |body| {
            // Insert a local CONSTANTS subblock defining 2 constants (values 51, 52),
            // shifting all instruction values by +2, plus dead math referencing local const 51.
            let local_consts = Block(CONSTANTS, vec![Record(vec![1, 1]), Record(vec![4, 14]), Record(vec![4, 18])]);
            let ops = vec![
                Record(vec![2, 2, 1, 0]),        // 53 = add(51, 52) (dead)
                Record(vec![28, 1, 2, 1, 31]),   // 54 = fcmp fast (dead, len 5!)
                Record(vec![20, 2, 1, 3, 0]),    // 55 = non-volatile load (dead)
            ];
            for line in body.iter_mut() {
                if let Record(r) = line && r[0] == 34 {
                    for operand in &mut r[4..] {
                        *operand += 2 + ops.len() as u64;
                    }
                }
            }
            body.splice(1..1, std::iter::once(local_consts).chain(ops));
        });
        let container = Container::parse(&mesh).unwrap();
        let rows = rows(part(&container, OSG1).unwrap()).unwrap();
        let m = Program::read(&container, 1, &rows).unwrap();
        let regs = m.registers(&[15, 0, 15], false);
        let edits = m.edits(&[15, 0, 15], &regs).unwrap();
        let before = m.module.with(&edits).unwrap();
        let after = shader_opt::eliminate(&m, &edits).unwrap();
        assert!(after.len() < before.len());
        let parsed = Module::parse(&after).unwrap();
        // Local CONSTANTS block survives verbatim and ATTACHMENTS survives with remapped index (12 - 3 dead ops - 4 dead stores = 5).
        assert!(parsed.items.iter().any(|it| matches!(it.what, What::Enter) && it.block == CONSTANTS));
        let att_rec = (0..parsed.items.len())
            .find(|&i| parsed.items[i].block == ATTACHMENTS && !parsed.record(i).is_empty())
            .map(|i| parsed.record(i).to_vec())
            .unwrap();
        assert_eq!(att_rec, vec![11, 5, 0, 0]);
    }

    #[test]
    fn shader_opt_eliminates_dead_srv_loads_and_preserves_uav_loads() {
        // Build a synthetic mesh program containing:
        //  - 2 calls to dx.op.createHandleFromHeap (218) + dx.op.annotateHandle (216) + dx.op.rawBufferLoad.f32 (139):
        //      (a) a live SRV load (basic = 11 = RawBuffer) feeding SV_Position.x
        //      (b) a dead SRV load (basic = 11 = RawBuffer) feeding trimmed TEXCOORD0.x -> MUST be eliminated!
        //      (c) a dead UAV load (basic = 0x100b = RawBuffer | IsUAV) feeding trimmed TEXCOORD0.y -> MUST be preserved!
        //  - 2 calls to dx.op.cbufferLoadLegacy.f32 (59):
        //      (d) a live CBV load feeding SV_Position.y
        //      (e) a dead CBV load feeding trimmed TEXCOORD0.z -> MUST be eliminated!
        let elements = &OUTPUTS[..2];
        let packed = 8u32;
        let state = vec![0u32, packed, 0];
        let num = |n: u64| Record(if n == 0 { vec![2] } else { vec![4, n * 2] });
        // Functions: 0=main, 1=storeVertexOutput.f32, 2=createHandleFromHeap, 3=annotateHandle, 4=rawBufferLoad.f32, 5=cbufferLoadLegacy.f32.
        // Constants start at value 6:
        //  6..=14: i32 0, 1, 2, 3, 59, 139, 216, 218, 171
        //  15: i32 11 (RawBuffer SRV), 16: i32 0x100b (RawBuffer | IsUAV), 17: i32 8 (packed)
        //  18..=22: i8 0..=4
        //  23: float 0.0
        //  24: struct { 11, 0 } (SRV ResourceProperties)
        //  25: struct { 0x100b, 0 } (UAV ResourceProperties)
        //  26: [3 x i32] viewIdState
        // First function value = 27.
        let mut constants = vec![Record(vec![1, 1])];
        for n in [0, 1, 2, 3, 59, 139, 216, 218, 171, 11, 0x100b, 8] {
            constants.push(num(n));
        }
        constants.push(Record(vec![1, 2]));
        for n in 0..=4 {
            constants.push(num(n));
        }
        constants.extend([
            Record(vec![1, 3]),
            Record(vec![6, 0]),
            Record(vec![1, 8]),
            Record(vec![7, 15, 6]), // val 24: SRV ResourceProperties { 11, 0 }
            Record(vec![7, 16, 6]), // val 25: UAV ResourceProperties { 0x100b, 0 }
            Record(vec![1, 7]),
            Record(vec![7, 6, 17, 6]), // val 26: [3 x i32] { 0, 8, 0 }
        ]);
        let mut metadata: Vec<Node> = Vec::new();
        let mut add = |record: Vec<u64>| {
            metadata.push(Record(record));
            metadata.len() as u64
        };
        let mut list = vec![3];
        for (i, &(name, index, system, register, mask, used)) in elements.iter().enumerate() {
            let first = mask.trailing_zeros();
            let [id, index, rows, register, tag, used] = [i as u32, index, 1, register, 3, (used >> first).into()]
                .map(|n| add(vec![2, 1, 6 + u64::from(n)]));
            let [kind, columns, first] = [system.min(3), mask.count_ones(), first]
                .map(|n| add(vec![2, 2, 18 + u64::from(n)]));
            let (name, index, usage) = (add(named(1, name)), add(vec![3, index]), add(vec![3, tag, used]));
            list.push(add(vec![3, id, name, kind, kind, index, kind, rows, columns, register, first, usage]));
        }
        let list = add(list);
        let signatures = add(vec![3, 0, list, 0]);
        let (main_md, name_md) = (add(vec![2, 4, 0]), add(named(1, "main")));
        let entry = add(vec![3, main_md, name_md, signatures, 0, 0]);
        let state_value = add(vec![2, 7, 26]);
        let state_node = add(vec![3, state_value]);
        for (n, node) in [("dx.entryPoints", entry), ("dx.viewIdState", state_node)] {
            metadata.extend([named(4, n), vec![10, node - 1]].map(Record));
        }
        let mut body = vec![Record(vec![1, 1])];
        let mut next = 27u64;
        fn push_call(body: &mut Vec<Node>, next: &mut u64, ty: u64, func: u64, args: &[u64], makes: bool) -> u64 {
            let mut rec = vec![34, 0, 1 << 15, ty, *next - func];
            for &a in args {
                rec.push(*next - a);
            }
            body.push(Record(rec));
            let res = *next;
            if makes { *next += 1; }
            res
        }
        fn push_extract(body: &mut Vec<Node>, next: &mut u64, src: u64, field: u64) -> u64 {
            body.push(Record(vec![26, *next - src, field]));
            let res = *next;
            *next += 1;
            res
        }
        // (a) Live SRV rawBufferLoad -> 27=heap, 28=annotate(SRV), 29=rawBufferLoad, 30=extract
        let h_live_srv = push_call(&mut body, &mut next, 6, 2, &[13, 6, 6, 6], true); // op=218(val13), idx=0, nonUniform=0, isSamp=0
        let a_live_srv = push_call(&mut body, &mut next, 6, 3, &[12, h_live_srv, 24], true); // op=216(val12), res, SRV props(val24)
        let l_live_srv = push_call(&mut body, &mut next, 6, 4, &[11, a_live_srv, 6, 6, 18, 6], true); // op=139(val11)
        let v_live_srv = push_extract(&mut body, &mut next, l_live_srv, 0);

        // (b) Dead SRV rawBufferLoad -> MUST be eliminated (along with its heap/annotate/extract)!
        let h_dead_srv = push_call(&mut body, &mut next, 6, 2, &[13, 7, 6, 6], true);
        let a_dead_srv = push_call(&mut body, &mut next, 6, 3, &[12, h_dead_srv, 24], true);
        let l_dead_srv = push_call(&mut body, &mut next, 6, 4, &[11, a_dead_srv, 7, 6, 18, 6], true);
        let v_dead_srv = push_extract(&mut body, &mut next, l_dead_srv, 0);

        // (c) Dead UAV rawBufferLoad -> MUST be PRESERVED (IsUAV = 0x1000)!
        let h_dead_uav = push_call(&mut body, &mut next, 6, 2, &[13, 8, 6, 6], true);
        let a_dead_uav = push_call(&mut body, &mut next, 6, 3, &[12, h_dead_uav, 25], true); // UAV props(val25)
        let l_dead_uav = push_call(&mut body, &mut next, 6, 4, &[11, a_dead_uav, 8, 6, 18, 6], true);
        let v_dead_uav = push_extract(&mut body, &mut next, l_dead_uav, 0);

        // (d) Live CBV load
        let l_live_cbv = push_call(&mut body, &mut next, 6, 5, &[10, h_live_srv, 6], true); // op=59(val10)
        let v_live_cbv = push_extract(&mut body, &mut next, l_live_cbv, 0);

        // (e) Dead CBV load -> MUST be eliminated!
        let l_dead_cbv = push_call(&mut body, &mut next, 6, 5, &[10, h_live_srv, 7], true);
        let v_dead_cbv = push_extract(&mut body, &mut next, l_dead_cbv, 0);

        // Stores: element 0 (SV_Position, kept) uses v_live_srv, v_live_cbv, 23, 23;
        // element 1 (TEXCOORD0, trimmed) uses v_dead_srv, v_dead_uav, v_dead_cbv, 23.
        let vals_el0 = [v_live_srv, v_live_cbv, 23, 23];
        let vals_el1 = [v_dead_srv, v_dead_uav, v_dead_cbv, 23];
        for (el, vals) in [(6u64, vals_el0), (7u64, vals_el1)] {
            for (c, &v) in vals.iter().enumerate() {
                push_call(&mut body, &mut next, 5, 1, &[14, el, 6, 18 + c as u64, v, 6], false);
            }
        }
        body.push(Record(vec![10]));

        // Types: 0=void, 1=i32, 2=i8, 3=f32, 4=void(), 5=void(i32,i32,i32,i8,f32,i32), 6=f32(...), 7=[3 x i32], 8={i32,i32}
        let types = [
            vec![1, 9], vec![2], vec![7, 32], vec![7, 8], vec![3],
            vec![21, 0, 0], vec![21, 0, 0, 1, 1, 1, 2, 3, 1], vec![21, 0, 3, 1],
            vec![11, state.len() as u64, 1], vec![18, 0, 1, 1],
        ];
        let module = vec![
            Record(vec![1, 1]),
            Block(TYPES, types.map(Record).into()),
            Record(vec![8, 4, 0, 0, 0]), // 0: main
            Record(vec![8, 5, 0, 1, 0]), // 1: storeVertexOutput.f32
            Record(vec![8, 6, 0, 1, 0]), // 2: createHandleFromHeap
            Record(vec![8, 6, 0, 1, 0]), // 3: annotateHandle
            Record(vec![8, 6, 0, 1, 0]), // 4: rawBufferLoad.f32
            Record(vec![8, 6, 0, 1, 0]), // 5: cbufferLoadLegacy.f32
            Block(CONSTANTS, constants),
            Block(METADATA, metadata),
            Block(SYMBOLS, [
                [vec![1, 0], text("main")].concat(),
                [vec![1, 1], text("dx.op.storeVertexOutput.f32")].concat(),
                [vec![1, 2], text("dx.op.createHandleFromHeap")].concat(),
                [vec![1, 3], text("dx.op.annotateHandle")].concat(),
                [vec![1, 4], text("dx.op.rawBufferLoad.f32")].concat(),
                [vec![1, 5], text("dx.op.cbufferLoadLegacy.f32")].concat(),
            ].map(Record).into()),
            Block(FUNCTION, body),
        ];
        let mut code = Out::default();
        code.fixed(0xdec0_4342, 32);
        write(&mut code, &[Block(MODULE, module)], 2);
        let size = code.bytes.len() as u32;
        let dxil = [words(&[0xD_0066, 6 + size / 4, 0x4c49_5844, 0x106, 16, size]), code.bytes].concat();
        let (text_b, places) = names(elements, 8 + 32 * elements.len());
        let mut sig = words(&[elements.len() as u32, 8]);
        for (&(_, index, system, register, mask, used), name) in elements.iter().zip(places) {
            sig.extend(words(&[0, name, index, system, 3, register]));
            sig.extend([mask, !used & 15, 0, 0, 0, 0, 0, 0]);
        }
        sig.extend(text_b);
        let mut val = words(&[48, 0, 0, 0, 128 | 128 << 16, 0, 0]);
        val.extend([&[0; 4][..], &[0, 2, 0, 0, 2], &[0; 15]].concat());
        let (mut vtxt, vpl) = names(elements, 1);
        vtxt.insert(0, 0);
        vtxt.resize(vtxt.len().next_multiple_of(4), 0);
        val.extend([words(&[0, vtxt.len() as u32]), vtxt, words(&[1, 0, 16])].concat());
        for (&(_, _, _, register, mask, _), name) in elements.iter().zip(vpl) {
            val.extend(words(&[name, 0]));
            val.extend([1, register as u8, (mask.trailing_zeros() << 4 | mask.count_ones() | 0x40) as u8, 0, 3, 2, 0, 0]);
        }
        let mesh = whole(&[(OSG1, Cow::Borrowed(&sig)), (PSV0, Cow::Borrowed(&val)), (DXIL, Cow::Borrowed(&dxil))]);
        let trimmed = position_only(&mesh).expect("position_only with SRV + UAV loads");
        let after_c = Container::parse(&trimmed).unwrap();
        let after_osg = rows(part(&after_c, OSG1).unwrap()).unwrap();
        let after_p = Program::read(&after_c, 1, &after_osg).unwrap();
        let count_calls = |name: &str| after_p.calls.iter().filter(|c| after_p.call_name(c) == Some(name)).count();
        // RawBufferLoad: live SRV (1) + preserved dead UAV (1) = 2 (dead SRV eliminated!).
        assert_eq!(count_calls("dx.op.rawBufferLoad.f32"), 2, "dead SRV rawBufferLoad must be cut, dead UAV rawBufferLoad preserved");
        // Heap/annotate: live SRV (1) + preserved dead UAV (1) = 2 (dead SRV heap+annotate eliminated!).
        assert_eq!(count_calls("dx.op.createHandleFromHeap"), 2);
        assert_eq!(count_calls("dx.op.annotateHandle"), 2);
        // CBufferLoadLegacy: live CBV (1) only (dead CBV eliminated!).
        assert_eq!(count_calls("dx.op.cbufferLoadLegacy.f32"), 1, "dead cbufferLoadLegacy must be eliminated");
    }

    #[test]
    fn meshtrim_all_trims_same_group_pairs_and_compacts_osg1_isg1_registers() {
        // 32 components -> 2 groups; dropping only 1 unused component leaves 31 -> 3 groups?
        // Use 36 components (2 groups, 128*36*4 + 128*3 = 18816 -> 49152/18816 = 2) -> dropping 2 components leaves 34 (still 2 groups!).
        const HEAVY: [Element; 9] = [
            ("SV_Position", 0, 1, 0, 0b1111, 0b1111),
            ("TEXCOORD", 0, 0, 1, 0b1111, 0b1111),
            ("TEXCOORD", 1, 0, 2, 0b1111, 0b1111),
            ("TEXCOORD", 2, 0, 3, 0b1111, 0b1111),
            ("TEXCOORD", 3, 0, 4, 0b1111, 0b1111),
            ("NORMAL", 0, 0, 5, 0b1111, 0b1111),
            ("NORMAL", 1, 0, 6, 0b1111, 0b1111),
            ("COLOR", 0, 0, 7, 0b1111, 0b1111),
            ("COLOR", 1, 0, 8, 0b1111, 0b1111),
        ];
        // Drop COLOR0 (register 7, 4 comps) -> 32 comps, STILL 2 groups (49152 / 16768 = 2)!
        // Register 7 becomes a hole between 6 and 8 -> compacted to 0..=7 (8 vectors instead of 9)!
        let ps_elems: Vec<Element> = HEAVY.iter().enumerate().map(|(i, &(n, idx, s, r, m, u))| {
            (n, idx, s, r, m, if i == 7 { 0 } else { u })
        }).collect();
        let mesh = program(1, &HEAVY, vec![]);
        let pixel = program(0, &ps_elems, vec![]);
        // Strict mode (all_unused = false) declines because groups stays 2 -> 2.
        assert!(trimmed_with(&mesh, &pixel, ENOUGH, false).is_none());
        // LARP_PC_MESHTRIM_ALL (all_unused = true) trims the dead row and compacts registers 0..6, 8 -> 0..7!
        let [new_m, new_p] = trimmed_with(&mesh, &pixel, ENOUGH, true).unwrap();
        let m_rows = rows(part(&Container::parse(&new_m).unwrap(), OSG1).unwrap()).unwrap();
        let p_rows = rows(part(&Container::parse(&new_p).unwrap(), ISG1).unwrap()).unwrap();
        assert_eq!(m_rows.len(), 8);
        assert_eq!(m_rows.iter().map(Row::register).collect::<Vec<_>>(), (0..8).map(Some).collect::<Vec<_>>());
        assert_eq!(p_rows.iter().map(Row::register).collect::<Vec<_>>(), (0..8).map(Some).collect::<Vec<_>>());
        // PSV0 output/input vector counts shrunk from 9 -> 8.
        assert_eq!(part(&Container::parse(&new_m).unwrap(), PSV0).unwrap()[4 + 32], 8);
        assert_eq!(part(&Container::parse(&new_p).unwrap(), PSV0).unwrap()[4 + 31], 8);
        // Once trimmed, nothing further remains.
        assert!(trimmed_with(&new_m, &new_p, ENOUGH, true).is_none());
        assert_eq!(["", "1", "on", "0", "off", "false", "no"].map(asked_trim_all), [true, true, true, false, false, false, false]);
    }

    #[test]
    fn a_trimmed_pair_says_what_one_written_so_does() {
        let (mesh, pixel) = (program(1, &OUTPUTS, Vec::new()), program(0, &inputs(READ), Vec::new()));
        let pair = trimmed(&mesh, &pixel, ENOUGH).unwrap();
        // The registers stay, the columns read move together.
        let mut left = [
            ("SV_Position", 0, 1, 0, 0b1111, 0b1111),
            ("TEXCOORD", 0, 0, 1, 0b0011, 0b0011),
            ("TEXCOORD", 2, 0, 3, 0b0001, 0b0001),
            ("TEXCOORD", 3, 0, 3, 0b1000, 0b1000),
            ("NORMAL", 0, 0, 4, 0b0111, 0b0111),
            ("COLOR", 0, 0, 6, 0b0001, 0b0001),
        ];
        assert_eq!(interface(&pair[0], 1), interface(&program(1, &left, Vec::new()), 1));

        left[0].5 = 0b0011;
        let mut asked = interface(&program(0, &left, Vec::new()), 0);
        // The outputs a column goes into are those of the column it was.
        let was = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (12, 13), (15, 15), (16, 16), (17, 17), (18, 18), (24, 24)];
        let mut table = [0; 28];
        for (now, before) in was {
            table[now] = before % 16;
        }
        asked.view_state = [25, 4].into_iter().chain(table[..25].iter().map(|&n| n.into())).collect();
        asked.validation.truncate(asked.validation.len() - 4 * table.len());
        asked.validation.extend(words(&table));
        assert_eq!(interface(&pair[1], 0), asked);
        // Nothing is left to do then.
        assert!(trimmed(&pair[0], &pair[1], u32::MAX).is_none());
    }

    #[test]
    fn a_pair_stays_as_it_is() {
        let (mesh, pixel) = (program(1, &OUTPUTS, Vec::new()), program(0, &inputs(READ), Vec::new()));
        // All of it is read.
        assert!(trimmed(&mesh, &program(0, &inputs(OUTPUTS.map(|e| e.4)), Vec::new()), u32::MAX).is_none());
        // Ten groups at a time as it is.
        let small = program(1, &OUTPUTS[..2], Vec::new());
        let few = program(0, &inputs([0b0011, 0, 0, 0, 0, 0, 0, 0, 0])[..2], Vec::new());
        assert!(trimmed(&small, &few, ENOUGH).is_none());
        assert!(trimmed(&small, &few, u32::MAX).is_some());
        // A block that is not known.
        let odd = || vec![Block(18, Vec::new())];
        assert!(trimmed(&program(1, &OUTPUTS, odd()), &pixel, u32::MAX).is_none());
        assert!(trimmed(&mesh, &program(0, &inputs(READ), odd()), u32::MAX).is_none());
        // The program reads a column that its signature does not list.
        let mut hidden = pixel;
        let at = Container::parse(&hidden).unwrap().part(ISG1).unwrap().offset;
        assert_eq!(std::mem::replace(&mut hidden[at + 16 + 32 + 25], 0b0001), 0b0101);
        assert!(trimmed(&mesh, &hidden, u32::MAX).is_none());
    }

    #[test]
    fn a_value_may_lie_elsewhere_in_the_pixel_program() {
        let mesh = program(1, &OUTPUTS, Vec::new());
        let mut elsewhere = inputs(READ);
        // Another register, and the first column of its own in the place of the last beside another value.
        (elsewhere[5].3, elsewhere[4].3, elsewhere[4].4, elsewhere[4].5) = (9, 8, 0b0001, 0b0001);
        let pair = trimmed(&mesh, &program(0, &elsewhere, Vec::new()), ENOUGH).unwrap();
        let usual = trimmed(&mesh, &program(0, &inputs(READ), Vec::new()), ENOUGH).unwrap();
        assert!(pair[0] == usual[0]);
        let (one, other) = (interface(&pair[1], 0), interface(&usual[1], 0));
        assert_eq!(one.uses, other.uses);
        let of = |bytes: &[u8]| rows(part(&Container::parse(bytes).unwrap(), ISG1).unwrap()).unwrap().iter().map(|r| (r.register(), r.mask())).collect::<Vec<_>>();
        assert_eq!((of(&pair[1])[3], of(&pair[1])[4]), ((Some(8), 0b0001), (Some(9), 0b0111)));
        assert_eq!(room(&mesh, &program(0, &elsewhere, Vec::new())), room(&mesh, &program(0, &inputs(READ), Vec::new())));
    }

    #[test]
    fn what_the_program_weighs_itself_is_read_though_the_signature_is_silent() {
        let mesh = program(1, &OUTPUTS, Vec::new());
        let elements = [&inputs(READ)[..], &[("SV_Barycentrics", 0, 23, 9, 0b0111, 0b0110)]].concat();
        let said = program(0, &elements, Vec::new());
        let mut silent = said.clone();
        let at = Container::parse(&silent).unwrap().part(ISG1).unwrap().offset;
        assert_eq!(std::mem::replace(&mut silent[at + 16 + 32 + 25], 0), 0b0101);
        // (As the compiler would have marked it.)
        let mark = digest(&silent);
        silent[4..20].copy_from_slice(&mark);
        assert_eq!(room(&mesh, &silent), room(&mesh, &said));
        let [one, other] = [&said, &silent].map(|pixel| trimmed(&mesh, pixel, ENOUGH).unwrap());
        assert!(one[0] == other[0]);
        assert_eq!(interface(&one[1], 0).uses, interface(&other[1], 0).uses);
    }

    #[test]
    fn the_switch_says_which_pairs_take_part() {
        assert_eq!(["", "0", "1", " on ", "all"].map(asked), [ENOUGH, 0, ENOUGH, ENOUGH, u32::MAX]);
        assert_eq!(
            ["", "0", "off", "false", "1", " on ", "TRUE", "all"].map(asked_pack),
            [0, 0, 0, 0, ENOUGH, ENOUGH, ENOUGH, u32::MAX]
        );
    }

    #[test]
    fn groups_follow_from_what_is_declared() {
        let held = [(9, 9), (23, 4), (24, 3), (31, 3), (32, 2), (47, 2), (48, 1), (62, 1)];
        for (components, n) in held {
            assert_eq!(groups(128, 128, components), n, "{components}");
        }
    }

    #[test]
    fn abbreviated_records_are_read_and_written_whole() {
        // For the constants: code 22, then an array of seven bits each.
        let abbreviation = [(2, 4), (3, 5), (1, 1), (22, 8), (0, 1), (3, 3), (0, 1), (1, 3), (7, 5)];
        let record = [(4, 4), (3, 6), (65, 7), (0, 7), (127, 7)];
        let module = vec![
            Block(INFO, vec![Record(vec![1, CONSTANTS.into()]), Fields(abbreviation.to_vec())]),
            Block(CONSTANTS, vec![Fields(record.to_vec()), Record(vec![1, 1 << 40])]),
        ];
        let mut out = Out::default();
        out.fixed(0xdec0_4342, 32);
        write(&mut out, &[Block(MODULE, module)], 2);
        let module = Module::parse(&out.bytes).unwrap();
        let at = (0..module.items.len()).find(|&i| !module.record(i).is_empty()).unwrap();
        assert_eq!((module.record(at), module.record(at + 1)), (&[22, 65, 0, 127][..], &[1, 1 << 40][..]));
        assert_eq!(module.with(&Edits::default()).unwrap(), out.bytes);

        let edits = [(at, vec![vec![22, 1 << 33], vec![2]])].into_iter().collect();
        let new = module.with(&edits).unwrap();
        let new = Module::parse(&new).unwrap();
        let records: Vec<_> = (0..new.items.len()).map(|i| new.record(i)).filter(|r| !r.is_empty()).collect();
        assert_eq!(records, [&[22, 1 << 33][..], &[2], &[1, 1 << 40]]);
        // Cut short.
        assert!(Module::parse(&out.bytes[..out.bytes.len() - 4]).is_none());
    }

    /// Pairs of the game's programs, from the list of its pipelines: what is trimmed and how long it takes. With `LARP_TEST_MESH_PAIRS=<folder>`
    /// some of them go there, for the SDK's validator to look at.
    #[test]
    #[ignore = "needs the pack of the game's programs"]
    fn pairs_of_the_game() {
        use super::super::desc::Stage;
        use super::super::pack::{Pack, tests::real};
        let pack = Pack::open(&real()).unwrap();
        let folder = std::env::var_os("LARP_TEST_MESH_PAIRS").map(std::path::PathBuf::from);
        let list = std::fs::read_to_string(std::env::var_os("LARP_TEST_MESH_LIST").expect("lines of two hashes")).unwrap();
        let (mut asked, mut can, mut new, mut time, mut looking) = (0, 0, 0, std::time::Duration::ZERO, std::time::Duration::ZERO);
        for line in list.lines() {
            let mut hashes = line.split_whitespace().map(|h| u64::from_str_radix(h, 16).unwrap());
            let (mesh, pixel) = (hashes.next().unwrap(), hashes.next().unwrap());
            let (Some(m), Some(p)) = (pack.find(mesh, Stage::Mesh), pack.find(pixel, Stage::Pixel)) else { continue };
            asked += 1;
            let start = std::time::Instant::now();
            let may = may(&m.code, &p.code);
            looking += start.elapsed();
            if !may {
                continue;
            }
            can += 1;
            let start = std::time::Instant::now();
            let pair = trimmed(&m.code, &p.code, ENOUGH);
            time += start.elapsed();
            let Some(pair) = pair else {
                println!("not trimmed: {line}");
                continue;
            };
            new += 1;
            assert!(!super::super::values::misfit(&super::super::values::handed_on(&pair[0]).unwrap(), &super::super::values::taken(&pair[1]).unwrap(), true).is_some_and(|why| panic!("{line}: {why}")));
            if let Some(folder) = &folder {
                for (bytes, stage) in pair.iter().zip(["mesh", "pixel"]) {
                    std::fs::write(folder.join(format!("{mesh:016x}-{pixel:016x}.{stage}")), bytes).unwrap();
                }
                std::fs::write(folder.join(format!("{mesh:016x}-{pixel:016x}.said")), vertices_said(&m.code).unwrap_or_default()).unwrap();
            }
        }
        println!("{asked} pairs, {can} hold too few groups, {new} trimmed in {time:?}, looked at in {looking:?}");
    }

    fn dxil_validate(container: &[u8]) -> Result<(), String> {
        use std::ffi::c_void;
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::{GUID, HRESULT, HSTRING, s};

        const VALIDATOR: GUID = GUID::from_u128(0x8ca3e215_f728_4cf3_8cdd_88af917587a1);
        const IDXC_VALIDATOR: GUID = GUID::from_u128(0xa6e82bd2_1fd7_4826_9811_2857e797f49a);
        const IUNKNOWN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);
        const IDXC_BLOB: GUID = GUID::from_u128(0x8ba5fb08_5195_40e2_ac58_0d989c3a0102);

        type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
        type Object = *mut *const usize;
        unsafe fn method<F: Copy>(object: Object, slot: usize) -> F {
            unsafe { std::mem::transmute_copy(&*(*object).add(slot)) }
        }
        struct Held(Object);
        impl Drop for Held {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { method::<unsafe extern "system" fn(Object) -> u32>(self.0, 2)(self.0) };
                }
            }
        }
        #[repr(C)]
        struct Blob { table: &'static Table, data: *mut u8, len: usize }
        #[repr(C)]
        struct Table {
            query: unsafe extern "system" fn(*mut Blob, *const GUID, *mut *mut c_void) -> HRESULT,
            add: unsafe extern "system" fn(*mut Blob) -> u32,
            release: unsafe extern "system" fn(*mut Blob) -> u32,
            pointer: unsafe extern "system" fn(*mut Blob) -> *mut u8,
            size: unsafe extern "system" fn(*mut Blob) -> usize,
        }
        unsafe extern "system" fn query(this: *mut Blob, of: *const GUID, out: *mut *mut c_void) -> HRESULT {
            unsafe {
                let ok = *of == IUNKNOWN || *of == IDXC_BLOB;
                *out = if ok { this.cast() } else { std::ptr::null_mut() };
                if ok { HRESULT(0) } else { windows::Win32::Foundation::E_NOINTERFACE }
            }
        }
        unsafe extern "system" fn one(_: *mut Blob) -> u32 { 1 }
        unsafe extern "system" fn ptr(this: *mut Blob) -> *mut u8 { unsafe { (*this).data } }
        unsafe extern "system" fn len(this: *mut Blob) -> usize { unsafe { (*this).len } }
        static TABLE: Table = Table { query, add: one, release: one, pointer: ptr, size: len };

        static CREATE: OnceLock<Option<Create>> = OnceLock::new();
        let create = (*CREATE.get_or_init(|| {
            let kits = || {
                let all = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin").ok()?;
                all.filter_map(Result::ok).map(|e| e.path().join(r"x64\dxil.dll")).filter(|p| p.is_file()).max()
            };
            let path = std::env::var_os("LARP_DXIL").map(std::path::PathBuf::from).or_else(kits)?;
            unsafe {
                let lib = LoadLibraryW(&HSTRING::from(path.as_os_str())).ok()?;
                let f = GetProcAddress(lib, s!("DxcCreateInstance"))?;
                Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(f))
            }
        }))
        .ok_or("no dxil.dll found")?;

        let mut buf = container.to_vec();
        let mut blob = Blob { table: &TABLE, data: buf.as_mut_ptr(), len: buf.len() };
        unsafe {
            let mut validator = Held(std::ptr::null_mut());
            let hr = create(&VALIDATOR, &IDXC_VALIDATOR, (&raw mut validator.0).cast());
            if hr.is_err() || validator.0.is_null() {
                return Err(format!("create validator failed: {hr:?}"));
            }
            let mut result = Held(std::ptr::null_mut());
            let validate: unsafe extern "system" fn(Object, *mut Blob, u32, *mut Object) -> HRESULT = method(validator.0, 3);
            let hr = validate(validator.0, &raw mut blob, 1, &raw mut result.0);
            if hr.is_err() || result.0.is_null() {
                return Err(format!("Validate failed: {hr:?}"));
            }
            let mut status = HRESULT(0);
            let get_status: unsafe extern "system" fn(Object, *mut HRESULT) -> HRESULT = method(result.0, 3);
            if get_status(result.0, &raw mut status).is_ok() && status.is_ok() {
                return Ok(());
            }
            let mut msg = Held(std::ptr::null_mut());
            let get_msg: unsafe extern "system" fn(Object, *mut Object) -> HRESULT = method(result.0, 5);
            if get_msg(result.0, &raw mut msg.0).is_ok() && !msg.0.is_null() {
                let p: unsafe extern "system" fn(Object) -> *const u8 = method(msg.0, 3);
                let n: unsafe extern "system" fn(Object) -> usize = method(msg.0, 4);
                let (at, sz) = (p(msg.0), n(msg.0));
                if !at.is_null() {
                    return Err(String::from_utf8_lossy(std::slice::from_raw_parts(at, sz)).trim().to_owned());
                }
            }
            Err(format!("invalid DXIL: {status:?}"))
        }
    }

    #[test]
    fn meshtrim_v2_real_pack_dxil_and_d3d12_pso_sweep() {
        use super::super::desc::Stage;
        use super::super::pack::Pack;
        use super::super::{rootsig, testgpu::Gpu};
        use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

        let Some(pack_path) = std::env::var_os("TEQUILA_TEST_PACK").map(std::path::PathBuf::from).filter(|p| p.is_file()) else {
            return;
        };
        let pack = Pack::open(&pack_path).unwrap();
        let gpu = Gpu::get();

        let make_pso = |rs_bytes: &[u8], ms: &[u8], ps: Option<&[u8]>, rt_formats: &[DXGI_FORMAT]| -> Result<(), String> {
            let Some(gpu) = &gpu else { return Ok(()) };
            let device: ID3D12Device2 = windows::core::Interface::cast(&gpu.device)
                .map_err(|e| format!("cast ID3D12Device2: {e}"))?;
            let rsig: ID3D12RootSignature = unsafe {
                device.CreateRootSignature(0, rs_bytes).map_err(|e| format!("CreateRootSignature: {e}"))?
            };
            let mut buf: Vec<usize> = Vec::new();
            fn push<T>(buf: &mut Vec<usize>, kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, val: &T) {
                let start = buf.len() * std::mem::size_of::<usize>();
                let val_off = (start + 4).next_multiple_of(std::mem::align_of::<T>());
                let end = (val_off + std::mem::size_of::<T>()).next_multiple_of(std::mem::size_of::<usize>());
                buf.resize(end / std::mem::size_of::<usize>(), 0);
                let raw = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), end) };
                raw[start..start + 4].copy_from_slice(&kind.0.to_le_bytes());
                let bytes = unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) };
                raw[val_off..val_off + bytes.len()].copy_from_slice(bytes);
            }
            let rs_raw = windows::core::Interface::as_raw(&rsig);
            push(&mut buf, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs_raw);
            let ms_bc = D3D12_SHADER_BYTECODE { pShaderBytecode: ms.as_ptr().cast(), BytecodeLength: ms.len() };
            push(&mut buf, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, &ms_bc);
            if let Some(ps) = ps {
                let ps_bc = D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() };
                push(&mut buf, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps_bc);
            }
            let mut rt = D3D12_RT_FORMAT_ARRAY::default();
            rt.NumRenderTargets = rt_formats.len().min(8) as u32;
            for (i, &fmt) in rt_formats.iter().take(8).enumerate() {
                rt.RTFormats[i] = fmt;
            }
            push(&mut buf, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
            let ds = DXGI_FORMAT_D32_FLOAT;
            push(&mut buf, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &ds);
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: buf.len() * std::mem::size_of::<usize>(),
                pPipelineStateSubobjectStream: buf.as_mut_ptr().cast(),
            };
            let _pso: ID3D12PipelineState = unsafe {
                device.CreatePipelineState(&desc).map_err(|e| {
                    let complaints = gpu.complaints();
                    format!("CreatePipelineState: {e}; complaints={complaints:?}")
                })?
            };
            Ok(())
        };

        // 1. Key MS+PS pairs: both previously shader_opt-blocked pairs and same-group LARP_PC_MESHTRIM_ALL pairs.
        let key_pairs: &[(u64, u64, &str)] = &[
            (0xadc5_c689_b055_2cc2, 0x64ea_0f34_28db_6a24, "adc5c689+64ea0f34 (foliage builtin)"),
            (0x89a6_2261_7919_c92a, 0x6539_386a_badf_88c7, "89a62261+6539386a (foliage bones builtin)"),
            (0xb7a8_1f5b_96f4_ca93, 0x43e2_4028_d4a1_faef, "b7a81f5b+43e24028 (builtin)"),
            (0xfe66_0f2d_6d57_de76, 0xb0e2_93b1_b8fa_5a77, "fe660f2d+b0e293b1 (local_consts+att)"),
            (0xba8d_52f4_ea1a_1bac, 0xb375_6505_5f2f_7d3b, "ba8d52f4+b3756505 (rigid builtin)"),
            (0x0a2e_a81c_a59d_6510, 0x19ac_d330_dacc_8f32, "0a2ea81c+19acd330 (vehicle same-group)"),
            (0x29f7_805f_fefc_2e63, 0x19ac_d330_dacc_8f32, "29f7805f+19acd330 (vehicle same-group)"),
            (0xdf4b_2c77_98c1_4c90, 0xd9fc_b8a4_425f_c59b, "df4b2c77+d9fcb8a4 (plants)"),
            (0x7923_14ea_e4f7_da77, 0x7bde_fdfd_e461_f6e3, "792314ea+7bdefdfd (same-group)"),
            (0xda22_b2ad_fd4f_76d3, 0xd4f7_cbbb_f181_e452, "da22b2ad+d4f7cbbb (road same-group)"),
            (0x4ee6_e34d_8e00_8c63, 0xa0f0_a3c9_7bd2_074d, "4ee6e34d+a0f0a3c9 (ped same-group)"),
        ];

        let count_insts = |p: &Program| -> usize {
            p.body.clone()
                .filter(|&i| p.module.items[i].block == FUNCTION)
                .filter(|&i| !matches!(p.module.record(i), [] | [1 | 33 | 35, ..]))
                .count()
        };

        let mut pair_trimmed = 0usize;
        let mut pair_inst_saved = 0usize;
        for &(mh, ph, label) in key_pairs {
            let (Some(m), Some(p)) = (pack.find(mh, Stage::Mesh), pack.find(ph, Stage::Pixel)) else {
                println!("SKIP missing {label}");
                continue;
            };
            let orig_c = Container::parse(&m.code).unwrap();
            let orig_osg = rows(part(&orig_c, OSG1).unwrap()).unwrap();
            let orig_comps: u32 = orig_osg.iter().map(|r| r.mask().count_ones()).sum();
            let orig_vecs = part(&orig_c, PSV0).unwrap()[4 + 32];
            let orig_prog = Program::read(&orig_c, 1, &orig_osg).unwrap();
            let orig_insts = count_insts(&orig_prog);
            let orig_calls = orig_prog.calls.len();
            let strict = trimmed_with(&m.code, &p.code, ENOUGH, false).is_some();
            let Some([tm, tp]) = trimmed_with(&m.code, &p.code, ENOUGH, true) else {
                println!("NO-TRIM {label}: comps={orig_comps} vecs={orig_vecs}");
                continue;
            };
            pair_trimmed += 1;
            let new_c = Container::parse(&tm).unwrap();
            let new_osg = rows(part(&new_c, OSG1).unwrap()).unwrap();
            let new_comps: u32 = new_osg.iter().map(|r| r.mask().count_ones()).sum();
            let new_vecs = part(&new_c, PSV0).unwrap()[4 + 32];
            let new_prog = Program::read(&new_c, 1, &new_osg).unwrap();
            let new_insts = count_insts(&new_prog);
            let new_calls = new_prog.calls.len();
            let dropped_stores = orig_prog.uses.len() - new_prog.uses.len();
            let extra_insts_cut = (orig_insts - new_insts).saturating_sub(dropped_stores);
            if extra_insts_cut > 0 { pair_inst_saved += 1; }
            println!(
                "PAIR {label}: strict={strict} comps {orig_comps}->{new_comps} vecs {orig_vecs}->{new_vecs} insts {orig_insts}->{new_insts} (stores=-{dropped_stores}, opt=-{extra_insts_cut}) calls {orig_calls}->{new_calls}"
            );
            dxil_validate(&tm).unwrap_or_else(|e| panic!("dxil.dll rejected MS {label}: {e}"));
            dxil_validate(&tp).unwrap_or_else(|e| panic!("dxil.dll rejected PS {label}: {e}"));
            assert!(
                super::super::values::misfit(
                    &super::super::values::handed_on(&tm).unwrap(),
                    &super::super::values::taken(&tp).unwrap(),
                    true
                ).is_none(),
                "interface misfit on {label}"
            );
            let rs = rootsig::build(&[(Stage::Mesh, &m.bindings), (Stage::Pixel, &p.bindings)], false).unwrap();
            let ps_osg = rows(part(&Container::parse(&tp).unwrap(), OSG1).unwrap()).unwrap();
            let mut rt_formats = Vec::new();
            for row in &ps_osg {
                if row.name.eq_ignore_ascii_case(b"SV_Target") {
                    let slot = row.index() as usize;
                    if rt_formats.len() <= slot {
                        rt_formats.resize(slot + 1, DXGI_FORMAT_R8G8B8A8_UNORM);
                    }
                    rt_formats[slot] = match row.mask().count_ones() {
                        1 => DXGI_FORMAT_R16_FLOAT,
                        2 => DXGI_FORMAT_R16G16_FLOAT,
                        _ => DXGI_FORMAT_R8G8B8A8_UNORM,
                    };
                }
            }
            make_pso(&rs.bytes, &tm, Some(&tp), &rt_formats)
                .unwrap_or_else(|e| panic!("D3D12 PSO creation refused {label}: {e}"));
        }
        assert!(pair_trimmed >= 8, "expected at least 8 key pairs trimmed, got {pair_trimmed}");
        assert!(pair_inst_saved >= 4, "expected shader_opt to eliminate extra instructions on >= 4 key pairs, got {pair_inst_saved}");

        // 2. Depth-only position_only sweep: all 5 embedded BUILTIN_NATIVE depth meshes (both embedded DXIL & pack form-0) + pack stock meshes.
        let embedded_depth: &[(u64, &[u8])] = &[
            (0x9b33_0a4c_15bc_3e97, include_bytes!("../../shaders/native_overrides/9b330a4c15bc3e97.mesh.dxil")),
            (0x8ded_0d53_f8c5_1e1f, include_bytes!("../../shaders/native_overrides/8ded0d53f8c51e1f.mesh.dxil")),
            (0xeea2_1ef2_9543_7d8e, include_bytes!("../../shaders/native_overrides/eea21ef295437d8e.mesh.dxil")),
            (0x5515_7e53_6826_fe12, include_bytes!("../../shaders/native_overrides/55157e536826fe12.mesh.dxil")),
            (0xe8ac_ddeb_40f1_4cdf, include_bytes!("../../shaders/native_overrides/e8acddeb40f14cdf.mesh.dxil")),
        ];
        for &(mh, embedded_dxil) in embedded_depth {
            let m = pack.program(mh, Stage::Mesh).unwrap();
            // On older packs where form 0 is a `shaders/replace` build (e.g. 9b330a4c in v082_good.pack),
            // the embedded BUILTIN_NATIVE shader matches form 82 (TITLES) bindings.
            let builtin_bindings = pack
                .form(mh, Stage::Mesh, super::super::pack::TITLES)
                .map(|t| t.bindings)
                .unwrap_or_else(|| m.bindings.clone());
            for (tag, code, bindings) in [("BUILTIN", embedded_dxil, &builtin_bindings), ("PACK", &*m.code, &m.bindings)] {
                let orig_c = Container::parse(code).unwrap();
                let orig_osg = rows(part(&orig_c, OSG1).unwrap()).unwrap();
                let orig_prog = Program::read(&orig_c, 1, &orig_osg).unwrap();
                let orig_insts = count_insts(&orig_prog);
                let pos = position_only(code).unwrap_or_else(|| panic!("position_only failed on {tag} {mh:016x}"));
                let new_c = Container::parse(&pos).unwrap();
                let new_osg = rows(part(&new_c, OSG1).unwrap()).unwrap();
                let new_prog = Program::read(&new_c, 1, &new_osg).unwrap();
                let new_insts = count_insts(&new_prog);
                println!(
                    "DEPTH-{tag} {mh:016x}: insts {orig_insts}->{new_insts} (-{}) calls {}->{}",
                    orig_insts - new_insts, orig_prog.calls.len(), new_prog.calls.len()
                );
                assert!(new_insts < orig_insts, "expected position_only + shader_opt to reduce insts on {tag} {mh:016x}");
                dxil_validate(&pos).unwrap_or_else(|e| panic!("dxil.dll rejected depth-only {tag} {mh:016x}: {e}"));
                let rs = rootsig::build(&[(Stage::Mesh, bindings)], false).unwrap();
                make_pso(&rs.bytes, &pos, None, &[])
                    .unwrap_or_else(|e| panic!("D3D12 depth PSO refused {tag} {mh:016x}: {e}"));
            }
        }

        // Sweep first 150 stock depth-only eligible meshes across the entire pack.
        let mut stock_depth_ok = 0usize;
        let mut stock_depth_pso = 0usize;
        for (mh, stage) in pack.programs() {
            if stage != Stage::Mesh || embedded_depth.iter().any(|&(h, _)| h == mh) {
                continue;
            }
            let Ok(m) = pack.program(mh, Stage::Mesh) else { continue };
            let Some(pos) = position_only(&m.code) else { continue };
            dxil_validate(&pos).unwrap_or_else(|e| panic!("dxil.dll rejected pack depth-only {mh:016x}: {e}"));
            stock_depth_ok += 1;
            if stock_depth_pso < 25 {
                let rs = rootsig::build(&[(Stage::Mesh, &m.bindings)], false).unwrap();
                make_pso(&rs.bytes, &pos, None, &[])
                    .unwrap_or_else(|e| panic!("D3D12 depth PSO refused pack {mh:016x}: {e}"));
                stock_depth_pso += 1;
            }
            if stock_depth_ok >= 150 {
                break;
            }
        }
        println!("DEPTH-STOCK sweep: {stock_depth_ok} dxil.dll validated, {stock_depth_pso} D3D12 PSOs created, 0 refused");
        assert!(stock_depth_ok >= 50, "expected >= 50 pack depth-only meshes, got {stock_depth_ok}");
        if let Some(gpu) = &gpu {
            let complaints = gpu.complaints();
            assert!(complaints.is_empty(), "D3D12 debug complaints: {complaints:?}");
        }
    }
}
