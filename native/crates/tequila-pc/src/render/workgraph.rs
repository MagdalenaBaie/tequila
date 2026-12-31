//! The classified gathers as one work graph (Direct3D 12 work graphs, Shader Model 6.8).
//!
//! The title gathers the light of its fog with one compute program for each class of tile: 32 of them, each an indirect dispatch of its
//! own, one behind the other. In most frames a few classes have nearly all the tiles and the others none, and the card still starts and
//! ends every one of them. A work graph has the card itself look at the 32 numbers of groups and run the classes that have any, as one
//! dispatch: `shaders/programs/wg_gather_classified_launcher.hlsl` has the two nodes of ours that do that, and the nodes of the classes are
//! the programs themselves.
//!
//! **Nothing of the title's is in the executable.** When the game starts, the 32 programs are read from the player's own pack, as the
//! pipelines read them, and each is made a node in memory ([`super::super::meshtrim::workgraph_dxil`]). Microsoft's validator (`dxil.dll`)
//! looks at every one and signs it before the driver sees it. A node binds what its program binds: its local root signature is the
//! program's own root signature without the table all programs share, which the graph has once, so the recorder puts a class's arguments
//! together exactly as for its dispatch ([`Recorder::stage`]) and writes them into the class's row of a table instead of setting them.
//!
//! **Where it runs.** On a card of its own with 6 GB and more whose driver has work graphs (`D3D12_WORK_GRAPHS_TIER_1_0`), where
//! `dxil.dll` is found (beside the program, where Windows looks for libraries, or in a Windows SDK; `LARP_DXIL` names another), the pack
//! has all 32 programs and every one of them comes out valid. Anywhere else, and with `LARP_PC_WORKGRAPH=0`, the 32 dispatches go one by
//! one as before; so does a single one of them whenever anything about it is not as it was when the graph was made.
//!
//! **Order.** Dispatches of the classes that follow each other in a list wait here and go to the card together
//! ([`Recorder::gather`], [`Recorder::run_nodes`]). They go before anything else is recorded: before the next list is begun for
//! ([`Recorder::begin`]), before a barrier of the engine's is taken in ([`Recorder::drain_barriers`]), and at a list's end.
//!
//! The graph keeps 7.44 MiB of the card's memory for its records, once for all lists; the first use in a list starts it anew
//! (`D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE`), later ones in the same list go on in it.

use std::mem::{ManuallyDrop, size_of, size_of_val};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
use windows::core::{HSTRING, Interface, PCWSTR};

use super::super::desc::Stage;
use super::super::meshtrim::workgraph_dxil::{self, Node};
use super::super::pack::Pack;
use super::super::plan::{Plan, Source};
use super::super::{card, dlss_inputs, rootsig};
use super::{Pipe, Recorder, Renderer, SYSTEM, Set, SlotTable, clock, get, listing, prove, raw};
use crate::d3d::err;

/// The classes.
const CLASSES: usize = 32;
/// The compute program of each class, as the title numbers them.
const PROGRAMS: [u64; CLASSES] = [
    0xc7fe_ccae_4e01_e454, 0xbc6c_a78d_5425_c179, 0x8bbc_bda6_008e_aa37, 0x915e_d81e_a580_a276, 0x7c14_19b5_888b_6d38, 0x2862_e80a_e0bf_bd1f,
    0xdf3a_ef23_e6df_0b24, 0x90f6_6a7c_e8cd_6085, 0x0184_869d_6e47_e5fa, 0xbba9_0b2f_0ff2_eada, 0xce30_cb33_0ef3_4306, 0x919b_afe0_17d5_9512,
    0xb493_9788_e50c_1ed7, 0x9c66_37ef_8c1f_1d96, 0xb307_7d23_eaff_71b8, 0x037b_a4fa_5aec_bf89, 0x84ea_fa50_504b_c9ef, 0x8a7b_6807_6089_f7a8,
    0x776d_835d_a5ff_a646, 0x87df_9971_1607_dd60, 0x85f8_e9ab_a7fd_e2a6, 0xdb18_772f_ff8e_2c62, 0x481d_8caa_494c_661c, 0xa764_02b7_1586_13cf,
    0xdd1a_1a81_67ae_636e, 0x26cf_79a8_14c4_a7c8, 0xe500_8781_a83e_9e6d, 0x5d31_643f_fcd8_4085, 0xc331_4946_6b53_52ed, 0x756f_a3f4_e4b4_e935,
    0xede5_9e0c_382b_d4d9, 0x0a4e_ca09_cad1_51c0,
];

/// The two nodes of ours and the root signature all nodes share (`shaders/programs/wg_gather_classified_launcher.hlsl`).
const LAUNCHER: &[u8] = include_bytes!("../../shaders/programs/wg_gather_classified_launcher.dxil");
const GRAPH: &str = "GatherClassifiedGraph";
const SHARED: &str = "GatherClassifiedGRS";
const ENTRY: &str = "GatherLauncher";
/// The array the classes' nodes stand in.
const ARRAY: &str = "GatherClass";
/// The register space of the samplers that stand in the nodes' local root signatures: one place for each that differs.
const SAMPLERS: u32 = 10;
/// What is kept for this graph's records at least, and the bounds on the cap: one 128th of the card's own memory, as drivers size the
/// records by the card's execution units (7.4 MiB on RTX 3070, 37.9 MiB on RTX 5080), while [`Backing::new`] allocates only what is asked.
const MEMORY: u64 = 7_798_784;
const LEAST_RECORD_CAP: u64 = 32 << 20;
const DEFAULT_RECORD_CAP: u64 = 64 << 20;
const MOST_RECORD_CAP: u64 = 256 << 20;
/// A card has so much memory of its own at least: one of 6 GB says a little less.
const CARD: u64 = 11 << 29;
/// What the clock calls the batch.
const NAME: &str = "the classified gathers as a work graph";
const MARK: u64 = 0x5747_4741_5448_4552;

/// The most memory a graph may ask for its records on a card with `card_memory` bytes of dedicated memory.
fn most_memory_for(card_memory: u64) -> u64 {
    (card_memory >> 7).clamp(LEAST_RECORD_CAP, MOST_RECORD_CAP)
}

/// The bytes of dedicated memory of `device`'s card: the renderer's chosen card, or what DXGI says for `device` (tests without `card::make`).
fn device_memory(device: &ID3D12Device) -> Option<u64> {
    if let Some(chosen) = card::get() {
        return Some(chosen.memory);
    }
    // SAFETY: plain DXGI queries on the device's own adapter LUID.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).ok()?;
        Some(adapter.GetDesc1().ok()?.DedicatedVideoMemory as u64)
    }
}

fn most_memory(device: &ID3D12Device) -> u64 {
    device_memory(device).map_or(DEFAULT_RECORD_CAP, most_memory_for)
}

fn class(hash: u64) -> Option<usize> {
    PROGRAMS.iter().position(|&of| of == hash)
}

/// `LARP_PC_WORKGRAPH=0`: the classes go one by one, whatever the card can do.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| dlss_inputs::says("LARP_PC_WORKGRAPH"))
}

/// Whether the card is one this is for: the reason where it is not.
fn fits(device: &ID3D12Device) -> Result<(), String> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS21::default();
    // SAFETY: a plain query into a structure of the size given.
    let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, (&raw mut options).cast(), size_of_val(&options) as u32) };
    if asked.is_err() || options.WorkGraphsTier.0 < D3D12_WORK_GRAPHS_TIER_1_0.0 {
        return Err("the card's driver has no work graphs".into());
    }
    // The device makes state objects and root signatures out of libraries, and its lists dispatch graphs.
    let lists = || {
        // SAFETY: an allocator and a list of our own, which goes as it came.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            let _ = list.Close();
            list.cast::<ID3D12GraphicsCommandList10>().ok()
        }
    };
    if device.cast::<ID3D12Device14>().is_err() || lists().is_none() {
        return Err("this Direct3D has no work graphs".into());
    }
    Ok(())
}

/// The same of the player's card as the renderer has chosen it: memory of its own, and enough of it.
fn card_fits() -> Result<(), String> {
    let Some(card) = card::get() else { return Err("no card".into()) };
    if card::is_uma() {
        return Err("the card shares the processor's memory".into());
    }
    if card.memory < CARD {
        return Err(format!("a card of {} MiB", card.memory >> 20));
    }
    Ok(())
}

/// Microsoft's validator of DXIL (`dxil.dll`, `IDxcValidator`): it checks a container and signs it.
mod validator {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{GUID, HRESULT, HSTRING, s};

    const VALIDATOR: GUID = GUID::from_u128(0x8ca3e215_f728_4cf3_8cdd_88af917587a1);
    const IDXC_VALIDATOR: GUID = GUID::from_u128(0xa6e82bd2_1fd7_4826_9811_2857e797f49a);
    const IUNKNOWN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);
    const IDXC_BLOB: GUID = GUID::from_u128(0x8ba5fb08_5195_40e2_ac58_0d989c3a0102);
    /// `DxcValidatorFlags_InPlaceEdit`: the container given is the one that is signed.
    const IN_PLACE: u32 = 1;

    type Create = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
    /// An object of COM: a pointer to its table of functions.
    type Object = *mut *const usize;

    /// The function at `slot` of an object's table.
    unsafe fn method<F: Copy>(object: Object, slot: usize) -> F {
        // SAFETY: the caller names a slot of the object's interface, and the type of what stands there.
        unsafe { std::mem::transmute_copy(&*(*object).add(slot)) }
    }

    /// An object that is given back when this goes.
    struct Held(Object);

    impl Drop for Held {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: an object we hold once; the third function of every one gives it back.
                unsafe { method::<unsafe extern "system" fn(Object) -> u32>(self.0, 2)(self.0) };
            }
        }
    }

    /// Bytes of ours as an `IDxcBlob`, for as long as a call lasts.
    #[repr(C)]
    struct Blob {
        table: &'static Table,
        data: *mut u8,
        len: usize,
    }

    #[repr(C)]
    struct Table {
        query: unsafe extern "system" fn(*mut Blob, *const GUID, *mut *mut c_void) -> HRESULT,
        add: unsafe extern "system" fn(*mut Blob) -> u32,
        release: unsafe extern "system" fn(*mut Blob) -> u32,
        pointer: unsafe extern "system" fn(*mut Blob) -> *mut u8,
        size: unsafe extern "system" fn(*mut Blob) -> usize,
    }

    unsafe extern "system" fn query(this: *mut Blob, of: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: the validator's pointers, as COM has them.
        unsafe {
            let known = *of == IUNKNOWN || *of == IDXC_BLOB;
            *out = if known { this.cast() } else { std::ptr::null_mut() };
            if known { HRESULT(0) } else { windows::Win32::Foundation::E_NOINTERFACE }
        }
    }
    /// (It lives on the caller's stack: nobody counts it.)
    unsafe extern "system" fn counted(_: *mut Blob) -> u32 {
        1
    }
    unsafe extern "system" fn pointer(this: *mut Blob) -> *mut u8 {
        // SAFETY: our blob.
        unsafe { (*this).data }
    }
    unsafe extern "system" fn size(this: *mut Blob) -> usize {
        // SAFETY: our blob.
        unsafe { (*this).len }
    }
    static TABLE: Table = Table { query, add: counted, release: counted, pointer, size };

    /// `DxcCreateInstance` of the library, which stays for good once it is found. `LARP_DXIL` names the file; else it is looked for as
    /// Windows looks for any library (beside the program first), then in the newest Windows SDK.
    fn create() -> Option<Create> {
        static CREATE: OnceLock<Option<Create>> = OnceLock::new();
        *CREATE.get_or_init(|| {
            let named = std::env::var_os("LARP_DXIL").map(PathBuf::from);
            let kits = || {
                let all = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin").ok()?;
                all.filter_map(Result::ok).map(|e| e.path().join(r"x64\dxil.dll")).filter(|p| p.is_file()).max()
            };
            let load = |path: PathBuf| {
                // SAFETY: plain calls; the library is never let go of, so what it gives stays good.
                unsafe {
                    let library = LoadLibraryW(&HSTRING::from(path.as_os_str())).ok()?;
                    let create = GetProcAddress(library, s!("DxcCreateInstance"))?;
                    Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(create))
                }
            };
            match named {
                Some(path) => load(path),
                None => load("dxil.dll".into()).or_else(|| load(kits()?)),
            }
        })
    }

    pub(super) fn found() -> bool {
        create().is_some()
    }

    /// Checks `container` and signs it in place. The validator's words where it is not valid.
    pub(super) fn sign(container: &mut [u8]) -> Result<(), String> {
        let create = create().ok_or("no dxil.dll")?;
        let mut blob = Blob { table: &TABLE, data: container.as_mut_ptr(), len: container.len() };
        // SAFETY: `IDxcValidator::Validate` is the fourth function of its table; of its result the fourth says how it went and the sixth
        // gives the words, a blob whose fourth and fifth are its bytes and their number. Every object is given back when it goes.
        unsafe {
            let mut validator = Held(std::ptr::null_mut());
            let made = create(&VALIDATOR, &IDXC_VALIDATOR, (&raw mut validator.0).cast());
            if made.is_err() || validator.0.is_null() {
                return Err(format!("no validator in dxil.dll: {made:?}"));
            }
            let mut result = Held(std::ptr::null_mut());
            let validate: unsafe extern "system" fn(Object, *mut Blob, u32, *mut Object) -> HRESULT = method(validator.0, 3);
            let ran = validate(validator.0, &raw mut blob, IN_PLACE, &raw mut result.0);
            if ran.is_err() || result.0.is_null() {
                return Err(format!("the validator did not run: {ran:?}"));
            }
            let mut status = HRESULT(0);
            let get_status: unsafe extern "system" fn(Object, *mut HRESULT) -> HRESULT = method(result.0, 3);
            if get_status(result.0, &raw mut status).is_ok() && status.is_ok() {
                return Ok(());
            }
            let mut words = Held(std::ptr::null_mut());
            let get_words: unsafe extern "system" fn(Object, *mut Object) -> HRESULT = method(result.0, 5);
            if get_words(result.0, &raw mut words.0).is_err() || words.0.is_null() {
                return Err(format!("not valid: {status:?}"));
            }
            let (at, len): (unsafe extern "system" fn(Object) -> *const u8, unsafe extern "system" fn(Object) -> usize) = (method(words.0, 3), method(words.0, 4));
            let (at, len) = (at(words.0), len(words.0));
            let text = if at.is_null() { &[][..] } else { std::slice::from_raw_parts(at, len) };
            Err(String::from_utf8_lossy(text).trim_end_matches(['\0', '\n']).replace('\n', " "))
        }
    }
}

/// A sampler of a root signature, without its register: two that are the same are one in a state object.
type Sampler = [u32; 10];

/// How a class's local root arguments lie in its row of the table: its words where it has them as root constants (and how many), then an
/// address or a table's handle for each other parameter, each on eight bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    words: Option<(u32, u32)>,
    /// The parameters, and of each where it lies in the row (`None`: the words).
    places: Vec<Option<u32>>,
    bytes: u32,
}

/// A class's local root signature: the root signature of its program without the shared table, which the graph has; its samplers at their
/// places in the state object. What comes back besides: how its arguments lie, and where each sampler went (space and register).
fn local(signature: &rootsig::Signature, palette: &mut Vec<Sampler>) -> Result<(Vec<u8>, Row, Vec<(u32, u32)>), String> {
    let plan = &signature.plan;
    let mut reader: Option<ID3D12VersionedRootSignatureDeserializer> = None;
    // SAFETY: the bytes and the reader outlive the description read from them; the unions' members are those the types name; what the new
    // description points at lives until it is written.
    unsafe {
        D3D12CreateVersionedRootSignatureDeserializer(signature.bytes.as_ptr().cast(), signature.bytes.len(), &ID3D12VersionedRootSignatureDeserializer::IID, (&raw mut reader).cast())
            .map_err(err("a root signature that does not read"))?;
        let reader = reader.ok_or("no reader of root signatures")?;
        let desc = &(*reader.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1).map_err(err("a root signature of another version"))?).Anonymous.Desc_1_1;
        let parameters = if desc.NumParameters == 0 { &[][..] } else { std::slice::from_raw_parts(desc.pParameters, desc.NumParameters as usize) };
        let samplers = if desc.NumStaticSamplers == 0 { &[][..] } else { std::slice::from_raw_parts(desc.pStaticSamplers, desc.NumStaticSamplers as usize) };
        // The shared table is the last parameter where there is one: all in front of it are the class's own.
        let own = match (plan.system, plan.reno4) {
            (_, Some(_)) => return Err("a program with constants of the display's".into()),
            (Some(system), None) if system as usize + 1 == parameters.len() => system as usize,
            (None, None) => parameters.len(),
            _ => return Err("the shared table is not the last parameter".into()),
        };
        let (mut row, mut at) = (Row { words: None, places: Vec::with_capacity(own), bytes: 0 }, 0u32);
        for (n, p) in parameters[..own].iter().enumerate() {
            if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS {
                if row.words.is_some() {
                    return Err("two blocks of root constants".into());
                }
                at = at.next_multiple_of(8);
                row.words = Some((n as u32, at));
                row.places.push(None);
                at += 4 * p.Anonymous.Constants.Num32BitValues;
            } else {
                at = at.next_multiple_of(8);
                row.places.push(Some(at));
                at += 8;
            }
        }
        row.bytes = at;
        // Each sampler takes the first place of one like it that no other of this program has taken.
        let mut places = vec![(SAMPLERS, 0); samplers.len()];
        let mut taken: Vec<usize> = Vec::with_capacity(samplers.len());
        let mut moved = Vec::with_capacity(samplers.len());
        for s in samplers {
            let key: Sampler = [
                s.Filter.0 as u32, s.AddressU.0 as u32, s.AddressV.0 as u32, s.AddressW.0 as u32, s.MipLODBias.to_bits(), s.MaxAnisotropy,
                s.ComparisonFunc.0 as u32, s.BorderColor.0 as u32, s.MinLOD.to_bits(), s.MaxLOD.to_bits(),
            ];
            let place = (0..palette.len()).find(|&n| palette[n] == key && !taken.contains(&n)).unwrap_or_else(|| {
                palette.push(key);
                palette.len() - 1
            });
            taken.push(place);
            *places.get_mut(s.ShaderRegister as usize).filter(|_| s.RegisterSpace == 0).ok_or("a sampler at a register this does not know")? = (SAMPLERS, place as u32);
            moved.push(D3D12_STATIC_SAMPLER_DESC { ShaderRegister: place as u32, RegisterSpace: SAMPLERS, ..*s });
        }
        let new = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: own as u32,
                    pParameters: parameters.as_ptr(),
                    NumStaticSamplers: moved.len() as u32,
                    pStaticSamplers: moved.as_ptr(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE,
                },
            },
        };
        let (mut blob, mut why): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        let bytes = |blob: &ID3DBlob| std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec();
        match D3D12SerializeVersionedRootSignature(&new, &mut blob, Some(&mut why)) {
            Ok(()) => Ok((blob.as_ref().map(bytes).ok_or("a local root signature of no bytes")?, row, places)),
            Err(e) => Err(format!("no local root signature: {e} {}", why.map_or(String::new(), |b| String::from_utf8_lossy(&bytes(&b)).trim_end_matches(['\0', '\n']).to_owned()))),
        }
    }
}

/// A class as a node: its library, valid and signed, its local root signature, and what its arguments are and how they lie.
struct Leaf {
    export: String,
    code: Vec<u8>,
    signature: Vec<u8>,
    plan: Plan,
    row: Row,
}

/// The 32 nodes out of the pack's programs. Nothing here asks the card.
fn leaves(pack: &Pack) -> Result<Vec<Leaf>, String> {
    if !pack.stable() {
        return Err("programs of a folder run in the place of the pack's".into());
    }
    if !validator::found() {
        return Err("no dxil.dll to check the nodes with".into());
    }
    let mut palette = Vec::new();
    let mut all = Vec::with_capacity(CLASSES);
    for (index, &hash) in PROGRAMS.iter().enumerate() {
        let program = pack.program(hash, Stage::Compute)?;
        let signature = rootsig::build(&[(Stage::Compute, &program.bindings)], false)?;
        let [stage] = &signature.plan.stages[..] else { return Err("a compute program of more stages than one".into()) };
        // (A word of the lamps' is made with the list in hand, and one nobody knows is not made at all.)
        if stage.words.as_ref().is_some_and(|w| w.from.iter().any(|(_, from)| matches!(from, Source::Lamps(_) | Source::Other(_)))) {
            return Err(format!("program {hash:016x} is told words a node is not"));
        }
        let (local, row, samplers) = local(&signature, &mut palette).map_err(|why| format!("program {hash:016x}: {why}"))?;
        let export = format!("{ARRAY}_{index}");
        let mut code = workgraph_dxil::node(&program.code, &Node { export: &export, array: ARRAY, index: index as u32, samplers: &samplers })?;
        validator::sign(&mut code).map_err(|why| format!("{export} ({hash:016x}) is not valid: {why}"))?;
        all.push(Leaf { export, code, signature: local, plan: signature.plan, row });
    }
    Ok(all)
}

/// The memory a graph keeps its records in: one buffer of the card's for all lists.
struct Backing {
    resource: ID3D12Resource,
    va: u64,
}

impl Backing {
    fn new(device: &ID3D12Device, bytes: u64) -> windows::core::Result<Self> {
        let bytes = bytes.max(MEMORY).next_multiple_of(64 << 10);
        if bytes > most_memory(device) {
            return Err(E_OUTOFMEMORY.into());
        }
        let device: ID3D12Device10 = device.cast()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: a plain creation. (Nothing reads it before a graph has started in it: no nought need be written.)
        unsafe { device.CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, None, &mut resource)? };
        let resource = resource.ok_or(E_FAIL)?;
        // SAFETY: a buffer has an address.
        let va = unsafe { resource.GetGPUVirtualAddress() };
        Ok(Self { resource, va })
    }
}

/// The graph, linked.
pub(super) struct Graph {
    /// (Kept: the program's identity lives in it.)
    _state: ID3D12StateObject,
    signature: ID3D12RootSignature,
    _locals: Vec<ID3D12RootSignature>,
    program: D3D12_PROGRAM_IDENTIFIER,
    memory: u64,
    entry: u32,
    nodes: u32,
    /// The bytes of a row of the table of local root arguments.
    stride: u32,
    /// Plan and row of each class.
    classes: Vec<(Plan, Row)>,
    backing: OnceLock<Option<Backing>>,
}

// SAFETY: objects of Direct3D 12 that any thread may use; the identifier is a number.
unsafe impl Send for Graph {}
// SAFETY: as above; nothing of it changes once it is made.
unsafe impl Sync for Graph {}

impl Graph {
    /// One state object of all of it: the two nodes of ours with the shared root signature, every class's library, and each local root
    /// signature with the classes it is for. (Linked whole and at once: a driver takes seconds over libraries it is to link later.)
    fn link(device: &ID3D12Device, leaves: Vec<Leaf>) -> Result<Self, String> {
        let wide = |text: &str| HSTRING::from(text);
        let (graph, entry) = (wide(GRAPH), wide(ENTRY));
        let device14: ID3D12Device14 = device.cast().map_err(err("a device without work graphs"))?;
        let device5: ID3D12Device5 = device.cast().map_err(err("a device without state objects"))?;
        // SAFETY: the library has a root signature of this name.
        let signature: ID3D12RootSignature = unsafe { device14.CreateRootSignatureFromSubobjectInLibrary(0, LAUNCHER, &wide(SHARED)) }.map_err(err("the graph's root signature"))?;
        // The local root signatures, each once, and the exports of each.
        let mut locals: Vec<(&[u8], ID3D12RootSignature, Vec<HSTRING>)> = Vec::new();
        for leaf in &leaves {
            let at = match locals.iter().position(|l| l.0 == leaf.signature) {
                Some(at) => at,
                None => {
                    // SAFETY: bytes Direct3D wrote itself.
                    let made = unsafe { device.CreateRootSignature(0, &leaf.signature) }.map_err(err("a local root signature"))?;
                    locals.push((&leaf.signature, made, Vec::new()));
                    locals.len() - 1
                }
            };
            locals[at].2.push(wide(&leaf.export));
        }
        let ours = [wide(ENTRY), wide("GatherExpander")];
        let ours: Vec<D3D12_EXPORT_DESC> = ours.iter().map(|name| D3D12_EXPORT_DESC { Name: PCWSTR(name.as_ptr()), ExportToRename: PCWSTR::null(), Flags: D3D12_EXPORT_FLAG_NONE }).collect();
        let library = |code: &[u8], exports: &[D3D12_EXPORT_DESC]| D3D12_DXIL_LIBRARY_DESC {
            DXILLibrary: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            NumExports: exports.len() as u32,
            pExports: if exports.is_empty() { std::ptr::null_mut() } else { exports.as_ptr().cast_mut() },
        };
        let libraries: Vec<D3D12_DXIL_LIBRARY_DESC> = [library(LAUNCHER, &ours)].into_iter().chain(leaves.iter().map(|leaf| library(&leaf.code, &[]))).collect();
        let shared = D3D12_GLOBAL_ROOT_SIGNATURE { pGlobalRootSignature: ManuallyDrop::new(Some(signature.clone())) };
        let local_of: Vec<D3D12_LOCAL_ROOT_SIGNATURE> = locals.iter().map(|l| D3D12_LOCAL_ROOT_SIGNATURE { pLocalRootSignature: ManuallyDrop::new(Some(l.1.clone())) }).collect();
        let names: Vec<Vec<PCWSTR>> = locals.iter().map(|l| l.2.iter().map(|name| PCWSTR(name.as_ptr())).collect()).collect();
        let whole = D3D12_WORK_GRAPH_DESC { ProgramName: PCWSTR(graph.as_ptr()), Flags: D3D12_WORK_GRAPH_FLAG_INCLUDE_ALL_AVAILABLE_NODES, ..Default::default() };
        // (Both are as long as they will ever be: what points into them stays where it is.)
        let count = 2 + libraries.len() + 2 * locals.len();
        let mut parts: Vec<D3D12_STATE_SUBOBJECT> = Vec::with_capacity(count);
        let mut with: Vec<D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION> = Vec::with_capacity(locals.len());
        parts.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE, pDesc: (&raw const shared).cast() });
        parts.extend(libraries.iter().map(|l| D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY, pDesc: std::ptr::from_ref(l).cast() }));
        for (local, names) in local_of.iter().zip(&names) {
            parts.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE, pDesc: std::ptr::from_ref(local).cast() });
            with.push(D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION { pSubobjectToAssociate: &raw const parts[parts.len() - 1], NumExports: names.len() as u32, pExports: names.as_ptr() });
            parts.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION, pDesc: (&raw const with[with.len() - 1]).cast() });
        }
        parts.push(D3D12_STATE_SUBOBJECT { Type: D3D12_STATE_SUBOBJECT_TYPE_WORK_GRAPH, pDesc: (&raw const whole).cast() });
        debug_assert_eq!(parts.len(), count);
        let desc = D3D12_STATE_OBJECT_DESC { Type: D3D12_STATE_OBJECT_TYPE_EXECUTABLE, NumSubobjects: parts.len() as u32, pSubobjects: parts.as_ptr() };
        // SAFETY: everything the description points at lives until the call returns; the root signatures it held are given back once.
        let state: windows::core::Result<ID3D12StateObject> = unsafe {
            let made = device5.CreateStateObject(&desc);
            drop(ManuallyDrop::into_inner(shared.pGlobalRootSignature));
            local_of.into_iter().for_each(|l| drop(ManuallyDrop::into_inner(l.pLocalRootSignature)));
            made
        };
        let state = state.map_err(err("the work graph's state object"))?;
        let of: ID3D12StateObjectProperties1 = state.cast().map_err(err("a state object without programs"))?;
        let graphs: ID3D12WorkGraphProperties = state.cast().map_err(err("a state object without work graphs"))?;
        let mut memory = D3D12_WORK_GRAPH_MEMORY_REQUIREMENTS::default();
        // SAFETY: names that end in a nought; a graph and an entry of these names are in the state object.
        let (program, nodes, entry) = unsafe {
            let index = graphs.GetWorkGraphIndex(&graph);
            graphs.GetWorkGraphMemoryRequirements(index, &mut memory);
            (of.GetProgramIdentifier(&graph), graphs.GetNumNodes(index), graphs.GetEntrypointIndex(index, D3D12_NODE_ID { Name: PCWSTR(entry.as_ptr()), ArrayIndex: 0 }))
        };
        let cap = most_memory(device);
        if nodes != CLASSES as u32 + 2 || entry == u32::MAX || memory.MinSizeInBytes > cap {
            return Err(format!("a graph of {nodes} nodes that wants {} bytes (cap {cap})", memory.MinSizeInBytes));
        }
        let stride = leaves.iter().map(|l| l.row.bytes).max().unwrap_or(0).next_multiple_of(16).max(16);
        let _locals = locals.into_iter().map(|l| l.1).collect();
        let classes = leaves.into_iter().map(|l| (l.plan, l.row)).collect();
        Ok(Graph { _state: state, signature, _locals, program, memory: memory.MinSizeInBytes, entry, nodes, stride, classes, backing: OnceLock::new() })
    }

    fn backing(&self, device: &ID3D12Device) -> Option<&Backing> {
        self.backing.get_or_init(|| Backing::new(device, self.memory).inspect_err(|e| tracing::warn!("PC renderer: no memory for the work graph's records: {e}")).ok()).as_ref()
    }

    /// Records the graph for `count` dispatches: where the engine's numbers of groups lie (`numbers`, from which each class's are so
    /// many bytes on), which classes they are (`classes`: 16 bytes each), their rows of local root arguments (`rows`), and the views all
    /// programs share. `begun`: the graph has run in this list already.
    ///
    /// # Safety
    /// An open list with the renderer's heaps set; addresses of buffers that live until it has run.
    #[expect(clippy::too_many_arguments, reason = "all of it is the dispatch's")]
    unsafe fn dispatch(&self, list: &ID3D12GraphicsCommandList10, backing: &Backing, begun: bool, numbers: u64, classes: u64, nothing: u64, rows: u64, shared: D3D12_GPU_DESCRIPTOR_HANDLE, count: u32) {
        // What ran in the records' memory before is over before this starts in it.
        let wait = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            pResource: ManuallyDrop::new(Some(backing.resource.clone())),
            Offset: 0,
            Size: u64::MAX,
        };
        let group = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &wait } };
        // The batch: how many, and that nothing is counted.
        let batch = [count, 0, 0, 0];
        let table = D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE { StartAddress: rows, SizeInBytes: CLASSES as u64 * u64::from(self.stride), StrideInBytes: self.stride.into() };
        let memory = D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: backing.va, SizeInBytes: self.memory.max(4096) };
        let flags = if begun { D3D12_SET_WORK_GRAPH_FLAG_NONE } else { D3D12_SET_WORK_GRAPH_FLAG_INITIALIZE };
        let program = D3D12_SET_PROGRAM_DESC {
            Type: D3D12_PROGRAM_TYPE_WORK_GRAPH,
            Anonymous: D3D12_SET_PROGRAM_DESC_0 { WorkGraph: D3D12_SET_WORK_GRAPH_DESC { ProgramIdentifier: self.program, Flags: flags, BackingMemory: memory, NodeLocalRootArgumentsTable: table } },
        };
        // One record for the entry: the first dispatch and how many there are.
        let record = [0u32, count];
        let graph = D3D12_DISPATCH_GRAPH_DESC {
            Mode: D3D12_DISPATCH_MODE_NODE_CPU_INPUT,
            Anonymous: D3D12_DISPATCH_GRAPH_DESC_0 {
                NodeCPUInput: D3D12_NODE_CPU_INPUT { EntrypointIndex: self.entry, NumRecords: 1, pRecords: record.as_ptr().cast_mut().cast(), RecordStrideInBytes: size_of_val(&record) as u64 },
            },
        };
        // SAFETY: the caller's list and addresses; what the descriptions point at lives for the calls (the record is copied by the
        // last); the buffer the barrier held is given back once.
        unsafe {
            list.Barrier(&[group]);
            drop(ManuallyDrop::into_inner(wait.pResource));
            list.SetComputeRootSignature(&self.signature);
            list.SetComputeRoot32BitConstants(0, batch.len() as u32, batch.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, numbers);
            list.SetComputeRootShaderResourceView(2, classes);
            list.SetComputeRootUnorderedAccessView(3, nothing);
            list.SetComputeRootDescriptorTable(4, shared);
            list.SetProgram(&program);
            list.DispatchGraph(&graph);
        }
    }
}

/// The graph of a renderer: none until it is made, and none for good where it cannot be.
#[derive(Default)]
pub(in super::super) struct Graphs {
    gather: Arc<OnceLock<Option<Graph>>>,
    /// Batches and the dispatches in them, since the start.
    batches: AtomicU64,
    dispatches: AtomicU64,
}

impl Graphs {
    #[inline]
    fn get(&self) -> Option<&Graph> {
        self.gather.get()?.as_ref()
    }
}

/// Makes the graph of the pack's programs beside the game's start: until it is there, and where it cannot be, the classes go one by one.
pub(in super::super) fn start(r: &Renderer, pack: &Arc<Pack>) {
    let (to, device, pack) = (r.nodes.gather.clone(), r.device.clone(), pack.clone());
    let unfit = (!wanted()).then(|| "LARP_PC_WORKGRAPH=0".to_owned()).or_else(|| fits(&device).and_then(|()| card_fits()).err());
    if let Some(why) = unfit {
        tracing::debug!("PC renderer: the classified gathers go one by one: {why}");
        let _ = to.set(None);
        return;
    }
    let make = move || {
        let began = Instant::now();
        let made = leaves(&pack).and_then(|leaves| {
            let converted = began.elapsed();
            Graph::link(&device, leaves).map(|graph| (graph, converted))
        });
        match &made {
            Ok((graph, converted)) => tracing::info!(
                nodes = graph.nodes, record_kib = graph.memory >> 10, row_bytes = graph.stride, nodes_ms = converted.as_millis() as u64, ms = began.elapsed().as_millis() as u64,
                "PC renderer: the classified gathers run as one work graph"
            ),
            Err(why) => tracing::info!("PC renderer: the classified gathers go one by one: {why}"),
        }
        let _ = to.set(made.ok().map(|(graph, _)| graph));
    };
    if let Err(e) = std::thread::Builder::new().name("pc-work-graph".into()).spawn(make) {
        tracing::debug!("PC renderer: no thread to make the work graph on: {e}");
    }
}

/// How many batches went to the card as a graph and how many dispatches were in them, for the log.
pub(in super::super) fn line(r: &Renderer) -> Option<String> {
    let (batches, dispatches) = (r.nodes.batches.load(Relaxed), r.nodes.dispatches.load(Relaxed));
    (batches != 0).then(|| format!("{batches} work graphs of {dispatches} classified gathers"))
}

/// The dispatches of classes that wait in a recorder to go to the card together.
pub(super) struct Pending {
    /// The rows of local root arguments, one for each class.
    rows: Vec<u8>,
    /// Class and where its numbers of groups lie, in the order they came.
    items: Vec<(u32, u64)>,
    /// The buffer the numbers lie in, from its first byte to its last.
    buffer: (u64, u64),
    seen: u32,
    /// The graph has run in the open list.
    begun: bool,
    /// Arguments are being put together for a row: nothing of them is set in the list ([`Recorder::set`]).
    pub(super) silent: bool,
}

impl Default for Pending {
    fn default() -> Self {
        Pending { rows: Vec::new(), items: Vec::with_capacity(CLASSES), buffer: (0, 0), seen: 0, begun: false, silent: false }
    }
}

impl Pending {
    /// Whether anything waits.
    #[inline]
    pub(super) fn waits(&self) -> bool {
        !self.items.is_empty()
    }

    /// A list begins: nothing waits, and the graph has not run in it.
    pub(super) fn open_list(&mut self) {
        self.items.clear();
        (self.seen, self.begun) = (0, false);
    }

    /// Whether the dispatch of a class whose numbers lie at `numbers` of `buffer` can go with those that wait: each class once, the
    /// numbers in one buffer and within what one view of it shows from the first on.
    fn takes(&self, class: usize, numbers: u64, buffer: (u64, u64)) -> bool {
        let Some(&(_, first)) = self.items.first() else { return true };
        let (low, high) = (self.items.iter().map(|i| i.1).min().unwrap_or(first).min(numbers) & !15, self.items.iter().map(|i| i.1).max().unwrap_or(first).max(numbers) + 12);
        self.seen & 1 << class == 0 && self.buffer == buffer && low >= buffer.0 && high <= buffer.1 && high - low <= 256 << 20
    }
}

impl Recorder {
    /// A dispatch of the engine's whose numbers of groups the card reads at `address`: taken in to go with others of its kind where it is
    /// one of the classes and all about it is as the graph was made for. `false`: it goes as every dispatch goes (nothing was recorded).
    ///
    /// # Safety
    /// As [`Self::dispatch`], which this is a part of: behind its barriers and with its program found.
    pub(super) unsafe fn gather(&mut self, pipe: Pipe, made: &super::Made, hash: u64, address: u64) -> bool {
        let r = self.shared();
        let (Some(class), Some(graph)) = (class(hash), r.nodes.get()) else { return false };
        // Only what the graph was made of: the program as the pack has it, with the words every dispatch of it gets, in a list of the
        // graphics queue whose arguments are set as usual; and nothing that is written down, proven or followed call by call.
        let usual = self.program.as_ref().is_some_and(|(_, p)| p.is_usual(made)) && self.first_word.is_none() && !made.paired;
        if pipe != Pipe::Compute || self.static_cbv || !usual || self.role().is_some() || prove::on() || listing::on() || listing::watches() || raw::goes() || clock::wanted() > 1 {
            return false;
        }
        let (plan, row) = &graph.classes[class];
        if *plan != *made.plan || graph.backing(&r.device).is_none() {
            return false;
        }
        let address = r.space.title_address(address);
        self.reach("arguments of the card's", address, 12);
        let Some((_, at, left, numbers)) = r.space.buffer_place(address) else { return false };
        if left < 12 || numbers % 4 != 0 {
            return false;
        }
        let buffer = (numbers - at, numbers + left);
        // SAFETY: the caller's, all the way down.
        unsafe {
            if !self.nodes.takes(class, numbers, buffer) {
                self.run_nodes();
            }
            // The arguments, put together as for the dispatch and kept instead of set.
            let Some(roots) = pipe.roots(self.ctx) else { return false };
            for i in 0..roots.tables.len() {
                self.table(pipe, 1, i, &roots);
            }
            let list_has = std::mem::take(&mut self.sets[1]);
            self.first_group = 0;
            if r.fast_lookup {
                self.views_base = Some(get(r.engine.views));
                let _ = self.touch();
            }
            let slots = SlotTable::new(&roots, r.fast_lookup);
            self.nodes.silent = true;
            for stage in &made.plan.stages {
                self.stage(None, pipe, 1, &slots, &made.plan, stage, 0);
            }
            self.nodes.silent = false;
            self.views_base = None;
            let staged = std::mem::replace(&mut self.sets[1], list_has);
            if !Self::row_of(row, &staged, &mut self.nodes.rows, class, graph.stride as usize) {
                return false;
            }
            self.writes_depth(pipe, [0; 3], false);
            // What this one waits for, or wants a texture laid out for, comes behind those that wait and in front of it.
            if self.tracker.has_said() {
                self.run_nodes();
                let Some(list) = self.list() else { return false };
                self.tracker.emit_said(&list);
            }
        }
        if let Some(touch) = self.touch() {
            touch.bytes(numbers, 12, false);
        }
        self.tracker.shaders(false, false, false, true, &made.plan);
        if self.nodes.items.is_empty() {
            self.nodes.buffer = buffer;
        }
        self.nodes.items.push((class as u32, numbers));
        self.nodes.seen |= 1 << class;
        self.worked = true;
        true
    }

    /// Writes a class's arguments, as [`Self::stage`] put them together in `staged`, into its row. `false`: one of them is missing.
    fn row_of(row: &Row, staged: &Set, rows: &mut Vec<u8>, class: usize, stride: usize) -> bool {
        if rows.len() != CLASSES * stride {
            rows.resize(CLASSES * stride, 0);
        }
        let to = &mut rows[class * stride..][..stride];
        to.fill(0);
        for (param, place) in row.places.iter().enumerate() {
            match *place {
                Some(at) => {
                    if staged.bound_mask & 1 << param == 0 {
                        return false;
                    }
                    to[at as usize..][..8].copy_from_slice(&staged.values[param].to_le_bytes());
                }
                None => {
                    let Some((_, at)) = row.words else { return false };
                    let Some(block) = staged.blocks.iter().position(|b| b.0 == param as u32) else { return false };
                    let words = &staged.words[block][..staged.blocks[block].1 as usize];
                    let Some(to) = to.get_mut(at as usize..at as usize + size_of_val(words)) else { return false };
                    to.as_chunks_mut::<4>().0.iter_mut().zip(words).for_each(|(to, word)| *to = word.to_le_bytes());
                }
            }
        }
        true
    }

    /// What waits goes to the card, as one graph.
    ///
    /// # Safety
    /// See [`Self::begin`].
    #[cold]
    pub(super) unsafe fn run_nodes(&mut self) {
        if !self.nodes.waits() {
            return;
        }
        let r = self.shared();
        let count = self.nodes.items.len();
        // (All of it was there when the first was taken in: without it nothing of the batch can run.)
        let list = self.list().and_then(|list| list.cast::<ID3D12GraphicsCommandList10>().ok());
        let (Some(graph), Some(list)) = (r.nodes.get(), list) else {
            r.why("classified gathers without a list for their work graph");
            return self.nodes.items.clear();
        };
        let Some(backing) = graph.backing(&r.device) else { return self.nodes.items.clear() };
        // The numbers of all of them through one view from the lowest on, and each class's place behind that.
        let numbers = self.nodes.items.iter().map(|i| i.1).min().unwrap_or(0) & !15;
        let mut classes = [[0u32; 4]; CLASSES];
        for (to, &(class, at)) in classes.iter_mut().zip(&self.nodes.items) {
            *to = [class, (at - numbers) as u32, 0, 0];
        }
        let bytes = (count * size_of::<[u32; 4]>()) as u64;
        let (classes_at, to) = Self::room_in(r, &mut self.piece, bytes, 16);
        // SAFETY: room of ours of this size, which lives until the list has run.
        unsafe { std::ptr::copy_nonoverlapping(classes.as_ptr().cast::<u8>(), to.cast::<u8>(), bytes as usize) };
        let (rows_at, to) = Self::room_in(r, &mut self.piece, self.nodes.rows.len() as u64, 16);
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(self.nodes.rows.as_ptr(), to.cast::<u8>(), self.nodes.rows.len()) };
        // The graph takes the place of the compute program and of its root signature and arguments in the list.
        self.state = 0;
        self.sets[1] = Set::default();
        self.crumb(|| NAME.into());
        if let (Some(clock), Some(open)) = (clock::running(), &mut self.open) {
            clock.mark(open, MARK, || NAME.into());
        }
        let tables = r.views.tables.va;
        // SAFETY: the open list; buffers of the renderer's and of the engine's that live until it has run.
        unsafe { graph.dispatch(&list, backing, self.nodes.begun, numbers, tables + classes_at, r.nothing.va, tables + rows_at, r.views.card(SYSTEM), count as u32) };
        self.nodes.begun = true;
        self.tally.dispatches += 1;
        self.tally.indirect += 1;
        r.nodes.batches.fetch_add(1, Relaxed);
        r.nodes.dispatches.fetch_add(count as u64, Relaxed);
        self.nodes.items.clear();
        self.nodes.seen = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::bindings::tests::{COMPUTE, Data};
    use super::super::super::pack::tests::pack;
    use super::super::super::testgpu::Gpu;
    use super::*;

    /// `TEQUILA_NO_TEST_GPU=1`: nothing is asked of the card.
    fn gpu() -> Option<Gpu> {
        if std::env::var("TEQUILA_NO_TEST_GPU").is_ok_and(|v| v.trim() == "1") {
            return None;
        }
        Gpu::get().filter(|gpu| fits(&gpu.device).is_ok())
    }

    #[test]
    fn every_class_is_one_program() {
        for (n, &hash) in PROGRAMS.iter().enumerate() {
            assert_eq!(class(hash), Some(n));
        }
        assert_eq!(class(0xdead_beef), None);
        assert!(LAUNCHER.starts_with(b"DXBC") && LAUNCHER[4..20].iter().any(|&b| b != 0), "compiled with dxil.dll beside dxc.exe");
    }

    #[test]
    fn dispatches_go_together_while_they_can() {
        let mut p = Pending::default();
        assert!(!p.waits() && p.takes(3, 0x1000, (0x1000, 0x2000)));
        (p.items, p.buffer, p.seen) = (vec![(3, 0x1000)], (0x1000, 0x2000), 1 << 3);
        assert!(p.waits());
        // Another class of the same buffer goes with it; the same class again, or numbers of another buffer, do not.
        assert!(p.takes(4, 0x1010, (0x1000, 0x2000)));
        assert!(!p.takes(3, 0x1010, (0x1000, 0x2000)));
        assert!(!p.takes(4, 0x9010, (0x9000, 0xa000)));
        // (One view shows them all from the lowest on, on sixteen bytes: that must lie in the buffer too.)
        (p.items, p.buffer) = (vec![(3, 0x1008)], (0x1004, 0x2000));
        assert!(!p.takes(4, 0x1018, (0x1004, 0x2000)));
        p.begun = true;
        p.open_list();
        assert!(!p.waits() && !p.begun && p.seen == 0);
    }

    /// A row has the words where the node's root constants are and an address on every eight bytes behind them; a parameter the
    /// arguments do not have leaves the dispatch to go alone.
    #[test]
    fn a_row_has_the_arguments_as_the_local_root_signature_takes_them() {
        let row = Row { words: Some((0, 0)), places: vec![None, Some(16), Some(24)], bytes: 32 };
        let mut staged = Set::default();
        staged.block(0, &[1, 2, 3]);
        staged.changed(1, 0x1111_2222_3333_4444);
        let mut rows = Vec::new();
        assert!(!Recorder::row_of(&row, &staged, &mut rows, 1, 32));
        staged.changed(2, 0x5555_6666_7777_8888);
        assert!(Recorder::row_of(&row, &staged, &mut rows, 1, 32));
        assert_eq!(rows.len(), CLASSES * 32);
        let words: Vec<u32> = rows[32..64].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        assert_eq!(words, [1, 2, 3, 0, 0x3333_4444, 0x1111_2222, 0x7777_8888, 0x5555_6666]);
        assert!(rows[..32].iter().chain(&rows[64..]).all(|&b| b == 0));
    }

    /// A program of ours with all a class has: words, constants and a raw buffer by their addresses, tables of views, a sampler of the
    /// root signature, the views all programs share, a view by its number in the heap, and a wave.
    const PROGRAM: &str = r#"
        cbuffer Words : register(b0, space0) { uint4 words[2]; };
        cbuffer Constants : register(b128, space1) { float4 scale; };
        ByteAddressBuffer raw : register(t128, space1);
        ByteAddressBuffer of_all : register(t252, space1);
        Texture2D<float4> picture : register(t0, space2);
        RWByteAddressBuffer written : register(u0, space2);
        SamplerState smooth : register(s0, space0);
        [WaveSize(32)]
        [numthreads(32, 1, 1)]
        void main(uint3 group : SV_GroupID, uint3 thread : SV_DispatchThreadID, uint in_group : SV_GroupIndex) {
            Texture2D<float4> other = ResourceDescriptorHeap[words[0].y];
            float4 texel = picture.SampleLevel(smooth, float2(thread.x, group.y) / 64.0, 0) * scale + other.Load(int3(0, 0, 0));
            uint sum = WaveActiveSum(raw.Load(4 * in_group)) + of_all.Load(0) + words[1].x;
            written.Store(4 * thread.x, sum + uint(texel.x) + 32 * group.x + thread.z);
        }"#;

    fn program() -> Option<(Vec<u8>, Data)> {
        let code = super::super::super::pipelines::tests::compiled("cs_6_6", PROGRAM)?;
        let data = Data {
            cbvs: vec![[128, 1, 0]],
            raw_srvs: vec![[128, 1, 1, 0]],
            roots: [vec![128], vec![128, 252], vec![]],
            shift_base: 1,
            srvs: vec![[0, 1, 2, 2]],
            uavs: vec![[0, 1, 3, 11]],
            static_samplers: vec![[0x15, 1, 1, 1, 0, 1, 0, 0, 0, f32::MAX.to_bits()]],
            ..Data::of(COMPUTE).with_words(8)
        };
        Some((code, data))
    }

    /// A compute program of ours as a node: valid for Microsoft's validator where there is one, with a local root signature that has
    /// the program's own parameters in their order and its sampler in the samplers' space.
    #[test]
    fn a_program_of_ours_becomes_a_valid_node_with_its_own_arguments() {
        let Some((code, data)) = program() else { return };
        let bindings = data.read().unwrap();
        let signature = rootsig::build(&[(Stage::Compute, &bindings)], false).unwrap();
        let mut palette = vec![[0; 10]];
        let (bytes, row, samplers) = local(&signature, &mut palette).unwrap();
        assert_eq!((samplers, palette.len()), (vec![(SAMPLERS, 1)], 2));
        // The words, then an address or a handle for each of the four other parameters; the shared table is the graph's.
        assert_eq!(signature.plan.system, Some(5));
        assert_eq!(row, Row { words: Some((0, 0)), places: vec![None, Some(32), Some(40), Some(48), Some(56)], bytes: 64 });
        let mut reader: Option<ID3D12VersionedRootSignatureDeserializer> = None;
        // SAFETY: the bytes and the reader outlive the description read from them.
        unsafe {
            D3D12CreateVersionedRootSignatureDeserializer(bytes.as_ptr().cast(), bytes.len(), &ID3D12VersionedRootSignatureDeserializer::IID, (&raw mut reader).cast()).unwrap();
            let desc = &(*reader.unwrap().GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1).unwrap()).Anonymous.Desc_1_1;
            assert_eq!((desc.NumParameters, desc.NumStaticSamplers, desc.Flags), (5, 1, D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE));
            assert_eq!(((*desc.pStaticSamplers).ShaderRegister, (*desc.pStaticSamplers).RegisterSpace), (1, SAMPLERS));
        }
        let node = Node { export: "GatherClass_7", array: ARRAY, index: 7, samplers: &[(SAMPLERS, 1)] };
        let mut made = workgraph_dxil::node(&code, &node).unwrap();
        // A library of Shader Model 6.8 with its features, its table for the runtime and its code, and nothing of a compute program's.
        let parts: Vec<&[u8]> = (0..made[28] as usize).map(|n| u32::from_le_bytes(made[32 + 4 * n..][..4].try_into().unwrap()) as usize).map(|at| &made[at..at + 4]).collect();
        assert_eq!(parts, [b"SFI0", b"RDAT", b"DXIL"]);
        assert_eq!(workgraph_dxil::node(&made, &node).unwrap_err(), "GatherClass_7: no compute program");
        assert!(workgraph_dxil::node(&code[..code.len() - 4], &node).is_err());
        if validator::found() {
            let unsigned = made.clone();
            validator::sign(&mut made).unwrap();
            // (The container says what it is itself: the validator's signature is the sum that was there.)
            assert_eq!(made, unsigned);
            // One bit of its table for the runtime turned: no longer what the validator makes of the code.
            let at = made.windows(4).position(|w| w == b"RDAT").unwrap() + 40;
            made[at] ^= 1;
            assert!(validator::sign(&mut made).unwrap_err().contains("RDAT"));
        }
    }

    /// The player's own pack (`TEQUILA_TEST_PACK`): every class becomes a valid node, and the card links the graph of all of them.
    #[test]
    fn the_packs_classes_become_nodes_and_the_card_links_their_graph() {
        let Some(path) = std::env::var_os("TEQUILA_TEST_PACK") else { return };
        let pack = Pack::open(std::path::Path::new(&path)).unwrap();
        assert!(validator::found(), "dxil.dll is needed: beside the test, in a Windows SDK, or at LARP_DXIL");
        let began = Instant::now();
        let all = leaves(&pack).unwrap();
        let converted = began.elapsed();
        assert_eq!(all.len(), CLASSES);
        let locals: std::collections::HashSet<&[u8]> = all.iter().map(|l| &l.signature[..]).collect();
        let (bytes, widest) = (all.iter().map(|l| l.code.len()).sum::<usize>(), all.iter().map(|l| l.row.bytes).max().unwrap());
        eprintln!("32 nodes of {bytes} bytes converted and validated in {converted:.1?}; {} local root signatures, the widest row {widest} bytes", locals.len());
        for (n, leaf) in all.iter().enumerate() {
            assert_eq!(leaf.export, format!("GatherClass_{n}"));
            assert!(leaf.code.starts_with(b"DXBC") && leaf.code[4..20].iter().any(|&b| b != 0));
            assert_eq!(leaf.plan.stages.len(), 1);
        }
        let Some(gpu) = gpu() else { return };
        let began = Instant::now();
        let graph = Graph::link(&gpu.device, all).unwrap();
        eprintln!("linked in {:.1?}: {} nodes, {} bytes for its records, rows of {} bytes", began.elapsed(), graph.nodes, graph.memory, graph.stride);
        assert_eq!(graph.nodes, 34);
        let cap = most_memory(&gpu.device);
        assert!(graph.memory <= cap && graph.stride >= widest);
        assert!(graph.backing(&gpu.device).is_some());
        let _ = pack;
    }

    #[test]
    fn record_memory_cap_scales_with_dedicated_vram() {
        assert_eq!(most_memory_for(0), LEAST_RECORD_CAP);
        // 8 GB cards (~7.84 GiB reported) cap around 62.7 MiB while still only allocating the ~7.5 MiB requested.
        let eight_gb = most_memory_for(8_032 << 20);
        assert!((60 << 20..=64 << 20).contains(&eight_gb));
        // 16 GB Blackwell (RTX 5080, 39,764,232 B requested) and 32 GB (RTX 5090) fit comfortably under their 1/128th caps.
        let sixteen_gb = most_memory_for(16_000 << 20);
        assert!(sixteen_gb >= 120 << 20 && sixteen_gb > 39_764_232);
        let thirty_two_gb = most_memory_for(32_000 << 20);
        assert!(thirty_two_gb >= 240 << 20 && thirty_two_gb <= MOST_RECORD_CAP);
        assert_eq!(most_memory_for(128 << 30), MOST_RECORD_CAP);
    }

    #[test]
    fn a_pack_without_the_classes_leaves_them_to_go_one_by_one() {
        let empty = pack("no-classes", &[(7, 3, 0, Data::of(COMPUTE).written(), b"x".to_vec())]);
        if validator::found() {
            assert!(leaves(&empty).err().unwrap().contains("c7feccae4e01e454"));
        } else {
            assert!(leaves(&empty).err().unwrap().contains("dxil.dll"));
        }
    }
}
