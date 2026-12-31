//! A finished compute program as a node of a work graph (Shader Model 6.8, `lib_6_8`).
//!
//! A work graph runs functions of libraries, not compute programs, and the programs of a pack are compute programs. This makes the one out
//! of the other in memory, from the container the pipeline of the same program is made of, so that nothing of the title's stands in the
//! executable or in a file of ours: the player's own pack is read, as it is for every other program.
//!
//! What changes, and nothing else:
//!
//! * The function becomes a broadcasting node of one group (`NodeDispatchGrid(1, 1, 1)`) that stands in an array of nodes at a given place
//!   and takes its local root arguments from the row of that number. Its record is one word, whose low half is the group in x it does:
//!   what the program read as `SV_GroupID.x`. (`.y` and `.z` are nought: [`super::super::workgraph`] sends it lists of one row only.)
//! * A library names what it binds by a variable, not by a register, so every handle a program makes from a binding
//!   (`createHandleFromBinding`) is made from a variable of its own (`createHandleForLib`). The registers stay in the metadata and are
//!   served by the node's local root signature, which is the program's own root signature without the shared table.
//! * The samplers that stand in a root signature get registers of a space of their own: two local root signatures of one state object
//!   must not say different things of one register.
//! * The container gets the parts a library has: its features and the table the runtime reads a library's functions from (`RDAT`).
//!
//! Every other instruction is the program's, in its order. Values are numbered anew behind what was put in, as any writer of bitcode
//! numbers them. A program with anything in it that is not known here is left alone (the reason comes back), and Microsoft's validator
//! looks at the result before a driver does ([`super::super::workgraph`]).

use std::borrow::Cow;

use super::{ATTACHMENTS, CONSTANTS, Container, DXIL, Edits, FUNCTION, METADATA, MODULE, Map, Module, Name, SYMBOLS, TYPES, What, integer, part, put, whole, word};

/// The blocks of attributes.
const ATTRIBUTES: u32 = 9;
const GROUPS: u32 = 10;

/// Attributes of a function: it throws nothing, and reads or writes no memory, or writes none.
const NO_UNWIND: u64 = 18;
const READ_NONE: u64 = 20;
const READ_ONLY: u64 = 21;

/// The operations of DXIL that matter here, by the number each call names first.
const THREAD_ID_IN_GROUP: i64 = 95;
const CREATE_HANDLE_FOR_LIB: i64 = 160;
const GET_NODE_RECORD_PTR: i64 = 239;
const CREATE_NODE_INPUT_RECORD_HANDLE: i64 = 250;
const ANNOTATE_NODE_RECORD_HANDLE: i64 = 251;

/// A record that is read, comes with its group and is the node's own: `DispatchNodeInputRecord`.
const DISPATCH_RECORD: i64 = 97;
/// The bytes of the record: one word, the group in x in its low half.
const RECORD_BYTES: i64 = 4;
const GROUP_MASK: i64 = 0xffff;

/// Uses of unordered views do not overlap: the validator of 1.7 and later wants it said where there are any.
const VIEWS_APART: u64 = 1 << 33;
/// The feature of more than eight unordered views, which is the module's and no function's.
const MANY_VIEWS: u64 = 1 << 3;

/// A compute program and a library of Shader Model 6.8, as the code's part says them; DXIL 1.8.
const COMPUTE: u32 = 5;
const LIBRARY_6_8: u32 = 6 << 16 | 6 << 4 | 8;
const DXIL_1_8: u32 = 1 << 8 | 8;
/// A node, as the kind of a function, and the first Shader Model that has one.
const NODE: u32 = 15;
const NODE_6_8: u32 = NODE << 16 | 6 << 4 | 8;

const SFI0: Name = *b"SFI0";
const RDAT: Name = *b"RDAT";

type Res<T> = Result<T, &'static str>;

/// What the node is to be.
pub(in super::super) struct Node<'a> {
    /// The function's name: what a state object exports.
    pub export: &'a str,
    /// The array of nodes it stands in and its place there, which is also its row of the table of local root arguments.
    pub array: &'a str,
    pub index: u32,
    /// Space and register, in a state object, of each sampler the program has in its root signature (`s<n>, space0`).
    pub samplers: &'a [(u32, u32)],
}

/// A value: one the program has (by its number there), or one of those put in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Val {
    Old(u32),
    Variable(u32),
    Function(u32),
    Constant(u32),
    Made(u32),
}

/// A metadata node: one the program has, or one of those put in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Md {
    Old(u32),
    New(u32),
}

enum Meta {
    Text(String),
    Value(u64, Val),
    Node(Vec<Option<Md>>),
}

enum Constant {
    Integer(i64),
    Aggregate(Vec<Val>),
    /// The address of a variable, which is a pointer of the type `from`, as one of another type.
    Cast { from: u64, of: Val },
}

/// An operand of an instruction's record.
#[derive(Clone, Copy, Debug)]
enum Op {
    Plain(u64),
    /// A value, by how far back it lies.
    Back(Val),
    /// The same, with its type behind it where the value comes later.
    Typed(Val, Option<u64>),
    /// The same with a sign: a phi's.
    Signed(Val),
    /// A value by its number.
    Number(Val),
}

struct Instruction {
    code: u64,
    ops: Vec<Op>,
    makes: Option<Val>,
    /// The program's record it stands for, where it does.
    from: Option<usize>,
}

struct Declared {
    item: usize,
    kind: u64,
    body: bool,
}

/// A view, a buffer of constants or a sampler the program binds, as its metadata has it.
struct Resource {
    /// 0: a shader view, 1: an unordered one, 2: constants, 3: a sampler.
    class: u32,
    id: u32,
    /// Space and register in the code, and in a state object.
    code: (u32, u32),
    bound: (u32, u32),
    shape: u32,
    flags: u32,
    variable: u32,
    used: bool,
}

/// What stands in the place of a record, in front of it and behind it.
#[derive(Default)]
struct Change {
    before: Vec<Vec<u64>>,
    instead: Option<Vec<Vec<u64>>>,
    after: Vec<Vec<u64>>,
}

struct Changes<'c>(&'c mut Map<usize, Change>);

impl Changes<'_> {
    fn at(&mut self, item: usize) -> &mut Change {
        self.0.entry(item).or_default()
    }
}

/// The module as a reader numbers it.
struct Scan<'a> {
    module: Module<'a>,
    type_count: usize,
    types: Vec<usize>,
    names: Map<String, u64>,
    groups: Vec<usize>,
    lists: Vec<usize>,
    variables: Vec<usize>,
    functions: Vec<Declared>,
    /// Type and record of each constant, by its number.
    constants: Map<u32, (u64, usize)>,
    /// The integers outside of the function, by type and value.
    shared: Map<(u64, i64), u32>,
    /// The constants made of other values, in and outside of the function.
    made_of: Vec<usize>,
    last_constant: usize,
    /// The values outside of the function, and those its own constants add.
    values: u32,
    own: u32,
    symbols: Vec<(usize, u32, String)>,
    last_symbol: usize,
    inner_symbols: Vec<usize>,
    metadata: Vec<usize>,
    named: Map<String, usize>,
    attachments: Vec<usize>,
    instructions: Vec<usize>,
}

fn text(record: &[u64]) -> String {
    record.iter().map(|&c| char::from(c as u8)).collect()
}

fn chars(text: &str) -> impl Iterator<Item = u64> + '_ {
    text.bytes().map(u64::from)
}

impl<'a> Scan<'a> {
    fn of(module: Module<'a>) -> Res<Self> {
        let mut s = Scan {
            module,
            type_count: usize::MAX,
            types: Vec::new(),
            names: Map::default(),
            groups: Vec::new(),
            lists: Vec::new(),
            variables: Vec::new(),
            functions: Vec::new(),
            constants: Map::default(),
            shared: Map::default(),
            made_of: Vec::new(),
            last_constant: usize::MAX,
            values: 0,
            own: 0,
            symbols: Vec::new(),
            last_symbol: usize::MAX,
            inner_symbols: Vec::new(),
            metadata: Vec::new(),
            named: Map::default(),
            attachments: Vec::new(),
            instructions: Vec::new(),
        };
        let module = &s.module;
        let mut open: Vec<u32> = Vec::new();
        let (mut name, mut kind, mut bodies) = (None, 0, 0);
        for (i, item) in module.items.iter().enumerate() {
            match item.what {
                What::Enter => {
                    open.push(item.block);
                    bodies += usize::from(item.block == FUNCTION);
                    continue;
                }
                What::Leave => {
                    open.pop();
                    continue;
                }
                What::Other => continue,
                What::Record(_) => {}
            }
            let r = module.record(i);
            let inside = open.get(1) == Some(&FUNCTION);
            match (item.block, r) {
                (_, []) => return Err("a record of nothing"),
                (TYPES, [1, _]) => s.type_count = i,
                (TYPES, [19, text @ ..]) => name = Some(self::text(text)),
                (TYPES, _) => {
                    if let Some(name) = name.take() {
                        s.names.insert(name, s.types.len() as u64);
                    }
                    s.types.push(i);
                }
                (GROUPS, [3, _, ..]) => s.groups.push(i),
                (ATTRIBUTES, [2, ..]) => s.lists.push(i),
                (GROUPS | ATTRIBUTES, _) => return Err("attributes in a form this does not know"),
                // Operands that count back from the next value; the kind of card and how it lays out memory.
                (MODULE, [1, 1]) | (MODULE, [2 | 3, ..]) => {}
                (MODULE, [7, _, _, _, ..]) if s.functions.is_empty() && s.constants.is_empty() => {
                    s.variables.push(i);
                    s.values += 1;
                }
                (MODULE, [8, kind, _, declared, _, _, rest @ ..]) if s.constants.is_empty() => {
                    // (What stands in front of a function or behind it is a value by its number.)
                    if [5, 8, 9].iter().any(|&at| rest.get(at).is_some_and(|&value| value != 0)) {
                        return Err("a function with more to it than its name");
                    }
                    s.functions.push(Declared { item: i, kind: *kind, body: *declared == 0 });
                    s.values += 1;
                }
                (MODULE, _) => return Err("a module in a form this does not know"),
                (CONSTANTS, [1, of]) => kind = *of,
                (CONSTANTS, r) => {
                    let number = s.values + s.own;
                    s.constants.insert(number, (kind, i));
                    match r {
                        // Nought, nothing said, an integer, a wider one, a number, an array of them, a text.
                        [2] | [3] | [4, _] | [5, ..] | [6, _] | [22, ..] | [8 | 9, ..] => {}
                        // An aggregate; a value as another type; the address of an element.
                        [7, ..] | [11, _, _, _] | [12 | 20, ..] => s.made_of.push(i),
                        _ => return Err("a constant this does not know"),
                    }
                    if inside {
                        s.own += 1;
                    } else {
                        s.last_constant = i;
                        if let Some(value) = integer(r) {
                            s.shared.entry((kind, value)).or_insert(number);
                        }
                        s.values += 1;
                    }
                }
                (METADATA, _) if inside => return Err("metadata of the function's own"),
                (METADATA, [1 | 2 | 3 | 5, ..]) => s.metadata.push(i),
                (METADATA, [4, text @ ..]) => name = Some(self::text(text)),
                (METADATA, [10, ..]) => _ = s.named.insert(name.take().ok_or("a list of metadata without a name")?, i),
                (METADATA, [6, ..]) => {}
                (METADATA, _) => return Err("metadata this does not know"),
                (SYMBOLS, [1, value, text @ ..]) if !inside => {
                    s.symbols.push((i, *value as u32, self::text(text)));
                    s.last_symbol = i;
                }
                (SYMBOLS, [1 | 2, _, ..]) if inside => s.inner_symbols.push(i),
                (SYMBOLS, _) => return Err("names in a form this does not know"),
                (ATTACHMENTS, [11, ..]) => s.attachments.push(i),
                (ATTACHMENTS, _) => return Err("attachments this does not know"),
                // The number of blocks.
                (FUNCTION, [1, _]) => {}
                (FUNCTION, _) => s.instructions.push(i),
                _ => return Err("a block this does not know"),
            }
        }
        let all = [s.type_count, s.last_constant, s.last_symbol].iter().all(|&i| i != usize::MAX);
        let any = !s.types.is_empty() && !s.metadata.is_empty() && !s.lists.is_empty() && !s.groups.is_empty() && !s.instructions.is_empty();
        if bodies != 1 || s.functions.iter().filter(|f| f.body).count() != 1 || !all || !any {
            return Err("not one function with all a program has around it");
        }
        Ok(s)
    }

    fn record(&self, item: usize) -> &[u64] {
        self.module.record(item)
    }

    fn integer(&self, value: u32) -> Res<i64> {
        integer(self.record(self.constants.get(&value).ok_or("a number that is no constant")?.1)).ok_or("a number that is no integer")
    }

    /// The metadata record that `reference`, its number and one, names.
    fn meta(&self, reference: u64) -> Res<&[u64]> {
        let item = reference.checked_sub(1).and_then(|n| self.metadata.get(n as usize)).ok_or("metadata that is not there")?;
        Ok(self.record(*item))
    }

    fn meta_value(&self, reference: u64) -> Res<(u64, u32)> {
        match *self.meta(reference)? {
            [2, kind, value] => Ok((kind, value as u32)),
            _ => Err("metadata that is no value"),
        }
    }

    fn meta_integer(&self, reference: u64) -> Res<i64> {
        self.integer(self.meta_value(reference)?.1)
    }

    fn meta_node(&self, reference: u64) -> Res<&[u64]> {
        match self.meta(reference)? {
            [3, of @ ..] => Ok(of),
            _ => Err("metadata that is no list"),
        }
    }

    fn list(&self, name: &str) -> Res<&[u64]> {
        match self.record(*self.named.get(name).ok_or("a program without the lists every one has")?) {
            [10, of @ ..] => Ok(of),
            _ => Err("a list of metadata that is none"),
        }
    }

    /// The number of the function so named.
    fn function(&self, name: &str) -> Option<u32> {
        let first = self.variables.len() as u32;
        self.symbols.iter().find(|s| s.2 == name).map(|s| s.1).filter(|v| (first..first + self.functions.len() as u32).contains(v))
    }
}

/// The entry of a compute program, as its metadata has it.
struct Entry {
    /// The function's value, the function as metadata and the list of its threads, each by its number and one.
    value: u32,
    function: u64,
    threads_of: u64,
    flags: u64,
    threads: [u32; 3],
    wave: Option<u32>,
    /// What is bound, by its number.
    resources: u64,
}

impl Entry {
    fn of(s: &Scan) -> Res<Self> {
        let &[entry] = s.list("dx.entryPoints")? else { return Err("more than one entry") };
        let &[function, _, 0, _, properties] = s.meta_node(entry + 1)? else { return Err("an entry with a signature") };
        let value = s.meta_value(function)?.1;
        let body = s.variables.len() + s.functions.iter().position(|f| f.body).ok_or("no function")?;
        if value as usize != body {
            return Err("an entry that is not the function");
        }
        let (mut flags, mut threads, mut wave) = (0, None, None);
        for pair in s.meta_node(properties)?.chunks(2) {
            let &[tag, of] = pair else { return Err("an entry's properties in another form") };
            match s.meta_integer(tag)? {
                0 => flags = s.meta_integer(of)? as u64,
                4 => threads = Some(of),
                11 => wave = Some(of),
                _ => return Err("an entry with properties this does not know"),
            }
        }
        let threads_of = threads.ok_or("a compute program without threads")?;
        let number = |of: u64| s.meta_integer(of).map(|v| v as u32);
        let &[x, y, z] = s.meta_node(threads_of)? else { return Err("threads in another form") };
        let wave = match wave {
            Some(wave) => match *s.meta_node(wave)? {
                [width] => Some(number(width)?),
                _ => return Err("a wave in another form"),
            },
            None => None,
        };
        let &[resources] = s.list("dx.resources")? else { return Err("more than one table of what is bound") };
        Ok(Entry { value, function, threads_of, flags, threads: [number(x)?, number(y)?, number(z)?], wave, resources })
    }
}

/// The program and what is put into it.
struct Maker<'a, 'n> {
    s: Scan<'a>,
    ask: &'n Node<'n>,
    entry: Entry,
    changes: Map<usize, Change>,
    /// All types by their numbers, and the records of the new ones (with the names of structures in front of them).
    kinds: Vec<Vec<u64>>,
    new_kinds: Vec<Vec<u64>>,
    new_groups: Vec<Vec<u64>>,
    new_lists: Vec<Vec<u64>>,
    variables: Vec<String>,
    /// Functions of the program that nothing calls any more.
    gone: Vec<u32>,
    /// Type, attributes and name of those declared anew.
    functions: Vec<(u64, u64, String)>,
    constants: Vec<(u64, Constant)>,
    integers: Map<(u64, i64), Val>,
    meta: Vec<Meta>,
    meta_values: Map<(u64, Val), Md>,
    resources: Vec<Resource>,
    code: Vec<Instruction>,
    /// The number of each value an instruction makes: the program's, and those put in.
    old_numbers: Map<u32, u32>,
    made_numbers: Vec<u32>,
    word: u64,
    handle: u64,
}

impl<'a, 'n> Maker<'a, 'n> {
    fn new(s: Scan<'a>, ask: &'n Node<'n>) -> Res<Self> {
        let kinds: Vec<Vec<u64>> = s.types.iter().map(|&i| s.record(i).to_vec()).collect();
        let word = kinds.iter().position(|k| k[..] == [7, 32]).ok_or("a program without a word")? as u64;
        let handle = *s.names.get("dx.types.Handle").ok_or("a program that binds nothing")?;
        let entry = Entry::of(&s)?;
        Ok(Maker {
            s,
            ask,
            entry,
            changes: Map::default(),
            kinds,
            new_kinds: Vec::new(),
            new_groups: Vec::new(),
            new_lists: Vec::new(),
            variables: Vec::new(),
            gone: Vec::new(),
            functions: Vec::new(),
            constants: Vec::new(),
            integers: Map::default(),
            meta: Vec::new(),
            meta_values: Map::default(),
            resources: Vec::new(),
            code: Vec::new(),
            old_numbers: Map::default(),
            made_numbers: Vec::new(),
            word,
            handle,
        })
    }

    /// The number of a type, which is added where the program does not have it.
    fn kind(&mut self, record: &[u64]) -> u64 {
        if let Some(at) = self.kinds.iter().position(|k| k == record) {
            return at as u64;
        }
        self.kinds.push(record.to_vec());
        self.new_kinds.push(record.to_vec());
        self.kinds.len() as u64 - 1
    }

    /// A structure by its name: the program's where it has one so named, which must be this one.
    fn structure(&mut self, name: &str, fields: &[u64]) -> Res<u64> {
        let record = [&[20, 0][..], fields].concat();
        if let Some(&at) = self.s.names.get(name) {
            return if self.kinds[at as usize] == record { Ok(at) } else { Err("a structure of the same name that is another") };
        }
        self.kinds.push(record.clone());
        self.new_kinds.push([19].into_iter().chain(chars(name)).collect());
        self.new_kinds.push(record);
        Ok(self.kinds.len() as u64 - 1)
    }

    fn pointer(&mut self, to: u64, space: u64) -> u64 {
        self.kind(&[8, to, space])
    }

    /// The list of attributes of a function that throws nothing and has `memory` to say of what it reads and writes.
    fn attributes(&mut self, memory: u64) -> u64 {
        let wanted = [u64::from(u32::MAX), 0, NO_UNWIND, 0, memory];
        let groups = || self.s.groups.iter().map(|&i| self.s.record(i)).chain(self.new_groups.iter().map(|r| &r[..]));
        let group = match groups().find(|r| r[2..] == wanted) {
            Some(group) => group[1],
            None => {
                let next = groups().map(|r| r[1]).max().unwrap_or(0) + 1;
                self.new_groups.push([&[3, next][..], &wanted].concat());
                next
            }
        };
        let lists = self.s.lists.iter().map(|&i| self.s.record(i)).chain(self.new_lists.iter().map(|r| &r[..]));
        if let Some(at) = lists.clone().position(|r| r[1..] == [group]) {
            return at as u64 + 1;
        }
        self.new_lists.push(vec![2, group]);
        (self.s.lists.len() + self.new_lists.len()) as u64
    }

    /// A function of DXIL and its type: the program's where it declares it, else declared anew.
    fn declared(&mut self, name: &str, returns: u64, takes: &[u64], memory: u64) -> Res<(Val, u64)> {
        let kind = self.kind(&[&[21, 0, returns][..], takes].concat());
        if let Some(value) = self.s.function(name) {
            let f = &self.s.functions[value as usize - self.s.variables.len()];
            return if f.kind == kind && !f.body { Ok((Val::Old(value), kind)) } else { Err("a function of DXIL of another type") };
        }
        if let Some(at) = self.functions.iter().position(|f| f.2 == name) {
            return Ok((Val::Function(at as u32), kind));
        }
        // (Its address has a type, as that of every function has.)
        self.pointer(kind, 0);
        let attributes = self.attributes(memory);
        self.functions.push((kind, attributes, name.to_owned()));
        Ok((Val::Function(self.functions.len() as u32 - 1), kind))
    }

    fn constant(&mut self, kind: u64, what: Constant) -> Val {
        self.constants.push((kind, what));
        Val::Constant(self.constants.len() as u32 - 1)
    }

    fn integer(&mut self, kind: u64, value: i64) -> Val {
        if let Some(&old) = self.s.shared.get(&(kind, value)) {
            return Val::Old(old);
        }
        if let Some(&made) = self.integers.get(&(kind, value)) {
            return made;
        }
        let made = self.constant(kind, Constant::Integer(value));
        self.integers.insert((kind, value), made);
        made
    }

    fn word(&mut self, value: i64) -> Val {
        self.integer(self.word, value)
    }

    fn add(&mut self, meta: Meta) -> Option<Md> {
        self.meta.push(meta);
        Some(Md::New(self.meta.len() as u32 - 1))
    }

    fn meta_value(&mut self, kind: u64, value: Val) -> Option<Md> {
        if let Some(&md) = self.meta_values.get(&(kind, value)) {
            return Some(md);
        }
        let md = self.add(Meta::Value(kind, value));
        self.meta_values.extend(md.map(|md| ((kind, value), md)));
        md
    }

    fn meta_word(&mut self, value: i64) -> Option<Md> {
        let word = self.word(value);
        self.meta_value(self.word, word)
    }

    fn meta_node(&mut self, of: Vec<Option<Md>>) -> Option<Md> {
        self.add(Meta::Node(of))
    }

    fn meta_words(&mut self, values: &[i64]) -> Option<Md> {
        let of = values.iter().map(|&v| self.meta_word(v)).collect();
        self.meta_node(of)
    }

    fn meta_text(&mut self, text: &str) -> Option<Md> {
        self.add(Meta::Text(text.to_owned()))
    }

    fn meta_number(&self, md: Option<Md>) -> u64 {
        match md {
            Some(Md::Old(n)) => u64::from(n) + 1,
            Some(Md::New(n)) => self.s.metadata.len() as u64 + u64::from(n) + 1,
            None => 0,
        }
    }

    fn change(&mut self, item: usize) -> &mut Change {
        self.changes.entry(item).or_default()
    }

    /// What the program binds, each with a variable of its own.
    fn bind(&mut self) -> Res<()> {
        let classes = self.s.meta_node(self.entry.resources + 1)?.to_vec();
        if classes.len() != 4 {
            return Err("a table of what is bound in another form");
        }
        // The values the metadata has already: a number named twice is one node.
        for (at, &item) in self.s.metadata.iter().enumerate() {
            if let [2, kind, value] = *self.s.record(item) {
                self.meta_values.entry((kind, Val::Old(value as u32))).or_insert(Md::Old(at as u32));
            }
        }
        let address = self.pointer(self.handle, 0);
        for (class, &list) in classes.iter().enumerate() {
            if list == 0 {
                continue;
            }
            for of in self.s.meta_node(list)?.to_vec() {
                let fields = self.s.meta_node(of)?.to_vec();
                let record = self.s.metadata[of as usize - 1];
                if fields.len() < 7 {
                    return Err("something bound in a form this does not know");
                }
                let number = |s: &Scan, at: usize| s.meta_integer(fields[at]).map(|v| v as u32);
                let (id, space, lower) = (number(&self.s, 0)?, number(&self.s, 3)?, number(&self.s, 4)?);
                if number(&self.s, 5)? != 1 {
                    return Err("an array of what is bound");
                }
                let (pointer, _) = self.s.meta_value(fields[1])?;
                let shape = match class {
                    2 => 13,
                    3 => 14,
                    _ => number(&self.s, 6)?,
                };
                // An unordered view says whether it is coherent everywhere, has a counter and is written in the order of the pixels; and,
                // among what else there is to say of it, whether 64 bits of it are changed in one step.
                let said = |s: &Scan, at: usize, bit: u32| Ok::<u32, &'static str>(if fields.get(at).map(|&f| s.meta_integer(f)).ok_or("an unordered view in another form")?? != 0 { bit } else { 0 });
                let mut flags = if class == 1 { said(&self.s, 7, 1)? | said(&self.s, 8, 2)? | said(&self.s, 9, 4)? } else { 0 };
                if class == 1 && let Some(&more) = fields.get(10).filter(|&&more| more != 0) {
                    for pair in self.s.meta_node(more)?.chunks(2) {
                        let &[tag, of] = pair else { return Err("an unordered view in another form") };
                        if self.s.meta_integer(tag)? == 3 && self.s.meta_integer(of)? != 0 {
                            flags |= 16;
                        }
                    }
                }
                let name = format!("wg_{}_{}_{id}_s{space}_r{lower}", self.ask.export, ["srv", "uav", "cbv", "smp"][class]);
                let variable = self.variables.len() as u32;
                let cast = self.constant(pointer, Constant::Cast { from: address, of: Val::Variable(variable) });
                let mut new: Vec<Option<Md>> = fields.iter().map(|&f| f.checked_sub(1).map(|f| Md::Old(f as u32))).collect();
                new[1] = self.meta_value(pointer, cast);
                new[2] = self.meta_text(&name);
                let mut bound = (space, lower);
                // A sampler of the root signature: its place in the state object.
                if class == 3 && space == 0 {
                    bound = *self.ask.samplers.get(lower as usize).ok_or("a sampler the root signature does not have")?;
                    new[3] = self.meta_word(bound.0.into());
                    new[4] = self.meta_word(bound.1.into());
                }
                let node = [3].into_iter().chain(new.iter().map(|&md| self.meta_number(md))).collect();
                self.change(record).instead = Some(vec![node]);
                self.variables.push(name);
                self.resources.push(Resource { class: class as u32, id, code: (space, lower), bound, shape, flags, variable, used: false });
            }
        }
        Ok(())
    }

    /// Reads an instruction's record: its operands, and whether it makes a value. `next` is the number of the value made next.
    fn read(&self, r: &[u64], next: u32) -> Res<(Vec<Op>, bool)> {
        struct Reader<'r> {
            r: &'r [u64],
            at: usize,
            next: u32,
            ops: Vec<Op>,
        }
        impl Reader<'_> {
            fn take(&mut self) -> Res<u64> {
                self.at += 1;
                self.r.get(self.at - 1).copied().ok_or("an instruction that ends early")
            }
            fn left(&self) -> usize {
                self.r.len().saturating_sub(self.at)
            }
            fn plain(&mut self, count: usize) -> Res<()> {
                for _ in 0..count {
                    let value = self.take()?;
                    self.ops.push(Op::Plain(value));
                }
                Ok(())
            }
            fn rest(&mut self) -> Res<()> {
                self.plain(self.left())
            }
            fn value(&mut self) -> Res<u32> {
                Ok(self.next.wrapping_sub(self.take()? as u32))
            }
            fn back(&mut self) -> Res<()> {
                let value = self.value()?;
                self.ops.push(Op::Back(Val::Old(value)));
                Ok(())
            }
            fn typed(&mut self) -> Res<()> {
                let value = self.value()?;
                let kind = if value >= self.next { Some(self.take()?) } else { None };
                self.ops.push(Op::Typed(Val::Old(value), kind));
                Ok(())
            }
            fn number(&mut self) -> Res<()> {
                let value = self.take()? as u32;
                self.ops.push(Op::Number(Val::Old(value)));
                Ok(())
            }
        }
        let mut o = Reader { r, at: 1, next, ops: Vec::with_capacity(r.len()) };
        let makes = match r[0] {
            // Two operands and what is done with them; a comparison.
            2 | 28 => {
                o.typed()?;
                o.back()?;
                o.rest()?;
                true
            }
            // A value as another type.
            3 => {
                o.typed()?;
                o.plain(2)?;
                true
            }
            // The address of an element.
            43 => {
                o.plain(2)?;
                while o.left() != 0 {
                    o.typed()?;
                }
                true
            }
            // One of two values, by a third.
            29 => {
                o.typed()?;
                o.back()?;
                o.typed()?;
                true
            }
            // The end of the function.
            10 => {
                if o.left() != 0 {
                    o.typed()?;
                }
                false
            }
            // A branch, with a condition where it has two ways.
            11 => {
                if o.left() == 1 {
                    o.plain(1)?;
                } else {
                    o.plain(2)?;
                    o.back()?;
                }
                false
            }
            // A branch of many ways: the cases are constants by their numbers.
            12 => {
                if r.get(1).is_none_or(|kind| kind >> 16 != 0) {
                    return Err("a switch in a form this does not know");
                }
                o.plain(1)?;
                o.back()?;
                o.plain(1)?;
                while o.left() != 0 {
                    o.number()?;
                    o.plain(1)?;
                }
                false
            }
            15 => false,
            // One of the values of the blocks that lead here.
            16 => {
                o.plain(1)?;
                while o.left() != 0 {
                    let by = o.take()?;
                    let back = if by & 1 == 0 { (by >> 1) as i64 } else { -((by >> 1) as i64) };
                    let value = u32::try_from(i64::from(next) - back).map_err(|_| "a phi of a value that cannot be")?;
                    o.ops.push(Op::Signed(Val::Old(value)));
                    o.plain(1)?;
                }
                true
            }
            // Memory of the function's own: its size is a constant by its number.
            19 => {
                o.plain(2)?;
                o.number()?;
                o.plain(1)?;
                true
            }
            // A read of memory; a member of a value.
            20 | 26 => {
                o.typed()?;
                o.rest()?;
                true
            }
            // A write to memory; a member of a value put in.
            44 | 27 => {
                o.typed()?;
                o.typed()?;
                o.rest()?;
                r[0] == 27
            }
            // A call, which says its function's type.
            34 => {
                let flags = r.get(2).copied().unwrap_or(0);
                if flags >> 15 & 1 == 0 || flags >> 17 & 1 != 0 {
                    return Err("a call in a form this does not know");
                }
                o.plain(3)?;
                o.typed()?;
                let kind = self.kinds.get(r[3] as usize).ok_or("a call of a function without a type")?;
                let [21, 0, returns, takes @ ..] = &kind[..] else { return Err("a call of what is no function") };
                if takes.len() != o.left() {
                    return Err("a call with other operands than its function takes");
                }
                while o.left() != 0 {
                    o.back()?;
                }
                self.kinds.get(*returns as usize).ok_or("a function that gives a type that is not there")?[..] != [2]
            }
            _ => return Err("an instruction this does not know"),
        };
        if o.left() != 0 {
            return Err("an instruction with more in it than is known");
        }
        Ok((o.ops, makes))
    }

    fn make(&mut self, code: u64, ops: Vec<Op>) -> Val {
        let value = Val::Made(self.made_numbers.len() as u32);
        self.made_numbers.push(0);
        self.code.push(Instruction { code, ops, makes: Some(value), from: None });
        value
    }

    fn call(&mut self, function: (Val, u64), operands: &[Val]) -> Val {
        let ops = Self::call_of(function, operands);
        self.make(34, ops)
    }

    fn call_of(function: (Val, u64), operands: &[Val]) -> Vec<Op> {
        let mut ops = vec![Op::Plain(0), Op::Plain(1 << 15), Op::Plain(function.1), Op::Typed(function.0, None)];
        ops.extend(operands.iter().map(|&v| Op::Back(v)));
        ops
    }

    /// `a` and `b` by an operation of two integers (0: their sum, 2: their product, 10: the bits both have).
    fn both(a: Val, b: Val, how: u64) -> Vec<Op> {
        vec![Op::Typed(a, None), Op::Back(b), Op::Plain(how)]
    }

    /// The function's instructions, with a node's in the place of a compute program's.
    fn rewrite(&mut self) -> Res<()> {
        let (word, handle) = (self.word, self.handle);
        let &[20, 0, address] = &self.kinds[handle as usize][..] else { return Err("a handle in another form") };
        // The record: its handle, which is told what it is, and from that the one word in it.
        let record_handle = self.structure("dx.types.NodeRecordHandle", &[address])?;
        let record_info = self.structure("dx.types.NodeRecordInfo", &[word, word])?;
        let record = self.structure("struct.WgGroupRec", &[word])?;
        let record_at = self.pointer(record, 6);
        self.pointer(word, 6);
        let create = self.declared("dx.op.createNodeInputRecordHandle", record_handle, &[word, word], READ_NONE)?;
        let annotate = self.declared("dx.op.annotateNodeRecordHandle", record_handle, &[word, record_handle, record_info], READ_NONE)?;
        let pointer = self.declared("dx.op.getNodeRecordPtr.struct.WgGroupRec", record_at, &[word, record_handle, word], READ_NONE)?;
        let (nought, size, kind) = (self.word(0), self.word(RECORD_BYTES), self.word(DISPATCH_RECORD));
        let operation = self.word(CREATE_NODE_INPUT_RECORD_HANDLE);
        let made = self.call(create, &[operation, nought]);
        let info = self.constant(record_info, Constant::Aggregate(vec![kind, size]));
        let operation = self.word(ANNOTATE_NODE_RECORD_HANDLE);
        let said = self.call(annotate, &[operation, made, info]);
        let operation = self.word(GET_NODE_RECORD_PTR);
        let at = self.call(pointer, &[operation, said, nought]);
        let at = self.make(43, vec![Op::Plain(0), Op::Plain(record), Op::Typed(at, None), Op::Typed(nought, None), Op::Typed(nought, None)]);
        let packed = self.make(20, vec![Op::Typed(at, None), Op::Plain(word), Op::Plain(3), Op::Plain(0)]);
        let mask = self.word(GROUP_MASK);
        let group = self.make(2, Self::both(packed, mask, 10));

        let [from_binding, group_id, thread_id] = ["dx.op.createHandleFromBinding", "dx.op.groupId.i32", "dx.op.threadId.i32"].map(|name| self.s.function(name));
        let mut next = self.s.values + self.s.own;
        for item in self.s.instructions.clone() {
            let r = self.s.record(item).to_vec();
            let (mut ops, makes) = self.read(&r, next)?;
            let makes = makes.then(|| {
                next += 1;
                Val::Old(next - 1)
            });
            let called = match (r[0], ops.get(3)) {
                (34, Some(&Op::Typed(Val::Old(function), _))) => Some(function),
                _ => None,
            };
            let operand = |at: usize| match ops.get(4 + at) {
                Some(&Op::Back(Val::Old(value))) => Ok(value),
                _ => Err("a call without the operand it needs"),
            };
            let mut code = r[0];
            if called.is_some() && called == from_binding {
                // The binding: lowest and highest register, the space, the class; then the register of this one.
                let (binding, register) = (operand(1)?, self.s.integer(operand(2)?)?);
                let fields: Vec<i64> = match self.s.record(self.s.constants.get(&binding).ok_or("a binding that is no constant")?.1) {
                    [2] => vec![0; 4],
                    [7, of @ ..] if of.len() == 4 => of.iter().map(|&v| self.s.integer(v as u32)).collect::<Res<_>>()?,
                    _ => return Err("a binding in a form this does not know"),
                };
                if fields[0] != register || fields[1] != register {
                    return Err("an array of what is bound");
                }
                let place = (fields[3], (fields[2], register));
                let bound = self.resources.iter_mut().find(|b| (i64::from(b.class), (i64::from(b.code.0), i64::from(b.code.1))) == place);
                let bound = bound.ok_or("a binding the program's table does not have")?;
                bound.used = true;
                let variable = Val::Variable(bound.variable);
                let for_lib = self.declared("dx.op.createHandleForLib.dx.types.Handle", handle, &[word, handle], READ_ONLY)?;
                let read = self.make(20, vec![Op::Typed(variable, None), Op::Plain(handle), Op::Plain(3), Op::Plain(0)]);
                let operation = self.word(CREATE_HANDLE_FOR_LIB);
                ops = Self::call_of(for_lib, &[operation, read]);
            } else if called.is_some() && called == group_id {
                // The group: in x the record's, else the first.
                let first = if self.s.integer(operand(1)?)? == 0 { group } else { nought };
                (code, ops) = (2, Self::both(first, nought, 0));
            } else if called.is_some() && called == thread_id {
                // The thread of the whole dispatch: the group's first and the thread's place in the group.
                let axis = operand(1)?;
                let in_group = self.declared("dx.op.threadIdInGroup.i32", word, &[word, word], READ_NONE)?;
                let operation = self.word(THREAD_ID_IN_GROUP);
                let within = self.call(in_group, &[operation, Val::Old(axis)]);
                let first = match self.s.integer(axis)? {
                    0 => {
                        let across = self.word(self.entry.threads[0].into());
                        self.make(2, Self::both(group, across, 2))
                    }
                    _ => nought,
                };
                (code, ops) = (2, if first == nought { Self::both(within, nought, 0) } else { Self::both(first, within, 0) });
            }
            self.code.push(Instruction { code, ops, makes, from: Some(item) });
        }
        self.gone = [from_binding, group_id, thread_id].into_iter().flatten().collect();
        Ok(())
    }

    fn flags(&self) -> u64 {
        self.entry.flags | if self.resources.iter().any(|r| r.class == 1) { VIEWS_APART } else { 0 }
    }

    /// The metadata of a library with one node in it.
    fn describe(&mut self) -> Res<()> {
        let Entry { function, threads_of, wave, resources, .. } = self.entry;
        let (function, threads, resources) = (Some(Md::Old(function as u32 - 1)), Some(Md::Old(threads_of as u32 - 1)), Some(Md::Old(resources as u32)));
        // DXIL 1.8, for a validator of 1.8; a library of Shader Model 6.8.
        let version = self.meta_words(&[1, 8]);
        let (library, six, eight) = (self.meta_text("lib"), self.meta_word(6), self.meta_word(8));
        let model = self.meta_node(vec![library, six, eight]);
        // What the function takes and gives: nothing.
        let (empty, nought, one) = (self.meta_node(Vec::new()), self.meta_word(0), self.meta_word(1));
        let returns = self.meta_node(vec![nought, empty, empty]);
        let all = self.meta_node(vec![returns]);
        let annotations = self.meta_node(vec![one, function, all]);
        // The module's own entry has what is bound and the flags, the function's what kind of node it is.
        let long = self.kind(&[7, 64]);
        let flags = self.integer(long, self.flags() as i64);
        let flags = self.meta_value(long, flags);
        let of_module = self.meta_node(vec![nought, flags]);
        let no_name = self.meta_text("");
        let module = self.meta_node(vec![None, no_name, None, resources, of_module]);
        let (array, index) = (self.meta_text(self.ask.array), self.meta_word(self.ask.index.into()));
        let id = self.meta_node(vec![array, index]);
        let grid = self.meta_words(&[1, 1, 1]);
        // The record: its size and how it is aligned.
        let size = self.meta_words(&[0, RECORD_BYTES, 2, RECORD_BYTES]);
        let (two, kind) = (self.meta_word(2), self.meta_word(DISPATCH_RECORD));
        let record = self.meta_node(vec![one, kind, two, size]);
        let records = self.meta_node(vec![record]);
        let spaces = self.meta_node(vec![nought]);
        // The kind of shader (a node) and how it is launched (broadcasting); the wave; its name in the graph, its row of local root
        // arguments, its grid and its records; the threads of a group; the spaces registers are given in.
        let mut properties = vec![eight, self.meta_word(15), self.meta_word(13), one];
        if let Some(wave) = wave {
            properties.extend([self.meta_word(23), self.meta_words(&[wave.into(), 0, 0])]);
        }
        properties.extend([self.meta_word(15), id, self.meta_word(16), index, self.meta_word(18), grid, self.meta_word(20), records]);
        properties.extend([self.meta_word(4), threads, self.meta_word(5), spaces]);
        let properties = self.meta_node(properties);
        let name = self.meta_text(self.ask.export);
        let node = self.meta_node(vec![function, name, None, None, properties]);
        // (A list names its nodes by their numbers, a node what is in it by the number and one.)
        let list = |m: &Self, of: &[Option<Md>]| [10].into_iter().chain(of.iter().map(|&md| m.meta_number(md) - 1)).collect::<Vec<u64>>();
        for (name, of) in [("dx.version", vec![version]), ("dx.valver", vec![version]), ("dx.shaderModel", vec![model]), ("dx.entryPoints", vec![module, node])] {
            let item = *self.s.named.get(name).ok_or("a program without the lists every one has")?;
            self.change(item).instead = Some(vec![list(self, &of)]);
        }
        let annotations = list(self, &[annotations]);
        match self.s.named.get("dx.typeAnnotations") {
            Some(&item) => self.change(item).instead = Some(vec![annotations]),
            None => {
                let item = self.s.named["dx.entryPoints"];
                self.change(item).after = vec![[4].into_iter().chain(chars("dx.typeAnnotations")).collect(), annotations];
            }
        }
        Ok(())
    }

    /// By how much the numbers move on behind the variables, behind the functions and behind the constants outside of the function.
    fn moved(&self) -> [u32; 3] {
        let variables = self.variables.len() as u32;
        let functions = variables + self.functions.len() as u32 - self.gone.len() as u32;
        [variables, functions, functions + self.constants.len() as u32]
    }

    /// The number of a value in the module as it is written.
    fn number(&self, value: Val) -> Res<u32> {
        let (variables, functions, gone) = (self.s.variables.len() as u32, self.s.functions.len() as u32, self.gone.len() as u32);
        let moved = self.moved();
        Ok(match value {
            Val::Old(v) if v < variables => v,
            Val::Old(v) if v < variables + functions => {
                if self.gone.contains(&v) {
                    return Err("a use of a function that is gone");
                }
                v + moved[0] - self.gone.iter().filter(|&&g| g < v).count() as u32
            }
            Val::Old(v) if v < self.s.values => v + moved[1],
            Val::Old(v) if v < self.s.values + self.s.own => v + moved[2],
            Val::Old(v) => *self.old_numbers.get(&v).ok_or("a value nothing makes")?,
            Val::Variable(n) => variables + n,
            Val::Function(n) => variables + functions + moved[0] - gone + n,
            Val::Constant(n) => self.s.values + moved[1] + n,
            Val::Made(n) => self.made_numbers[n as usize],
        })
    }

    fn write(&self, i: &Instruction, next: u32) -> Res<Vec<u64>> {
        let mut r = vec![i.code];
        for op in &i.ops {
            match *op {
                Op::Plain(value) => r.push(value),
                Op::Back(value) => r.push(next.wrapping_sub(self.number(value)?).into()),
                Op::Typed(value, kind) => {
                    let number = self.number(value)?;
                    r.push(next.wrapping_sub(number).into());
                    if number >= next {
                        r.push(kind.ok_or("a value that comes later, of a type nobody said")?);
                    }
                }
                Op::Signed(value) => {
                    let back = i64::from(next) - i64::from(self.number(value)?);
                    r.push(if back >= 0 { (back as u64) << 1 } else { (back.unsigned_abs() << 1) | 1 });
                }
                Op::Number(value) => r.push(self.number(value)?.into()),
            }
        }
        Ok(r)
    }

    /// The bitcode with all of it in its place.
    fn finish(mut self) -> Res<Vec<u8>> {
        let s = &self.s;
        // The values the instructions make, in their new order.
        let first = s.values + s.own + self.moved()[2];
        let mut next = first;
        let mut places: Map<usize, u64> = Map::default();
        for (at, i) in self.code.iter().enumerate() {
            places.extend(i.from.map(|item| (item, at as u64)));
            match i.makes {
                Some(Val::Old(v)) => _ = self.old_numbers.insert(v, next),
                Some(Val::Made(n)) => self.made_numbers[n as usize] = next,
                Some(_) => return Err("an instruction that makes what is none of its own"),
                None => continue,
            }
            next += 1;
        }
        let mut changes = std::mem::take(&mut self.changes);
        let m = &self;
        let mut change = Changes(&mut changes);

        // Types, attributes, variables and functions.
        change.at(s.type_count).instead = Some(vec![vec![1, m.kinds.len() as u64]]);
        change.at(s.types[s.types.len() - 1]).after = m.new_kinds.clone();
        change.at(s.groups[s.groups.len() - 1]).after = m.new_groups.clone();
        change.at(s.lists[s.lists.len() - 1]).after = m.new_lists.clone();
        // (A variable that is ours to read, made elsewhere, of four bytes' alignment.)
        let variables = vec![vec![7, m.handle, 3, 0, 0, 3, 0]; m.variables.len()];
        // (What a variable of the program's starts as is a constant by its number and one.)
        for &item in &s.variables {
            let mut r = s.record(item).to_vec();
            if r[3] != 0 {
                r[3] = u64::from(m.number(Val::Old(r[3] as u32 - 1))?) + 1;
                change.at(item).instead = Some(vec![r]);
            }
        }
        match s.variables.last() {
            Some(&last) => change.at(last).after = variables,
            None => change.at(s.functions[0].item).before = variables,
        }
        for (at, f) in s.functions.iter().enumerate() {
            if m.gone.contains(&((s.variables.len() + at) as u32)) {
                change.at(f.item).instead = Some(Vec::new());
            }
        }
        let declared = m.functions.iter().map(|&(kind, attributes, _)| vec![8, kind, 0, 1, 0, attributes, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        change.at(s.functions[s.functions.len() - 1].item).after = declared.collect();
        for &(item, _, _) in &s.symbols {
            let r = s.record(item);
            let value = r[1] as u32;
            let new = if m.gone.contains(&value) {
                Vec::new()
            } else if value == m.entry.value {
                vec![[1, u64::from(m.number(Val::Old(value))?)].into_iter().chain(chars(m.ask.export)).collect()]
            } else {
                vec![[&[1, u64::from(m.number(Val::Old(value))?)][..], &r[2..]].concat()]
            };
            change.at(item).instead = Some(new);
        }
        let named = |value: Val, name: &str| Ok::<_, &'static str>([1, u64::from(m.number(value)?)].into_iter().chain(chars(name)).collect::<Vec<u64>>());
        let variables = m.variables.iter().enumerate().map(|(n, name)| named(Val::Variable(n as u32), name));
        let functions = m.functions.iter().enumerate().map(|(n, f)| named(Val::Function(n as u32), &f.2));
        change.at(s.last_symbol).after = variables.chain(functions).collect::<Res<_>>()?;
        for &item in &s.inner_symbols {
            if let [1, value, name @ ..] = s.record(item) {
                change.at(item).instead = Some(vec![[&[1, u64::from(m.number(Val::Old(*value as u32))?)][..], name].concat()]);
            }
        }

        // Constants: those made of other values name them by their numbers.
        let old = |value: u64| m.number(Val::Old(value as u32)).map(u64::from);
        for &item in &s.made_of {
            let new = match s.record(item) {
                [7, of @ ..] => [Ok(7)].into_iter().chain(of.iter().map(|&v| old(v))).collect::<Res<Vec<u64>>>()?,
                &[11, how, kind, value] => vec![11, how, kind, old(value)?],
                // The type it points at where the count is odd, then a type and a value each.
                [code, of @ ..] => {
                    let mut new = vec![*code];
                    for (at, &v) in of.iter().enumerate() {
                        new.push(if (at + of.len()) % 2 == 0 { v } else { old(v)? });
                    }
                    new
                }
                [] => continue,
            };
            change.at(item).instead = Some(vec![new]);
        }
        let mut constants = Vec::with_capacity(2 * m.constants.len());
        for (kind, what) in &m.constants {
            constants.push(vec![1, *kind]);
            constants.push(match what {
                Constant::Integer(v) => vec![4, if *v >= 0 { (*v as u64) << 1 } else { (v.unsigned_abs() << 1) | 1 }],
                Constant::Aggregate(of) => [Ok(7)].into_iter().chain(of.iter().map(|&v| m.number(v).map(u64::from))).collect::<Res<_>>()?,
                Constant::Cast { from, of } => vec![11, 11, *from, m.number(*of)?.into()],
            });
        }
        change.at(s.last_constant).after = constants;

        // Metadata: a value by its number.
        for &item in &s.metadata {
            if let [2, kind, value] = *s.record(item) {
                change.at(item).instead = Some(vec![vec![2, kind, old(value)?]]);
            }
        }
        let mut meta = Vec::with_capacity(m.meta.len());
        for new in &m.meta {
            meta.push(match new {
                Meta::Text(text) => [1].into_iter().chain(chars(text)).collect(),
                Meta::Value(kind, value) => vec![2, *kind, m.number(*value)?.into()],
                Meta::Node(of) => [3].into_iter().chain(of.iter().map(|&md| m.meta_number(md))).collect(),
            });
        }
        change.at(s.metadata[s.metadata.len() - 1]).after = meta;
        // What is attached to an instruction names it by its place among them.
        for &item in &s.attachments {
            let r = s.record(item);
            if r.len() % 2 == 0 {
                let place = *r.get(1).and_then(|&at| places.get(s.instructions.get(at as usize)?)).ok_or("something attached to no instruction")?;
                change.at(item).instead = Some(vec![[&[11, place][..], &r[2..]].concat()]);
            }
        }

        // The instructions: those put in stand in front of the program's own that follows them.
        let (mut next, mut ahead) = (first, Vec::new());
        for i in &m.code {
            ahead.push(m.write(i, next)?);
            next += u32::from(i.makes.is_some());
            if let Some(item) = i.from {
                change.at(item).instead = Some(std::mem::take(&mut ahead));
            }
        }
        if !ahead.is_empty() {
            return Err("instructions behind the function's end");
        }

        let mut edits = Edits::default();
        for (item, c) in changes {
            let own = c.instead.unwrap_or_else(|| vec![s.record(item).to_vec()]);
            edits.insert(item, c.before.into_iter().chain(own).chain(c.after).collect());
        }
        s.module.with(&edits).ok_or("bitcode that does not go together")
    }

    /// The table a runtime reads the library's one function from, as Microsoft's compiler writes it.
    fn runtime_data(&self, features: u64) -> Vec<u8> {
        #[derive(Default)]
        struct Arrays {
            words: Vec<u32>,
            starts: Vec<usize>,
        }
        impl Arrays {
            /// An array is there once, however often it is asked for.
            fn of(&mut self, values: &[u32]) -> u32 {
                let same = |&start: &usize| self.words[start] as usize == values.len() && self.words[start + 1..][..values.len()] == *values;
                if let Some(&start) = self.starts.iter().find(|s| same(s)) {
                    return start as u32;
                }
                self.starts.push(self.words.len());
                self.words.push(values.len() as u32);
                self.words.extend_from_slice(values);
                *self.starts.last().unwrap_or(&0) as u32
            }
        }
        let (mut texts, mut arrays) = (vec![0u8], Arrays::default());
        let mut text = |text: &str| {
            let at = texts.len() as u32;
            texts.extend_from_slice(text.as_bytes());
            texts.push(0);
            at
        };
        // What is bound, in the order of the classes there: constants, samplers, views, unordered views.
        let order = [2, 3, 0, 1];
        let bound: Vec<&Resource> = order.iter().flat_map(|&class| self.resources.iter().filter(move |r| r.class == class)).collect();
        let mut resources = Vec::with_capacity(bound.len());
        for r in &bound {
            let name = text(&self.variables[r.variable as usize]);
            resources.push([r.class, r.shape, r.id, r.bound.0, r.bound.1, r.bound.1, name, r.flags]);
        }
        let used: Vec<u32> = (0..).zip(&bound).filter(|(_, r)| r.used).map(|(n, _)| n).collect();
        let used = arrays.of(&used);
        let name = text(self.ask.export);
        let array = text(self.ask.array);
        let wave = self.entry.wave.unwrap_or(0) & 0xff;
        // The function: a node of Shader Model 6.8 that depends on no other; the wave it wants; the first row of the nodes' table.
        let function = [name, name, used, u32::MAX, NODE, 0, 0, (features & !MANY_VIEWS) as u32, (features >> 32) as u32, 1 << NODE, NODE_6_8, wave | wave << 8, 0];
        // Its name in the graph, the threads of a group, its row of local root arguments, its grid.
        let threads = arrays.of(&self.entry.threads);
        let grid = arrays.of(&[1, 1, 1]);
        let said = [[1, 0], [2, threads], [6, self.ask.index], [4, grid]];
        let said_all = arrays.of(&[0, 1, 2, 3]);
        // The record: its size and how it is aligned.
        let of_record = [[4, RECORD_BYTES as u32], [8, RECORD_BYTES as u32]];
        let of_record_all = arrays.of(&[0, 1]);
        let inputs = arrays.of(&[0]);
        let outputs = arrays.of(&[]);
        // Broadcasting; no memory the group shares.
        let node = [1, 0, said_all, outputs, inputs];

        fn table<const N: usize>(rows: &[[u32; N]]) -> Vec<u8> {
            let mut out = [(rows.len() as u32).to_le_bytes(), (4 * N as u32).to_le_bytes()].concat();
            out.extend(rows.iter().flatten().flat_map(|w| w.to_le_bytes()));
            out
        }
        texts.resize(texts.len().next_multiple_of(4), 0);
        let parts: [(u32, Vec<u8>); 9] = [
            (1, texts),
            (3, table(&resources)),
            (4, table(&[function])),
            (2, arrays.words.iter().flat_map(|w| w.to_le_bytes()).collect()),
            (7, table(&[[array, self.ask.index]])),
            (9, table(&said)),
            (8, table(&of_record)),
            (10, table(&[[DISPATCH_RECORD as u32, of_record_all]])),
            (11, table(&[node])),
        ];
        // The version of the table, the parts and where each begins.
        let mut out = [0x10u32.to_le_bytes(), (parts.len() as u32).to_le_bytes()].concat();
        let mut at = 8 + 4 * parts.len();
        for (_, data) in &parts {
            out.extend((at as u32).to_le_bytes());
            at += 8 + data.len();
        }
        for (kind, data) in &parts {
            out.extend(kind.to_le_bytes());
            out.extend((data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }
}

/// The library with `code`, a compute program's container, as the node `ask` says. The reason where that cannot be.
pub(in super::super) fn node(code: &[u8], ask: &Node) -> Result<Vec<u8>, String> {
    make(code, ask).map_err(|why| format!("{}: {why}", ask.export))
}

fn make(code: &[u8], ask: &Node) -> Res<Vec<u8>> {
    let container = Container::parse(code).ok_or("no container")?;
    let dxil = part(&container, DXIL).ok_or("a container without code")?;
    let features = part(&container, SFI0).and_then(|f| Some(u64::from_le_bytes(*f.first_chunk()?))).ok_or("a container that does not say its features")?;
    let head = |at: usize| word(dxil, at).ok_or("code without a head");
    if head(0)? >> 16 != COMPUTE || head(16)? != 16 || head(20)? as usize + 24 != dxil.len() {
        return Err("no compute program");
    }
    let mut m = Maker::new(Scan::of(Module::parse(&dxil[24..]).ok_or("bitcode this does not read")?)?, ask)?;
    m.bind()?;
    m.rewrite()?;
    // (A compiler leaves nothing bound that nothing reads, and which of it a library's table then lists is not known here.)
    if m.resources.is_empty() || m.resources.iter().any(|r| !r.used) {
        return Err("something bound that the program does not read, or nothing");
    }
    m.describe()?;
    let data = m.runtime_data(features);
    let bitcode = m.finish()?;
    let mut code = dxil[..24].to_vec();
    put(&mut code, 0, LIBRARY_6_8);
    put(&mut code, 4, ((24 + bitcode.len()) / 4) as u32);
    put(&mut code, 12, DXIL_1_8);
    put(&mut code, 20, bitcode.len() as u32);
    code.extend(bitcode);
    Ok(whole(&[(SFI0, Cow::Owned(features.to_le_bytes().to_vec())), (RDAT, Cow::Owned(data)), (DXIL, Cow::Owned(code))]))
}
