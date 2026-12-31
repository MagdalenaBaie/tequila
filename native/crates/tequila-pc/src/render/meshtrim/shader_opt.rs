//! Dead values left by removing mesh exports. Adapted from EngineHook's
//! dead::dead and bits_read::bits_read (GPL-3.0-or-later). Works on the
//! translator's and DXC's scalar LLVM records, after the interface edits,
//! including function-local `CONSTANTS`, `ATTACHMENTS`/`SYMBOLS` remapping,
//! groupshared/alloca `gep`/`load`/`store`, and dead read-only CBV/SRV loads.
//! No changes to instruction order, arithmetic semantics, control flow, or
//! memory writes.

use super::{
    ATTACHMENTS, CONSTANTS, Edits, FUNCTION, Module, OnceLock, Out, Program, Range, SYMBOLS, What,
    put,
};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| asked(&std::env::var("LARP_PC_SHADER_IR_OPT").unwrap_or_default()))
}

fn asked(value: &str) -> bool {
    !matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false"
    )
}

// Both the preparation stamp (pack::ours) and the individual trimmed PSO
// names (Recipe::variant_of) include this. Rollback reuses the original keys.
pub(super) fn version(enabled: bool) -> &'static [u8] {
    if enabled {
        b"without what nothing reads 3"
    } else {
        b"without what nothing reads 1"
    }
}

pub(super) fn version_all(enabled: bool) -> &'static [u8] {
    if enabled {
        b"without what nothing reads 3 all"
    } else {
        b"without what nothing reads 1 all"
    }
}

pub(super) fn arithmetic(name: &str) -> bool {
    matches!(name, "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32")
        || matches!(
            name.strip_prefix("dx.op.").and_then(|s| s.split_once('.')),
            Some((
                "unary"
                    | "unaryBits"
                    | "binary"
                    | "binaryWithTwoOuts"
                    | "tertiary"
                    | "dot2"
                    | "dot3"
                    | "dot4"
                    | "isSpecialFloat",
                "f32" | "i32" | "f16" | "i16"
            ))
        )
}

/// Pure DXIL call families that `shader_opt` may drop when dead (with SRV
/// provenance verified on buffer loads). Used by `position_only` verification
/// as well as dead-code elimination.
pub(super) fn may_eliminate_call(name: &str) -> bool {
    arithmetic(name)
        || matches!(
            name,
            "dx.op.annotateHandle" | "dx.op.createHandleFromHeap"
        )
        || matches!(
            name.strip_prefix("dx.op.").and_then(|s| s.split_once('.')),
            Some((
                "cbufferLoadLegacy" | "rawBufferLoad" | "bufferLoad",
                "f32" | "i32" | "f16" | "i16" | "f64" | "i64"
            ))
        )
}

/// Operand slots containing relative value IDs in the LLVM 3.7 DXIL subset.
/// Types, flags, field indices, branch destinations and ALLOCA constant sizes
/// are literals/absolutes. PHI pairs alternate signed value distances and
/// absolute block numbers.
fn operands(r: &[u64]) -> Option<std::iter::StepBy<Range<usize>>> {
    let slots = match r {
        [2, _, _, _] | [2, _, _, _, _] | [28, _, _, _] | [28, _, _, _, _] => 1..3, // binop, cmp2 (+fmf)
        [3, _, _, _] | [26, _, _] | [20, _, _, _] | [20, _, _, _, _] => 1..2,      // cast, extractvalue, load
        [29, _, _, _] => 1..4,                                                     // select
        [10] | [11, _] | [19, _, _, _, _] => 0..0,                                 // ret, br, alloca (abs size)
        [11, _, _, _] => 3..4,                                                     // cond br
        [44, _, _, _, _] => 1..3,                                                  // store (ptr, val)
        [43, inbounds, _, _, _, ..] if *inbounds <= 1 => 3..r.len(),               // gep (ptr, idx...)
        [16, _, _, _, ..] if r.len() % 2 == 0 => return Some((2..r.len()).step_by(2)),
        [34, _, 32768, _, _, _, ..] => 4..r.len(), // explicit function type
        _ => return None,
    };
    Some(slots.step_by(1))
}

fn target(next: usize, operand: u64, phi: bool) -> Option<usize> {
    let distance = usize::try_from(operand >> u32::from(phi)).ok()?;
    if phi && operand & 1 != 0 {
        (distance != 0).then_some(next.checked_add(distance)?)
    } else {
        next.checked_sub(distance)
    }
}

/// Operand slots whose type is fixed by the instruction or an earlier operand,
/// so LLVM 3.7 writes forward references as 32-bit wrapped relative distances
/// without emitting an extra type word.
fn allows_untyped_fwd(code: u64, slot: usize) -> bool {
    matches!(
        (code, slot),
        (2 | 28 | 44, 2) | (29, 2 | 3) | (11, 3) | (34, 5..)
    )
}

fn target_val(next: usize, operand: u64, code: u64, slot: usize, limit: usize) -> Option<usize> {
    if code == 16 {
        return target(next, operand, true).filter(|&v| v < limit);
    }
    if let Ok(distance) = usize::try_from(operand)
        && let Some(back) = next.checked_sub(distance)
    {
        return Some(back);
    }
    if allows_untyped_fwd(code, slot)
        && let Ok(raw) = u32::try_from(operand)
        && raw & (1 << 31) != 0
    {
        let fwd = (next as u32).wrapping_sub(raw) as usize;
        return (fwd > next && fwd < limit).then_some(fwd);
    }
    None
}

/// A removed store has no record. The other store edits change argument IDs,
/// so the liveness walk and writer must both see those same edits.
fn instruction<'a>(module: &'a Module, edits: &'a Edits, item: usize) -> &'a [u64] {
    let r = module.record(item);
    if r.first() == Some(&34)
        && let Some(call) = edits.get(&item)
    {
        return call.first().map_or(&[], Vec::as_slice);
    }
    r
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HandleKind {
    Other,
    /// SRV handle from `createHandleFromBinding` (class == 0) or `createHandle` (class == 0).
    BindSrv,
    /// Non-sampler heap handle from `createHandleFromHeap`; needs `annotateHandle` to prove !IsUAV.
    HeapResource,
    /// `annotateHandle` verified as read-only buffer SRV (Typed/Raw/Structured, IsUAV/ROV/Coherent/Counter == 0).
    ProvenSrv,
}

impl HandleKind {
    fn is_read_only_srv(self) -> bool {
        matches!(self, Self::BindSrv | Self::ProvenSrv)
    }
}

struct Inst {
    item: usize,
    orig_inst: usize,
    next: usize,
    live: bool,
    call_fn: Option<usize>,
}

pub(super) struct Body {
    pub(super) range: Range<usize>,
    first: usize,
    instructions: Vec<Inst>,
    /// Old value number (including the number just past the end) to new.
    numbers: Vec<usize>,
    /// Whether each local value (`val - first`) survived.
    value_live: Vec<bool>,
    /// Original 0-based instruction index -> new 0-based instruction index.
    inst_map: Vec<Option<usize>>,
    /// Range of trailing sub-blocks (`ATTACHMENTS`, `SYMBOLS`) inside `FUNCTION`.
    trailing: Range<usize>,
}

pub(super) fn eliminate(p: &Program, edits: &Edits) -> Option<Vec<u8>> {
    let body = Body::build(p, edits)?;
    p.module.write(edits, Some(&body))
}

fn is_readonly_srv_properties(p: &Program, props_val: u64) -> bool {
    let Some(&(_, rec_item)) = p.constants.get(&props_val) else {
        return false;
    };
    // `%dx.types.ResourceProperties { i32 basic, i32 extra }`
    let &[7, basic_val, _extra_val] = p.module.record(rec_item) else {
        return false;
    };
    let Some(basic) = p.integer(basic_val) else {
        return false;
    };
    let basic = basic as u32;
    let kind = basic & 0xff;
    // ResourceKind: 10 = TypedBuffer, 11 = RawBuffer, 12 = StructuredBuffer.
    // Flags bits 12..15: IsUAV (0x1000), IsROV (0x2000), IsGloballyCoherent (0x4000), HasCounter (0x8000).
    matches!(kind, 10..=12) && (basic & 0xf000) == 0
}

fn is_bind_srv(p: &Program, resbind_val: u64) -> bool {
    let Some(&(_, rec_item)) = p.constants.get(&resbind_val) else {
        return false;
    };
    match *p.module.record(rec_item) {
        // zeroinitializer => ResBind { 0, 0, 0, class=0 (SRV) }
        [2] => true,
        // %dx.types.ResBind { i32 lower, i32 upper, i32 space, i8 class }
        [7, _, _, _, class_val] => p.integer(class_val) == Some(0),
        _ => false,
    }
}

impl Body {
    fn build(p: &Program, edits: &Edits) -> Option<Self> {
        let module = &p.module;
        let mod_first = usize::try_from(p.first).ok()?;
        let [1, _] = module.record(p.body.start) else {
            return None;
        };

        // Optional leading function-local CONSTANTS sub-block precedes all instructions.
        // Because its constants occupy `[mod_first, first)` and are never deleted, their
        // absolute value IDs remain invariant and the sub-block is copied verbatim.
        let mut cursor = p.body.start + 1;
        let mut local_consts = 0usize;
        while cursor < p.body.end && matches!(module.items[cursor].what, What::Other) {
            cursor += 1;
        }
        if cursor < p.body.end
            && matches!(module.items[cursor].what, What::Enter)
            && module.items[cursor].block == CONSTANTS
        {
            cursor += 1;
            loop {
                if cursor >= p.body.end {
                    return None;
                }
                let item = &module.items[cursor];
                match item.what {
                    What::Leave if item.block == CONSTANTS => {
                        cursor += 1;
                        break;
                    }
                    What::Enter | What::Leave => return None,
                    What::Other => {}
                    What::Record(_) => {
                        if item.block != CONSTANTS {
                            return None;
                        }
                        let r = module.record(cursor);
                        if r.first() != Some(&1) {
                            local_consts += 1;
                        }
                    }
                }
                cursor += 1;
            }
        }

        let first = mod_first.checked_add(local_consts)?;
        let inst_start = cursor;
        let mut instructions = Vec::with_capacity(p.body.end - inst_start);
        let mut definitions = Vec::with_capacity(p.body.end - inst_start);
        let mut handles: Vec<HandleKind> = Vec::with_capacity(p.body.end - inst_start);
        let mut open = Vec::new();
        let mut calls = p.calls.iter();
        let mut first_call_of: Vec<Option<usize>> = vec![None; mod_first];
        let mut orig_inst_count = 0usize;

        while cursor < p.body.end {
            let item = &module.items[cursor];
            if matches!(item.what, What::Enter) {
                break;
            }
            if item.block != FUNCTION {
                return None;
            }
            if matches!(item.what, What::Other) {
                cursor += 1;
                continue;
            }
            let r = module.record(cursor);
            let _ = operands(r)?;
            let orig_inst = orig_inst_count;
            orig_inst_count += 1;
            let next = first + definitions.len();

            let mut hkind = HandleKind::Other;
            let mut call_fn = None;
            let (makes, root) = match r[0] {
                10 | 11 | 44 => (false, true),
                19 => {
                    // ALLOCA: r[3] is an absolute value ID for the allocation count.
                    // Require it to be a module or local constant (< first) so it never shifts.
                    if r[3] >= first as u64 {
                        return None;
                    }
                    (true, true)
                }
                20 => {
                    // Non-volatile groupshared/alloca load has no side effects.
                    let volatile = r.last() != Some(&0);
                    (true, volatile)
                }
                29 => {
                    // Propagate proven SRV handle through select of two SRV handles.
                    if let (Some(t_val), Some(f_val)) = (target(next, r[1], false), target(next, r[2], false))
                        && let (Some(tl), Some(fl)) = (t_val.checked_sub(first), f_val.checked_sub(first))
                    {
                        match (handles.get(tl).copied(), handles.get(fl).copied()) {
                            (Some(a), Some(b)) if a.is_read_only_srv() && b.is_read_only_srv() => {
                                hkind = HandleKind::ProvenSrv;
                            }
                            (Some(HandleKind::HeapResource), Some(HandleKind::HeapResource)) => {
                                hkind = HandleKind::HeapResource;
                            }
                            _ => {}
                        }
                    }
                    (true, false)
                }
                34 => {
                    let call = calls.next()?;
                    if call.item != cursor
                        || call.next != next as u64
                        || call.instruction != orig_inst as u64
                    {
                        return None;
                    }
                    if edits.get(&cursor).is_some_and(Vec::is_empty) {
                        if call.makes {
                            return None;
                        }
                        cursor += 1;
                        continue;
                    }
                    let function = target(next, r[4], false)?;
                    if function >= mod_first {
                        return None;
                    }
                    call_fn = Some(function);
                    if first_call_of[function].is_none() {
                        first_call_of[function] = Some(instructions.len());
                    }

                    let op_code = target(next, r[5], false).and_then(|v| p.integer(v as u64));
                    let fn_name = p.functions.get(&(function as u64)).map(String::as_str).unwrap_or("");
                    let mut removable = call.makes && call.arithmetic;

                    if call.makes {
                        match fn_name {
                            "dx.op.createHandleFromBinding" if op_code == Some(217) && r.len() >= 9 => {
                                if let Some(rb) = target(next, r[6], false)
                                    && is_bind_srv(p, rb as u64)
                                {
                                    hkind = HandleKind::BindSrv;
                                }
                            }
                            "dx.op.createHandle" if op_code == Some(57) && r.len() >= 10 => {
                                if let Some(cls) = target(next, r[6], false)
                                    && p.integer(cls as u64) == Some(0)
                                {
                                    hkind = HandleKind::BindSrv;
                                }
                            }
                            "dx.op.createHandleFromHeap" if op_code == Some(218) && r.len() >= 9 => {
                                if let Some(is_samp) = target(next, r[7], false)
                                    && p.integer(is_samp as u64) == Some(0)
                                {
                                    hkind = HandleKind::HeapResource;
                                }
                                removable = true;
                            }
                            "dx.op.annotateHandle" if op_code == Some(216) && r.len() >= 8 => {
                                if let (Some(res), Some(props)) = (target(next, r[6], false), target(next, r[7], false))
                                    && let Some(local) = res.checked_sub(first)
                                    && matches!(
                                        handles.get(local),
                                        Some(HandleKind::BindSrv | HandleKind::HeapResource)
                                    )
                                    && is_readonly_srv_properties(p, props as u64)
                                {
                                    hkind = HandleKind::ProvenSrv;
                                }
                                removable = true;
                            }
                            _ if fn_name.starts_with("dx.op.cbufferLoadLegacy.") && op_code == Some(59) => {
                                removable = true;
                            }
                            _ if (fn_name.starts_with("dx.op.rawBufferLoad.") && op_code == Some(139)
                                || fn_name.starts_with("dx.op.bufferLoad.") && op_code == Some(68))
                                && r.len() >= 7 =>
                            {
                                if let Some(handle) = target(next, r[6], false)
                                    && let Some(local) = handle.checked_sub(first)
                                    && handles.get(local).is_some_and(|h| h.is_read_only_srv())
                                {
                                    removable = true;
                                }
                            }
                            _ => {}
                        }
                    }

                    (call.makes, !removable)
                }
                _ => (true, false),
            };
            if makes {
                definitions.push(instructions.len());
                handles.push(hkind);
            }
            if root {
                open.push(instructions.len());
            }
            instructions.push(Inst {
                item: cursor,
                orig_inst,
                next,
                live: root,
                call_fn,
            });
            cursor += 1;
        }

        // Validate trailing sub-blocks (ATTACHMENTS, SYMBOLS) after all instructions.
        let trailing_start = cursor;
        let total_values = first + definitions.len();
        let mut active_sub: Option<u32> = None;
        while cursor < p.body.end {
            let item = &module.items[cursor];
            match item.what {
                What::Enter => {
                    if active_sub.is_some() || !matches!(item.block, ATTACHMENTS | SYMBOLS) {
                        return None;
                    }
                    active_sub = Some(item.block);
                }
                What::Leave => {
                    if active_sub != Some(item.block) {
                        return None;
                    }
                    active_sub = None;
                }
                What::Other => {
                    if active_sub.is_none() {
                        return None;
                    }
                }
                What::Record(_) => {
                    let blk = active_sub?;
                    if item.block != blk {
                        return None;
                    }
                    let r = module.record(cursor);
                    match blk {
                        ATTACHMENTS => match r {
                            [11, idx, _, _, ..] if r.len() % 2 == 0 => {
                                if *idx >= orig_inst_count as u64 {
                                    return None;
                                }
                            }
                            [11, _, _, ..] if r.len() % 2 == 1 => {}
                            _ => return None,
                        },
                        SYMBOLS => match r {
                            [1, val, _, ..] => {
                                if *val >= total_values as u64 {
                                    return None;
                                }
                            }
                            [2, _, _, ..] => {}
                            _ => return None,
                        },
                        _ => return None,
                    }
                }
            }
            cursor += 1;
        }
        if active_sub.is_some() || calls.next().is_some() {
            return None;
        }

        // Chase definitions from effects, including both ways round a loop.
        // Marking on insertion bounds the work even for cyclic PHIs.
        let chase = |open: &mut Vec<usize>, instructions: &mut [Inst]| -> Option<()> {
            while let Some(i) = open.pop() {
                let Inst { item, next, .. } = instructions[i];
                let r = instruction(module, edits, item);
                for slot in operands(r)? {
                    let value = target_val(next, r[slot], r[0], slot, total_values)?;
                    if let Some(local) = value.checked_sub(first) {
                        let &def = definitions.get(local)?;
                        if !std::mem::replace(&mut instructions[def].live, true) {
                            open.push(def);
                        }
                    }
                }
            }
            Some(())
        };
        chase(&mut open, &mut instructions)?;

        // DXIL forbids an unused function declaration. If every call to some
        // declared overload died, resurrect only its first call (and its
        // operand chain) until every originally called overload has >= 1 live call.
        let mut fn_live = vec![false; mod_first];
        loop {
            for inst in &instructions {
                if inst.live
                    && let Some(fn_id) = inst.call_fn
                {
                    fn_live[fn_id] = true;
                }
            }
            let mut revived = false;
            for (fn_id, &first_idx) in first_call_of.iter().enumerate() {
                if let Some(idx) = first_idx
                    && !fn_live[fn_id]
                {
                    if !std::mem::replace(&mut instructions[idx].live, true) {
                        open.push(idx);
                        revived = true;
                    }
                    fn_live[fn_id] = true;
                }
            }
            if !revived {
                break;
            }
            chase(&mut open, &mut instructions)?;
        }

        let mut numbers: Vec<_> = (0..first).collect();
        numbers.reserve(definitions.len() + 1);
        let mut value_live = Vec::with_capacity(definitions.len());
        let mut next = first;
        for &def in &definitions {
            let live = instructions[def].live;
            numbers.push(next);
            value_live.push(live);
            next += usize::from(live);
        }
        if instructions.iter().all(|inst| inst.live) {
            return None;
        }
        numbers.push(next);

        let mut inst_map = vec![None; orig_inst_count];
        let mut new_inst = 0usize;
        for inst in &instructions {
            if inst.live {
                inst_map[inst.orig_inst] = Some(new_inst);
                new_inst += 1;
            }
        }

        Some(Self {
            range: inst_start..p.body.end,
            first,
            instructions,
            numbers,
            value_live,
            inst_map,
            trailing: trailing_start..p.body.end,
        })
    }

    pub(super) fn write(&self, module: &Module, edits: &Edits, out: &mut Out) -> Option<()> {
        let mut record = Vec::new();
        let total_values = self.first + self.value_live.len();
        for inst in self.instructions.iter().filter(|inst| inst.live) {
            let r = instruction(module, edits, inst.item);
            let phi = r[0] == 16;
            let next = *self.numbers.get(inst.next)?;
            record.clear();
            record.extend_from_slice(r);
            for slot in operands(r)? {
                let old = target_val(inst.next, r[slot], r[0], slot, total_values)?;
                let new = *self.numbers.get(old)?;
                record[slot] = if phi {
                    (next.abs_diff(new) as u64) * 2 + u64::from(next < new)
                } else if new <= next {
                    (next - new) as u64
                } else if allows_untyped_fwd(r[0], slot) {
                    u64::from((next as u32).wrapping_sub(new as u32))
                } else {
                    return None;
                };
            }
            out.record(&record, module.items[inst.item].width);
        }

        // Rewrite trailing ATTACHMENTS and SYMBOLS blocks against surviving instructions/values.
        let mut i = self.trailing.start;
        while i < self.trailing.end {
            let enter = &module.items[i];
            if !matches!(enter.what, What::Enter) {
                return None;
            }
            let blk = enter.block;
            let mut end = i + 1;
            while end < self.trailing.end && !matches!(module.items[end].what, What::Leave) {
                end += 1;
            }
            if end >= self.trailing.end {
                return None;
            }
            let inner_width = module.items[end].width;
            let mut kept_records: Vec<Vec<u64>> = Vec::new();
            for item_idx in i + 1..end {
                let r = module.record(item_idx);
                if r.is_empty() {
                    continue;
                }
                match blk {
                    ATTACHMENTS => {
                        if r.len() % 2 == 0 {
                            if let Some(new_idx) = self.inst_map.get(r[1] as usize).copied().flatten() {
                                let mut rec = Vec::with_capacity(r.len());
                                rec.push(r[0]);
                                rec.push(new_idx as u64);
                                rec.extend_from_slice(&r[2..]);
                                kept_records.push(rec);
                            }
                        } else {
                            kept_records.push(r.to_vec());
                        }
                    }
                    SYMBOLS => match r[0] {
                        1 => {
                            let val = r[1] as usize;
                            let live = val < self.first
                                || self.value_live.get(val - self.first).copied().unwrap_or(false);
                            if live {
                                let new_val = *self.numbers.get(val)?;
                                let mut rec = Vec::with_capacity(r.len());
                                rec.push(1);
                                rec.push(new_val as u64);
                                rec.extend_from_slice(&r[2..]);
                                kept_records.push(rec);
                            }
                        }
                        2 => kept_records.push(r.to_vec()),
                        _ => return None,
                    },
                    _ => return None,
                }
            }
            if !kept_records.is_empty() {
                out.copy(module.data, &enter.bits);
                out.align();
                let at = out.bytes.len();
                out.fixed(0, 32);
                for rec in &kept_records {
                    out.record(rec, inner_width);
                }
                out.fixed(0, inner_width);
                out.align();
                let words = (out.bytes.len() - at) / 4 - 1;
                put(&mut out.bytes, at, words as u32);
            }
            i = end + 1;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollback_restores_the_original_trim_key() {
        for setting in ["0", " off ", "OFF", "false"] {
            assert_eq!(version(asked(setting)), b"without what nothing reads 1");
        }
        for setting in ["", "1", "on"] {
            assert_ne!(version(asked(setting)), version(false));
            assert_ne!(version_all(asked(setting)), version(asked(setting)));
        }
    }

    #[test]
    fn only_scalar_math_intrinsics_can_disappear() {
        for name in [
            "dx.op.tertiary.f32",
            "dx.op.unary.i32",
            "dx.op.legacyF32ToF16",
            "dx.op.dot4.f32",
        ] {
            assert!(arithmetic(name));
            assert!(may_eliminate_call(name));
        }
        for name in [
            "dx.op.cbufferLoadLegacy.i32",
            "dx.op.cbufferLoadLegacy.f32",
            "dx.op.rawBufferLoad.i32",
            "dx.op.rawBufferLoad.f32",
            "dx.op.bufferLoad.f32",
            "dx.op.annotateHandle",
            "dx.op.createHandleFromHeap",
        ] {
            assert!(!arithmetic(name));
            assert!(may_eliminate_call(name));
        }
        for name in [
            "dx.op.waveReadLaneFirst.i32",
            "dx.op.barrier",
            "dx.op.atomicBinOp.i32",
            "dx.op.bufferStore.f32",
            "dx.op.storeVertexOutput.f32",
            "dx.op.createHandleFromBinding",
            "dx.op.tertiary.f32.other",
            "unknown",
        ] {
            assert!(!arithmetic(name));
            assert!(!may_eliminate_call(name));
        }
    }
}
