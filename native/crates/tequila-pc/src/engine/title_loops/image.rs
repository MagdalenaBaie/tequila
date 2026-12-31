//! Checking that the title's mapped instructions match what each replacement expects.
//! After PengVIn 0.3.3's `title/native_jobs/image.rs` (GPL-3.0-or-later), on this engine's loader.
use std::sync::atomic::{AtomicUsize, Ordering};

static BASE: AtomicUsize = AtomicUsize::new(0);

/// The title of this build is mapped at `base`, from now on.
pub(super) fn mapped(base: usize) {
    BASE.store(base, Ordering::Release);
}

#[inline(always)]
pub(super) fn base() -> usize {
    BASE.load(Ordering::Relaxed)
}

/// Whether the title's code in `start..end` is what `expected` was taken of. The loader has turned each `mov r64, gs:[58h]` into a call of a thunk that
/// begins with that same instruction (`larp_loader::tls`): such a call counts as the instruction it stands for.
pub(super) fn unchanged(start: usize, end: usize, expected: &str) -> bool {
    const LOAD: usize = 9;
    let mut code = vec![0; end - start];
    if !super::super::image::read(base() + start, &mut code) {
        return false;
    }
    let mut i = 0;
    while i + LOAD <= code.len() {
        if code[i] == 0xe8 && code[i + 5..i + LOAD] == [0x0f, 0x1f, 0x40, 0x00] {
            let to = i32::from_le_bytes([code[i + 1], code[i + 2], code[i + 3], code[i + 4]]);
            let mut stands_for = [0; LOAD];
            if super::super::image::read(
                (base() + start + i + 5).wrapping_add_signed(to as isize),
                &mut stands_for,
            ) && stands_for[0] == 0x65
                && stands_for[4..] == [0x25, 0x58, 0, 0, 0]
            {
                code[i..i + LOAD].copy_from_slice(&stands_for);
                i += LOAD;
                continue;
            }
        }
        i += 1;
    }
    blake3::hash(&code).to_hex().as_str() == expected
}

/// [`unchanged`], for each `(start, end, expected)`.
pub(super) fn same(code: &[(usize, usize, &str)]) -> bool {
    code.iter()
        .all(|&(start, end, expected)| unchanged(start, end, expected))
}
