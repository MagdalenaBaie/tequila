//! Guard and code-signature checks for `title_loops`.

#[test]
fn another_build_is_left_alone() {
    unsafe {
        super::install_last("another", 0x1000);
    }
    assert_ne!(super::image::base(), 0x1000);
}

#[test]
fn code_comparison_accepts_matching_bytes_and_rejects_mismatch() {
    static SAMPLE: [u8; 32] = [
        0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xec, 0x20,
        0x48, 0x8b, 0xf9, 0x48, 0x8b, 0xf2, 0x90, 0x90, 0x90, 0x48, 0x83, 0xc4, 0x20, 0x5f, 0xc3,
        0xcc, 0xcc,
    ];
    let want = blake3::hash(&SAMPLE).to_hex();
    super::image::mapped(SAMPLE.as_ptr() as usize);
    assert!(super::image::same(&[(0, SAMPLE.len(), want.as_str())]));
    assert!(!super::image::same(&[(
        0,
        SAMPLE.len(),
        "0000000000000000000000000000000000000000000000000000000000000000"
    )]));
    super::image::mapped(0);
}
