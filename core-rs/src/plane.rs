//! Block modulation: payload bits or base-N digits <-> raw pixel planes.
//!
//! A port of native/frame_ops.c. The geometry, the level constellation and
//! the nearest-level slicer are reproduced exactly, because existing videos
//! decode with them -- bench/test_native.py checks the output pixel for pixel
//! against an independent NumPy model.

/// Evenly spaced levels across 0..255 for `n` levels:
/// `level[s] = round(s * 255 / (n-1))`.
pub fn build_levels_n(n: usize, lv: &mut [u8; 256]) {
    if n <= 1 {
        lv[0] = 0;
        return;
    }
    for s in 0..n {
        lv[s] = ((s * 255 * 2 + (n - 1)) / (2 * (n - 1))) as u8;
    }
}

#[inline(always)]
pub fn slice_level(mean: i32, lm1: i32) -> i32 {
    (mean * lm1 + 127) / 255
}

// ── packed bit access, MSB-first, matching numpy packbits/unpackbits ────────
//
// The 3-byte versions move at most 17 bits at an arbitrary offset; base-N
// groups are wider, so they use the 8-byte pair. Callers guarantee PACK_PAD
// bytes of readable slack past the payload.

#[inline(always)]
pub fn get_bits(src: &[u8], pos: u64, n: u32) -> u32 {
    let byte = (pos >> 3) as usize;
    let off = (pos & 7) as u32;
    let v = ((src[byte] as u32) << 16) | ((src[byte + 1] as u32) << 8) | (src[byte + 2] as u32);
    (v >> (24 - off - n)) & ((1u32 << n) - 1)
}

#[inline(always)]
pub fn put_bits(dst: &mut [u8], pos: u64, n: u32, val: u32) {
    let byte = (pos >> 3) as usize;
    let off = (pos & 7) as u32;
    let v = (val & ((1u32 << n) - 1)) << (24 - off - n);
    dst[byte] |= (v >> 16) as u8;
    dst[byte + 1] |= (v >> 8) as u8;
    dst[byte + 2] |= v as u8;
}

#[inline(always)]
pub fn get_bits64(src: &[u8], pos: u64, n: u32) -> u64 {
    let byte = (pos >> 3) as usize;
    let off = (pos & 7) as u32;
    let mut v: u64 = 0;
    for i in 0..8 {
        v = (v << 8) | src[byte + i] as u64;
    }
    let mask = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
    (v >> (64 - off - n)) & mask
}

#[inline(always)]
pub fn put_bits64(dst: &mut [u8], pos: u64, n: u32, val: u64) {
    let byte = (pos >> 3) as usize;
    let off = (pos & 7) as u32;
    let mask = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
    let v = (val & mask) << (64 - off - n);
    for i in 0..8 {
        dst[byte + i] |= (v >> (56 - 8 * i)) as u8;
    }
}

// ── one frame's worth of work ───────────────────────────────────────────────

/// The sync checkerboard at the top of every plane.
pub fn write_sync(frame: &mut [u8], plane_w: usize, block: usize, blocks_x: usize, sync_rows: usize) {
    for sy in 0..sync_rows {
        let base = sy * block;
        for bx in 0..blocks_x {
            let v = if (sy + bx) & 1 != 0 { 0u8 } else { 255u8 };
            let s = base * plane_w + bx * block;
            frame[s..s + block].fill(v);
        }
        for py in 1..block {
            let (head, tail) = frame.split_at_mut((base + py) * plane_w);
            tail[..plane_w].copy_from_slice(&head[base * plane_w..base * plane_w + plane_w]);
        }
    }
}

/// Mean of the inner region of one block, which is what the slicer reads.
///
/// Sliced a row at a time rather than indexed a pixel at a time: that is one
/// bounds check per row instead of one per pixel, and the inner loop over a
/// slice compiles without any. This function runs once per block -- 128,640
/// times per luma frame at the default profile -- so the difference is the
/// whole gap against the C version, which indexes a raw pointer.
#[inline(always)]
pub fn block_mean(frame: &[u8], row0: usize, col0: usize, plane_w: usize, inner: usize) -> i32 {
    let mut sum = 0u32;
    for py in 0..inner {
        let r = (row0 + py) * plane_w + col0;
        for &v in &frame[r..r + inner] {
            sum += v as u32;
        }
    }
    (sum / (inner * inner) as u32) as i32
}

/// Paint one block row from a slice of already-chosen pixel values, then
/// replicate it down the block.
#[inline(always)]
pub fn paint_row(
    frame: &mut [u8],
    base_row: usize,
    plane_w: usize,
    block: usize,
    blocks_x: usize,
    values: &[u8],
) {
    let start = base_row * plane_w;
    let row = &mut frame[start..start + blocks_x * block];
    for (chunk, &v) in row.chunks_exact_mut(block).zip(values.iter()) {
        chunk.fill(v);
    }
    for py in 1..block {
        let (head, tail) = frame.split_at_mut((base_row + py) * plane_w);
        tail[..plane_w].copy_from_slice(&head[start..start + plane_w]);
    }
}
