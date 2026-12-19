//! VidCompiler compute core, exposed over the same C ABI as native/frame_ops.c
//! and native/rs.c so the Python loader can swap one for the other.
//!
//! Scope, stated honestly: this is the compute core, not the whole backend.
//! The HTTP server, the YouTube client and the job plumbing stay in Python
//! because they are not compute-bound -- a measured 3 GB round trip spends
//! 160-216 s in local compute against 67-118 minutes of upload, and of that
//! compute most is ffmpeg, a subprocess whose cost does not care what
//! language calls it. What is left that Rust can actually make faster is
//! here: block modulation and Reed-Solomon.
//!
//! Every exported function keeps the C signature exactly, including the
//! `n_threads` argument, which rayon ignores in favour of its own pool except
//! where it is used to pin a single-threaded run for benchmarking.
//!
//! Safety: each entry point is `unsafe extern "C"` and rebuilds slices from
//! caller pointers. The lengths come from the same geometry the C version
//! indexed with, and the Python layer allocates from the same Profile, so the
//! bounds are the ones already in use -- but they are the caller's promise,
//! not something this library can check.

use rayon::prelude::*;

mod gf;
mod plane;
mod rs;

use plane::*;

/// Byte count the pixel entry points read or write past the last payload bit.
/// Must match PACK_PAD in native/__init__.py.
const PACK_PAD: usize = 8;

#[inline]
fn threads() -> usize {
    rayon::current_num_threads()
}

// ===========================================================================
// Pixel planes -- packed bits (v5)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn encode_plane_packed(
    src: *const u8,
    bit_offset: u64,
    bit_stride: u64,
    out: *mut u8,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    bpp: i32,
    _n_threads: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;

    let mut lv = [0u8; 256];
    build_levels_n(1usize << bpp, &mut lv);

    let src_len = ((bit_offset + (nf as u64 - 1) * bit_stride) >> 3) as usize
        + (byd * bx * bpp as usize).div_ceil(8)
        + PACK_PAD;
    let src = std::slice::from_raw_parts(src, src_len);
    let out = std::slice::from_raw_parts_mut(out, nf * frame_pixels);

    out.par_chunks_mut(frame_pixels)
        .enumerate()
        .for_each(|(f, frame)| {
            let mut pos = bit_offset + f as u64 * bit_stride;
            write_sync(frame, pw, block, bx, sr);
            let mut row = vec![0u8; bx];
            for dy in 0..byd {
                for v in row.iter_mut() {
                    *v = lv[get_bits(src, pos, bpp as u32) as usize];
                    pos += bpp as u64;
                }
                paint_row(frame, (sr + dy) * block, pw, block, bx, &row);
            }
            let used = (sr + byd) * block;
            if used < ph {
                frame[used * pw..].fill(0);
            }
        });
}

#[no_mangle]
pub unsafe extern "C" fn decode_plane_packed(
    frames: *const u8,
    out: *mut u8,
    bit_offset: u64,
    bit_stride: u64,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    bpp: i32,
    margin: i32,
    _n_threads: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;

    let mut m = margin as usize;
    if block as i32 - 2 * margin < 1 {
        m = 0;
    }
    let inner = block - 2 * m;
    let lm1 = (1i32 << bpp) - 1;

    let frames = std::slice::from_raw_parts(frames, nf * frame_pixels);
    let out_len = ((bit_offset + (nf as u64 - 1) * bit_stride) >> 3) as usize
        + (byd * bx * bpp as usize).div_ceil(8)
        + PACK_PAD;
    let out = std::slice::from_raw_parts_mut(out, out_len);

    // Frames write disjoint byte ranges (bit_stride is a whole number of
    // bytes), which is what makes this safe to split. Rust will not take that
    // on trust, so the ranges are handed out explicitly.
    let out_ptr = out.as_mut_ptr() as usize;
    (0..nf).into_par_iter().for_each(|f| {
        let frame = &frames[f * frame_pixels..(f + 1) * frame_pixels];
        let mut pos = bit_offset + f as u64 * bit_stride;
        let dst = std::slice::from_raw_parts_mut(out_ptr as *mut u8, out_len);
        for dy in 0..byd {
            let row0 = (sr + dy) * block + m;
            for b in 0..bx {
                let mean = block_mean(frame, row0, b * block + m, pw, inner);
                put_bits(dst, pos, bpp as u32, slice_level(mean, lm1) as u32);
                pos += bpp as u64;
            }
        }
    });
}

// ===========================================================================
// Pixel planes -- base-N digits (v8)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn encode_plane_basen(
    src: *const u8,
    bit_offset: u64,
    bit_stride: u64,
    out: *mut u8,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    n_levels: i32,
    digits: i32,
    gbits: i32,
    _n_threads: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;
    let (nl, dg, gb) = (n_levels as u64, digits as usize, gbits as u32);
    let n_groups = (bx * byd) / dg;

    let mut lv = [0u8; 256];
    build_levels_n(n_levels as usize, &mut lv);

    let src_len = ((bit_offset + (nf as u64 - 1) * bit_stride) >> 3) as usize
        + (n_groups * gb as usize).div_ceil(8)
        + PACK_PAD;
    let src = std::slice::from_raw_parts(src, src_len);
    let out = std::slice::from_raw_parts_mut(out, nf * frame_pixels);

    out.par_chunks_mut(frame_pixels)
        .enumerate()
        .for_each(|(f, frame)| {
            let mut pos = bit_offset + f as u64 * bit_stride;
            write_sync(frame, pw, block, bx, sr);

            let mut gi = 0usize;
            let mut di = dg; // forces a fetch on the first block
            let mut cur = 0u64;
            let mut row = vec![0u8; bx];

            for dy in 0..byd {
                for v in row.iter_mut() {
                    if di == dg {
                        cur = if gi < n_groups { get_bits64(src, pos, gb) } else { 0 };
                        pos += gb as u64;
                        gi += 1;
                        di = 0;
                    }
                    let d = (cur % nl) as usize;
                    cur /= nl;
                    di += 1;
                    *v = lv[d];
                }
                paint_row(frame, (sr + dy) * block, pw, block, bx, &row);
            }
            let used = (sr + byd) * block;
            if used < ph {
                frame[used * pw..].fill(0);
            }
        });
}

#[no_mangle]
pub unsafe extern "C" fn decode_plane_basen(
    frames: *const u8,
    out: *mut u8,
    bit_offset: u64,
    bit_stride: u64,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    n_levels: i32,
    digits: i32,
    gbits: i32,
    margin: i32,
    _n_threads: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;
    let (dg, gb) = (digits as usize, gbits as u32);
    let n_groups = (bx * byd) / dg;

    let mut m = margin as usize;
    if block as i32 - 2 * margin < 1 {
        m = 0;
    }
    let inner = block - 2 * m;

    let frames = std::slice::from_raw_parts(frames, nf * frame_pixels);
    let out_len = ((bit_offset + (nf as u64 - 1) * bit_stride) >> 3) as usize
        + (n_groups * gb as usize).div_ceil(8)
        + PACK_PAD;
    let out = std::slice::from_raw_parts_mut(out, out_len);
    let out_ptr = out.as_mut_ptr() as usize;

    (0..nf).into_par_iter().for_each(|f| {
        let frame = &frames[f * frame_pixels..(f + 1) * frame_pixels];
        let mut pos = bit_offset + f as u64 * bit_stride;
        let dst = std::slice::from_raw_parts_mut(out_ptr as *mut u8, out_len);

        let mut gi = 0usize;
        let mut di = 0usize;
        let mut cur = 0u64;
        let mut place = 1u64;

        for dy in 0..byd {
            let row0 = (sr + dy) * block + m;
            for b in 0..bx {
                let mean = block_mean(frame, row0, b * block + m, pw, inner);
                let d = slice_level(mean, n_levels - 1) as u64;
                cur += d * place;
                place *= n_levels as u64;
                di += 1;
                if di == dg {
                    if gi < n_groups {
                        put_bits64(dst, pos, gb, cur);
                    }
                    pos += gb as u64;
                    gi += 1;
                    di = 0;
                    cur = 0;
                    place = 1;
                }
            }
        }
    });
}

// ===========================================================================
// Pixel planes -- one byte per bit (v4 compatibility, and the header frame)
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn encode_plane(
    bits: *const u8,
    out: *mut u8,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    bpp: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;
    let bits_per_frame = byd * bx * bpp as usize;

    let mut lv = [0u8; 256];
    build_levels_n(1usize << bpp, &mut lv);

    let bits = std::slice::from_raw_parts(bits, nf * bits_per_frame);
    let out = std::slice::from_raw_parts_mut(out, nf * frame_pixels);

    out.par_chunks_mut(frame_pixels)
        .enumerate()
        .for_each(|(f, frame)| {
            let b = &bits[f * bits_per_frame..(f + 1) * bits_per_frame];
            write_sync(frame, pw, block, bx, sr);
            let mut idx = 0usize;
            let mut row = vec![0u8; bx];
            for dy in 0..byd {
                for v in row.iter_mut() {
                    let mut sym = 0usize;
                    for _ in 0..bpp {
                        sym = (sym << 1) | (b[idx] & 1) as usize;
                        idx += 1;
                    }
                    *v = lv[sym];
                }
                paint_row(frame, (sr + dy) * block, pw, block, bx, &row);
            }
            let used = (sr + byd) * block;
            if used < ph {
                frame[used * pw..].fill(0);
            }
        });
}

#[no_mangle]
pub unsafe extern "C" fn decode_plane(
    frames: *const u8,
    out: *mut u8,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    blocks_y_data: i32,
    sync_rows: i32,
    bpp: i32,
    margin: i32,
) {
    let (ph, pw) = (plane_h as usize, plane_w as usize);
    let (block, bx, byd, sr) = (
        block_size as usize,
        blocks_x as usize,
        blocks_y_data as usize,
        sync_rows as usize,
    );
    let nf = n_frames as usize;
    let frame_pixels = ph * pw;
    let bits_per_frame = byd * bx * bpp as usize;

    let mut m = margin as usize;
    if block as i32 - 2 * margin < 1 {
        m = 0;
    }
    let inner = block - 2 * m;
    let lm1 = (1i32 << bpp) - 1;

    let frames = std::slice::from_raw_parts(frames, nf * frame_pixels);
    let out = std::slice::from_raw_parts_mut(out, nf * bits_per_frame);

    out.par_chunks_mut(bits_per_frame)
        .enumerate()
        .for_each(|(f, b)| {
            let frame = &frames[f * frame_pixels..(f + 1) * frame_pixels];
            let mut idx = 0usize;
            for dy in 0..byd {
                let row0 = (sr + dy) * block + m;
                for bxi in 0..bx {
                    let mean = block_mean(frame, row0, bxi * block + m, pw, inner);
                    let sym = slice_level(mean, lm1);
                    for k in (0..bpp).rev() {
                        b[idx] = ((sym >> k) & 1) as u8;
                        idx += 1;
                    }
                }
            }
        });
}

// ===========================================================================
// Sync scoring
// ===========================================================================

fn sync_score(
    frame: &[u8],
    plane_w: usize,
    block: usize,
    blocks_x: usize,
    sync_rows: usize,
    margin: i32,
) -> i32 {
    let mut m = margin as usize;
    if block as i32 - 2 * margin < 1 {
        m = 0;
    }
    let inner = block - 2 * m;
    let mut correct = 0i32;
    let mut total = 0i32;

    for sy in 0..sync_rows {
        let row0 = sy * block + m;
        for bx in 0..blocks_x {
            let expected_white = ((sy + bx) & 1) == 0;
            let mean = block_mean(frame, row0, bx * block + m, plane_w, inner);
            if (mean >= 128) == expected_white {
                correct += 1;
            }
            total += 1;
        }
    }
    if total != 0 {
        correct * 100 / total
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn check_sync(
    frame: *const u8,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    sync_rows: i32,
    margin: i32,
) -> i32 {
    let frame = std::slice::from_raw_parts(frame, (plane_h * plane_w) as usize);
    sync_score(
        frame,
        plane_w as usize,
        block_size as usize,
        blocks_x as usize,
        sync_rows as usize,
        margin,
    )
}

#[no_mangle]
pub unsafe extern "C" fn check_sync_batch(
    frames: *const u8,
    scores_out: *mut i32,
    n_frames: i32,
    plane_h: i32,
    plane_w: i32,
    block_size: i32,
    blocks_x: i32,
    sync_rows: i32,
    margin: i32,
) {
    let nf = n_frames as usize;
    let frame_pixels = (plane_h * plane_w) as usize;
    let frames = std::slice::from_raw_parts(frames, nf * frame_pixels);
    let scores = std::slice::from_raw_parts_mut(scores_out, nf);

    scores.par_iter_mut().enumerate().for_each(|(f, s)| {
        *s = sync_score(
            &frames[f * frame_pixels..(f + 1) * frame_pixels],
            plane_w as usize,
            block_size as usize,
            blocks_x as usize,
            sync_rows as usize,
            margin,
        );
    });
}

// ===========================================================================
// Reed-Solomon
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn rs_decode_batch(
    data: *mut u8,
    status_out: *mut i32,
    n_chunks: i32,
    n: i32,
    nroots: i32,
    _n_threads: i32,
) -> i32 {
    if nroots as usize > rs::MAXROOTS || n as usize > rs::MAXN {
        return -1;
    }
    let (nc, n_us, nr) = (n_chunks as usize, n as usize, nroots as usize);
    let data = std::slice::from_raw_parts_mut(data, nc * n_us);
    let status = std::slice::from_raw_parts_mut(status_out, nc);

    let failed: usize = data
        .par_chunks_mut(n_us)
        .zip(status.par_iter_mut())
        .map(|(cw, st)| {
            let r = rs::decode_one(cw, n_us, nr);
            *st = r;
            usize::from(r < 0)
        })
        .sum();
    failed as i32
}

#[no_mangle]
pub unsafe extern "C" fn rs_encode_batch(
    msg: *const u8,
    out: *mut u8,
    n_chunks: i32,
    n: i32,
    nroots: i32,
    _n_threads: i32,
) -> i32 {
    if nroots as usize > rs::MAXROOTS || n as usize > rs::MAXN {
        return -1;
    }
    let (nc, n_us, nr) = (n_chunks as usize, n as usize, nroots as usize);
    let k = n_us - nr;

    let mut gpoly = [0u8; rs::MAXROOTS + 1];
    rs::gen_poly(nr, &mut gpoly);

    let msg = std::slice::from_raw_parts(msg, nc * k);
    let out = std::slice::from_raw_parts_mut(out, nc * n_us);

    out.par_chunks_mut(n_us).enumerate().for_each(|(c, cw)| {
        rs::encode_one(&msg[c * k..(c + 1) * k], cw, n_us, nr, &gpoly);
    });
    0
}

#[no_mangle]
pub extern "C" fn rs_max_roots() -> i32 {
    rs::MAXROOTS as i32
}

// ===========================================================================
// Build introspection
// ===========================================================================

#[no_mangle]
pub extern "C" fn native_threads() -> i32 {
    threads() as i32
}

/// Non-zero only in this implementation, so the Python loader can report
/// which core it actually got rather than guessing from a filename.
#[no_mangle]
pub extern "C" fn core_is_rust() -> i32 {
    1
}
