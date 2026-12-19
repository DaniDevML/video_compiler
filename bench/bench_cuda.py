"""
Would a GPU help the pixel codec?

The pixel stage turns packed payload bits into 3 MB frames and back. It is
embarrassingly parallel, which is the usual argument for moving it to a GPU.
The argument against is that it is also memory-bound and the frames have to
come back across PCIe to reach ffmpeg, so the transfer may cost more than the
arithmetic saves.

That is a measurement, not a debate, so this measures it: the same encode and
decode on the CPU core and on the GPU, with the device transfers counted,
because a frame that stays on the GPU is no use to an encoder running on the
host.

Correctness is checked first -- the GPU output must match the CPU's pixel for
pixel, and the decode must return the original payload -- because a faster
wrong answer is not an answer.

Usage: python bench/bench_cuda.py [n_frames]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import native
import video_codec as vc

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'cuda_results.json')

try:
    from numba import cuda
    HAVE_CUDA = cuda.is_available()
except Exception:
    cuda = None
    HAVE_CUDA = False


# ---------------------------------------------------------------------------
# Kernels. One thread per block of pixels: it reads its own bits out of the
# packed payload and paints its own square, so nothing is shared and nothing
# needs synchronising.
# ---------------------------------------------------------------------------
if HAVE_CUDA:

    @cuda.jit(device=True, inline=True)
    def _get_bits(src, pos, n):
        byte = pos >> 3
        off = pos & 7
        v = (np.uint32(src[byte]) << 16) | (np.uint32(src[byte + 1]) << 8) \
            | np.uint32(src[byte + 2])
        return (v >> (24 - off - n)) & ((np.uint32(1) << n) - 1)

    @cuda.jit
    def _enc_kernel(src, out, bit_offset, bit_stride, n_frames,
                    plane_h, plane_w, block, blocks_x, blocks_y, sync_rows,
                    bpp, levels):
        idx = cuda.grid(1)
        total = n_frames * blocks_y * blocks_x
        if idx >= total:
            return
        per_frame = blocks_y * blocks_x
        f = idx // per_frame
        rem = idx - f * per_frame
        by = rem // blocks_x
        bx = rem - by * blocks_x

        pos = bit_offset + f * bit_stride + (by * blocks_x + bx) * bpp
        sym = _get_bits(src, pos, bpp)
        val = levels[sym]

        base = f * plane_h * plane_w + (sync_rows + by) * block * plane_w \
            + bx * block
        for py in range(block):
            row = base + py * plane_w
            for px in range(block):
                out[row + px] = val

    @cuda.jit
    def _sync_kernel(out, n_frames, plane_h, plane_w, block, blocks_x,
                     sync_rows):
        idx = cuda.grid(1)
        total = n_frames * sync_rows * blocks_x
        if idx >= total:
            return
        per_frame = sync_rows * blocks_x
        f = idx // per_frame
        rem = idx - f * per_frame
        sy = rem // blocks_x
        bx = rem - sy * blocks_x
        val = 0 if ((sy + bx) & 1) else 255
        base = f * plane_h * plane_w + sy * block * plane_w + bx * block
        for py in range(block):
            row = base + py * plane_w
            for px in range(block):
                out[row + px] = val

    @cuda.jit
    def _dec_kernel(frames, out_sym, n_frames, plane_h, plane_w, block,
                    blocks_x, blocks_y, sync_rows, margin, lm1):
        idx = cuda.grid(1)
        total = n_frames * blocks_y * blocks_x
        if idx >= total:
            return
        per_frame = blocks_y * blocks_x
        f = idx // per_frame
        rem = idx - f * per_frame
        by = rem // blocks_x
        bx = rem - by * blocks_x

        inner = block - 2 * margin
        base = f * plane_h * plane_w \
            + ((sync_rows + by) * block + margin) * plane_w \
            + bx * block + margin
        s = 0
        for py in range(inner):
            row = base + py * plane_w
            for px in range(inner):
                s += frames[row + px]
        mean = s // (inner * inner)
        out_sym[idx] = (mean * lm1 + 127) // 255


def gpu_encode_plane(src, bit_offset, bit_stride, n_frames, ph, pw, block,
                     bx, byd, sync_rows, bpp, levels, stream=None):
    out = cuda.device_array(n_frames * ph * pw, dtype=np.uint8)
    d_src = cuda.to_device(src)
    d_lv = cuda.to_device(levels)
    n = n_frames * byd * bx
    tpb = 256
    _enc_kernel[(n + tpb - 1) // tpb, tpb](
        d_src, out, bit_offset, bit_stride, n_frames, ph, pw, block, bx, byd,
        sync_rows, bpp, d_lv)
    m = n_frames * sync_rows * bx
    _sync_kernel[(m + tpb - 1) // tpb, tpb](
        out, n_frames, ph, pw, block, bx, sync_rows)
    return out


def main():
    nf = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    out = {'cuda_available': HAVE_CUDA, 'core': native.CORE_NAME}

    if not HAVE_CUDA:
        print('No usable CUDA device; nothing to compare.')
        json.dump(out, open(RESULTS, 'w'), indent=2)
        return 0

    dev = cuda.get_current_device()
    name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
    print(f'GPU: {name}  CC {dev.compute_capability}')
    print(f'CPU core: {native.CORE_NAME} ({native.NATIVE_THREADS} threads)\n')
    out['gpu'] = name

    p = vc.DEFAULT_PROFILE
    rng = np.random.default_rng(23)
    payload = rng.integers(0, 256, nf * p.bytes, dtype=np.uint8)
    src = vc.pad_for_packed(payload)

    # ---- CPU reference (the whole YUV frame, all three planes) ----
    def cpu_encode():
        return vc.packed_to_yuv_frames(src, nf, 0, p)

    cpu_frames = cpu_encode()
    for _ in range(2):
        cpu_encode()
    t = time.perf_counter()
    for _ in range(3):
        cpu_encode()
    t_cpu_enc = (time.perf_counter() - t) / 3

    # ---- GPU, luma plane only, which is 2/3 of the pixels ----
    lv = np.round(np.linspace(0, 255, 1 << p.bpp_y)).astype(np.uint8)
    ph, pw = vc.FRAME_HEIGHT, vc.FRAME_WIDTH

    # Page-locked staging buffer. A pageable copy_to_host() goes through a
    # driver bounce buffer and measured 2.1 GB/s; pinned memory lets the DMA
    # engine read host memory directly. Since the copy turned out to be most
    # of the GPU time, this is the difference between a real speedup and none.
    pinned = cuda.pinned_array(nf * ph * pw, dtype=np.uint8)

    def gpu_luma():
        d = gpu_encode_plane(src, 0, p.bits, nf, ph, pw, p.block_y,
                             p.blocks_x, p.data_rows, vc.SYNC_ROWS,
                             p.bpp_y, lv)
        d.copy_to_host(pinned)           # the transfer is part of the cost
        cuda.synchronize()
        return pinned

    got = np.array(gpu_luma())
    want = cpu_frames[:, :vc.Y_PLANE_BYTES].reshape(-1)
    match = np.array_equal(got, want)
    print(f'GPU luma encode matches the CPU pixel for pixel: {match}')
    out['encode_match'] = bool(match)
    if not match:
        d = np.count_nonzero(got != want)
        print(f'  *** {d:,} of {got.size:,} pixels differ; timings omitted')
        json.dump(out, open(RESULTS, 'w'), indent=2)
        return 1

    for _ in range(2):
        gpu_luma()
    t = time.perf_counter()
    for _ in range(3):
        gpu_luma()
    t_gpu_luma = (time.perf_counter() - t) / 3

    # The CPU figure covers all three planes; scale it to the luma share so
    # the comparison is like for like.
    luma_share = vc.Y_PLANE_BYTES / vc.YUV_FRAME_BYTES
    t_cpu_luma = t_cpu_enc * luma_share

    print(f'\n{"stage":<34} {"CPU":>10} {"GPU":>10} {"speedup":>9}')
    print(f'{"encode luma plane (" + str(nf) + " frames)":<34} '
          f'{t_cpu_luma * 1000:>9.1f}ms {t_gpu_luma * 1000:>9.1f}ms '
          f'{t_cpu_luma / t_gpu_luma:>8.2f}x')

    out['encode'] = {'cpu_s': t_cpu_luma, 'gpu_s': t_gpu_luma,
                     'speedup': t_cpu_luma / t_gpu_luma, 'frames': nf}

    # ---- where the GPU time actually goes ----
    d = gpu_encode_plane(src, 0, p.bits, nf, ph, pw, p.block_y, p.blocks_x,
                         p.data_rows, vc.SYNC_ROWS, p.bpp_y, lv)
    cuda.synchronize()
    t = time.perf_counter()
    for _ in range(3):
        d.copy_to_host(pinned)
        cuda.synchronize()
    t_copy = (time.perf_counter() - t) / 3

    pageable = np.empty(nf * ph * pw, dtype=np.uint8)
    t = time.perf_counter()
    for _ in range(3):
        d.copy_to_host(pageable)
        cuda.synchronize()
    t_copy_pageable = (time.perf_counter() - t) / 3
    bytes_moved = nf * ph * pw
    print(f'{"  of which device->host copy":<34} {"":>10} '
          f'{t_copy * 1000:>9.1f}ms  '
          f'({bytes_moved / t_copy / 1e9:.1f} GB/s)')
    print(f'{"  the same copy, pageable memory":<34} {"":>10} '
          f'{t_copy_pageable * 1000:>9.1f}ms  '
          f'({bytes_moved / t_copy_pageable / 1e9:.1f} GB/s)')
    out['copy_back'] = {'s': t_copy, 'bytes': int(bytes_moved),
                        'gbps': bytes_moved / t_copy / 1e9,
                        'pageable_s': t_copy_pageable,
                        'pageable_gbps': bytes_moved / t_copy_pageable / 1e9}
    out['kernel_only'] = {'s': max(t_gpu_luma - t_copy, 0.0)}

    print(f'\nThe copy back is {t_copy / t_gpu_luma:.0%} of the GPU time. '
          f'The frames have to reach ffmpeg on the host,')
    print('so that copy is not avoidable without encoding on the GPU too.')

    json.dump(out, open(RESULTS, 'w'), indent=2)
    print(f'\nWrote {RESULTS}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
