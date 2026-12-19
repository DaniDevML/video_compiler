"""
The Rust core against the C core, on identical work.

Both libraries export the same C ABI and are selected by VIDCOMPILER_CORE, so
this runs the same Python against each in a separate process and compares.
Correctness first: every kernel's output must be byte-identical between the
two before any timing is reported, because a faster core that disagrees is
not a faster core.

What is measured is the compute kernels only -- block modulation and
Reed-Solomon. That is the part a language choice can affect. It is not the
end-to-end time: a measured 3 GB round trip spends 160-216 s in local compute
against 67-118 minutes of upload, and most of that compute is ffmpeg, a
subprocess that does not care what called it.

Usage:
    python bench/bench_core.py            # run both and compare
    python bench/bench_core.py --one      # measure whichever core is loaded
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'core_results.json')

W, H = 1920, 1080
CW, CH = 960, 540
SYNC = 2


def timeit(fn, warmup=1, rounds=3):
    for _ in range(warmup):
        fn()
    best = float('inf')
    for _ in range(rounds):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def measure():
    """Run every kernel, returning {name: (seconds, checksum)}."""
    import native
    import video_codec as vc

    out = {'core': native.CORE_NAME, 'threads': native.NATIVE_THREADS, 'k': {}}
    rng = np.random.default_rng(99)

    # ---- packed pixel path (v5 default profile) ----
    p = vc.PROFILE_V5
    n = 24
    payload = rng.integers(0, 256, n * p.bytes, dtype=np.uint8)
    src = vc.pad_for_packed(payload)
    frames = [None]

    def enc_packed():
        frames[0] = vc.packed_to_yuv_frames(src, n, 0, p)

    t = timeit(enc_packed)
    out['k']['encode packed (v5)'] = [t, int(frames[0].sum())]

    def dec_packed():
        return vc.yuv_frames_to_packed(frames[0], p)

    t = timeit(dec_packed)
    got = dec_packed()
    out['k']['decode packed (v5)'] = [t, int(got[:len(payload)].sum())]
    assert np.array_equal(got[:len(payload)], payload), 'packed round trip broken'

    # ---- base-N pixel path (v8) ----
    p8 = vc.PROFILE_V8
    n8 = 8
    payload8 = rng.integers(0, 256, n8 * p8.bytes, dtype=np.uint8)
    src8 = vc.pad_for_packed(payload8)
    frames8 = [None]

    def enc_basen():
        frames8[0] = vc.packed_to_yuv_frames(src8, n8, 0, p8)

    t = timeit(enc_basen)
    out['k']['encode base-3 (v8)'] = [t, int(frames8[0].sum())]

    def dec_basen():
        return vc.yuv_frames_to_packed(frames8[0], p8)

    t = timeit(dec_basen)
    got8 = dec_basen()
    out['k']['decode base-3 (v8)'] = [t, int(got8[:len(payload8)].sum())]
    assert np.array_equal(got8[:len(payload8)], payload8), 'base-N round trip broken'

    # ---- Reed-Solomon ----
    import native as nat
    chunks = rng.integers(0, 256, (20000, 215), dtype=np.uint8)
    enc = [None]

    def rs_enc():
        enc[0] = nat.rs_encode_batch_c(chunks, 40)

    t = timeit(rs_enc)
    out['k']['RS encode 20k chunks'] = [t, int(enc[0].sum())]

    # Damage a realistic number of symbols: the measured operating point is
    # ~14% of blocks needing repair, so most chunks are clean and some are not.
    dirty = enc[0].copy()
    idx = rng.choice(len(dirty), size=len(dirty) // 7, replace=False)
    for i in idx:
        cols = rng.choice(255, size=4, replace=False)
        dirty[i, cols] ^= rng.integers(1, 256, size=4, dtype=np.uint8)

    def rs_dec():
        return nat.rs_decode_batch_c(dirty, 40)

    t = timeit(rs_dec)
    fixed, status = rs_dec()
    out['k']['RS decode 20k chunks'] = [t, int(fixed.sum())]
    assert np.array_equal(fixed, enc[0]), 'RS decode did not restore the codewords'
    out['rs_repaired'] = int((np.asarray(status) > 0).sum())

    # ---- sync scoring ----
    def sync():
        return nat.check_sync_batch_c(
            frames[0][:, :W * H].reshape(n, H, W), H, W,
            p.block_y, p.blocks_x, SYNC, 1)

    t = timeit(sync)
    out['k']['check_sync 24 frames'] = [t, int(np.asarray(sync()).sum())]
    return out


def run_core(core):
    env = dict(os.environ, VIDCOMPILER_CORE=core)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--one'],
                       capture_output=True, text=True, env=env,
                       cwd=os.path.dirname(HERE))
    if r.returncode != 0:
        print(f'  {core}: FAILED\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}')
        return None
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    if '--one' in sys.argv:
        print(json.dumps(measure()))
        return 0

    print('Measuring each core in its own process...\n')
    rust = run_core('rust')
    c = run_core('c')
    if not rust or not c:
        print('Could not measure both cores.')
        return 1

    print(f'  rust: {rust["threads"]} threads   c: {c["threads"]} threads')
    print(f'  RS decode repaired {rust["rs_repaired"]:,} of 20,000 chunks\n')

    # Correctness before speed.
    bad = [k for k in rust['k'] if rust['k'][k][1] != c['k'][k][1]]
    if bad:
        print('*** OUTPUTS DIFFER, timings not comparable: '
              + ', '.join(bad))
        return 1
    print('Every kernel produced byte-identical output in both cores.\n')

    print(f'{"kernel":<24} {"C":>10} {"Rust":>10} {"speedup":>9}')
    rows = []
    for k in rust['k']:
        tc, tr = c['k'][k][0], rust['k'][k][0]
        rows.append({'kernel': k, 'c_s': tc, 'rust_s': tr, 'speedup': tc / tr})
        print(f'{k:<24} {tc * 1000:>9.1f}ms {tr * 1000:>9.1f}ms '
              f'{tc / tr:>8.2f}x')

    json.dump({'rust': rust, 'c': c, 'rows': rows},
              open(RESULTS, 'w'), indent=2)
    print(f'\nWrote {RESULTS}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
