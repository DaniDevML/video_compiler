"""
The pipeline across file types and file sizes, measured.

Two axes, because they behave differently:

  types   at one size, because what dominates is compressibility. The archive
          stage gzips when that helps and skips it when it does not, so a log
          file and a video of the same size are not the same job at all.
  sizes   for one incompressible type, because that is the worst case and the
          one that scales linearly.

Every file is a real file of its type -- actual JPEG and H.264 produced by
ffmpeg, actual zip, actual text -- not random bytes with a renamed extension.
A JPEG is incompressible *because it is a JPEG*, and the point is to measure
that rather than assume it.

Every row is a full round trip (archive -> optional gzip -> Reed-Solomon ->
frames -> H.264 -> and back) verified byte-identical by SHA-256. Local
compute only: no upload. Upload time at these sizes is tens of minutes and
dominated by the network, and bench_v8_vs_v7.py covers that trade separately.

Usage:
    python bench/bench_matrix.py              # both axes
    python bench/bench_matrix.py types        # types only
    python bench/bench_matrix.py sizes        # sizes only
"""
import hashlib
import json
import math
import os
import random
import shutil
import string
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import native
import paths
import video_codec as vc
import video_decoder as vd
import video_encoder as ve

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'matrix_results.json')
WORK = os.environ.get('VIDCOMPILER_BENCH_WORK', 'E:/vid_compiler/benchwork')
WORK = os.path.join(WORK, 'matrix')

TYPE_SIZE = 64 * 1000 * 1000          # per-type payload
SIZES_MB = [10, 100, 1000, 3000]      # size axis, incompressible


# ---------------------------------------------------------------------------
# Real files of each type
# ---------------------------------------------------------------------------

def _ffmpeg(args):
    kw = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == 'win32':
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW
    subprocess.run([paths.ffmpeg_exe(), '-y', *args], check=True, **kw)


def make_random(path, n):
    rng = np.random.default_rng(1)
    with open(path, 'wb', buffering=1 << 20) as f:
        left = n
        while left > 0:
            b = rng.bytes(min(64 << 20, left))
            f.write(b)
            left -= len(b)


def make_text(path, n):
    """English-like prose: repetitive, so gzip earns its keep."""
    words = ('the quick brown fox jumps over lazy dog while reading a long '
             'report about storage systems and their many interesting '
             'failure modes in production').split()
    rng = random.Random(7)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        written = 0
        while written < n:
            line = ' '.join(rng.choice(words) for _ in range(rng.randint(8, 18)))
            line += '.\n'
            f.write(line)
            written += len(line)


def make_csv(path, n):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('id,timestamp,sensor,value,status\n')
        written = 0
        i = 0
        rng = random.Random(11)
        while written < n:
            row = (f'{i},2026-0{rng.randint(1, 9)}-{rng.randint(10, 28)}T'
                   f'{rng.randint(10, 23)}:{rng.randint(10, 59)}:00,'
                   f'sensor_{rng.randint(1, 40)},{rng.random() * 100:.4f},ok\n')
            f.write(row)
            written += len(row)
            i += 1


def make_json(path, n):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('[\n')
        written = 2
        i = 0
        rng = random.Random(13)
        while written < n:
            rec = ('  {"id": %d, "user": "user_%d", "active": %s, '
                   '"score": %.3f, "tags": ["alpha", "beta"]},\n'
                   % (i, rng.randint(1, 9999),
                      'true' if rng.random() > .5 else 'false',
                      rng.random() * 10))
            f.write(rec)
            written += len(rec)
            i += 1
        f.write('  {"id": -1}\n]\n')


def make_jpeg(path, n):
    """A real JPEG, big enough to hit the target, from noise so it stays dense."""
    rng = np.random.default_rng(3)
    raw = os.path.join(os.path.dirname(path), '_jpegsrc.raw')
    w = h = 4000
    with open(raw, 'wb') as f:
        f.write(rng.integers(0, 256, w * h * 3, dtype=np.uint8).tobytes())
    one = os.path.join(os.path.dirname(path), '_one.jpg')
    _ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
             '-i', raw, '-q:v', '2', one])
    os.unlink(raw)
    # Concatenate copies until the target size is reached. Still every byte a
    # real JPEG bitstream, just more than one of them.
    unit = open(one, 'rb').read()
    with open(path, 'wb') as f:
        written = 0
        while written < n:
            f.write(unit)
            written += len(unit)
    os.unlink(one)


def make_mp4(path, n):
    """Real H.264 in a real container, encoded from noise."""
    rng = np.random.default_rng(4)
    raw = os.path.join(os.path.dirname(path), '_vidsrc.raw')
    w, h, frames = 1280, 720, 150
    with open(raw, 'wb') as f:
        for _ in range(frames):
            f.write(rng.integers(0, 256, w * h * 3 // 2, dtype=np.uint8).tobytes())
    one = os.path.join(os.path.dirname(path), '_one.mp4')
    _ffmpeg(['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}',
             '-r', '30', '-i', raw, '-c:v', 'libx264', '-preset', 'veryfast',
             '-crf', '20', one])
    os.unlink(raw)
    unit = open(one, 'rb').read()
    with open(path, 'wb') as f:
        written = 0
        while written < n:
            f.write(unit)
            written += len(unit)
    os.unlink(one)


def make_zip(path, n):
    """Already-compressed container: deflate has nothing left to give."""
    src = os.path.join(os.path.dirname(path), '_ziptext.txt')
    make_text(src, n)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(src, 'text.txt')
    os.unlink(src)
    # Deflate shrinks prose a lot, so pad with more entries to hit the target.
    while os.path.getsize(path) < n:
        extra = os.path.join(os.path.dirname(path), '_more.txt')
        make_text(extra, n)
        with zipfile.ZipFile(path, 'a', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.write(extra, f'text_{os.path.getsize(path)}.txt')
        os.unlink(extra)


def make_many(path, n):
    """A directory of many small files: tar overhead, not payload size."""
    os.makedirs(path, exist_ok=True)
    each = 24 * 1024
    count = max(1, n // each)
    rng = np.random.default_rng(5)
    for i in range(count):
        sub = os.path.join(path, f'dir_{i // 200:03d}')
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, f'file_{i:05d}.bin'), 'wb') as f:
            f.write(rng.bytes(each))
    return count


TYPES = [
    ('binary (random)', 'payload.bin', make_random),
    ('text / log', 'payload.txt', make_text),
    ('csv', 'payload.csv', make_csv),
    ('json', 'payload.json', make_json),
    ('jpeg', 'payload.jpg', make_jpeg),
    ('mp4 (h.264)', 'payload.mp4', make_mp4),
    ('zip', 'payload.zip', make_zip),
    ('many small files', 'manyfiles', make_many),
]


# ---------------------------------------------------------------------------

def sha_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tree_sha(path):
    if os.path.isfile(path):
        return sha_of(path)
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(root, name)
            h.update(os.path.relpath(full, path).replace('\\', '/').encode())
            h.update(sha_of(full).encode())
    return h.hexdigest()


def payload_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f))
               for r, _d, fs in os.walk(path) for f in fs)


def run_case(label, src, out_dir):
    """One full local round trip. Returns a result dict."""
    rec = {'label': label}
    nbytes = payload_size(src)
    rec['payload_bytes'] = nbytes
    before = tree_sha(src)

    t = time.perf_counter()
    archive = ve.create_archive([src])
    rec['t_archive'] = time.perf_counter() - t
    rec['archive_bytes'] = len(archive)
    rec['archive_ratio'] = len(archive) / nbytes if nbytes else float('nan')

    vid = os.path.join(out_dir, 'case.mp4')
    t = time.perf_counter()
    ve.encode_bytes_to_video(archive, vid, progress=None)
    rec['t_encode'] = time.perf_counter() - t
    rec['video_bytes'] = os.path.getsize(vid)
    rec['expansion'] = rec['video_bytes'] / nbytes if nbytes else float('nan')

    got_dir = os.path.join(out_dir, 'out')
    os.makedirs(got_dir, exist_ok=True)
    t = time.perf_counter()
    vd.decode_video_to_files(vid, got_dir, progress=None)
    rec['t_decode'] = time.perf_counter() - t

    restored = os.path.join(got_dir, os.path.basename(src))
    rec['identical'] = (os.path.exists(restored)
                        and tree_sha(restored) == before)
    rec['ok'] = rec['identical']
    rec['enc_mbps'] = nbytes / rec['t_encode'] / 1e6
    rec['dec_mbps'] = nbytes / rec['t_decode'] / 1e6

    os.unlink(vid)
    sc = vid + '.sidecar'
    if os.path.exists(sc):
        os.unlink(sc)
    shutil.rmtree(got_dir, ignore_errors=True)
    return rec


def human(n):
    return f'{n / 1e9:.2f} GB' if n >= 1e9 else f'{n / 1e6:.0f} MB'


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)

    out = {'core': native.CORE_NAME, 'threads': native.NATIVE_THREADS,
           'profile': vc.DEFAULT_PROFILE.name,
           'bytes_per_frame': vc.DEFAULT_PROFILE.bytes,
           'type_size': TYPE_SIZE, 'types': [], 'sizes': []}
    if os.path.exists(RESULTS):
        try:
            prev = json.load(open(RESULTS))
            out['types'] = prev.get('types', [])
            out['sizes'] = prev.get('sizes', [])
        except Exception:
            pass

    print(f'core: {out["core"]} ({out["threads"]} threads), '
          f'profile {out["profile"]} ({out["bytes_per_frame"]:,} B/frame)')

    if which in ('both', 'types'):
        print(f'\n=== file types, {human(TYPE_SIZE)} each ===')
        rows = []
        for label, name, maker in TYPES:
            case = os.path.join(WORK, 'type_' + name.replace('.', '_'))
            os.makedirs(case, exist_ok=True)
            src = os.path.join(case, name)
            try:
                maker(src, TYPE_SIZE)
                rec = run_case(label, src, case)
            except Exception as exc:
                rec = {'label': label, 'ok': False,
                       'error': f'{exc.__class__.__name__}: {exc}'}
            rows.append(rec)
            if rec.get('ok'):
                print(f'  {label:<18} {human(rec["payload_bytes"]):>7} -> '
                      f'archive {rec["archive_ratio"]:>6.3f}x  '
                      f'video {human(rec["video_bytes"]):>7} '
                      f'({rec["expansion"]:>5.2f}x)  '
                      f'enc {rec["t_encode"]:>6.1f}s dec {rec["t_decode"]:>6.1f}s  '
                      f'IDENTICAL', flush=True)
            else:
                print(f'  {label:<18} FAILED {rec.get("error", "")}', flush=True)
            shutil.rmtree(case, ignore_errors=True)
            out['types'] = rows
            json.dump(out, open(RESULTS, 'w'), indent=2)

    if which in ('both', 'sizes'):
        print('\n=== sizes, incompressible binary ===')
        rows = []
        for mb in SIZES_MB:
            case = os.path.join(WORK, f'size_{mb}')
            os.makedirs(case, exist_ok=True)
            src = os.path.join(case, f'payload_{mb}MB.bin')
            try:
                make_random(src, int(mb * 1e6))
                rec = run_case(f'{mb} MB', src, case)
            except Exception as exc:
                rec = {'label': f'{mb} MB', 'ok': False,
                       'error': f'{exc.__class__.__name__}: {exc}'}
            rows.append(rec)
            if rec.get('ok'):
                print(f'  {human(rec["payload_bytes"]):>8}  '
                      f'video {human(rec["video_bytes"]):>8} '
                      f'({rec["expansion"]:.2f}x)  '
                      f'enc {rec["t_encode"]:>6.1f}s ({rec["enc_mbps"]:.1f} MB/s)  '
                      f'dec {rec["t_decode"]:>6.1f}s ({rec["dec_mbps"]:.1f} MB/s)  '
                      f'IDENTICAL', flush=True)
            else:
                print(f'  {mb} MB FAILED {rec.get("error", "")}', flush=True)
            shutil.rmtree(case, ignore_errors=True)
            out['sizes'] = rows
            json.dump(out, open(RESULTS, 'w'), indent=2)

    shutil.rmtree(WORK, ignore_errors=True)
    print(f'\nWrote {RESULTS}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
