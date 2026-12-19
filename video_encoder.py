"""
Video encoder (v5): files → H.264/AAC video

The frame format lives in video_codec.Profile; see DEFAULT_PROFILE there for
the geometry and the measurements behind it.
"""

import io
import math
import os
import queue
import subprocess
import sys
import tarfile
import threading
import zlib
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import imageio_ffmpeg

import paths

from video_codec import (
    BLOCK_SIZE, FRAME_WIDTH, FRAME_HEIGHT, YUV_FRAME_BYTES,
    BITS_PER_FRAME, BYTES_PER_FRAME, HEADER_SIZE_LEVELS,
    NROOTS, CHUNK_IN, FPS,
    HEADER_SIZE, HEADER_REPEAT,
    pack_header, bytes_to_bits, encode_sidecar,
    bits_to_yuv_frames, header_to_yuv_frame,
    pad_for_packed, packed_to_yuv_frames,
    DEFAULT_PROFILE, PROFILE_HEADER,
    NATIVE_AVAILABLE, PACKED_AVAILABLE, NATIVE_THREADS,
)
import audio_codec as _ac

try:
    from native import RS_AVAILABLE, rs_encode_batch_c
except ImportError:
    RS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Reed-Solomon encode  (galois – numba-JIT vectorised)
# ---------------------------------------------------------------------------
import galois as _galois

_GF = _galois.GF(2 ** 8)
_RS = _galois.ReedSolomon(255, CHUNK_IN)


def _rs_warmup():
    dummy = _GF(np.zeros((1, CHUNK_IN), dtype=int))
    _RS.encode(dummy)


# Only worth warming the galois path when something will actually use it.
# With the native encoder present galois is dead code, and warming it is not
# merely wasted work: the warm-up runs numba's LLVM JIT on a background
# thread, and that JIT was seen to abort the whole process
# ("UNREACHABLE executed at ...llvm/lib/IR/Value.cpp") *after* a test run had
# already passed. A crash in a daemon thread takes the interpreter with it,
# so a fallback nobody calls could fail an upload that had succeeded.
if not RS_AVAILABLE:
    threading.Thread(target=_rs_warmup, daemon=True).start()


_RS_WORKERS = min(12, (os.cpu_count() or 4))
# Below this many chunks the thread hand-off costs more than it saves.
_RS_THREAD_MIN_CHUNKS = 64


def rs_encode(data: bytes, nroots: int = None) -> bytes:
    """Reed-Solomon encode.

    Prefers the native encoder. The galois path below is the fallback for
    builds without the C library: it hands the payload over as uint8 rather
    than widening it to int64 first, and splits the chunk matrix across
    threads (galois runs numba ufuncs that release the GIL). All three paths
    are verified to produce byte-identical parity.
    """
    nroots = NROOTS if nroots is None else nroots
    chunk_in = 255 - nroots
    pad    = (-len(data)) % chunk_in
    padded = data + b'\x00' * pad
    chunks = np.frombuffer(padded, dtype=np.uint8).reshape(-1, chunk_in)

    if RS_AVAILABLE:
        # Native encoder: verified byte-identical to galois in
        # bench/test_rs_native.py, and about 3x faster.
        return rs_encode_batch_c(chunks, nroots).tobytes()

    rs = _RS if nroots == NROOTS else _galois.ReedSolomon(255, chunk_in)
    if len(chunks) < _RS_THREAD_MIN_CHUNKS or _RS_WORKERS < 2:
        return np.asarray(rs.encode(chunks.view(_GF)), dtype=np.uint8).tobytes()

    bounds = np.linspace(0, len(chunks), _RS_WORKERS + 1).astype(int)
    parts  = [chunks[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    with ThreadPoolExecutor(max_workers=len(parts)) as ex:
        outs = list(ex.map(
            lambda c: np.asarray(rs.encode(c.view(_GF)), dtype=np.uint8),
            parts))
    return np.concatenate(outs).tobytes()

# ---------------------------------------------------------------------------
# Hardware encoder detection
# ---------------------------------------------------------------------------

# Quantiser used for the upload. The blocks are flat by construction, so a
# coarse quantiser reproduces them exactly through our own decoder, and raising
# it from the v4 default of qp18 to qp44 cuts the uploaded bytes substantially
# at no cost to recovery.
#
# It does NOT keep paying: measured against real YouTube, qp51 -- which is
# still clean through our own decoder at 2.75x expansion -- loses the data,
# with 22 of 39,031 blocks beyond repair (video PWEOo6HEmDY). Uploading a
# coarser file degrades the source YouTube re-encodes from, and past roughly
# qp47 that starts to matter. qp44 is verified end to end through the real
# service at 8, 64, 256 and 1024 MB.
# See bench/sweep_upload_qp_v5.py and bench/bench_youtube.py.
UPLOAD_QP = 44


def _probe_hw_encoder() -> tuple:
    exe = paths.ffmpeg_exe()
    kw  = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE)
    if sys.platform == 'win32':
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW
    payload = b'\x80' * (64 * 64 * 8)
    q = str(UPLOAD_QP)
    # The low-latency NVENC presets encode this content markedly faster than
    # the default at identical output size; the newer p1..p7 preset names are
    # not implemented on older (Pascal-era) drivers, so 'llhp' is used.
    candidates = [
        ('h264_nvenc', ['-preset', 'llhp', '-rc', 'constqp', '-qp', q,
                        '-g', '1', '-bf', '0']),
        ('h264_nvenc', ['-rc', 'constqp', '-qp', q, '-g', '1', '-bf', '0']),
        ('h264_qsv',   ['-preset', 'veryfast', '-global_quality', q, '-g', '1']),
        ('h264_amf',   ['-quality', 'speed', '-rc', 'cqp', '-qp_i', q, '-g', '1']),
    ]
    for codec, params in candidates:
        cmd = [exe, '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '64x64', '-r', '24',
               '-i', 'pipe:0', '-c:v', codec, *params, '-f', 'null', '-']
        try:
            p = subprocess.Popen(cmd, **kw)
            try:
                p.stdin.write(payload)
                p.stdin.close()
            except (BrokenPipeError, OSError):
                p.wait(timeout=10)
                continue
            p.wait(timeout=10)
            if p.returncode == 0:
                return codec, params
        except Exception:
            pass
    return ('libx264',
            ['-qp', str(UPLOAD_QP), '-preset', 'ultrafast', '-g', '1',
             '-aq-mode', '0', '-movflags', '+faststart', '-threads', '0'])


_HW_CODEC: str | None = None
_HW_PARAMS: list | None = None


def _get_encoder():
    global _HW_CODEC, _HW_PARAMS
    if _HW_CODEC is None:
        _HW_CODEC, _HW_PARAMS = _probe_hw_encoder()
    return _HW_CODEC, _HW_PARAMS

# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------

def _looks_compressible(file_paths: list, sample_bytes: int = 2 << 20) -> bool:
    """Cheap guess at whether gzip will earn its keep.

    Compressing incompressible input is pure loss: measured on 256 MB of random
    bytes, gzip level 1 cost 8.4 s and produced a file no smaller -- about
    34 seconds thrown away per gigabyte. Sampling a couple of megabytes answers
    the question for a fraction of a second.
    """
    import zlib

    sample = bytearray()
    for p in file_paths:
        for root, _dirs, files in os.walk(p) if os.path.isdir(p) else [(None, None, None)]:
            candidates = ([os.path.join(root, f) for f in files]
                          if root is not None else [p])
            for c in candidates:
                try:
                    with open(c, 'rb') as f:
                        sample += f.read(sample_bytes - len(sample))
                except OSError:
                    continue
                if len(sample) >= sample_bytes:
                    break
            if len(sample) >= sample_bytes:
                break
        if len(sample) >= sample_bytes:
            break

    if len(sample) < 65536:
        return True          # too little to judge; compressing is cheap anyway
    ratio = len(zlib.compress(bytes(sample), 1)) / len(sample)
    return ratio < 0.95


def create_archive(file_paths: list, progress=None) -> bytes:
    """Pack the inputs into a tar, compressed only when that helps."""
    compress = _looks_compressible(file_paths)
    if progress:
        progress('Creating archive'
                 + (' (compressing)...' if compress else
                    ' (already incompressible, skipping gzip)...'))

    buf = io.BytesIO()
    mode = 'w:gz' if compress else 'w'
    kw = {'compresslevel': 1} if compress else {}
    with tarfile.open(fileobj=buf, mode=mode, **kw) as tar:
        for p in file_paths:
            p = Path(p)
            tar.add(str(p), arcname=p.name, recursive=True)
    return buf.getvalue()

# ---------------------------------------------------------------------------
# Background pipe-write thread
# ---------------------------------------------------------------------------

def _pipe_writer(pipe, q: queue.Queue):
    """Drain the queue into ffmpeg's stdin.

    Items are NumPy arrays rather than bytes: pipe.write takes any object
    supporting the buffer protocol, so queueing the arrays directly avoids
    copying every batch a second time on its way out.
    """
    while True:
        item = q.get()
        if item is None:
            pipe.close()
            return
        pipe.write(memoryview(item).cast('B'))

# ---------------------------------------------------------------------------
# Main encode entry point
# ---------------------------------------------------------------------------

# Frames generated per batch before handing off to the writer thread. Keeping
# the batch small bounds how long ffmpeg waits on a block being generated and
# how much sits queued (8 frames is ~25 MB). Measured best of 2/4/8/16/32/64.
ENCODE_BATCH = 8


def encode_files_to_video(file_paths: list, output_path: str, progress=None):
    """Archive `file_paths` and write the whole thing to one video."""
    def log(msg):
        if progress:
            progress(msg)
    log('Creating archive...')
    archive = create_archive(file_paths)
    log(f'Archive: {len(archive):,} bytes.')
    return encode_bytes_to_video(archive, output_path, progress=progress)


# Whether v8 profiles fill the audio track with payload rather than silence.
#
# Worth knowing before turning it on: the audio channel is about 0.04% of total
# capacity, so this buys very little throughput. What it costs is that the
# track stops being pure redundancy. Today a mangled audio track is harmless --
# the header has two other copies. With payload in it, losing the track loses
# data the frames never carried.
AUDIO_PAYLOAD_DEFAULT = True


def plan_audio_payload(encoded_size: int, bytes_per_frame: int,
                       header_len: int, enabled: bool = True):
    """How much of the payload the audio track can carry.

    v7 and earlier put only a copy of the header in the audio and left the
    rest of the track silent. v8 fills it with actual payload, so the audio
    spans the whole video and the video needs correspondingly fewer frames.

    This is a fixed point: audio capacity depends on the video's duration,
    which depends on how many bytes the audio took. Iterating converges in a
    couple of rounds and is safe to stop early -- taking *less* audio only
    lengthens the video, which only increases capacity, so the final plan can
    never ask the track to hold more than it can.

    Returns (audio_bytes, num_data_frames, total_samples).
    """
    audio = 0
    ndf = total_samples = 0
    for _ in range(8):
        video_bytes = encoded_size - audio
        ndf = max(1, math.ceil(video_bytes / bytes_per_frame))
        total_samples = int((1 + ndf) / FPS * _ac.SAMPLE_RATE)
        if not enabled:
            return 0, ndf, total_samples
        cap = _ac.max_payload_bytes(total_samples)
        # Leave the header copy in place: it is what lets a video whose frames
        # are damaged still report its own parameters.
        nxt = max(0, cap - header_len)
        # Never let the audio empty the video.
        nxt = min(nxt, max(0, encoded_size - bytes_per_frame))
        if nxt == audio:
            break
        audio = nxt

    video_bytes = encoded_size - audio
    ndf = max(1, math.ceil(video_bytes / bytes_per_frame))
    total_samples = int((1 + ndf) / FPS * _ac.SAMPLE_RATE)
    cap = _ac.max_payload_bytes(total_samples)
    if audio + header_len > cap:                 # belt and braces
        audio = max(0, cap - header_len)
        video_bytes = encoded_size - audio
        ndf = max(1, math.ceil(video_bytes / bytes_per_frame))
        total_samples = int((1 + ndf) / FPS * _ac.SAMPLE_RATE)
    return audio, ndf, total_samples


def encode_bytes_to_video(archive: bytes, output_path: str, progress=None,
                          extra_sidecar: str = '', profile=None,
                          audio_payload: bool = None, nroots: int = None):
    """Write an arbitrary byte string to one video.

    Split out from encode_files_to_video so a shard -- a slice of a larger
    archive, not a valid archive on its own -- can be encoded by the same path.
    `extra_sidecar` is appended to the .sidecar file, which is how the shard
    manifest travels alongside the header.

    `profile` selects the frame format. It defaults to the module default; the
    header records it, so a video encoded with any profile decodes without the
    reader being told which one.

    `audio_payload` fills the audio track with real payload instead of leaving
    it silent after the header copy. It defaults on for v8 profiles and off
    otherwise, because it is not free: the audio stops being pure redundancy
    and becomes load-bearing, so a track YouTube strips or mangles takes real
    data with it. See AUDIO_PAYLOAD_DEFAULT.
    """
    prof = profile or DEFAULT_PROFILE
    bytes_per_frame = prof.bytes
    nroots = NROOTS if nroots is None else nroots
    if audio_payload is None:
        audio_payload = AUDIO_PAYLOAD_DEFAULT and (prof.basen_y or prof.basen_c)
    def log(msg):
        if progress:
            progress(msg)

    if NATIVE_AVAILABLE:
        mode = 'packed' if PACKED_AVAILABLE else 'byte-per-bit'
        log(f'Pixel engine: C native library ({mode}, {NATIVE_THREADS} thread'
            f'{"s" if NATIVE_THREADS != 1 else ""})')
    else:
        log('Pixel engine: NumPy fallback  —  run  python native/build.py  for faster encoding')

    archive_size = len(archive)
    archive_crc  = zlib.crc32(archive) & 0xFFFFFFFF
    log('Applying error correction...')

    encoded      = rs_encode(archive, nroots)
    encoded_size = len(encoded)
    log(f'ECC encoded: {encoded_size:,} bytes  '
        f'({bytes_per_frame:,} bytes/frame, profile {prof.name}).')

    header_len = (HEADER_SIZE_LEVELS if (prof.basen_y or prof.basen_c)
                  else HEADER_SIZE)
    audio_bytes, num_data_frames, total_audio_samples = plan_audio_payload(
        encoded_size, bytes_per_frame, header_len, enabled=audio_payload)

    # The audio takes the tail of the coded stream; the frames take the rest.
    video_encoded = encoded[:encoded_size - audio_bytes] if audio_bytes else encoded
    audio_slice   = encoded[encoded_size - audio_bytes:] if audio_bytes else b''

    # One zero-padded buffer covering every frame, with the slack the packed
    # bit reader needs past the end. Frames are cut from this without copying.
    frame_src = pad_for_packed(
        video_encoded.ljust(num_data_frames * bytes_per_frame, b'\x00'))

    total_frames   = 1 + num_data_frames
    audio_capacity = _ac.max_payload_bytes(total_audio_samples)
    if audio_bytes:
        log(f'Audio channel: {audio_bytes:,} payload bytes carried '
            f'({audio_bytes / encoded_size * 100:.3f}% of the coded stream), '
            f'capacity {audio_capacity:,}')
    else:
        log(f'Audio channel capacity: {audio_capacity:,} bytes '
            f'(header copy embedded for decode robustness)')

    # Header frame
    header_raw = pack_header(archive_size, num_data_frames, encoded_size,
                             archive_crc, audio_bytes=audio_bytes,
                             profile=prof, nroots=nroots)
    assert len(header_raw) == header_len
    header_yuv = header_to_yuv_frame(header_raw)   # (YUV_FRAME_BYTES,) uint8

    codec, hw_params = _get_encoder()
    log(f'Generating {total_frames} YUV frames using {codec}...')

    # ── Pre-generate audio PCM while building the ffmpeg command ──
    sr = _ac.SAMPLE_RATE
    total_samples = int(total_frames / FPS * sr)
    has_audio = (_ac.max_payload_bytes(total_samples)
                 >= len(header_raw) + len(audio_slice))
    if audio_slice and not has_audio:
        raise RuntimeError('audio payload planned but the track cannot hold it')

    exe = paths.ffmpeg_exe()

    if has_audio:
        log('Encoding video + audio in a single pass...')
        audio_pcm = _ac.float32_to_s16(
            _ac.encode_audio(header_raw + audio_slice, total_samples))
        # Write audio to a temp file (ffmpeg can't read two pipes simultaneously)
        import tempfile
        audio_tmp = tempfile.mktemp(suffix='.raw')
        with open(audio_tmp, 'wb') as af:
            af.write(audio_pcm)

        cmd = [
            exe,
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
            '-s', f'{FRAME_WIDTH}x{FRAME_HEIGHT}',
            '-r', str(FPS),
            '-i', 'pipe:0',
            '-f', 's16le', '-ar', str(sr), '-ac', '1', '-i', audio_tmp,
            '-c:v', codec, *hw_params,
            '-c:a', 'aac', '-b:a', '128k',
            '-pix_fmt', 'yuv420p',
            '-shortest',
            '-y', output_path,
        ]
    else:
        audio_tmp = None
        cmd = [
            exe,
            '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
            '-s', f'{FRAME_WIDTH}x{FRAME_HEIGHT}',
            '-r', str(FPS),
            '-i', 'pipe:0',
            '-c:v', codec, *hw_params,
            '-pix_fmt', 'yuv420p',
            '-an',
            '-y', output_path,
        ]

    kw = dict(stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == 'win32':
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.Popen(cmd, **kw)

    write_q: queue.Queue = queue.Queue(maxsize=4)
    writer_t = threading.Thread(target=_pipe_writer, args=(proc.stdin, write_q), daemon=True)
    writer_t.start()

    try:
        # Header frame
        write_q.put(header_yuv)

        # Data frames in batches. The arrays are queued directly rather than
        # via .tobytes(); pipe.write accepts the buffer protocol, so this
        # avoids copying every batch (~100 MB each) a second time.
        for batch_start in range(0, num_data_frames, ENCODE_BATCH):
            n = min(ENCODE_BATCH, num_data_frames - batch_start)
            write_q.put(packed_to_yuv_frames(frame_src, n, batch_start,
                                             profile=prof))

            done = batch_start + n
            if done % (ENCODE_BATCH * 10) == 0:
                log(f'  frame {done}/{num_data_frames}...')

    finally:
        write_q.put(None)
        writer_t.join()
        proc.wait()

    if audio_tmp and os.path.exists(audio_tmp):
        os.unlink(audio_tmp)

    log('Video encoding complete!')
    # Written alongside the video so the uploader can copy it into the
    # description, giving the decoder a lossless copy of the header.
    with open(output_path + '.sidecar', 'w', encoding='utf-8') as f:
        f.write(encode_sidecar(header_raw))
        if extra_sidecar:
            f.write(chr(10) + extra_sidecar)
    return output_path


