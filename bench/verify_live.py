"""
Prove the download-and-decode path against the live service.

Downloads a video this project uploaded earlier, decodes it, and checks the
recovered bytes against the SHA-256 recorded at upload time. That is the one
test that exercises everything outside our control: YouTube's transcode, its
delivery, yt-dlp, the muxing, the frame decode and the error correction.

It also saves the correction histogram, which is what decides how much parity
this channel actually needs -- see bench/bench_ecc.py --risk.

Usage: python bench/verify_live.py [video_id] [expected_sha256]
"""
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import video_decoder as vd
import youtube_api as yt

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = os.path.join(HERE, 'live_correction_stats.json')
WORK = os.environ.get('VIDCOMPILER_SCRATCH', 'E:/vid_compiler/benchwork/live')

# An 8 MB archive uploaded by bench_youtube.py, with the payload hash it
# recorded at the time.
DEFAULT_ID = 'hIemEEpu1Xs'
DEFAULT_SHA = 'bba33f48bc6e1f16e8305a39e8b2c7e9fde7b6f7622b352fa9e4595b57e738fe'


def sha_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    vid = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ID
    want = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_SHA

    os.makedirs(WORK, exist_ok=True)
    case = os.path.join(WORK, 'verify')
    shutil.rmtree(case, ignore_errors=True)
    os.makedirs(case)
    url = f'https://www.youtube.com/watch?v={vid}'

    print(f'yt-dlp {__import__("yt_dlp").version.__version__}')
    print(f'video  {url}')

    dl = os.path.join(case, 'video.mp4')
    t = time.perf_counter()
    yt.download_video(url, dl, progress=lambda m: print(f'  {m}', flush=True))
    t_dl = time.perf_counter() - t
    size = os.path.getsize(dl)
    print(f'  downloaded {size:,} bytes in {t_dl:.1f}s '
          f'({size * 8 / t_dl / 1e6:.0f} Mbit/s)')

    desc = ''
    try:
        desc = yt.fetch_description(url) or ''
    except Exception as exc:
        print(f'  (description unavailable: {exc.__class__.__name__})')

    out = os.path.join(case, 'out')
    os.makedirs(out)
    t = time.perf_counter()
    files = vd.decode_video_to_files(dl, out, description=desc,
                                     progress=lambda m: print(f'  {m}', flush=True))
    t_dec = time.perf_counter() - t
    print(f'  decoded in {t_dec:.1f}s -> {len(files)} file(s)')

    # decode_video_to_files returns names relative to the output directory.
    cand = [files[0] if os.path.isabs(files[0]) else os.path.join(out, files[0])] if files else []
    if cand and not os.path.exists(cand[0]):
        found = [os.path.join(r, f) for r, _d, fs in os.walk(out) for f in fs]
        cand = found[:1]
    got = sha_of(cand[0]) if cand and os.path.exists(cand[0]) else ''
    ok = (got == want)
    print(f'\n  expected sha256 {want}')
    print(f'  recovered       {got}')
    print(f'  {"MATCH - the live round trip is intact" if ok else "*** MISMATCH ***"}')

    stats = dict(vd.LAST_CORRECTION_STATS)
    if stats:
        cap = stats.get('capacity')
        print(f'\n  error correction: {stats["repaired"]:,} of {stats["chunks"]:,} '
              f'chunks repaired ({stats["repaired"] / stats["chunks"]:.1%}), '
              f'worst {stats.get("worst")} symbols against a capacity of {cap}')
        hist = stats.get('hist') or []
        shown = [(i, n) for i, n in enumerate(hist) if n]
        print('  histogram (symbols repaired -> chunks):')
        for i, n in shown:
            print(f'    {i:>3} -> {n:>8,}')
        stats['video_id'] = vid
        json.dump(stats, open(STATS, 'w'), indent=2)
        print(f'\n  wrote {STATS}')

    shutil.rmtree(case, ignore_errors=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
