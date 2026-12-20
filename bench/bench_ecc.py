"""
How much error correction is this channel worth?

Reed-Solomon parity is a direct tax on capacity: RS(255, 255-r) spends
r/(255-r) of every uploaded byte on parity. The default r=40 costs 18.8%.
Dropping to r=10 would hand that back as payload -- about 14% more file per
uploaded byte, which is a bigger win than any density change measured so far.

The question is whether the channel allows it, and that is not a question
local testing can answer. What this does:

  gain    measured locally and exactly -- encode the same payload at each
          parity, byte-identical round trip, and report the coded size, the
          frame count and the resulting video size
  risk    computed from a *measured* correction histogram, which the decoder
          now records (LAST_CORRECTION_STATS). Without one, the risk side is
          reported as unknown rather than guessed

Usage:
    python bench/bench_ecc.py                 # local gain, every parity
    python bench/bench_ecc.py --risk FILE     # add risk from a saved histogram
"""
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import video_codec as vc
import video_decoder as vd
import video_encoder as ve

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'ecc_results.json')
WORK = os.environ.get('VIDCOMPILER_BENCH_WORK', 'E:/vid_compiler/benchwork')
WORK = os.path.join(WORK, 'ecc')

PARITIES = [40, 30, 20, 16, 12, 10, 8, 6, 4]
PAYLOAD = 24 * 1000 * 1000


def capacity_cost(nroots):
    """Fraction of every coded byte spent on parity."""
    return nroots / 255.0


def required_parity(hist, target_failures_per_archive=1e-3, chunks=None):
    """Smallest parity whose capacity covers the measured distribution.

    `hist[i]` is the number of chunks that needed i symbols repaired. The tail
    is extrapolated geometrically from the measured decay, because the
    interesting region is exactly the one too rare to have been observed --
    which is the whole reason a mean is not good enough.

    Returns (parity, why) or (None, why) when the histogram cannot support
    a conclusion.
    """
    h = np.asarray(hist, dtype=float)
    n = h.sum()
    if n <= 0:
        return None, 'empty histogram'
    chunks = chunks or int(n)
    worst = int(np.max(np.nonzero(h)[0])) if np.any(h) else 0

    # Decay ratio over the populated tail, which is what says how fast the
    # rare cases fall off.
    nz = np.nonzero(h)[0]
    if len(nz) < 3:
        return None, f'only {len(nz)} populated bins; cannot see a tail'
    hi = nz[nz >= 1]
    if len(hi) < 2:
        return None, 'no repaired chunks; nothing to extrapolate from'
    ratios = [h[i + 1] / h[i] for i in hi[:-1] if h[i] > 0 and h[i + 1] > 0]
    if not ratios:
        return None, 'tail bins empty; cannot estimate decay'
    r = float(np.median(ratios))
    if not 0 < r < 1:
        return None, f'tail is not decaying (ratio {r:.2f}); parity cannot be reduced'

    # P(chunk needs > t) ~ h[worst]/n * r^(t-worst), extrapolated.
    base = h[hi[-1]] / n
    allowed = target_failures_per_archive / max(1, chunks)
    t = hi[-1]
    p = base
    while p > allowed and t < 127:
        t += 1
        p *= r
    return 2 * (t + 1), (f'observed worst {worst}, tail ratio {r:.3f}, '
                         f'extrapolated to 1 chunk in {1 / max(p, 1e-300):.1e}')


def run_local_gain():
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)
    rng = np.random.default_rng(17)
    src = os.path.join(WORK, 'payload.bin')
    with open(src, 'wb') as f:
        f.write(rng.bytes(PAYLOAD))
    archive = ve.create_archive([src])

    rows = []
    base = None
    print(f'{"parity":>7} {"overhead":>9} {"coded":>12} {"frames":>8} '
          f'{"video":>11} {"vs r=40":>9} {"round trip":>11}')
    for nr in PARITIES:
        vid = os.path.join(WORK, f'p{nr}.mp4')
        t = time.perf_counter()
        ve.encode_bytes_to_video(archive, vid, progress=None, nroots=nr)
        t_enc = time.perf_counter() - t
        size = os.path.getsize(vid)
        coded = len(ve.rs_encode(archive, nr))
        frames = math.ceil(coded / vc.DEFAULT_PROFILE.bytes)

        got = vd.decode_video_to_bytes(vid, progress=None)
        ok = (got == archive)
        if base is None:
            base = size
        rows.append({'nroots': nr, 'overhead': capacity_cost(nr),
                     'coded_bytes': coded, 'frames': frames,
                     'video_bytes': size, 'vs_default': base / size,
                     't_encode': t_enc, 'identical': ok, 'ok': ok})
        print(f'{nr:>7} {capacity_cost(nr):>8.1%} {coded:>12,} {frames:>8,} '
              f'{size / 1e6:>10.1f}M {base / size:>8.3f}x '
              f'{"identical" if ok else "*** FAILED ***":>11}', flush=True)
        os.unlink(vid)
        sc = vid + '.sidecar'
        if os.path.exists(sc):
            os.unlink(sc)

    shutil.rmtree(WORK, ignore_errors=True)
    return rows


def main():
    out = {'payload_bytes': PAYLOAD, 'profile': vc.DEFAULT_PROFILE.name}

    print('Local gain: the same payload at every parity, each verified '
          'byte-identical\n')
    out['gain'] = run_local_gain()

    print('\nRisk: what the channel actually needs')
    risk_file = None
    if '--risk' in sys.argv:
        risk_file = sys.argv[sys.argv.index('--risk') + 1]
    if risk_file and os.path.exists(risk_file):
        stats = json.load(open(risk_file))
        parity, why = required_parity(stats.get('hist', []),
                                      chunks=stats.get('chunks'))
        out['risk'] = {'source': risk_file, 'stats': stats,
                       'required_parity': parity, 'reasoning': why}
        if parity:
            print(f'  measured histogram from {risk_file}')
            print(f'  {why}')
            print(f'  -> parity {parity} would cover it')
        else:
            print(f'  cannot conclude: {why}')
    else:
        out['risk'] = {'source': None,
                       'note': 'no measured correction histogram available'}
        print('  No measured correction histogram available, so the risk side')
        print('  is unknown and the default parity is not changed.')
        print()
        print('  This is deliberate. The two things known about this channel')
        print('  both argue against trusting a local estimate:')
        print('    * an 8 MB round trip repaired 13.7% of its blocks, mean')
        print('      1.28 symbols against a capacity of 20 -- which looks')
        print('      like enormous headroom')
        print('    * and yet one shard of a four-shard 1 GB upload came back')
        print('      with 533,893 of 1,248,917 blocks beyond repair')
        print('  The mean says there is room to spare; the tail says the')
        print('  variance between videos is what kills you. Cutting parity on')
        print('  the strength of the mean is the same mistake that cost this')
        print('  project its v4 format.')
        print()
        print('  To decide it with evidence: decode a real downloaded video,')
        print('  save video_decoder.LAST_CORRECTION_STATS to JSON, and pass')
        print('  it with --risk.')

    json.dump(out, open(RESULTS, 'w'), indent=2, default=str)
    print(f'\nWrote {RESULTS}')
    return 0 if all(r['ok'] for r in out['gain']) else 1


if __name__ == '__main__':
    sys.exit(main())
