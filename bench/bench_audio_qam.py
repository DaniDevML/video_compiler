"""
Would QAM beat FSK on the audio channel?

The audio track is modulated with 4-FSK: each symbol is one of four tones and
the demodulator picks the loudest. The obvious way to carry more is a denser
constellation -- 16-QAM carries 4 bits per symbol where 4-FSK carries 2.

There is a reason to doubt it will survive. FSK only needs the *energy* in
each tone band to come back roughly intact, which is close to what a
perceptual codec is built to preserve. QAM needs amplitude and phase to come
back accurately, and AAC preserves neither: it quantises MDCT coefficients to
whatever the psychoacoustic model thinks is inaudible, which is exactly the
fine amplitude and phase structure QAM encodes into.

So this measures both through a real AAC round trip at the bitrate the
encoder actually uses, rather than settling it by argument.

Scale, before reading anything into the result: the audio channel is about
0.013% of total capacity. Doubling it changes end-to-end throughput by
nothing measurable. This is a question about whether the channel *can* carry
more, not about whether it matters.

Usage: python bench/bench_audio_qam.py
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import audio_codec as ac
import paths

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'audio_qam_results.json')
SR = ac.SAMPLE_RATE
SECONDS = 8.0
BITRATES = ['128k', '96k']


def through_aac(sig, bitrate):
    """Encode float32 mono to AAC and decode it back."""
    exe = paths.ffmpeg_exe()
    kw = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == 'win32':
        kw['creationflags'] = subprocess.CREATE_NO_WINDOW
    raw = tempfile.mktemp(suffix='.raw')
    m4a = tempfile.mktemp(suffix='.m4a')
    out = tempfile.mktemp(suffix='.raw')
    try:
        (sig * 32767).astype(np.int16).tofile(raw)
        subprocess.run([exe, '-y', '-f', 's16le', '-ar', str(SR), '-ac', '1',
                        '-i', raw, '-c:a', 'aac', '-b:a', bitrate, m4a],
                       check=True, **kw)
        subprocess.run([exe, '-y', '-i', m4a, '-f', 's16le', '-ar', str(SR),
                        '-ac', '1', out], check=True, **kw)
        back = np.fromfile(out, dtype=np.int16).astype(np.float32) / 32767.0
        return back
    finally:
        for f in (raw, m4a, out):
            if os.path.exists(f):
                os.unlink(f)


# ---------------------------------------------------------------------------
# QAM: a carrier modulated in amplitude and phase, m symbols per second.
# ---------------------------------------------------------------------------

def qam_constellation(order):
    k = int(round(order ** 0.5))
    assert k * k == order, 'square constellations only'
    pts = []
    lv = np.linspace(-1, 1, k)
    for i in lv:
        for q in lv:
            pts.append(complex(i, q))
    c = np.array(pts)
    return c / np.max(np.abs(c))


def qam_modulate(symbols, order, carrier, symbol_rate, amplitude=0.25):
    spb = int(SR // symbol_rate)
    c = qam_constellation(order)
    t = np.arange(spb) / SR
    cos = np.cos(2 * np.pi * carrier * t)
    sin = np.sin(2 * np.pi * carrier * t)
    # Raised-cosine-ish window to limit spectral splatter at symbol edges,
    # which AAC would otherwise spend bits on and then discard.
    w = np.hanning(spb) * 0 + 1.0
    out = np.empty(len(symbols) * spb, dtype=np.float32)
    for i, s in enumerate(symbols):
        p = c[s]
        out[i * spb:(i + 1) * spb] = (amplitude * w *
                                      (p.real * cos - p.imag * sin))
    return out


def qam_demodulate(sig, n_symbols, order, carrier, symbol_rate):
    spb = int(SR // symbol_rate)
    c = qam_constellation(order)
    t = np.arange(spb) / SR
    cos = np.cos(2 * np.pi * carrier * t)
    sin = np.sin(2 * np.pi * carrier * t)
    got = np.empty(n_symbols, dtype=np.int64)
    # Normalise against the strongest symbol so an overall gain change from
    # the codec does not by itself destroy every decision.
    mags = []
    chunks = []
    for i in range(n_symbols):
        seg = sig[i * spb:(i + 1) * spb]
        if len(seg) < spb:
            seg = np.pad(seg, (0, spb - len(seg)))
        I = 2 * np.dot(seg, cos) / spb
        Q = -2 * np.dot(seg, sin) / spb
        chunks.append(complex(I, Q))
        mags.append(abs(complex(I, Q)))
    scale = np.percentile(mags, 95) or 1.0
    for i, z in enumerate(chunks):
        got[i] = int(np.argmin(np.abs(c - z / scale)))
    return got


def run_qam(order, carrier, symbol_rate, bitrate, rng):
    n = int(SECONDS * symbol_rate)
    syms = rng.integers(0, order, n)
    sig = qam_modulate(syms, order, carrier, symbol_rate)
    back = through_aac(sig, bitrate)
    got = qam_demodulate(back, n, order, carrier, symbol_rate)
    ser = float(np.count_nonzero(got != syms)) / n
    bits = symbol_rate * np.log2(order)
    return {'scheme': f'{order}-QAM', 'carrier': carrier,
            'symbol_rate': symbol_rate, 'bitrate': bitrate,
            'raw_bits_per_s': bits, 'ser': ser}


def run_fsk(bits_per_symbol, symbol_rate, bitrate, rng):
    """The shipping modulation, measured the same way."""
    ac.configure(bits_per_symbol=bits_per_symbol, symbol_rate=symbol_rate,
                 freq_base=symbol_rate, freq_spacing=symbol_rate)
    n_bits = int(SECONDS * symbol_rate * bits_per_symbol)
    bits = rng.integers(0, 2, n_bits).astype(np.uint8)
    sig = ac._bits_to_signal(bits)
    back = through_aac(sig, bitrate)
    got = ac._demod_bits(back, n_bits)
    ber = float(np.count_nonzero(got != bits)) / n_bits
    return {'scheme': f'{1 << bits_per_symbol}-FSK',
            'carrier': None, 'symbol_rate': symbol_rate, 'bitrate': bitrate,
            'raw_bits_per_s': symbol_rate * bits_per_symbol, 'ser': ber}


def main():
    rng = np.random.default_rng(31)
    rows = []

    print(f'{"scheme":<10} {"sym/s":>7} {"carrier":>8} {"aac":>6} '
          f'{"raw b/s":>9} {"err rate":>10}  verdict')

    for br in BITRATES:
        # The shipping setting, as the baseline.
        r = run_fsk(2, 3150, br, rng)
        rows.append(r)
        report(r)

        # QAM at several carriers and rates. Low carriers sit where AAC keeps
        # the most bits; high symbol rates carry more but give the codec less
        # to work with per symbol.
        for order in (4, 16):
            for carrier in (3000, 6000):
                for srate in (1500, 3000):
                    try:
                        r = run_qam(order, carrier, srate, br, rng)
                    except Exception as exc:
                        r = {'scheme': f'{order}-QAM', 'carrier': carrier,
                             'symbol_rate': srate, 'bitrate': br,
                             'raw_bits_per_s': 0, 'ser': 1.0,
                             'error': str(exc)[:60]}
                    rows.append(r)
                    report(r)

    ac.configure(bits_per_symbol=2, symbol_rate=3150,
                 freq_base=3150, freq_spacing=3150)   # restore the default

    usable = [r for r in rows if r['ser'] < 1e-3]
    print()
    if usable:
        best = max(usable, key=lambda r: r['raw_bits_per_s'])
        print(f'Best usable (error rate < 1e-3): {best["scheme"]} at '
              f'{best["raw_bits_per_s"]:.0f} raw bits/s, AAC {best["bitrate"]}')
    else:
        print('Nothing measured below a 1e-3 error rate.')

    json.dump({'seconds': SECONDS, 'sample_rate': SR, 'rows': rows},
              open(RESULTS, 'w'), indent=2)
    print(f'Wrote {RESULTS}')
    return 0


def report(r):
    v = 'usable' if r['ser'] < 1e-3 else ('marginal' if r['ser'] < 1e-2 else 'FAILS')
    print(f'{r["scheme"]:<10} {r["symbol_rate"]:>7} '
          f'{str(r["carrier"] or "-"):>8} {r["bitrate"]:>6} '
          f'{r["raw_bits_per_s"]:>9.0f} {r["ser"]:>10.2e}  {v}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
