"""
The parallel button: does asking for a playlist actually get you one?

The split used to be decided purely by size -- below 64 MB you got one video
and had no say. The button makes it explicit, which introduces three ways to
be wrong, all checked here:

  * asking for parallel on a small file must still produce several videos
    and a playlist link, not quietly ignore the request
  * declining to split must happen only when a split is genuinely useless,
    and must be said rather than silently downgraded
  * the automatic behaviour must be unchanged when nothing is asked for

As with the other explorer tests, only the four YouTube transport calls are
substituted; the archive, the codec, the sharding and the playlist assembly
are the real ones.
"""
import os
import shutil
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

WORK = os.environ.get('VIDCOMPILER_BENCH_WORK', 'E:/vid_compiler/benchwork')
WORK = os.path.join(WORK, 'parallel')
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK, exist_ok=True)
os.environ['VIDCOMPILER_DATA'] = WORK
os.environ['VIDCOMPILER_SCRATCH'] = os.path.join(WORK, 'scratch')

import numpy as np                                                  # noqa: E402

import shards                                                       # noqa: E402
import youtube_api as yt                                            # noqa: E402

CHANNEL = os.path.join(WORK, 'channel')
os.makedirs(CHANNEL, exist_ok=True)
_uploads, _playlists, _n, _lock = {}, {}, [0], threading.Lock()


def fake_upload(path, title='Data Archive', progress=None):
    with _lock:
        _n[0] += 1
        vid = f'vid{_n[0]:08d}'
    dest = os.path.join(CHANNEL, vid + '.mp4')
    shutil.copyfile(path, dest)
    sc = path + '.sidecar'
    _uploads[vid] = {'path': dest,
                     'description': open(sc).read() if os.path.exists(sc) else ''}
    return vid, f'https://www.youtube.com/watch?v={vid}'


def fake_create_playlist(title, description='', progress=None):
    with _lock:
        _n[0] += 1
        pid = f'PL{_n[0]:010d}'
    _playlists[pid] = []
    return pid


def fake_add(pid, vid, position=None):
    items = _playlists[pid]
    items.append(vid) if position is None else items.insert(position, vid)


yt.upload_video = fake_upload
yt.create_playlist = fake_create_playlist
yt.add_to_playlist = fake_add

import app as webapp                                                # noqa: E402

fails = 0


def check(name, cond, detail=''):
    global fails
    print(f'  {"PASS" if cond else "FAIL"}  {name}'
          + (f'  [{detail}]' if detail and not cond else ''))
    if not cond:
        fails += 1


def upload(payload: bytes, parallel):
    msgs, videos = [], []
    out = webapp._upload_payload(payload, 'test', msgs.append, videos, parallel)
    for v in videos:
        for f in (v, v + '.sidecar'):
            if os.path.exists(f):
                os.unlink(f)
    return out, msgs


def main():
    rng = np.random.default_rng(5)

    print('The planner, before any uploading')
    MB = 1 << 20
    check('5 MB alone is one video', shards.shard_count_for(5 * MB) == 1)
    check('5 MB asked to go parallel becomes 2',
          shards.shard_count_for(5 * MB, True) == 2)
    check('100 MB already splits on its own',
          shards.shard_count_for(100 * MB) == 2)
    check('100 MB forced to one video stays one',
          shards.shard_count_for(100 * MB, False) == 1)
    check('2 GB cannot be one video even if asked',
          shards.shard_count_for(2000 * MB, False) == 2)
    check('32 KB is too small to split usefully',
          shards.shard_count_for(32 * 1024, True) == 1)

    print('\nA small payload, asked to go parallel')
    payload = rng.bytes(3 * MB)
    out, msgs = upload(payload, True)
    check('several videos were produced', out['shards'] > 1,
          f'got {out["shards"]}')
    check('a playlist link came back',
          bool(out['playlist']) and 'list=' in (out['playlist'] or ''),
          str(out['playlist']))
    check('one url per video', len(out['urls']) == out['shards'])
    check('the request was acknowledged in the log',
          any('parallel' in m.lower() for m in msgs))

    print('\nThe same payload, left alone')
    out2, _ = upload(payload, None)
    check('defaults to a single video', out2['shards'] == 1)
    check('and gives no playlist', out2['playlist'] is None)

    print('\nThe same payload, explicitly single')
    out3, _ = upload(payload, False)
    check('stays one video', out3['shards'] == 1)

    print('\nA payload too small to split, asked to go parallel')
    tiny = rng.bytes(40_000)
    out4, msgs4 = upload(tiny, True)
    check('is still one video', out4['shards'] == 1)
    check('and says so rather than pretending',
          any('too small to split' in m for m in msgs4),
          '; '.join(msgs4[:2]))

    print('\nThe form parser')
    class F:
        def __init__(self, d): self.d = d
        def get(self, k, default=None): return self.d.get(k, default)
    check("'true' means parallel", webapp._wants_parallel(F({'parallel': 'true'})) is True)
    check("'on' means parallel", webapp._wants_parallel(F({'parallel': 'on'})) is True)
    check("'false' means single", webapp._wants_parallel(F({'parallel': 'false'})) is False)
    check('absent means automatic', webapp._wants_parallel(F({})) is None)
    check('empty means automatic', webapp._wants_parallel(F({'parallel': ''})) is None)

    print()
    if fails:
        print(f'{fails} check(s) FAILED')
        return 1
    print('All parallel checks passed.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
