<p align="center">
  <h1 align="center">VidCompiler</h1>
  <p align="center">
    Cloud storage with no cloud storage bill — your files live inside
    YouTube videos.
    <br />
    Encrypted before upload, browsable as a file manager, with a Rust
    compute core.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/codec-H.264%20YUV%204%3A2%3A0-green" alt="H.264 YUV 4:2:0">
  <img src="https://img.shields.io/badge/ECC-Reed--Solomon-orange" alt="Reed-Solomon">
  <img src="https://img.shields.io/badge/pixel%20engine-C%20native-red" alt="C native">
  <img src="https://img.shields.io/badge/upload-2.14x%20parallel-0E7490" alt="Parallel upload">
  <img src="https://img.shields.io/badge/docker-portable-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/crypto-AES--256--GCM-16A34A" alt="AES-256-GCM">
  <img src="https://img.shields.io/badge/pipeline-5%20GB%20verified%20locally-0E7490" alt="5 GB verified locally">
  <img src="https://img.shields.io/badge/v8-166%2C540%20B%2Fframe-7C3AED" alt="166,540 bytes per frame">
  <img src="https://img.shields.io/badge/core-Rust-CE422B?logo=rust&logoColor=white" alt="Rust core">
  <img src="https://img.shields.io/badge/license-GPL--3.0-lightgrey" alt="GPL-3.0 License">
</p>

**Contents** — [History](#one-branch-and-what-came-before) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Usage](#usage) · [Technical specs](#technical-specs) · [Performance](#performance) · [The v5 format](#the-v5-format-and-why-v4-had-to-change) · [Parallel shards](#parallel-shards) · [v7: one link](#v7-one-link-not-many) · [The file explorer](#the-file-explorer) · [Encryption](#encryption) · [v8](#v8-more-levels-per-block-and-a-soundtrack-that-carries-data) · [Benchmarks](#benchmarks-by-file-type-and-size) · [Rust core](#the-compute-core-is-rust) · [Tests](#tests) · [License](#license)

---

## One branch, and what came before

Everything lives on `dev`. It carries the whole pipeline: the v5 frame
format with the denser v8 profile selectable, sharding and playlists, the
file explorer with encryption, Docker, and a Rust compute core.

It did not start that way. The project ran as seven branches while the
format was being worked out, and they were collapsed into `dev` with every
one of them as a parent, so all 58 commits are still reachable and nothing
was thrown away. Each old tip also keeps a tag:

| tag | what it was |
|---|---|
| `archive/dev`, `archive/optimization-v2` | the v3 codec, never measured against YouTube |
| `archive/optimization-v3` | the v4 density experiment, which lost data on the real service |
| `archive/v5-max-throughput` | the first format chosen from real round trips |
| `archive/v6-parallel` | sharding across concurrent uploads |
| `archive/v7-playlists` | one playlist link, Docker |
| `archive/file_explorer` | file manager, AES-256-GCM before upload |
| `archive/v8-dense-audio` | 3 luma levels, payload in the audio track |

```bash
git log --oneline archive/optimization-v3     # the format that failed
```

That history is worth keeping because the project's central lesson came out
of it: **v4 passed every local test and lost its data on the real service.**
Local simulation does not settle a format question here, and every format
decision since has been made from a real upload.

## What it can and cannot do

**Can**

- Store any file in YouTube videos and get it back byte-identical, verified
  by real upload and download at 8 MB, 64 MB, 256 MB and 1 GB.
- Carry 56,100 bytes per frame by default, or 166,540 with the v8 profile.
- Encrypt before anything leaves the machine, so YouTube holds neither your
  contents nor your filenames.
- Present it all as a file manager that stores no file content locally — a
  terabyte of files is a few hundred kilobytes of index.
- Split across several videos on request and hand back one playlist link.
- Run from one `.exe`, from source, or from a Docker image.

**Cannot**

- **Beat the upload.** Transfer dominates everything: a 3 GB archive is
  roughly 3 minutes of local compute against an estimated 67 minutes of
  upload. Nothing in the codec changes that.
- **Guarantee a very large sharded upload.** The default profile normally
  spends ~14% of its error-correction budget, and YouTube transcodes
  individual videos inconsistently — in one four-shard 1 GB run, one shard
  came back too damaged to repair. See *the error-correction margin*.
- **Survive losing the audio track on v8**, where payload rides in it.
- **Serve more than one person.** The index is unauthenticated and assumes
  the localhost or private-network deployment the rest of the project does.
- **Get around YouTube's daily upload allowance**, which counts videos.

## How It Works

```
Files  →  tar.gz  →  Reed-Solomon ECC  →  YUV pixel encoding  →  H.264 video  →  YouTube upload
                                                                                        ↓
Files  ←  untar   ←  RS error correction ←  YUV pixel decoding ←  H.264 decode ←  YouTube download
```

1. **Archive** — Input files are packed into a `.tar.gz` archive with CRC-32 integrity check.
2. **Encryption** *(optional)* — The archive is sealed with AES-256-GCM under a passphrase, before anything leaves the machine. See *Encryption* below.
3. **Error Correction** — The archive is split into 215-byte chunks, each protected with 40 bytes of Reed-Solomon parity (RS(255, 215)).
4. **Pixel Encoding** — Corrected data is written into YUV 4:2:0 frames: 2 bits per 4x4 block on the Y plane and 3 bits per 4x4 block on the Cb/Cr chroma planes. The split is deliberate and measured — see *The v5 format* below.
5. **Video Encoding** — Frames are piped to ffmpeg as raw YUV and encoded to H.264 with hardware acceleration (NVENC / QSV / AMF) or software fallback (libx264).
6. **Side channels** — A copy of the header goes into the audio track as FSK tones *and* into the video description, so the decoder can recover the archive parameters three independent ways.
7. **Upload** — The video is uploaded to YouTube as unlisted via the Data API v3.

Decoding reverses the pipeline: download → extract raw frames → decode pixels → Reed-Solomon correct → verify CRC → extract files.

## Features

- **C native pixel engine**, multithreaded, operating directly on packed bits
- **Hardware encoder auto-detection** — NVIDIA NVENC, Intel QSV, AMD AMF, or software libx264
- **Three independent header channels** — pixels, FSK audio, and the video description
- **Sharding across videos** — archives larger than one video split automatically, and parallel uploads run 2.1x faster than a single stream
- **Selectable density** — a `Profile` sets block size and bits per block independently per plane; the header records both, so any profile decodes
- **Backward compatible** — decodes v4 (`VIDCMPR4`), v3 (`VIDCMPR3`), and legacy v2 (`VIDCMPR2`) videos
- **Single executable** — one double-click starts the server and opens the app; no Python, ffmpeg or compiler needed
- **File manager** — folders, upload, preview, download, rename, move, search; the bytes are on YouTube, the index is a few hundred kilobytes
- **Encryption before upload** — AES-256-GCM with scrypt key derivation, so YouTube holds neither your contents nor your filenames
- **Web UI** — drag-and-drop files, real-time progress via SSE, one-click decode

## Requirements

- **Nothing, if you use `VidCompiler.exe`** — Python, ffmpeg and the native library are inside it

To run from source instead:

- Python 3.10+
- ffmpeg on PATH (or installed via `imageio-ffmpeg`)
- Google account with YouTube Data API v3 credentials
- *(Optional)* C compiler (GCC/MinGW, MSVC, or Clang) for the fast pixel path

## Quick Start

### Docker (any machine)

```bash
docker build -t vidcompiler .
```

```bash
docker run -d -p 5000:5000 -v vidcompiler-data:/data vidcompiler
```

Open <http://localhost:5000>. Put `client_secrets.json` in the mounted volume
before first use; the OAuth token and all scratch space live there too.

**Built and tested**, not just written: the image builds clean, serves the page
on the published port, reports `healthy`, and passes the native, Reed-Solomon,
shard and end-to-end suites inside the container. Image is 1.56 GB.

The image deliberately does **not** depend on CUDA or NVENC. Those need the
host's driver and the NVIDIA container runtime, which is precisely the
assumption that stops an image being shareable — so it encodes in software and
runs anywhere. Where a GPU *is* available, pass it through and the encoder
probe finds it on its own:

```bash
docker run -d --gpus all -p 5000:5000 -v vidcompiler-data:/data vidcompiler
```

That choice has a measurable cost, worth knowing before you pick:

| | encoder | expansion |
|---|---|---|
| host with NVENC | `h264_nvenc` | 3.16x |
| container, no GPU | `libx264` | **4.14x** |

Software encoding uploads about **31% more bytes** for the same payload. The
recovered data is identical either way — it is upload time you pay, not
integrity.

> A job needs roughly **7x the payload** free in the mounted volume — the
> uploaded copy, the ~3x encoded video, and the downloaded copy.

### Windows executable

Double-click `VidCompiler.exe`. It starts the server, opens your browser, and
prints the address as a fallback. Put `client_secrets.json` beside it.

```bash
python build_exe.py
```

Produces `dist/VidCompiler.exe` (~143 MB — it carries Python, ffmpeg, numba and
the native library).

### From source

```bash
pip install -r requirements.txt
```

```bash
python native/build.py
```

```bash
python launcher.py
```

> First launch takes about a minute either way: galois compiles its
> Reed-Solomon kernels on first use. The page is up while that happens.

## Usage

### The file manager (the default page)

1. Drop a file anywhere on the page, or click **Upload file**.
2. Tick **Encrypt this file** if you want it sealed, and set a passphrase.
3. Tick **Upload in parallel** to split it across several videos sent at
   once, handed back as one playlist link. See *the parallel button* below.
4. Watch it encode and upload. When it finishes, it appears in the listing —
   what is stored on this machine is the name, size and YouTube link.
5. Click a file to open it. The first open fetches and decodes it, which takes
   as long as a download takes; after that it is cached and instant.

Folders, rename, move and search are ordinary metadata operations — moving a
gigabyte between folders is one `UPDATE`, not a copy.

### The raw codec tool (`/codec`)

For working with links directly, without the file manager around them.

#### Encode & Upload

1. Drop any files or folders onto the drop zone.
2. Optionally set a video title.
3. Press **Parallel** if you want the archive split across concurrent
   uploads rather than one video.
4. Click **Encode & Upload to YouTube**.
5. Copy the returned link. A split archive gives you a single playlist link that is all you need.

#### Decode

1. Switch to the **Decode from URL** tab.
2. Paste the link. One playlist link is enough for a split archive; otherwise paste every video URL, one per line.
3. Click **Download & Decode**.
4. Download the recovered files as a `.zip`.

### The parallel button

By default the number of videos follows the size: one video until the archive
is big enough that concurrent uploads pay for themselves, and a mandatory
split above what a single video can hold. The button overrides the first half
of that.

| button | what you get |
|---|---|
| off | one video, unless the archive is too large for one |
| **on** | split across several videos, uploaded at once, returned as one playlist link |

It is worth pressing because **upload is the bottleneck and a single HTTP
stream does not saturate the link**: three concurrent uploads measured
39.9 Mbit/s against 18.6 for one, which is the 2.14x this project quotes. It
does nothing for local encode time — that is CPU-bound and already uses every
core.

Two things it will not do, both deliberate:

- **It will not split a file too small to benefit.** Below 64 KiB per shard
  the videos are mostly header and sync rows, so the request is declined and
  the progress log says so rather than silently handing back one video.
- **It cannot override a mandatory split.** A 2 GB archive is at least two
  videos whatever the button says, because one video cannot hold it.

> **Note:** YouTube takes 2–5 minutes to finish processing the 1080p version after upload. If decoding fails immediately after uploading, wait and try again.

## Architecture

```
video_compiler/
├── app.py              # Flask web server, job management, SSE streaming
├── video_codec.py      # YUV frame encode/decode primitives + sidecar header
├── video_encoder.py    # File → H.264/AAC video pipeline
├── video_decoder.py    # H.264/AAC video → file pipeline
├── audio_codec.py      # FSK steganography encoder/decoder
├── youtube_api.py      # YouTube Data API v3 (OAuth, upload, download)
├── core-rs/            # Rust compute core (preferred); cargo build --release
│   └── src/
│       ├── lib.rs      #   C ABI: the same symbols native/ exports
│       ├── plane.rs    #   block modulation
│       ├── rs.rs       #   Reed-Solomon over GF(2^8)
│       └── gf.rs       #   field tables
├── native/             # the C core it replaces, still buildable and testable
│   ├── frame_ops.c     # C pixel encode/decode (hot path)
│   ├── build.py        # Auto-detect compiler and build DLL/.so
│   └── __init__.py     # ctypes loader with fallback detection
├── launcher.py         # One entry point: serve, open the browser, stay up
├── Dockerfile          # Portable image, no CUDA assumption
├── docker-compose.yml  # docker compose up
├── paths.py            # Resource vs user-data paths, frozen or from source
├── shards.py           # Split an archive across parallel videos
├── library.py          # The file explorer's index: names and links, no content
├── crypto_box.py       # AES-256-GCM + scrypt, chunked and authenticated
├── filecache.py        # LRU cache of files fetched back from YouTube
├── build_exe.py        # Build dist/VidCompiler.exe
├── vidcompiler.spec    # PyInstaller recipe
├── bench/              # Benchmarks and test suites (see below)
└── static/
    ├── explorer.html   # The file manager (served at /)
    └── index.html      # The raw codec tool (served at /codec)
```

## Technical Specs

| Property | Value |
|---|---|
| Resolution | 1920 x 1080 (YUV 4:2:0) |
| Block size | 4 x 4 px (both planes) |
| Bits per block | Y: 2 bpp (4 levels) / Cb, Cr: 3 bpp (8 levels) |
| Data per frame | 56,100 bytes (`PROFILE_DENSE`: 128,880) |
| FPS | 30 |
| Error correction | Reed-Solomon RS(255, 215) — 40 parity bytes/chunk |
| Header redundancy | 5 in-frame copies + audio track + video description |
| Audio channel | 4-FSK at 3,150 sym/s = 6,300 bps (652 payload B/s) |
| Max per video | ~1.27 GB (YouTube 15-min cap); larger archives shard automatically |
| Upload quantiser | constqp 44 (see *the quantiser cliff* below) |
| Video encoder | H.264 via NVENC / QSV / AMF / libx264 (auto-detected) |
| Compute core | Rust (`core-rs/`, rayon) with the C core as a drop-in alternative |

---

# Performance

All numbers below were produced by the scripts in `bench/` on the machine
listed under *Test system*. Nothing here is estimated. Re-run any of them to
reproduce.

**Test system:** Intel Core i7-8700 (6C/12T), NVIDIA GTX 1060 6 GB, Windows 10,
Python 3.11, ffmpeg 2026-01-14. Payloads are incompressible random bytes — the
worst case, since gzip cannot shrink them before encoding.

## End-to-end: v4 vs v5

`bench/bench_e2e.py`, best of 2–3 runs, byte-identity verified by SHA-256 on
every run.

> These figures were taken while v5 still used v4's 64,200 B/frame geometry, so
> they isolate the *engineering* changes (pixel engine, quantiser, decode
> architecture) from the later format change. The format now carries 56,100 B
> per frame, which shifts the absolute times and the video size a little; the
> real-YouTube table above is the current end-to-end reference.

| Payload | | encode | decode | uploaded video |
|---|---|---|---|---|
| **4 MB** | v4 | 1.21 s | 2.51 s | 23.67 MB |
| | v5 | **0.75 s** | **0.75 s** | **12.45 MB** |
| | | 1.61x | 3.35x | 1.90x smaller |
| **8 MB** | v4 | 2.17 s | 3.92 s | 47.37 MB |
| | v5 | **1.21 s** | **1.17 s** | **24.90 MB** |
| | | 1.79x | 3.35x | 1.90x smaller |
| **16 MB** | v4 | 4.19 s | 7.20 s | 94.72 MB |
| | v5 | **2.14 s** | **1.96 s** | **49.77 MB** |
| | | 1.96x | 3.67x | 1.90x smaller |

In throughput terms at 16 MB: encode went from 4.00 to 7.82 MB/s, decode from
2.33 to 8.57 MB/s.

**The 1.90x size reduction is the number that matters most in practice.** Real
upload and download time is network-bound, not CPU-bound: on a 20 Mbit/s
uplink, the 8 MB case spends ~19 s uploading under v4 against ~10 s under v5,
which dwarfs the ~1 s of encode time either way.

## Real YouTube round trips

`bench/bench_youtube.py` runs the whole thing against the live service: encode,
upload, wait for the 1080p rendition, download, decode, compare SHA-256. This
is the only measurement that actually proves the format works.

| stage | 8 MB payload |
|---|---|
| encode | 1.4 s → 26.5 MB video (3.16x) |
| upload | 18.2 s (11.6 Mbit/s) |
| YouTube processing to 1080p | 24 s |
| download | 5.0 s — YouTube served 20.6 MB |
| decode + error correction | 1.5 s |
| **result** | **bytes identical** |

### Scaling, to 1 GB

| payload | video | upload | processing | download | decode | result |
|---|---|---|---|---|---|---|
| 8 MB | 26.5 MB | 18.2 s @ 11.6 Mbit/s | 24 s | 5.0 s | **1.5 s** | identical |
| 64 MB | 202 MB | 108 s @ 15.7 Mbit/s | 50 s | 8.5 s | 352.7 s* | identical |
| 256 MB | 808 MB | 369 s @ 18.4 Mbit/s | 91 s | 30.6 s | **38.8 s** | identical |
| **1 GB** | **3.38 GB** | **1441 s @ 18.8 Mbit/s** | 246 s | 149 s | **156.5 s** | **identical** |

\* the 64 MB decode predates the native Reed-Solomon decoder. Re-measured on
the same 256 MB video, decode went from **1252 s to 38.8 s — 32x faster**.

A 1 GB archive becomes an 11-minute 1080p video. Note that puts a ceiling on a
single video: YouTube caps unverified accounts at 15 minutes, which at this
profile is about 1.28 GB (56,100 B/frame x 30 fps x 900 s x 215/255).

**YouTube returns less than it was given** — 2.44 GB back from a 3.38 GB
upload. It re-encodes everything, which is why the upload quantiser can be
raised at all, and why a format has to be validated against the service rather
than against our own encoder.

**How hard error correction works.** The decoder records it: on the 8 MB round
trip, 5,353 of 39,031 blocks needed repair (13.71%), averaging 1.28 corrected
symbols each against a per-block capacity of 20. Healthy, but the tail matters
— see the quantiser note below.

### The upload quantiser has a cliff

Raising the quantiser shrinks the upload for free, until abruptly it does not.
Through our own decoder every setting up to qp51 round-trips perfectly. Through
real YouTube:

| upload | expansion | our decoder | real YouTube |
|---|---|---|---|
| qp 44 | 3.16x | clean | **clean** (verified at 8/64/256/1024 MB) |
| qp 51 | 2.75x | clean | **fails** — 22 of 39,031 blocks beyond repair |

Uploading a coarser file degrades the source YouTube re-encodes *from*. The
15% saving at qp51 is not worth the failure, so qp44 ships. This is the clearest
illustration of why the local benchmarks cannot settle a format question.

## Known problem: the error-correction margin is thin

A four-shard 1 GB upload through the web app did **not** recover. Three of the
four videos decoded cleanly; the fourth lost the data outright, with 533,893 of
its 1,248,917 blocks beyond repair. Re-downloading it gave the same result, so
the stored rendition is damaged rather than the transfer.

The cause is not sharding, and not the GUI. It is how little headroom the
default profile leaves:

| shard | delivered video | blocks repaired | result |
|---|---|---|---|
| 0 | **534 MB** | — | **unrecoverable** |
| 1 | 658 MB | 172,332 / 1,248,917 (13.8%) | ok |
| 2 | 658 MB | 172,699 / 1,248,917 (13.8%) | ok |
| 3 | 656 MB | 156,997 / 1,248,917 (12.6%) | ok |

Every shard was the same size going in. YouTube transcoded one of them far
harder than its siblings — 534 MB delivered against ~658 MB — and that was
enough to cross the line. The healthy videos were already spending ~14% of
their blocks on repair, so the normal operating point is closer to the edge
than the small single-video tests suggested (the 8 MB round trip reported the
same 13.7%, which looked fine in isolation).

**The measured fix is `PROFILE_ROBUST`** (Y 4px/2bpp + C 2px/2bpp). Probe 3
put it at a 4.3e-07 bit error rate against the default's 1.1e-05 — 25x the
margin — while also carrying 1.7x more per frame, at about 35% more uploaded
bytes. That trade was rejected when upload was serial and one stream cost
24 minutes per gigabyte; with shards uploading concurrently it looks very
different. Switching the default needs its own round-trip validation, which is
why this is written down rather than already done.

Until then, treat multi-hundred-megabyte uploads on the default profile as
needing verification after the fact, not as guaranteed.

## Where the gains came from

### Pixel engine — 4.2x encode, 13.2x decode

`bench/bench_pixel.py`. Both the old and new C engines are compiled here with
the same `gcc -O3 -march=native`, so this is a like-for-like comparison of the
code rather than of compilers.

| Engine | encode | decode |
|---|---|---|
| NumPy fallback | 4.9 MB/s | 5.7 MB/s |
| v4 C (single-threaded, byte-per-bit) | 25.4 MB/s | 18.5 MB/s |
| v5 C (threaded, byte-per-bit) | 95.2 MB/s | 191.3 MB/s |
| **v5 C (threaded, packed bits)** | **107.8 MB/s** | **244.4 MB/s** |

Three changes: the loops are parallelised across frames with OpenMP; block
rows are built once and replicated with 64-bit stores instead of filling
byte-at-a-time; and the payload is read as packed bits rather than one byte per
bit, which removes an 8x intermediate array (75 MB for an 8 MB payload) from
both sides of the pipeline.

### Upload size — 1.90x smaller, for free

`bench/bench_upload_preset.py`, `bench/sweep_upload_qp.py`. The v4 pipeline
uploaded at `qp 18`. The encoded blocks are flat by construction, so a much
coarser quantiser still reproduces them exactly:

| upload setting | expansion | bit errors |
|---|---|---|
| qp 18 (v4 default) | 4.76x | 0 |
| qp 34 | 3.27x | 0 |
| **qp 44 (v5)** | **2.50x** | **0** |
| qp 47 | 2.30x | 1.7e-05 |
| qp 50 | 2.16x | 5.9e-04 |

Raising the quantiser costs nothing on the far side either: measured through a
simulated YouTube transcode, the recovered error rate is **flat** from qp 18 to
qp 46 (2.39e-01 → 2.43e-01), because YouTube discards our bitstream and
re-encodes from scratch regardless of how carefully we encoded it.

The low-latency NVENC presets (`llhp`) also encode this content at the same
size but noticeably faster than the default preset.

### Decode architecture — 3.4x

Profiling (`bench/profile_decode.py`) showed decode was 94% ffmpeg and only
1.4% pixel work, because the video was being **fully decoded twice** — once to
detect the format and once to read the payload — with ~490 MB of raw YUV staged
to disk each time. Three fixes:

- **Detect on a prefix.** Format detection now decodes only the first 16
  frames instead of the entire video.
- **Stream instead of staging.** Frames are piped straight from ffmpeg rather
  than written to a temp file and read back.
- **Drop CUDA, drop the scale filter.** Measured on this machine
  (`bench/bench_decode_cmd.py`): CPU decode runs at 250 fps against 142 fps
  with `-hwaccel cuda`, because hwaccel has to copy every frame back over PCIe
  to reach system memory. The scale filter was a full-frame no-op whenever the
  video is already 1080p.
- **Batch size.** A batch is read in full before pixel work starts, so batch
  size sets how long ffmpeg sits blocked on a full pipe. 158 fps at 4 frames
  per batch against 62 at 32 and 34 at 64.

### Reed-Solomon — 55x decode, 3x encode

`bench/bench_rs.py`, `bench/test_rs_native.py`. `native/rs.c` implements the
same code galois does — table-driven GF(2^8), syndromes, Berlekamp-Massey,
Chien search, Forney — parallelised across chunks.

| operation | galois | native | |
|---|---|---|---|
| decode | 0.8 MB/s | **44.2 MB/s** | 55x |
| encode | 52 MB/s | **153 MB/s** | 3x |

This is the single largest win in the project, because decode is where the
time actually went. Off YouTube the payload always carries some errors, so the
cheap path (strip parity, check CRC) never fires on a large archive and every
block goes through correction. Measured on the same 256 MB video: **1252 s
before, 38.8 s after**.

Matching galois bit-for-bit matters, since existing videos were encoded with
it. `bench/test_rs_native.py` checks agreement at every error count from zero
to the correction limit, past it, and on burst patterns, and confirms an
uncorrectable block is *reported* rather than silently returned as wrong bytes.
galois remains the fallback when the C library is unavailable.

---

# How the frame format was chosen

**The v4 format did not survive YouTube.** A real 8 MB round trip failed its
integrity check after error correction. This was not a marginal failure: the
luma plane came back with a 3.6e-02 bit error rate, far past what RS can
repair. v4 had only ever been validated against our own encoder, which
reproduces the blocks exactly and therefore proves nothing about the service.

Three probe uploads then measured the real channel. Each test video is built
from consecutive segments modulated at different densities, so a single round
trip measures a whole ladder (`bench/diag_youtube_formats.py`).

## What the real channel does

| format | B/frame | overall | Y | Cb | Cr |
|---|---|---|---|---|---|
| Y 8px/2bpp + C 8px/1bpp | 9,930 | 0 | 0 | 0 | 0 |
| Y 4px/1bpp + C 4px/1bpp | 24,060 | 0 | 0 | 0 | 0 |
| Y 4px/2bpp + C 4px/2bpp | 48,120 | 2.3e-05 | 3.4e-05 | 0 | 0 |
| **Y 4px/3bpp + C 4px/2bpp** (v4) | **64,200** | **3.6e-02** | **4.8e-02** | 0 | 0 |
| Y 4px/4bpp + C 4px/3bpp | 88,260 | 1.4e-01 | 1.9e-01 | 0 | 0 |

Two findings, neither of which the simulation predicted:

1. **Chroma is far more robust than luma.** It came back *bit-perfect* at every
   density tried, up to 3 bits per block. Every failure above is a luma
   failure. v4 broke for exactly one reason: 3 bpp on the Y plane.
2. **Luma needs contrast, not area.** 2x2 blocks at 1 bpp -- pure black and
   white -- returned zero errors, while 4x4 blocks at 3 bpp did not. What
   survives a transcode is the spacing between levels, not the size of a block.

## Density and upload size pull opposite ways

Following those findings upward gives formats carrying far more per frame. But
high-contrast 2x2 blocks are the most expensive thing a video codec can be
asked to represent, so the frames themselves get much bigger
(`bench/bench_profile_size.py`):

| profile | B/frame | expansion | YouTube BER |
|---|---|---|---|
| **Y 4px/2bpp + C 4px/3bpp** (default) | 56,100 | **2.34x** | 1.1e-05 |
| Y 4px/2bpp + C 2px/2bpp | 96,480 | 3.15x | 4.3e-07 |
| Y 2px/1bpp + C 2px/2bpp (`PROFILE_DENSE`) | 128,880 | 4.81x | 1.6e-07 |

End-to-end time is dominated by bytes on the wire, not frame count. On the
measured 12 Mbit/s uplink an 8 MB payload costs about 12.5 s of upload at 2.34x
against 25.7 s at 4.81x, while the extra frames of the sparse profile cost well
under a second of CPU. So **the default optimises for total bytes**, and
`PROFILE_DENSE` is exposed for the case where frame count is what matters --
fitting a very large archive inside YouTube's per-video duration limit.

The default carries 87% of v4's bytes per frame, uploads *smaller* per payload
byte than v4 did, and unlike v4 it actually round-trips.

## Things that were tried and did not work

- **Adaptive demodulation.** `bench/sweep_adaptive.py` recalibrated the slicer
  per frame from the observed level distribution, on the theory that the
  transcode applies a gain shift the fixed thresholds miss. It changed nothing
  (1.65e-01 fixed against 1.65e-01 adaptive) -- the damage is per-block
  information loss, not a correctable level shift.
- **Trusting the simulation.** The local ffmpeg channel model in
  `bench/channel.py` did correctly predict that v4 would fail, but for the
  wrong reason: it mangles chroma, which the real service leaves untouched. It
  is kept for fast iteration, but no format decision should rest on it.

## The side channels, in proportion

The audio track and the video description are genuinely useful, but not for
capacity — and it is worth being precise about the scale:

| channel | payload rate | share of total |
|---|---|---|
| Pixels | 1,926,000 bytes/s | 99.989% |
| Audio (FSK) | 215 bytes/s | 0.011% |
| Description | ~3.7 KB, one-off | ~0% |

Their real value is redundancy and speed of decode:

- **Video description.** YouTube stores it verbatim, making it the one
  perfectly lossless channel available. v5 puts a base64 header there, so the
  decoder learns the archive size, frame count and CRC without decoding and
  scanning any frames. Malformed or absent descriptions fall back cleanly.
- **Audio track.** v4 wrote an FSK header copy but **nothing ever read it**,
  and a length-framing bug made exact recovery impossible regardless — the
  decoder could not distinguish payload from the zero padding added to fill the
  last RS chunk. v5 fixes the framing, wires it in as a last-resort fallback,
  and raises the symbol rate from 100 to 2,100 bps after verifying exact
  recovery through a real AAC round-trip down to 64 kbps.

---

# Parallel shards

An archive can be split across several videos: built once, cut into contiguous
slices, each slice encoded as an independent video carrying a manifest (the
whole-archive length and CRC, plus this shard's offset) in its description.

```python
import shards
jobs = shards.encode_files_to_shards(['big.iso'], 'out/', n_shards=4)
shards.decode_shards_to_files(paths, 'recovered/', descriptions)
```

Shards may be supplied in any order — the manifest puts them back. A missing
shard, or one belonging to a different upload, is rejected rather than silently
producing a corrupt archive.

## Why it is worth it: parallel upload

Upload dominates end-to-end time at any real size, and one HTTP stream does not
saturate the link. Measured against the live service, three shards uploaded
concurrently (`bench/bench_shards_upload.py`):

| | throughput |
|---|---|
| one stream (measured on 256 MB and 1 GB uploads) | 18.6 Mbit/s |
| **three concurrent streams, aggregate** | **39.9 Mbit/s** |
| each individual stream | 13.4 Mbit/s |

**2.14x.** Per-stream throughput drops, but the aggregate more than doubles —
YouTube throttles each stream rather than the connection. Download parallelises
too: 189.8 Mbit/s aggregate across three streams.

A complete 96 MB sharded round trip: encode 10.9 s, upload 63.8 s, processing
48 s, download 10.5 s, decode 11.9 s, bytes identical.

## Why local parallelism barely helps

Sharding the *compute* is much less dramatic (`bench/bench_shards.py`, 64 MB):

| shards | encode | decode |
|---|---|---|
| 1 | 8.47 s | 7.83 s |
| 2 | 6.87 s | 6.61 s |
| 3 | **6.70 s** | 6.70 s |
| 4 | 6.72 s | 7.02 s |

It saturates at two or three: consumer NVENC caps concurrent sessions, and the
pixel and Reed-Solomon stages already use every core, so extra shards just
re-divide the same CPU. 1.26x encode, 1.18x decode — worth having, but the
upload is where sharding actually pays.

## The audio channel, now M-ary

Each symbol is one of M tones carrying log2(M) bits. Three constraints
interact: orthogonality needs tone spacing >= the symbol rate; AAC low-passes
around 15 kHz, capping M * spacing; and AAC's transform smears very short
symbols, putting a floor on symbol duration that has nothing to do with
bandwidth.

Those bound throughput at log2(M)/M * B, which peaks near M = 3 — so theory
says M-ary FSK should barely beat binary. Sweeping every viable combination
through a real AAC 128k round trip (`bench/sweep_audio_mary.py`) agrees:

| | symbol rate | raw | payload |
|---|---|---|---|
| **4-FSK** (shipping) | 3,150/s | 6,300 bps | **652 B/s** |
| 8-FSK | 1,575/s | 4,725 bps | 448 B/s |
| 2-FSK | 4,410/s | 4,410 bps | 430 B/s |

4-FSK at 3,150 sym/s is the bandwidth-limited optimum — one symbol rate higher
pushes the top tone past AAC's cutoff. **2.9x the previous binary setting.**

That sweep also surfaced a bug: sections were modulated as a single bit stream,
so whenever `BITS_PER_SYMBOL` did not divide a section length the payload began
mid-symbol while the decoder read it at a symbol offset. Every 8-FSK
configuration failed, which looked exactly like a channel limit. Each section
is now modulated separately.

Scale, honestly: 652 B/s against the pixel channel's 1.68 MB/s is **0.04% of
total capacity**. The audio channel's value is redundancy — it carries a backup
header — not throughput.

---

# One link, not many

An archive split across several videos used to leave you holding a list of
URLs, **every one of which is required** — lose one and the archive is gone.
v7 collects them into an unlisted YouTube playlist and hands back a single
link. The playlist also records the order, which is exactly what the decoder
needs, so pasting that one link is enough:

```
https://www.youtube.com/playlist?list=PLcu_a8cy1Xns
```

Decoding reads the playlist with yt-dlp rather than the Data API, so it needs
no credentials at all — an unlisted playlist is readable by link, and requiring
OAuth to read something the link already grants would be a poor trade.

**Encoding a playlist does need a wider permission** than uploading: the
`youtube` scope rather than `youtube.upload` alone. The first run after
upgrading asks for it. If only the narrower grant is available the upload still
succeeds and the individual video links are returned instead, with a warning
that all of them are needed.

Verified without spending an upload — creating a playlist costs a fraction of
what a video does, so `bench/test_playlist.py` builds one from videos already
on the channel, adds them **in reverse order**, reads it back by link, and
checks the archive still reassembles byte-identically. The manifest sorts the
order out.

## Faster archiving

gzip on incompressible input is pure loss: it costs time and produces a file no
smaller. The archive stage now samples a couple of megabytes first and skips
compression when it will not help.

| input | before | after |
|---|---|---|
| incompressible, 128 MB | 31.9 MB/s | **190.9 MB/s** |
| compressible, 128 MB | — | 397 MB/s, archive 0.5% of input |

About 28 seconds off a gigabyte. Compressible input is unaffected — it still
compresses, and the decoder accepts either form.

## Uploads start before encoding finishes

Encoding used to complete for every shard before the first upload began.
Uploads now start the moment each shard is encoded, so the first one begins
roughly 25 seconds in rather than 95.

---

# The file explorer

The rest of this project is a codec that hands you a URL. This branch puts a
file manager in front of it, so the thing behaves like storage rather than
like a tool.

Upload a file and it appears in a listing with a name, a size and a date. Put
it in a folder. Rename it. Search for it. Click it and it opens. None of which
is remarkable — except that **none of those files are here.**

## Nothing is stored locally

The index is a SQLite table of rows like this one:

| name | size | mime | encrypted | url | shards |
|---|---|---|---|---|---|
| `quarterly.pdf` | 5,000,000 | `application/pdf` | 0 | `https://youtu.be/...` | 1 |

There is no content column and no blob on disk. A terabyte of files is a few
hundred kilobytes of index — the seeded three-entry database in the test suite
is 20 KB, and it does not grow with file size at all.

Folders are equally imaginary: a `parent_id` on a row. Nothing on disk mirrors
the tree, so moving a gigabyte between folders is one `UPDATE` statement.

The footer says exactly what is going on, and does not round it in the
project's favour:

```
2 files · 1 folder   9.0 MB stored on YouTube (31 MB uploaded)
index: 20 KB on this machine   1 encrypted   cache: 336 B
```

"31 MB uploaded" against 9 MB of files is the expansion this codec costs. It
is measured per file at upload time, not estimated.

## Opening a file is a real download

A preview is a YouTube download, a full frame decode, Reed-Solomon repair and
a decryption. For a large file that is minutes, and no amount of interface
polish changes it. Two things make it bearable:

- **The result is cached.** The second open is instant. The cache is capped
  (2 GB by default, `VIDCOMPILER_CACHE_MB`) and evicted least-recently-used.
  Eviction is never data loss: every entry can be rebuilt from YouTube.
- **Previews are streamed with byte ranges**, so a cached video or audio file
  seeks in the browser instead of restarting.

Images, video, audio, PDF and text render inline. Text is capped at 1 MB in
the viewer — a browser asked to lay out a 200 MB log simply stops.

> **The cache holds plaintext**, including of encrypted files. That is the
> honest cost of being able to preview them at all. It is capped, evicted, and
> there is a **clear** button next to the cache figure in the footer.

## Deleting does not delete

Removing a file drops the index row and leaves the video on YouTube, and the
response hands back the links it just orphaned. That way a misclick costs you
a paste into `/codec`, not the file.

Deleting the videos themselves is a separate checkbox, labelled as
irreversible, and it is the only thing in the codebase that calls
`videos.delete`. Nothing invokes it implicitly.

---

# Encryption

An unlisted YouTube video is **not private**. Anyone with the link can fetch
it, YouTube keeps it, and the entire premise of this project is that the bytes
are recoverable. Encryption is what turns "recoverable by anyone" into
"recoverable by you".

The archive is sealed **before** it becomes frames, so what YouTube holds is
not your file contents, not the tar structure, and not your filenames. The
test suite asserts that last point directly: a file called
`confidential-filename.txt` containing the word `CONFIDENTIAL` produces
uploaded bytes containing neither string.

## The construction

AES-256-GCM over 1 MiB chunks, keyed by scrypt (N=2^15, r=8, p=1 — about
32 MB and a tenth of a second per file).

Chunking is not an optimisation. GCM has a hard limit near 64 GB per
(key, nonce) pair, and a single tag over a multi-gigabyte ciphertext would
mean buffering unverified plaintext before it could be checked. Per-chunk tags
let the decoder reject damage as it goes.

But per-chunk tags open three holes that a single tag does not, so each chunk's
associated data binds:

| bound in | closes |
|---|---|
| the file header | swapping the KDF parameters for weaker ones |
| the chunk index | reordering or duplicating chunks |
| a final-chunk flag | truncating the stream |

`bench/test_crypto.py` performs each of those attacks and requires a specific
exception, not merely a failure — including splicing in a chunk from a
*different file encrypted under the same passphrase*, which authenticates
perfectly on its own and is rejected only by the index binding.

## Checking the passphrase before the download

A wrong passphrase discovered after a five-minute download is a bad
experience, so the index stores a verifier.

It runs the same scrypt as the real key and hashes the result with a domain
separator. A fast hash here would have been a serious mistake: it would hand
an attacker a cheap oracle for a passphrase otherwise protected by a 32 MB
KDF. As built, guessing against a stolen index costs exactly what guessing
against the ciphertext costs — and the salt it uses is the ciphertext's own,
which is public anyway, sitting in the header inside a video whose link is in
the same index.

## What it does not do

- **There is no recovery.** The passphrase is never stored, never logged and
  never leaves the machine. Lose it and the file is gone.
- **The index is not encrypted.** Filenames, sizes and links are in plain
  SQLite on your disk. Anyone with that file learns what you have and where it
  is — they just cannot read it.
- **It is single-user and unauthenticated**, like the rest of the project. It
  assumes the localhost or private-network deployment everything else here
  assumes. Do not expose it to the internet as it stands.

## The explorer, end to end at five sizes

`bench/test_explorer_sizes.py` drives a **real waitress server** — configured
exactly as `launcher.py` configures it — over real HTTP, with multipart
uploads streamed from disk and real SSE progress. Upload, store, list, fetch,
decode, decrypt, download, and check the SHA-256.

Only the four YouTube transport calls are substituted, by a local directory
standing in for the channel. The videos written there are the same H.264 files
that would have been uploaded, decoded from disk exactly as they would be
after a download.

```bash
python bench/test_explorer_sizes.py
```

| payload | encrypted | store | fetch | videos | uploaded | second open |
|---|:--:|---|---|:--:|---|---|
| 1 MB | no | 7.8 s* | 0.6 s | 1 | 3.17x | 32 ms |
| 10 MB | yes | 1.8 s | 2.5 s | 1 | 3.16x | 94 ms |
| 100 MB | no | 8.0 s | 9.4 s | 2 → playlist | 3.16x | 16 ms |
| 500 MB | yes | 42.3 s | 53.2 s | 2 → playlist | 3.16x | 80 ms |
| 1 GB | yes | 87.2 s | 110.0 s | 4 → playlist | 3.16x | 80 ms |

\* the first run pays for ffmpeg probing and JIT warm-up; the 10 MB row four
seconds later is the honest small-file figure.

**62 checks, all passing.** Every payload came back byte-identical. Each
encrypted case also confirms the wrong passphrase is refused *before* any
download begins, and every multi-shard case confirms the videos were collected
into a single playlist link rather than handed back as a list.

The last line of the run is the branch's whole argument in one measurement:

```
5 files, 1611 MB of content, 5083 MB uploaded, index 20 KB
```

1.6 GB of files, indexed in **20 KB** on the local disk — and the 20 KB does
not grow with file size.

---

# The max-density profile, and payload in the audio track

Two changes, both aimed at getting more out of the same video.

## The format could only count in powers of two

Every version up to v7 described a block as *bits per block*. That is a
severe restriction and it was never stated as one: a block can hold 2, 4, 8 or
16 levels and nothing in between, because those are the only level counts a
whole number of bits can address.

It matters because the real cliff does not land on a power of two. Measuring
luma at 2x2 blocks against real YouTube:

| levels | spacing | bits/block | measured SER | |
|---|---|---|---|---|
| 2 | 255.0 | 1.000 | 0.0 | clean |
| **3** | **127.5** | **1.585** | **2.7e-06** | **clean** |
| 4 | 85.0 | 2.000 | 4.5e-02 | fails |

Two levels works perfectly and four is unusable — a 4.5e-02 error rate is
thousands of times past what the code can repair. The old format had to pick
one of those. **Three levels is clean and carries 58.5% more than two**, and
it was simply not expressible before.

Chroma got the same treatment and refused it: every non-power-of-two rung
tried on chroma failed, so chroma stays at 4 levels. The two planes really do
behave differently, which is the finding v5 was built on and it still holds.

### How it was measured

One upload, video `fMINe--kLfo`, built as a ladder: each segment varies a
single plane's level count while the other plane is pinned to a setting
already measured clean, so a failure is attributable to the rung that caused
it. `bench/probe_levels.py` reproduces it.

The local transcode simulator was no help at all here, and that is worth
recording. It destroys settings that real YouTube carries **bit-perfectly** —
it reported a 0.22 symbol error rate for luma at 2 levels, which the real
service delivers with zero errors. It is far harsher than the thing it
models, so it is marked as screening-only and every decision here rests on
the upload. This project already learned the opposite failure once, when v4
passed every local test and lost 3.6e-02 of its luma bits on the real service.

## Base-N packing, and why the groups are small

Three levels per block means bytes have to become base-3 digits. A group of
12 digits carries 19 bits, because 3^12 = 531,441 covers 2^19 = 524,288 —
99.9% of the theoretical log2(3) per digit.

Bigger groups are slightly more efficient and much more fragile. A corrupted
digit changes the whole group *integer*, so it damages every byte the group
touches; at 19 bits that is at most 3 bytes, comfortably inside what
RS(255,215) repairs. At 58 bits it would be 8. The group size is an
error-containment decision as much as a packing one, and
`bench/test_basen.py` asserts the blast radius directly rather than trusting
the reasoning.

The geometry works out exactly, which is luck worth noting: 960 x 538 luma
blocks is 516,480, which is 43,040 whole groups, and 43,040 x 19 bits is
102,220 bytes on the nose. Every plane stays byte-aligned per frame, so the
threaded encoder's guarantee that no two frames touch the same output byte
survives untouched.

**166,540 bytes per frame — 2.97x v7** — and the per-video ceiling rises from
1.27 GB to **3.78 GB**, so a 3 GB file fits in one video where v7 needs three.

## The audio track now carries payload

Before v8 the audio held one copy of the header and then went silent for the
rest of the video. It now continues with real payload, so the sound covers
the whole file and those bytes are not in the frames at all.

How much it is worth, honestly: **about 0.013% of the coded stream.** On a
1 GB payload that is 132 KB out of a gigabyte. The audio channel runs at
609 payload bytes/s against the pixel channel's 5 MB/s, and no amount of
cleverness in the modulation changes that ratio by an order of magnitude.

There is a second effect that pulls the wrong way, and it is a direct
consequence of the other half of v8: **denser frames make the video shorter,
and a shorter video has less audio.** For the same 60 MB payload the track
holds 27,520 bytes under v7 and 8,815 under v8. Maximising pixel density and
maximising audio capacity are in tension.

### What it costs

This is the part to weigh. Until v8 the audio was pure redundancy, and losing
it cost nothing — the header has two other copies. Now those bytes exist
nowhere else. A track that YouTube strips or mangles takes real data with it.

The decoder is built to be loud about that rather than quietly returning a
short archive: if the header says bytes are in the track and the track cannot
be read, it raises and names the reason. `bench/test_max_profile.py` strips the audio
from a finished video and requires the error.

It is a switch. `audio_payload=False` restores the v7 behaviour, and
`AUDIO_PAYLOAD_DEFAULT` turns it off globally. Given it buys 0.013% and makes
a redundant channel load-bearing, that switch exists for a reason.

---

# Benchmarks by file type and size

Everything below is measured on this machine with the Rust core, at the
default v5 profile (56,100 bytes/frame), and every row is a
full local round trip verified byte-identical by SHA-256. No upload is
included; see *v8 against v7* for the transfer side.

```bash
python bench/bench_matrix.py
```

## By file type

Every file is a genuine file of its type — actual JPEG and H.264 produced by
ffmpeg, an actual zip, actual text — not random bytes with the extension
changed. A JPEG is incompressible *because it is a JPEG*, and that is the
thing worth measuring.

| type | payload | archive | video | expansion | encode / decode | result |
|---|---|---|---|---|---|---|
| binary (random) | 64 MB | 1.000x | 202 MB | **3.16x** | 6.5 s / 7.4 s | identical |
| text / log | 64 MB | 0.246x | 50 MB | **0.78x** | 1.5 s / 2.3 s | identical |
| csv | 64 MB | 0.339x | 68 MB | **1.07x** | 1.8 s / 3.0 s | identical |
| json | 64 MB | 0.135x | 27 MB | **0.43x** | 0.9 s / 1.5 s | identical |
| jpeg | 90 MB | 1.000x | 283 MB | **3.16x** | 6.6 s / 10.0 s | identical |
| mp4 (h.264) | 94 MB | 1.000x | 295 MB | **3.16x** | 6.8 s / 10.2 s | identical |
| zip | 68 MB | 1.000x | 216 MB | **3.16x** | 5.1 s / 7.7 s | identical |
| many small files | 64 MB | 1.063x | 208 MB | **3.24x** | 5.0 s / 8.8 s | identical |

> Payload sizes differ between types because the generators build whole
> units — a JPEG is a whole number of JPEGs. The measured size is what is
> reported, not the size that was aimed at.

**The type matters more than the size.** The archive stage gzips only when
sampling says it will help, so the same 64 MB of input can
become anything from 0.43x to
3.24x of video.

**Compressible input produces a video smaller than the original file.**
JSON at 0.43x and text at 0.78x both
come out smaller than they went in: gzip shrinks them by more than the codec
then expands them. Storing a log file this way costs *less* upload than the
file itself.

**Anything already compressed lands on the same number.** JPEG, H.264 and
zip all measure 3.16x — identical to random bytes,
because to this codec that is exactly what they are. There is no point
hoping for better on media files; 3.16x is the real
figure to plan with.

**Many small files cost 6.3% in tar
headers.** Many small files came to
1.063x of the payload before encoding and
3.24x after — the overhead is the archive format, not
the codec.

## By size

Incompressible binary, the worst case and the one that scales linearly.

| payload | video | expansion | encode | decode | result |
|---|---|---|---|---|---|
| 10 MB | 32 MB | 3.16x | 2.5 s (4.0 MB/s) | 1.4 s (7.1 MB/s) | identical |
| 100 MB | 316 MB | 3.16x | 7.3 s (13.8 MB/s) | 10.8 s (9.3 MB/s) | identical |
| 1.00 GB | 3.15 GB | 3.15x | 64.8 s (15.4 MB/s) | 99.2 s (10.1 MB/s) | identical |
| 3.00 GB | 9.47 GB | 3.16x | 209.3 s (14.3 MB/s) | 322.4 s (9.3 MB/s) | identical |

---

# The compute core is Rust

`core-rs/` is a cdylib exporting the same C ABI as the C it replaces — block
modulation (packed, base-N, byte-per-bit), sync scoring, and Reed-Solomon
over GF(2^8) — using rayon where the C used OpenMP. The loader prefers it,
and `VIDCOMPILER_CORE=c` or `=rust` pins either one.

```bash
cd core-rs && cargo build --release
python bench/bench_core.py
```

**Correctness before speed.** Every kernel produces byte-identical output in
both cores, checked before any timing is reported, and all 15 suites pass
against Rust — including the pixel engine's pixel-for-pixel comparison with
an independent NumPy model and the Reed-Solomon comparison with `galois`.

| kernel | C | Rust | speedup |
|---|---|---|---|
| RS decode 20k chunks | 68.8 ms | 60.0 ms | **1.15x** |
| RS encode 20k chunks | 27.3 ms | 25.1 ms | **1.09x** |
| encode base-3 (v8) | 22.4 ms | 20.8 ms | **1.08x** |
| decode base-3 (v8) | 25.0 ms | 24.8 ms | **1.01x** |
| decode packed (v5) | 39.5 ms | 40.3 ms | **0.98x** |
| check_sync 24 frames | 20.2 ms | 20.7 ms | **0.98x** |
| encode packed (v5) | 44.5 ms | 45.8 ms | **0.97x** |

## What that means, honestly

Rust is ahead on Reed-Solomon (1.15x on
RS decode 20k chunks) and level with the C everywhere else — the slowest row is
encode packed (v5) at 0.97x. This is not a transformation,
and claiming one would be false.

Two reasons it was never going to be. The C was already good: threaded,
operating on packed bits, with hand-rolled 64-bit fills. And the pixel
kernels are memory-bandwidth-bound — they fill and read 3 MB frames, so the
limit is the memory bus, not the instructions. Reed-Solomon is the one piece
that is genuinely compute-bound, and that is exactly where the gain shows up.

The first Rust build was 5-9% *behind* on the pixel path. Slicing a row at a
time in `block_mean` instead of indexing per pixel closed the gap: one bounds
check per row rather than one per pixel, across 128,640 calls per luma frame.

## What is not in Rust, and why

The HTTP server, the YouTube client, the job plumbing and the file explorer
are still Python. That is a measurement, not an omission: **a 3 GB round trip
spends roughly 3 minutes in local compute against an estimated 67 minutes of
upload**, and most of that compute is ffmpeg — a subprocess that does not care
what language invoked it. Rewriting the orchestration would optimise a few
percent of a few percent.

If the upload were not the bottleneck this calculus would change. It is.

---

# Where the remaining capacity is, and what it costs

Four directions were measured rather than argued about. Two are worth having,
one is a dead end, and one is a trade not worth taking.

## Error correction is the largest single lever

Reed-Solomon parity is a direct tax: RS(255, 255-r) spends r/255 of every
uploaded byte. The default r=40 costs **15.7%**, and handing some back is
worth more than any density change measured on this project.

```bash
python bench/bench_ecc.py
```

| parity | overhead | coded bytes | frames | video | payload per uploaded byte | round trip |
|---|---|---|---|---|---|---|
| 40 | 15.7% | 28,468,200 | 508 | 75.7 MB | **1.000x** | identical |
| 20 | 7.8% | 26,045,445 | 465 | 69.3 MB | **1.093x** | identical |
| 10 | 3.9% | 24,982,350 | 446 | 66.5 MB | **1.139x** | identical |
| 6 | 2.4% | 24,580,980 | 439 | 65.4 MB | **1.158x** | identical |

Dropping r=40 to r=10 is **13.9% more file for the same upload** (1.139x),
and every setting round-trips byte-identically. The format already
records the parity in its header, so this is a per-archive choice and old
videos keep decoding.

### What the channel actually did

The decoder records the whole correction histogram now, not just the mean, so
this is measured rather than assumed. From a live round trip of an 8 MB
archive off the real service (`bench/verify_live.py`):

| symbols repaired | chunks | share |
|---|---|---|
| 0 | 34,288 | 87.7941% |
| 1 | 3,720 | 9.5250% |
| 2 | 860 | 2.2020% |
| 3 | 153 | 0.3918% |
| 4 | 25 | 0.0640% |
| 5 | 4 | 0.0102% |
| 6 | 3 | 0.0077% |
| 7 | 2 | 0.0051% |

4,767 of 39,055 chunks needed repair (12.2%),
and the **worst chunk in the whole archive needed 7 symbols against a
capacity of 20**. The tail falls off by roughly 4x per step, so
extrapolating it (observed worst 7, tail ratio 0.205, extrapolated to 1 chunk in 5.5e+07) says **parity 26 would have covered this video**
against the current 40.

**The default stays at 40 anyway.** That is one video. The failure
this project actually suffered was not a chunk in the tail of a well-behaved
video -- it was a whole shard of a four-shard 1 GB upload coming back with
533,893 of 1,248,917 blocks beyond repair, because YouTube transcoded that
one video far harder than its three siblings. A histogram from a healthy
video says nothing about how bad an unhealthy one gets, and it is the
between-video variance that loses files.

What would justify changing it: histograms from several videos, including
large multi-shard ones, showing the worst case across videos rather than
within one. The tooling for that is now in place -- every decode records it,
and `bench/bench_ecc.py --risk stats.json` turns it into a number.

## A GPU is worth about 3.6x on the pixel stage

The pixel stage is embarrassingly parallel, so a GPU should help; it is also
memory-bound and the frames must come back across PCIe to reach ffmpeg, so it
might not. Measured, with the transfer counted:

```bash
python bench/bench_cuda.py
```

| | time | |
|---|---|---|
| CPU (rust core, 12 threads) | 30.3 ms | |
| GPU (NVIDIA GeForce GTX 1060 6GB) | 8.4 ms | **3.61x** |
| of which copy back to host | 3.9 ms | 12.7 GB/s |

The output matches the CPU pixel for pixel. The first attempt measured
**1.06x** — nothing — because `copy_to_host()` on pageable memory ran at
4.0 GB/s through a driver bounce buffer. Staging through a page-locked buffer
took the same copy to 12.7 GB/s and the speedup to 3.61x. Nearly half the
remaining GPU time is still that copy, and it cannot be avoided while ffmpeg
runs on the host.

This is measured as a prototype kernel, not wired into the pipeline: the
benchmark covers the luma plane of the encode path. Finishing it means the
chroma planes, the decode direction, the base-N path, and pinned buffers
throughout.

## QAM can carry more audio, and should not

The audio track uses 4-FSK. A denser constellation carries more per symbol,
so 16-QAM was measured against it through a real AAC round trip:

| scheme | symbols/s | carrier | raw bits/s | error rate | |
|---|---|---|---|---|---|
| 4-FSK | 3,150 | — | 6,300 | 0.00e+00 | usable |
| 4-QAM | 3,000 | 3000 | 6,000 | 0.00e+00 | usable |
| 4-QAM | 3,000 | 6000 | 6,000 | 0.00e+00 | usable |
| 16-QAM | 3,000 | 3000 | 12,000 | 2.08e-04 | usable |
| 16-QAM | 1,500 | 6000 | 6,000 | 0.00e+00 | usable |
| 16-QAM | 3,000 | 6000 | 12,000 | 5.83e-04 | usable |

16-QAM does reach **12,000 raw bits/s against 4-FSK's 6,300** — 1.9x — and
that contradicts the expectation that a perceptual codec would destroy the
amplitude and phase structure QAM depends on. At AAC 128k it survives.

It still should not be used. At 96k the same setting fails outright
(1.25e-02) where 4-FSK is still perfect, so the margin is thin and depends on
a bitrate the uploader does not control — YouTube re-encodes the audio itself.
And the prize is small: the audio track is **0.013%** of total capacity, so
doubling it buys 0.012% more throughput in exchange for a channel that breaks
when the bitrate drops.

## There is no alpha channel to use

An alpha plane would be a fourth sub-channel, which is an appealing idea and
is not available. Neither encoder in the upload path accepts an
alpha-capable pixel format:

```
libx264     yuv420p yuvj420p yuv422p yuv444p nv12 nv16 nv21 yuv420p10le ... gray
h264_nvenc  yuv420p nv12 p010le yuv444p p016le yuv444p16le bgr0 rgb0 cuda
```

`bgr0` and `rgb0` carry a padding byte, not alpha, and are converted to YUV
before encoding regardless. H.264 as YouTube delivers it is opaque 4:2:0, and
the same applies to the VP9 and AV1 renditions.

The neighbouring idea has the same answer for a different reason: `yuv444p`
*is* supported and would quadruple the chroma sample count. YouTube
transcodes every upload to 4:2:0, so that extra chroma resolution would be
discarded before anyone could read it. The format uses 4:2:0 because that is
what survives, which is also why the chroma planes here are 960x540.

---

# The download path, and keeping it working

Downloading is the one part of this project that depends on something nobody
here controls, and it broke twice in ways worth recording.

**YouTube bot-checks stale yt-dlp.** Every request, on every player client,
came back with "Sign in to confirm you're not a bot" -- including requests
for the account's own unlisted videos. There is no option that avoids it. The
cause was simply an old yt-dlp: the installed copy was four months behind, and
YouTube's detection had moved on. Updating fixed it outright, so
`requirements.txt` now asks for a minimum version rather than any version:

```
yt-dlp>=2026.12.12
```

This will recur. When downloads start failing with a bot check, update yt-dlp
first; it is the fix far more often than anything clever. If an update is not
enough, `VIDCOMPILER_COOKIES_FROM_BROWSER=chrome` lets yt-dlp present the
browser's YouTube cookies, which is the documented remedy. It is off by
default and never enabled silently, because it means reading a YouTube
session out of a local browser profile.

**YouTube serves 1080p twice, and the wrong one is unreadable.** Many videos
get both an AVC and an AV1 rendition at 1080p, and yt-dlp prefers AV1 --
reasonably, since for ordinary video it looks better per bit. For this codec
it is the wrong choice, and it fails silently rather than refusing. Measured
on the same video, same archive:

| rendition | size | result |
|---|---|---|
| **avc1 (137)** | 21.47 MB | decoded, SHA-256 matched — 4,767 of 39,055 blocks repaired, worst 7 symbols |
| av01 (399) | 16.54 MB | **16,592 of 39,055 blocks beyond repair** |

The frame format was chosen against AVC's transform. AV1 spends its bits
differently and smooths exactly the block edges this depends on, so the
download now asks for `vcodec^=avc1` rather than whatever is "best". This had
nothing to do with the upload: the archive was fine, and the same video
decodes perfectly once the right rendition is fetched.

**Downloads went to the system temp directory.** On a machine whose system
drive was full, a download died with "No space left on device" while a volume
with 798 GB free sat unused. A downloaded video is gigabytes; it now goes to
the same scratch directory as the rest of the pipeline, which the app already
points at a roomy volume.

## Verified against the live service

```bash
python bench/verify_live.py
```

Downloads a video this project uploaded earlier, decodes it, and checks the
result against the SHA-256 recorded at upload time -- the only test that
exercises YouTube's transcode, its delivery, yt-dlp, the muxing, the frame
decode and the error correction together.

```
downloaded 21,474,277 bytes
Header recovered from the video description.
decoded in 2.9s -> 1 file(s)
expected sha256 bba33f48...e738fe
recovered       bba33f48...e738fe
MATCH - the live round trip is intact
```

And the whole loop, upload included, with `python bench/bench_youtube.py 8`:

```
uploaded in 17.1s (12.4 Mbit/s) -> https://www.youtube.com/watch?v=m-NYQ3_PQvU
1080p ready after 26s (heights: [144, 240, 360, 480, 720, 1080])
description sidecar present: True
downloaded 20.54 MB in 4.1s (41.9 Mbit/s)
decoded in 2.5s -> BYTES IDENTICAL
```

The same run confirms two things the rest of the documentation asserts: the
delivered video is `yuv420p` (no alpha plane, 4:2:0 chroma), and the audio
track now comes down with it, which archives that carry payload in the audio
depend on.

## Uploading needs re-authorising periodically

Upload goes through the YouTube Data API, not yt-dlp, and has its own failure
mode: `invalid_grant` when the saved refresh token is no longer accepted.
Google expires refresh tokens after **seven days** while the OAuth consent
screen is in "Testing", which is where it sits unless published.

That used to surface as a raw `RefreshError`. It now discards the dead token
and opens the consent screen instead, so the cure is to sign in again when
the browser appears. Publishing the consent screen, or adding your own
address under "Test users" in the Google Cloud console, stops it recurring.

---

# Tests

```bash
python bench/run_all.py
```

| suite | covers |
|---|---|
| `test_native.py` | C engine matches NumPy pixel-for-pixel; packed and byte-per-bit paths agree; survives noise up to half the level spacing |
| `test_rs_native.py` | The C Reed-Solomon codec agrees with `galois` on clean, corrupted and uncorrectable inputs |
| `test_e2e.py` | Files → video → files byte-identical, across empty, tiny, compressible, incompressible and multi-file payloads |
| `test_shards.py` | Shards supplied out of order, one missing, and shards from two uploads mixed — each detected rather than silently reassembled wrong |
| `test_sidecar.py` | Description header round-trips; malformed input never raises; decoding identical with, without, and with a corrupt sidecar |
| `test_audio.py` | Exact recovery through real AAC at 128/96/64 kbps, across RS chunk boundaries |
| `test_audio_fallback.py` | Header recoverable from the audio track alone |
| `test_crypto.py` | Round trips at every chunk boundary, and rejection of the wrong passphrase, a flipped bit, a weakened KDF parameter, truncation, reordering, duplication, and a chunk spliced from another file under the same key |
| `test_library.py` | Name collisions, folder cycles, cascading deletes, breadcrumbs; and that no row holds file content |
| `test_explorer_api.py` | Every HTTP route, chiefly the refusals — serving an unfetched file, a missing id, a folder as a file, a fetch with no passphrase or the wrong one |
| `test_explorer_e2e.py` | File → archive → encrypt → video → decrypt → file, byte-identical, including across three shards; and that neither the contents nor the filename appear in the uploaded bytes |
| `test_basen.py` | The base-N block codec: round trips at every level count, agreement with a NumPy model, bounded error amplification, and safe truncation of an over-range group |
| `test_max_profile.py` | The max-density profile end to end, including that a stripped audio track is reported rather than silently producing a short archive |
| `test_parallel.py` | The parallel button: a forced split really produces several videos and a playlist, a file too small to split says so, and a mandatory split cannot be overridden |

Two heavier runs sit outside `run_all.py`, because they take minutes rather than seconds:

| run | covers |
|---|---|
| `bench/test_explorer_sizes.py` | The explorer over real HTTP at 1 MB - 1 GB: upload, index, playlist, fetch, decrypt, download, SHA-256 |
| `bench/bench_matrix.py` | File types and sizes, every row a verified round trip |
| `bench/verify_live.py` | A real download and decode off YouTube, checked against the hash recorded at upload |
| `bench/bench_ecc.py` | Payload gained at each parity setting, each verified byte-identical |
| `bench/bench_cuda.py` | The pixel kernel on the GPU against the CPU core, transfers counted |
| `bench/bench_audio_qam.py` | QAM against FSK through a real AAC round trip |
| `bench/bench_profiles.py` | The standard profile against the max-density one, end to end |
| `bench/bench_core.py` | Rust core against C core, correctness first then timing |
| `bench/probe_levels.py` | Uploads one ladder video to measure which level counts survive |

All fifteen suites pass, against both the Rust and the C core.

The benchmark and sweep scripts (`bench_*.py`, `sweep_*.py`, `diag_*.py`,
`profile_*.py`) are separate from the tests and reproduce every number in this
README.

## Version History

| | v2 | v3 | v4 | v5 (v5/v6/v7/file_explorer) |
|---|---|---|---|---|
| Colour space | Grayscale | YUV 4:2:0 | YUV 4:2:0 | YUV 4:2:0 |
| Bits per block | 1 | 2 Y / 1 C | 3 Y / 2 C | **2 Y / 3 C** |
| Data per frame | 16,080 B | 40,140 B | 64,200 B | 56,100 B |
| Survives real YouTube | untested | untested | **no** (3.6e-02 BER) | **yes** (1.1e-05) |
| Format chosen by | — | — | local encoder only | **real round trips** |
| Pixel engine | NumPy | C single-thread | C single-thread | C threaded, packed bits |
| Reed-Solomon | galois | galois | galois | **native C (55x decode)** |
| Upload quantiser | qp 18 | qp 18 | qp 18 | **qp 44** |
| Decode passes | 2 | 2 | 2 | **1 (streamed)** |
| Audio channel | — | header (never read) | header (never read) | **2,100 bps, read as fallback** |
| Description channel | — | — | — | **header sidecar + shard manifest** |
| Audio channel rate | — | 100 bps | 100 bps | **6,300 bps (4-FSK)** |
| Multi-video sharding | — | — | — | **yes, parallel (2.1x upload)** |

This branch adds no format change of its own — the file explorer and its
encryption sit entirely above the codec, which is why a file stored here
decodes with any build from v5 onward (given the passphrase).

v5 carries 13% fewer bytes per frame than v4 and is the first version that
actually round-trips through the service. `PROFILE_DENSE` carries 128,880 B per
frame — 2.0x v4 — at roughly twice the uploaded size.

## License

Copyright (C) 2026 DaniDevML

This program is free software: you can redistribute it and/or modify it under
the terms of the **GNU General Public License version 3** as published by the
Free Software Foundation, either version 3 of the License, or (at your option)
any later version. See [LICENSE](LICENSE) for the full text.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.

> Relicensed from MIT. Note that GPL-3.0 is copyleft: anyone distributing a
> modified version must release their changes under the same licence. If you
> also want that obligation to apply to people who run a modified version as a
> network service without distributing it, use the GNU **Affero** GPL (AGPL-3.0)
> instead — it is a drop-in swap of this file.
