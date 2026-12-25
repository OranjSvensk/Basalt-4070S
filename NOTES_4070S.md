# RTX 4070 SUPER (12 GB) Notes

Measurements and setup notes for running this fork on a single **NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM, `sm_89`)** with **63 GiB system RAM** on Windows.

## Build & environment

- **GPU:** RTX 4070 SUPER (12 GB VRAM, compute `8.9`)
- **Driver / CUDA:** NVIDIA `621.24` (CUDA `13.5` driver) + CUDA `13.0.88` Toolkit (`cuBLAS 13.1.0`)
- **System RAM:** `63 GiB` total (`~43–44 GiB` available before loading)
- **Toolchain:** Visual Studio 2022 Build Tools (`MSVC 19.44`), Ninja `1.13.2`, CMake `4.4.3`
- **Python:** `3.12.10` in `.venv` via `uv`

If a newer Visual Studio install without CUDA 13.0 MSBuild integration is also present, configure and build from the VS 2022 x64 environment instead of `cmake --workflow --preset release`:

```powershell
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all && cmake --build build'
```

## Qwen4-35B-A3B NVFP4 smoke test

Pack: `Qwen4-35B-A3B-NVFP4.basalt` (`32.02 GiB`), run with `--ple-io direct --vision dynamic --gpu 0`.

- Baseline (`--kv int8 --max-context 32768`):
  - Load time: `14.8s` (`cuda0=8.0 GiB`, `ram=16.8 GiB`, `0.0 GiB` experts on SSD)
  - KV cache: `0.1 / 0.4 GiB` (`ceiling=32768`), images on (`vision=gpu0`)
  - First cold reply (`"Reply with the word ready."`): `"ready"`, `46.8 tok/s` (`2/2` drafts accepted, `70.2%` VRAM expert hit rate, `11` CPU AVX-2 worker threads)

## Qwen4-35B-A3B NVFP4 max-context measurements

All runs used `--ple-io direct --vision dynamic --gpu 0` and kept `0.0 GiB` experts on SSD:

| KV format | `--max-context` | `--kv-resident` | GPU KV (start / max) | Actual ceiling | Load time | Status |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `int8` | `131072` | off | `0.1 / 1.5 GiB` | `131072` | `14.6s` | Full, no warning |
| `int8` | `262144` | off | `0.1 / 3.0 GiB` | `262144` | `15.3s` | Full, no warning |
| `int8` | `524288` | off | `0.1 / 5.3 GiB` | `~465152` | `19.4s` | Warning: capped below target |
| `int8` | `1048576` | off | `0.1 / 5.1 GiB` | `~448512` | `15.0s` | Warning: capped below target |
| `nvfp4` | `262144` | off | `0.1 / 1.8 GiB` | `262144` | `15.3s` | Full, no warning |
| `nvfp4` | `524288` | off | `0.1 / 3.6 GiB` | `524288` | `15.3s` | Full, no warning |
| `nvfp4` | `1048576` | off | `0.1 / 5.2 GiB` | `~758016` | `15.6s` | Warning: capped below target |
| `nvfp4` | `1048576` | `65536` | `0.4 / 1.9 GiB` | `1048576` | `19.2s` | Full 1M native context, no warning |

### Takeaways

- On-GPU elastic KV tops out around `~5.1–5.3 GiB` on 12 GB VRAM once dense weights, reserve, and minimum expert-cache slots are accounted for.
- Best pure on-GPU setups (no streaming): **`int8` at `262144` (256K)** or **`nvfp4` at `524288` (512K)**.
- Full **1M (`1048576`)** native context works cleanly with `--kv nvfp4 --kv-resident 65536`, keeping max GPU KV at `1.9 GiB` and streaming overflow beyond 64K from pinned RAM (`cuda0=7.8 GiB`, `ram=17.4 GiB`).

## Qwen4-35B-A3B `--kv-disk` test (`v0.11.0-ada.1`)

Tested `Qwen4-35B-A3B-NVFP4.basalt` at full `1048576` context with `--kv int8 --kv-resident 65536 --kv-disk DIR --ple-io direct --vision dynamic --gpu 0` and conversation parking off (`conversation-cache-mib: 0`, `conversation-cache-disk-mib: 0` on the model entry). Note: `v0.11.0-ada.1` requires `uv sync` (`pillow 12.3.0` → `13.0.0`).

- **Load:** `16.3s` (`cuda0=6.3 GiB`, `ram=16.8 GiB`, `0.0 GiB` experts on SSD, `26.84 GiB` RAM free, `815 MiB` VRAM free)
- **KV & disk backing:** `direct_io=1`, `65536` of `1048576` cells per QSA layer in VRAM (`1.97 GiB` KV, `2481` expert cache slots = `4.09 GiB`), **`358.2 MiB` RAM ring+scales** (`16.60 MiB` pinned / `321.00 MiB` pageable / `0.03 MiB` VRAM, plus `20.63 MiB` pinned per-layer rings)
- **Requests:**
  - Short prompt (`29` tok): `"ready"`, **`147.5 tok/s`** decode (`13/13` drafts accepted, `54.8%` cache hit)
  - Long needle prompt (`90,053` tok, `VOLCANO-742` placed ~82.5K tokens in): **`VOLCANO-742`**, **`4,927 tok/s`** prefill (`18.3s`), **`53.8 tok/s`** decode (`19/30` drafts accepted, `62.2%` cache hit)
  - Follow-up (`90,082` tok = `90,049` reused + `33` read): **`VOLCANO-742`**, `0.2s` prompt read, **`78.9 tok/s`** decode (`16/28` drafts accepted, `80.7%` cache hit)
- **Notes / quirks observed:**
  - Conversation parking warns and skips cleanly as expected with `--kv-disk`.
  - Scratch file uses `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_DELETE_ON_CLOSE` (Windows `Get-ChildItem` shows `Length=0` while open; cleans up automatically on exit).
  - Minor cosmetic log line: `engine.log` still prints `the slots' K/V streamed from RAM` even when `direct_io=1` `--kv-disk` is active.

### Deep dual-needle control (`247,569` tokens, `1M` ceiling, `kv-resident=65536`)

Prompt: ~247.5K tokens with `CEDAR-318` early (~22K) and `VOLCANO-742` deep (~157K).

| Mode | Prompt (`247,569` tok) | Decode | Needles | `cuda0` / `ram` |
| --- | ---: | ---: | --- | --- |
| `int8` + `--kv-disk` *(pre-fix)* | `69.7s` (`3,554 tok/s`, decayed `6,268 → 3,563`, `chunk=15616`) | **Timeout at layer 3** *(stalled ~11s at `pp=247565`)* | Failed (`end=error`) | `6.6 / 16.7 GiB` (`2644` slots) |
| `int8` + `--kv-disk` *(post-fix)* | `86.1s` (`2,874 tok/s`, read `85,950ms` / `2,880.4 tok/s`, decayed `5,914 → 2,970`, `chunk=11008`) | `47.3 tok/s` (`15` tok, `5` windows, `10/14` drafts = `71%`, `dl=3.0`, `46.7%` hit, `pcie=0.0%`) | Pass (`CEDAR-318, VOLCANO-742`) | `5.8 / 16.8 GiB` (`2174` slots) |
| `int8` (pinned RAM) | `35.0s` (`7,071 tok/s`) | `74.3 tok/s` (`14/28` drafts, `56.7%` hit)* | Pass (`CEDAR-318, VOLCANO-742`) | `6.7 / 16.7 GiB` (`2685` slots) |
| `nvfp4` (pinned RAM) | `33.7s` (`7,343 tok/s`) | `75.7 tok/s` (`14/30` drafts, `58.4%` hit)* | Pass (`CEDAR-318, VOLCANO-742`) | `6.9 / 16.7 GiB` (`2849` slots) |

The pre-fix layer-3 timeout was specific to `--kv-disk` (error text: `verify: timed out at layer 3; device plan: ring 3 published (entries: VRAM 7, peer 0, CPU 17), host flag 3`). Setting Windows IOCP `NumberOfConcurrentThreads = 0` in `DirectFile::finish_open` (plus `__threadfence_system()` in `disk_prepare_part` and bounded `12 s` / `15 s` timeouts in `kv_disk`) eliminated the stall.

- **Post-fix run conditions (`220.00 W` GPU power limit, `kv_disk` on `C:`, `direct_io=1`, `conversation-cache-mib=0`, `conversation-cache-disk-mib=0`):**
  - `247,564` tokens ran in batch prefill + `5`-token folded tail into `Verifier::run`, with `disk_selected` active across the final chunks (`p0 >= 132,096`).
  - Why prefill was `86.1s` vs `69.7s` pre-fix: ~0.8 GiB less free VRAM at startup reduced expert cache from `2,644` slots (`4.36 GiB`) to `2,174` slots (`3.58 GiB`) and shrank auto-sized prefill chunks from `15,616` (16 chunks, `384`-slot ring) to `11,008` (23 chunks, `256`-slot ring). Because `--kv-disk` re-reads growing history per chunk without `history_copy` overlap, `23/16` (`1.44×`) more chunks increased the I/O stall from `~34.7s` to `~51s` (`35s + 51s = 86s`).
  - Decode note: `*` pinned-RAM rows above aggregate the cold prompt + follow-up turns; on the cold first `247,569`-token request alone, `int8` pinned RAM decoded `8` tokens in `91 ms` (`87.9 tok/s`, `6/7` drafts, `47.4%` hit) vs post-fix `--kv-disk`'s `15` tokens in `317 ms` (`47.3 tok/s`, `10/14` drafts, `46.7%` hit, `63.4 ms/window`) with `470` fewer VRAM expert slots and disk reads during verify.
  - Cleanup: scratch file deleted cleanly on exit.
