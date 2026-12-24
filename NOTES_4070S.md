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
