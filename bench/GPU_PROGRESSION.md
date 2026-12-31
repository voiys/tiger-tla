# tiger-tla Bucket 3 · GPU Explicit-State BFS Benchmark Log

Strictly separated from CPU leaderboards ([`bench/PROGRESSION.md`](PROGRESSION.md)).
Runs are partitioned by GPU hardware/backend (**3A Apple Silicon Metal**, **3C AMD ROCm/HIP**, future **3B NVIDIA CUDA**).

**Correctness Qualification Gate:** Every GPU model run is cross-checked against CPU BFS (`ttla -workers auto`) on the same spec and config; any distinct-state, generated-state, or verdict mismatch disqualifies the run.

## Progression History (Bucket 3: GPU)

| Run | Commit | Tag | Backend / Hardware | Qualified | Peak Throughput | `Commit (9P)` (10.1M) | `Philosophers N=7` (14.3M) | `Commit (10P)` (60.5M) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 (2026-12-09) | `5937107` | `v0.10.0-metal` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **46.56M/s** | 238.3 ms | 335.6 ms | 3917.7 ms | v0.10.0 baseline: lock-free 2-pass wide commit + dynamic table growth |
| 2 (2026-12-09) | `1b071db` | `w29-metal-opt` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **240.80M/s** | 126.7 ms | 150.4 ms | 725.4 ms | Dense 1-bit bitmap, GPU parallel rehash_table, chunked wide commit, MTLBinaryArchive, noinline vm_exec_action, strict Metal completion & init-check guards |
| 3 (2026-12-31) | `metal-v2` | `v0.19.0-metal-v2-m4max` | metal · Apple M4 Max (40 GPU cores) | 10/10 | **454.67M/s** | **53.2 ms** | **56.6 ms** | **141.6 ms** | Metal v2: direct `emit_state_mult` (`PaxosCommit` fix), single-pass 4B `quotient_u32` (≤54b, 3× less RAM), `hw_profile` + `MTLResidencySet` + MSL 3.2, `TTLA_GPU_PROFILE=1`, 0%-overhead rerun GPU traces |
| 4 (2026-12-31) | `metal-v2` | `v0.19.0-metal-v2-m5ultra` | metal · Apple M5 Ultra (64 GPU cores, 256 GB) | 10/10 | **556.28M/s** | **45.6 ms** | **44.0 ms** | **138.6 ms** | Metal v2 on M5 Ultra (`MTLGPUFamilyApple10`, 240 GiB working set); bonus `Philosophers N=8` (150.1M distinct) in 1.83 s cold / 1.32 s exec via `2^28` wide table |
| 5 (2026-12-31) | `549e476b` | `v0.20.0-hip-strix-halo` | hip · AMD Radeon 8060S (`gfx1151`, 40 CU / 20 WGP, 128 GB) | 10/10 | **98.43M/s** *(645.3M/s exec)* | **223.5 ms** *(73 ms exec)* | **235.5 ms** *(87 ms exec)* | **716.0 ms** *(561 ms exec)* | Pure-Zig `std.DynLib` + HIPRTC (`libamdhip64`/`libhiprtc`), agent-scope wide atomics, `quotient_u32`, HSACO cache, rerun traces; bonus `Philosophers N=8` (150.1M distinct) in 4.42 s warm (`4.27 s` exec) via `2^28` wide table (6,144 MiB VRAM) |

## Latest Bucket 3A · Apple M4 Max (`v0.19.0-metal-v2-m4max` · 2026-12-31)

- **Hardware:** `Apple M4 Max (40 GPU cores, 48 GB)` · `metal` (`Apple9`) · `Darwin 27.2.0` (`arm64`)
- **Rounds:** median of `3` per column. **Cold** = `TTLA_NO_GPU_CACHE=1`. **Warm** = cached `MTLBinaryArchive` (`TTLA_GPU_PROFILE=1`). **CPU** = `ttla -workers auto` (16 cores).

| Model | Distinct States | 16c CPU (ms) | Cold Wall (ms) | Warm Wall (ms) | GPU vs CPU | Warm Throughput | Table Mode / RAM | Gate Parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `PaxosCommit (2RM)` | 1,321,761 | 62.4 | **93.3** | **93.4** | 0.67× | 14.15M states/s | `hash` · 144 MiB | EXACT |
| `MCLamportMutex` | 724,274 | 38.0 | **73.7** | **94.6** | 0.40× | 7.65M states/s | `hash` · 72 MiB | EXACT |
| `Commit (7P)` | 282,251 | 13.1 | **32.9** | **33.5** | 0.39× | 8.42M states/s | `hash` · 16 MiB | EXACT |
| `Commit (8P)` | 1,686,433 | 31.5 | **37.6** | **41.0** | 0.77× | 41.10M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Commit (9P)` | 10,097,891 | 167.0 | **53.2** | **59.9** | **2.79×** | 168.63M states/s | `quotient_u32` · 128 MiB | EXACT |
| `Commit (10P)` | 60,526,249 | 1102.4 | **142.2** | **141.6** | **7.79×** | **427.57M states/s** | `quotient_u32` · 512 MiB | EXACT |
| `Philosophers N=5` | 128,889 | 11.7 | **31.2** | **32.6** | 0.36× | 3.95M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=6` | 1,356,113 | 29.6 | **35.1** | **38.8** | 0.76× | 34.92M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=7` | 14,267,241 | 228.0 | **56.6** | **57.0** | **4.00×** | **250.14M states/s** | `quotient_u32` · 128 MiB | EXACT |
| `Grid4D (64^4)` | 16,777,216 | 164.2 | **36.9** | **41.2** | **3.99×** | **407.40M states/s** | `dense_bitmap` · 2 MiB | EXACT |

## Latest Bucket 3A · Apple M5 Ultra (`v0.19.0-metal-v2-m5ultra` · 2026-12-31)

- **Hardware:** `Apple M5 Ultra (64 GPU cores, 256 GB)` · `metal` (`Apple10`, 240 GiB working set) · `Darwin 27.2.0` (`arm64`)
- **Rounds:** median of `3` per column. **CPU** = `ttla -workers auto` (30 cores).

| Model | Distinct States | 30c CPU (ms) | Cold Wall (ms) | Warm Wall (ms) | GPU vs CPU | Warm Throughput | Table Mode / RAM | Gate Parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `PaxosCommit (2RM)` | 1,321,761 | 421.4 | **74.7** | **78.1** | **5.39×** | 16.92M states/s | `hash` · 144 MiB | EXACT |
| `MCLamportMutex` | 724,274 | 37.8 | **60.4** | **63.0** | 0.60× | 11.50M states/s | `hash` · 72 MiB | EXACT |
| `Commit (7P)` | 282,251 | 15.2 | **23.4** | **22.4** | 0.68× | 12.58M states/s | `hash` · 16 MiB | EXACT |
| `Commit (8P)` | 1,686,433 | 26.3 | **28.1** | **28.9** | 0.91× | 58.39M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Commit (9P)` | 10,097,891 | 117.0 | **45.6** | **48.2** | **2.42×** | **209.31M states/s** | `quotient_u32` · 128 MiB | EXACT |
| `Commit (10P)` | 60,526,249 | 663.7 | **140.1** | **138.6** | **4.79×** | **436.85M states/s** | `quotient_u32` · 512 MiB | EXACT |
| `Philosophers N=5` | 128,889 | 14.0 | **26.0** | **23.9** | 0.59× | 5.40M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=6` | 1,356,113 | 26.8 | **27.6** | **26.9** | **1.00×** | 50.48M states/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=7` | 14,267,241 | 159.8 | **44.0** | **44.4** | **3.60×** | **321.62M states/s** | `quotient_u32` · 128 MiB | EXACT |
| `Grid4D (64^4)` | 16,777,216 | 165.7 | **34.0** | **30.2** | **5.49×** | **556.28M states/s** | `dense_bitmap` · 2 MiB | EXACT |
| `Philosophers N=8` *(scale bonus)* | **150,102,977** | — | **1829.4** | **1324** *(exec)* | — | **113.37M states/s** | `hash` (`2^28`) · 5,120 MiB | OK |

## Latest Bucket 3C · AMD Strix Halo Radeon 8060S (`v0.20.0-hip-strix-halo` · 2026-12-31)

- **Hardware:** `AMD Radeon 8060S Graphics (gfx1151, 40 CU / 20 WGP, 61.3 GiB GPU pool / 128 GB unified RAM)` · `hip` (`ROCm 7.2`, pure-Zig `std.DynLib` + HIPRTC) · `Ubuntu 26 LTS` (`x86_64`)
- **Rounds:** median of `3` per column. **Cold** = `TTLA_NO_GPU_CACHE=1` (fresh HIPRTC compile). **Warm** = cached `.hsaco` (`TTLA_GPU_PROFILE=1`; includes ~145 ms one-time ROCm init + module load). **Exec** = `exec_ms` inside GPU BFS loop (`bfs_gpu_ms` event-timed on-device). **CPU** = `ttla -workers auto` (32 threads, Ryzen AI Max+ 395).

| Model | Distinct States | 32t CPU (ms) | Cold Wall (ms) | Warm Wall (ms) | Exec / GPU BFS (ms) | Warm / Exec Throughput | Table Mode / RAM | Gate Parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `PaxosCommit (2RM)` | 1,321,761 | 53.1 | 3346.8 | **210.5** | **42** / 25.3 | 6.28M / 31.47M/s | `hash` · 160 MiB | EXACT |
| `MCLamportMutex` | 724,274 | 36.8 | 4308.8 | **174.4** | **26** / 12.8 | 4.15M / 27.86M/s | `hash` · 160 MiB | EXACT |
| `Commit (7P)` | 282,251 | 13.3 | 368.5 | **156.9** | **7** / 1.5 | 1.80M / 40.32M/s | `hash` · 16 MiB | EXACT |
| `Commit (8P)` | 1,686,433 | 25.8 | 412.8 | **161.8** | **12** / 5.5 | 10.43M / 140.54M/s | `quotient_u32` · 16 MiB | EXACT |
| `Commit (9P)` | 10,097,891 | 128.7 | 480.8 | **223.5** | **73** / 44.2 | 45.18M / 138.33M/s | `quotient_u32` · 128 MiB | EXACT |
| `Commit (10P)` | 60,526,249 | 834.9 | 974.6 | **716.0** | **561** / 463.2 | **84.53M** / **107.89M/s** | `quotient_u32` · 512 MiB | EXACT |
| `Philosophers N=5` | 128,889 | 11.2 | 471.2 | **157.5** | **8** / 2.6 | 0.82M / 16.11M/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=6` | 1,356,113 | 26.1 | 546.4 | **157.6** | **13** / 6.9 | 8.60M / 104.32M/s | `quotient_u32` · 16 MiB | EXACT |
| `Philosophers N=7` | 14,267,241 | 176.7 | 622.6 | **235.5** | **87** / 66.1 | **60.59M** / **163.99M/s** | `quotient_u32` · 128 MiB | EXACT |
| `Grid4D (64^4)` | 16,777,216 | 142.8 | 297.8 | **170.5** | **26** / 18.5 | **98.43M** / **645.28M/s** | `dense_bitmap` · 2 MiB | EXACT |
| `Philosophers N=8` *(scale bonus)* | **150,102,977** | — | 5627.1 | **4417.1** | **4265** / 3589.1 | **33.98M** / **35.19M/s** | `hash` (`2^28`) · 6,144 MiB | OK |

## GPU Validation & Profiling

```sh
zig build test-gpu-validate                 # Run Metal unit + trace tests with MTL_SHADER_VALIDATION=1
TTLA_GPU_PROFILE=1 ttla --gpu -config C S   # Emit GPU hardware timing + memory telemetry JSON to stderr
```
