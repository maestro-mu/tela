# CPU ASan / UBSan / LSan execution — PR1

2026-12-11 JST. **Status: complete. Sweet Linux passes the matched CPU sanitizer matrix. Mandarin WSL retains the same unsuppressed driver-startup LSan failures in upstream and candidate, with zero candidate-specific sanitizer regressions observed.** This is a read-only execution subtask under `AUDITOR_TEST_RIGOR`, not merge approval.

Fixed upstream: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
Candidate source snapshot: `f0a96dd0db002b396234f011c3c82c7bb6d3484a`.
Equivalent regrouped history: `189712f14fedaab8d420d2f9d85641d167103660`.
Current candidate: `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`.
The `f0a96dd` and `189712f` histories have identical native tree `075b999836713d8a9791f65ca26cf9eeb9c4e439`; `git diff --quiet f0a96dd 189712f -- native scripts` exited 0. The current candidate differs under native/scripts only in `native/tests/volta/component.cpp` (one SM70 GPU-test fixture allocation), which does not appear in the configured modern CPU compilation database. Production/apps/cmake/CMakeLists, CPU tests, `volta/contract.cpp`, and scripts remain byte-identical (`git diff --quiet 189712f 55bb9b5 -- <those paths>` exit 0). These CPU results cover the same input closure without a rebuild; they do not cover the changed GPU fixture. The full current native tree is not claimed identical.

## Method and reproduction

Read the candidate `docs/CODING_STYLE.md`, current `.github/workflows/ci.yml`, and retained `docs/HOUSE/AUDITOR_TEST_RIGOR.md`. Each host uses independent build directories and the same toolchain/options for base and head. Both sweet configure logs identify GCC 14.3.0 and CUDA 12.9.86. The CUDA target is legally supported SM86; these runs execute CPU-labelled tests only, not SM86 kernels on the available SM70/SM61 devices.

```bash
cmake -S "$SOURCE/native" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DH3_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer' \
  '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined' \
  '-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=address,undefined'
mapfile -t cpu_targets < <(ctest --test-dir "$BUILD" -L cpu -N | awk '/#[0-9]+:/{print "test_" $3}')
cmake --build "$BUILD" --parallel 6 --target "${cpu_targets[@]}"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir "$BUILD" -L cpu --no-tests=error --output-on-failure
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir "$BUILD" --no-tests=error --output-on-failure \
  -R '^(spill_file_lifecycle_and_stale_sweep|os_cgroup_mem_info|vram_pick|concurrency)$'
```

Base registers 66 CPU tests; head registers 67, including `volta_contract`. Zero skips are required. Configure/build/test subprocesses use a Linux-only PATH to avoid WSL discovery traversing Windows-mounted executable directories. No OS, driver, toolkit, model, permanent service, source, or suppression setting is changed. ASAN/UBSAN options are explicit, inherited LSAN_OPTIONS/LD_PRELOAD were unset on mandarin, and sweet clears LSAN_OPTIONS. Unlike upstream CI's full CPU step (`detect_leaks=0`), this matrix keeps LSan enabled for the entire CPU suite; the pure-CPU LSan subset is also run explicitly. C++ translation units are instrumented; CUDA translation units, including their host code, are not, matching the CI design. The configured local compilation database confirms sanitizer/frame-pointer flags on all 270 base / 281 head C++ entries and no such flags on 85 base / 87 head CUDA entries. These are configured entries, not a claim that every target was built; only CPU target closures were built. This does not replace SM70 backend tests or compute-sanitizer.

Sweet source archives were verified against manifests of every tracked native file: base 929/head 996 files, zero mismatches and zero extra source files. Both builds completed independently. CPU execution on sweet is wrapped in `flock /tmp/tela-volta-phase2a.lock`, preserving isolation from the primary agent's render/memory profiles. Compilers do not execute GPU model workloads.

## Final evidence

| Host / gate | Base | Head | Classification |
|---|---|---|---|
| sweet independent ASan/UBSan builds | Pass, 941.17 s | Pass, 950.84 s | Built concurrently in distinct dirs; build time is not inference performance |
| sweet compiler warnings | 203 lines / 3 forms | 203 lines / same 3 forms | No new warning kind; zero-warning gate is not established |
| mandarin WSL ASan/UBSan builds and compiler warnings | Pass; 203 warning lines across retained build attempts | Pass; same 203 warning lines / 3 forms | Separate build dirs, identical toolchain and flags; no new warning kind |
| sweet full CPU ASan/UBSan/LSan | Pass, 66/66, 0 skip, 119.58 s | Pass, 67/67, 0 skip, 117.44 s | `detect_leaks=1`, no suppressions; added `volta_contract` passes |
| sweet pure-CPU LSan subset | Pass, 4/4, 0 skip, 2.16 s | Pass, 4/4, 0 skip, 2.16 s | No suppressions |
| mandarin WSL full CPU, initial Linux PATH | 56/66 pass; 10 fail; 0 skip | 57/67 pass; same 10 fail; 0 skip | Identical LSan 49,785 bytes/4 allocations and driver offsets; no ASan memory error/UBSan runtime error; `volta_contract` passes |
| mandarin WSL pure-CPU subset, initial Linux PATH | 1/4 pass; 3 fail; 0 skip | 1/4 pass; same 3 fail; 0 skip | Same driver leak class; `os_cgroup_mem_info` passes |
| mandarin WSL full CPU, driver PATH restored | 56/66 pass; 10 fail; 0 skip | 57/67 pass; same 10 fail; 0 skip | Same per-test statuses and normalized sanitizer findings as initial PATH; `volta_contract` passes |
| mandarin WSL pure-CPU subset, driver PATH restored | 1/4 pass; 3 fail; 0 skip | 1/4 pass; same 3 fail; 0 skip | Same driver failure class; missing `nvidia-smi` warning resolved |
| mandarin independent driver-only LSan reproducer | Fails twice | Same external driver | 49,785 bytes / 4 allocations on both fresh runs; no native engine/model code |

The three identical compiler diagnostic forms on both hosts are two libstdc++14 regex/std_function `-Wmaybe-uninitialized` forms (101 lines each) and a `stl_algobase.h` `-Warray-bounds` warning instantiated by unchanged upstream `engine/inpaint.cpp:268` (`uniform_starts = {0}`, one line). These are recorded without suppression. Matching baseline warnings are not a zero-warning pass.

The WSL driver reproducer calls only `cudaGetDeviceCount` and exits. Both runs fail with `libcuda.so.1` frames at offsets `0xd87a`/`0x1e55d`, `cuGetProcAddress_v2` at `0x22ac9`, and an unknown module; the current total is 49,785 bytes/4 allocations. Driver BuildId: `27bacff77fe66ecf21a3ab645847b1e667444b98`. This is fresh evidence, not the earlier report's 300-byte/2-allocation figure. The complete matched suite traces below have the same allocation signature and driver offsets.

To reproduce independently of native engine/model code, use this retained `cpu-sanitizers/driver-startup.cpp` and compile with the same CUDA runtime and host sanitizers:

```cpp
#include <cuda_runtime_api.h>
#include <cstdio>
int main() {
  int count = -1;
  const auto status = cudaGetDeviceCount(&count);
  std::printf("cudaGetDeviceCount status=%d count=%d\n", int(status), count);
  return 0;
}
```

```bash
g++-14 -std=c++20 -g -O2 -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I/usr/local/cuda-12.9/include cpu-sanitizers/driver-startup.cpp \
  -L/usr/local/cuda-12.9/lib64 -Wl,-rpath,/usr/local/cuda-12.9/lib64 \
  -lcudart -o cpu-sanitizers/driver-startup
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  cpu-sanitizers/driver-startup
```

The initial WSL Linux-only PATH omitted `/usr/lib/wsl/lib`, so `vram_pick` logged a monitoring warning that `nvidia-smi` was unavailable. The same PATH was used by both initial builds and test suites. A second complete matched execution included the WSL Linux driver directory without reintroducing Windows-mounted executable paths; its XML/logs have a distinct `-wslpath` suffix. The missing-executable warning disappeared. Every testcase status and normalized sanitizer finding remained identical across the two PATH variants for both baseline and candidate.

Both WSL matrices have the same ten failures in base and head: `concurrency`, `core_oom_report`, `engine_options`, `engine_preview`, `text_encoder_nvfp4`, `text_encoder_w4a8`, `vae_fit`, `vram_pick`, `spill_file_lifecycle_and_stale_sweep`, and `regressions_v0518`. Each shows direct allocations of 260, 56 and 40 bytes plus an indirect allocation of 49,429 bytes. Both symbolized driver offsets and totals match the independent driver-only reproducer. The pure subset fails `concurrency`, `vram_pick`, and `spill_file_lifecycle_and_stale_sweep` with that same signature; `os_cgroup_mem_info` passes. There are no new failures, removed tests, changed sanitizer signatures or skips; the added `volta_contract` passes. No WSL testcase records an ASan memory-error or UBSan runtime-error class. Every sweet testcase records zero ASan/UBSan/LSan findings.

The sweet CPU sanitizer gate is PASS. The unsuppressed WSL CPU sanitizer gate is FAIL with an inherited driver-startup failure class; it is not relabeled pass because the baseline also fails. These results provide completed CPU verification for Draft PR evidence. Merge approval also requires the separately recorded SM70/GPU safety, modern GPU regression/performance, Windows and other applicable House gates.

## Infrastructure handling and artifact locations

Dedicated local root: `work/volta/pr1/cpu-sanitizers/` in the preparation workspace. Dedicated sweet root: `/home/mune/tela-pr1-cpu-sanitizers/`. The local `sweet/` subdirectory mirrors bounded remote logs/manifests, not binaries/build trees. `manifest.json`, `manifest-wslpath.json`, and `sweet/manifest.json` record exact commands, explicit environment overrides, observed exit codes, timestamps and log SHA256 values. `manifest-final.json` reconciles the retained interrupted baseline build attempt with an explicit unobserved exit code, preserving the original manifest. `sweet-source-manifest.json` records source content hashes; `source-identity-final.json` qualifies the current candidate. JUnit XML and the three `comparison*.json` files contain per-test results and baseline/head failure deltas. Bounded `summary.json` contains the final matrix, classification, exact counts and XML hashes.

The first WSL configure stalled in Windows PATH filesystem discovery; only that owned incomplete configure was stopped, and attempt0 evidence was retained. The first tool-bound build later ended with tool-session exit143 at 41/349 without a compiler diagnostic. Ordinary local nohup did not survive process-group cleanup before Python began. A `setsid --fork`/nohup runner then resumed the retained objects successfully. After primary Release builds finished, that owned process group was cleanly interrupted to raise parallelism from2 to6; all completed objects and separate attempt logs were retained. These are infrastructure/runner transitions, not failed CPU tests. No source was edited or test failure suppressed.

All requested CPU executions are complete. No further test repeats, source edits, suppressions, upstream contacts or downloads were performed for this subtask.
