# Final-sync bounded WSL LSan baseline audit

2026-12-11 JST. **Complete: the fixed new base and refreshed candidate have the same measured results in the selected WSL CPU subset. The unsuppressed WSL subset gate remains FAIL. No candidate-specific sanitizer regression was observed in these four tests.** This is a bounded remeasurement, not a full current WSL CPU suite or merge approval.

Fixed upstream: `78240f65a14f3ca046b8333a3e483870b4f462c7`. Refreshed candidate: `1c02110bad18a7e6bd49c61b697b4c7642a7779b`.

## Actual execution

| Actual repository test | Fixed base | Candidate | Classification |
|---|---|---|---|
| `vram_pick` | FAIL: LSan 49,785 B / 4 allocations | FAIL: LSan 49,785 B / 4 allocations | Same independent-driver signature |
| `engine_preview` | FAIL: LSan 49,785 B / 4 allocations | FAIL: LSan 49,785 B / 4 allocations | Same independent-driver signature |
| `engine_geometry` | PASS | PASS | Clean control; identical output log hash |
| `latent_upscaler_cpu` | FAIL: LSan 49,785 B / 4 allocations | FAIL: LSan 49,785 B / 4 allocations | Same independent-driver signature; new upstream CPU/API test |

Each revision executed exactly four real repository CPU binaries once: **1 pass, 3 fail, 0 skip**. `vram_pick`, `engine_preview`, and the new upstream `latent_upscaler_cpu` all fail with the same LSan allocation sizes and driver offsets on both revisions. `engine_geometry` passes on both; its complete output log is byte-identical. No ASan memory-error, UBSan runtime-error, test assertion failure marker, or skip was observed in any selected run. The individual process exit codes remain failures and are not relabeled pass because the baseline matches.

The historical preparation measured ten failing tests across its complete older WSL suite. That count is **not** reused as a new-baseline total. This run directly measures that the newly added upstream `latent_upscaler_cpu` test also exposes the same driver failure class. The remaining current WSL CPU tests were not rerun here; their aggregate pass/fail count is unknown. The complete fresh Linux CPU sanitizer matrix is separate primary-agent evidence.

## Driver failure class and independent reproduction

A fresh GCC14/CUDA12.9 `cudaGetDeviceCount`-only program was compiled and executed once on mandarin WSL. It fails unsuppressed with **49,785 bytes in 4 allocations**: direct 260, 56 and 40 bytes, plus indirect 49,429 bytes. Its libcuda offsets are `0xd87a`, `0x1e55d` and `0x22ac9`, with driver BuildId `27bacff77fe66ecf21a3ab645847b1e667444b98`. All those normalized fields match the previous driver-only evidence and all six fresh failing repository-test processes. No new native engine/model code is needed to reproduce this driver-startup signature.

Raw probe log: `wsl-lsan/driver-probe.log`, SHA256 `71bcf02092125927c51caa64014f6e58e0b304e5c27e305ed25f88723d924d79`. The retained source is `wsl-lsan/driver-startup.cpp`. Its exact compile/run commands, source/binary hashes, exit code and environment are in `wsl-lsan/manifest.json`.

## Source, build and execution provenance

The source archives at `/home/mune/tela-pr1-final-sync/{base,candidate}` on sweet were checked against the pinned primary source manifest immediately before copying the selected binaries: **base 1,020 files and candidate 1,089 files, zero content mismatches**. These are complete manifest entry counts, not CPU-test counts. SHA256 was checked for each original binary and for each local copied binary; local and remote values match. `ldd` outputs retain actual linked runtime paths, with no unresolved dependency.

The fresh ASan/UBSan compilation was performed by `prebuild-sanitizers.py` while the already-timed CLI had finished and the GPU caller sanitizer was running. The owned coordinator was temporarily paused and is resumed by that runner's `finally` block. Readiness was the `prebuild-asan.complete` marker **and** successful `prebuild-{base,candidate}-asan-{configure,build}` records in `prebuild-runs.json`. The actual configuration/build logs were copied and hash-verified under `wsl-lsan/build-provenance/`. This report binds to those real fresh compile records, not to the coordinator's later no-op build. The coordinator's later complete Linux CPU tests are not duplicated by this subtask.

Both builds use GCC14 and CUDA12.9, `RelWithDebInfo`, SM86 as the compile target, C++ flags `-fsanitize=address,undefined -fno-omit-frame-pointer`, and corresponding executable/shared linker flags. All **275 base / 286 candidate configured C++ compilation entries** contain both required instrumentation flags; these counts describe the compilation database rather than claiming every configured target was built. Only the CPU target closure was built by the primary runner. CUDA translation units, including CUDA host code, remain uninstrumented under the repository's CI design. These WSL runs execute CPU tests and driver queries, without SM86 kernel execution.

WSL execution used the existing local CUDA12.9 libraries and driver, with:

```text
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
LSAN_OPTIONS=
LD_PRELOAD unset
PATH includes /usr/lib/wsl/lib
```

`H3_DATA` and model-root environment overrides were unset; the geometry test's optional official-asset branch was not exercised. Each revision’s copied executables ran in its new artifact directory, with task-local scratch space. No source, existing build, branch, OS, driver, toolkit, model, service, suppression rule or GPU lock was changed. No full model render or Linux CPU suite was run again by this subtask. The durations here are verification-process records, not inference performance comparisons.

## Bounded artifacts and result identities

- `wsl-lsan/summary.json`: machine-readable source identities, four matched test results, probe signature, explicit scope and limitations.
- `wsl-lsan/manifest.json`: exact commands/environment, per-process times, exit codes, binary/log hashes and normalized findings.
- `wsl-lsan/remote-binary-manifest.json`: pinned source verification, current build configuration/instrumentation, prebuild records/log hashes and original binary identities.
- `wsl-lsan/build-provenance/`: the four actual fresh configure/build logs, each verified against its recorded SHA256.
- `wsl-lsan/{base,candidate}-<test>.log`: eight fresh WSL process logs; binaries and local `ldd` logs remain in ignored `{base,candidate}/` subdirectories.

| Test | Base log SHA256 | Candidate log SHA256 |
|---|---|---|
| `vram_pick` | `a4baa405f5414592562a95d7d630764b84c0bb01766a774819c027bc91fbbdc4` | `1418249ea44698945b00530c9b65db41ee16cd73b8b23df5bb0da6a93b1730b2` |
| `engine_preview` | `ffb71494e05c07676a62b40f6d2ea9f4beb3363e3850802dde93aaf92df08cdf` | `fc4705276199e048c7788039caaa044a842250a45bcf4dfc2c09b3a6ac3c942a` |
| `engine_geometry` | `74e4962fda6e4e0c088649ee6f5604523efd35f494ce1ab98295aef947b4222a` | `74e4962fda6e4e0c088649ee6f5604523efd35f494ce1ab98295aef947b4222a` |
| `latent_upscaler_cpu` | `2b9060c04047e3c7b1d4211cc966044929e372dc55710010ced46ba40af0f9a4` | `bf259b70253254bf5936a062911de90df0839b7fcc249dbaba0a04113df79046` |

These results support the bounded statement that the selected new-base/head WSL failure records match the independently reproduced driver-startup class. They do not establish a passing WSL sanitizer gate, a new full-suite failure count, modern GPU parity, Windows readiness, official numerical goldens or merge readiness.
