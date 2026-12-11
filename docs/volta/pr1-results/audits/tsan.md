# CPU ThreadSanitizer and Test-Rigor Audit — PR1

2026-12-11 JST. **Fresh host TSan gates PASS on both revisions.** Source audit approves the reviewed implementation fixes; the overall merge verdict remains **REQUEST_CHANGES** until the remaining mandatory hardware, sanitizer, mutation and canonical gates are closed. No complete merge-approval score is assigned by this scoped execution report.

## Source identity and environment

| Item | Fixed upstream | Candidate |
|---|---|---|
| Built source revision | `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` | `f0a96dd0db002b396234f011c3c82c7bb6d3484a` |
| Final review candidate | — | `189712f14fedaab8d420d2f9d85641d167103660` |
| Native source inventory | 929 files | 996 files |
| Native inventory SHA256 | `f030ca9e2f5a82f1b97a13db85642f722d161f693dbc8a920e2aa23e6d2db432` | `f28142044fd46088877e4b2d243991f20141908c56abbfda9ccc7d5fd13e6c5d` |
| Dedicated sweet source root | `/home/mune/tela-pr1-upstream/native` | `/home/mune/tela-pr1/native` |
| Separate build directory | `/home/mune/tela-pr1-upstream/build-tsan-modern` | `/home/mune/tela-pr1/build-tsan-modern` |

Independently verified `git diff --exit-code f0a96dd0db002b396234f011c3c82c7bb6d3484a 189712f14fedaab8d420d2f9d85641d167103660 -- native scripts` returns 0 with no differences. Final native Git tree is `075b999836713d8a9791f65ca26cf9eeb9c4e439`. Thus these binaries remain identified by their actual build snapshot, with proven byte-equivalence to final production/test/scripts. The final documentation edits do not imply a separately rebuilt commit. Full source inventory hashes were rechecked after execution and are unchanged. The public toy-boat fixture, initially absent from the remote candidate, was copied verbatim from the frozen candidate before testing; no implementation source was edited.

Machine: sweet Linux `7.0.0-44-generic`, 48 logical CPUs, about 123 GiB RAM. CUDA `12.9.86`, GCC `14.3.0`, CMake `4.2.3`, Ninja, SM86 compilation. The new builds were independent of the owner's Release directories and each used at most six compile jobs. All CPU targets were discovered from CTest and built; no CUDA L0 tests or model renders were executed by this task.

Read first: current `docs/CODING_STYLE.md`, `AGENTS.md`, current `.github/workflows/ci.yml`, and the preparation branch's `docs/HOUSE/AUDITOR_TEST_RIGOR.md` (that persona file is absent from fixed upstream). CI workflow SHA256: `fd233d89225717cfc25a2d986efb090b1a4fbd70bc82fca38c7336b33245d473`.

## Actual results

| Gate | Fixed upstream | Candidate |
|---|---:|---:|
| Configure/build all discovered CPU executables | PASS | PASS |
| CPU CTest | 66/66 PASS | 67/67 PASS |
| Skipped / Not Run tests | 0 | 0 |
| CTest wall time (not a performance comparison) | 132.41 s | 132.42 s |
| `test_concurrency`, five consecutive invocations | 5/5 PASS | 5/5 PASS |
| `test_engine_serve`, five consecutive invocations | 5/5 PASS | 5/5 PASS |
| `test_engine_output_name`, five consecutive invocations | 5/5 PASS | 5/5 PASS |
| `test_model_nvfp4_cache`, five consecutive invocations | 5/5 PASS | 5/5 PASS |
| TSan WARNING / FATAL / SUMMARY diagnostics in all runtime logs | 0 | 0 |

Every one of the 20 stress invocations per revision returned 0. The concurrency source uses barrier-coordinated 8/12/16-thread cases, including 16-thread telemetry, graph-note, C ABI TLS/registry and pin-budget stress. This verifies the real production host concurrency suite; it does not establish GPU-kernel race freedom or concurrent full native engines on multiple GPUs. CUDA translation units are not TSan-instrumented, matching the upstream CI host-code convention.

Both test phases held `/tmp/tela-volta-phase2a.lock` for the entire CTest plus stress phase. They waited until the owner's render/memory-profile and GPU-safety work released the lock, so CPU tests that initialize CUDA driver contexts could not perturb those measurements. No failure-triggered retry, suppression, ignored-test selection, threshold change or OS configuration change was used. Idle SSH transports disconnected after building, but the remote shells remained alive; their completed `result.json` and all runtime logs were subsequently collected. No test result was inferred from a transport exit.

## Exact configuration and reproduction

The retained `run-tsan-modern.sh` is the executed runner. It uses:

```bash
cmake -S native -B build-tsan-modern -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  '-DCMAKE_CXX_FLAGS=-fsanitize=thread -fno-omit-frame-pointer' \
  '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread' \
  '-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread' -DH3_TESTS=ON
mapfile -t cpu_targets < <(ctest --test-dir build-tsan-modern -L cpu -N | awk '/#[0-9]+:/{print "test_" $3}')
cmake --build build-tsan-modern --parallel 6 --target "${cpu_targets[@]}"
export TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1
ctest --test-dir build-tsan-modern -L cpu --no-tests=error --output-on-failure
for run in 1 2 3 4 5; do
  ./build-tsan-modern/test_concurrency
  ./build-tsan-modern/test_engine_serve
  ./build-tsan-modern/test_engine_output_name
  ./build-tsan-modern/test_model_nvfp4_cache
done
```

Run each source revision in its own clean source/build directory and hold the shared validation lock during execution. CXX/link flags and TSan environment match current upstream CI. Build type is Release as requested; CI normally uses RelWithDebInfo. The script records every exit code and validates zero skips plus actual passed/expected test counts.

## Compiler-warning gate

Both TSan builds emit three GCC14 `-Wstringop-overflow` diagnostics at `std::construct_at`, through the existing modern `build_h3_modes` vector push_back (`dit_sampler.cpp:601/608` candidate, `:623/630` upstream; line shift follows the sampler-helper extraction). Diagnostic type, count and call path match the fixed baseline. No candidate-only warning was found. Full contexts are retained without suppression. Successful build and baseline equivalence do not turn this into a zero-warning gate pass.

## Joint Test-Rigor matrix

| Dimension | Scoped finding | Merge implication |
|---|---|---|
| Real production code | Source PASS: norm guards call real wrappers; pipeline rejection tests call the C API; host concurrency tests exercise production helpers | Source **APPROVE** for reviewed fixes; no mock GPU-parity claim |
| Mutation strength | General regression cases exist; latest candidate guard mutation proof was not executed by this auditor | Keep **Not run** unless the owner supplies fresh candidate mutation records; old 3B.2 mutation totals are not current evidence |
| TSan / concurrency | PASS: current 66/66 vs 67/67, zero skips/TSan diagnostics; all four CI stress targets each pass five consecutive times | Host TSan requirement closed for this exact source/toolchain/environment |
| ASan / GPU sanitizers | Outside this TSan run; owner's final sanitizer manifests must state exact executables and scope | Do not infer GPU race/memory safety from host TSan, or full 50-block × 8-step safety from local L0 cases |
| Unhappy paths / caps | Reviewed invalid spans, oversized pre-TE geometry and unsupported-tuning rejection. Fresh owner API memory manifest was independently read: passed=true, configured 64G cap, two processes, RSS 20691.98 MiB each, swap 0, VRAM leak 0, orphan 0 | Scoped cap/lifecycle evidence; not 24GiB full-pipeline support or multi-device isolation. Process writes were 12.68/12.71 MiB, including expected media, not zero total SSD writes |
| Oracle / determinism | Production small-oracle and graph/cancel/retry tests exist; official full-model/golden and dual-modern-GPU canonical proof remain separate | Keep full-model CFG1/CFG2 graph, official TE/VAE/attention goldens, sm86+sm89 canonical A/B and Windows gates open unless measured separately |

The fresh API memory reference copied locally is `tsan-api-memory-reference.json`, SHA256 `cd261cb1682c288ce1e795052e4c3968e90440314856e6f20ab6fcf40462cdf4`, read from sweet's dedicated candidate `api-memory.json`. It reports no failures/OOMs, with `cgroup_io_write_mb` unavailable; no stronger disk-I/O assertion is made here.

The source re-audit in `audit-maintainability.md` resolves the three original maintainability findings: canonical region reuse and complete writable/read metadata checks, pre-encode FP16 shape admission, and explicit unsupported native tuning rejection. **Source APPROVE is separate from merge REQUEST_CHANGES.** Missing mandatory proof and the matched compiler warnings remain visible rather than waived for a draft.

## Retained evidence

- `tsan-candidate/` and `tsan-upstream/`: environment, configure/build, CMake cache, CPU inventory/targets, CTest log, all 20 stress logs/status rows and `result.json`.
- `tsan-evidence.json`: bounded results, exact source/target identities and SHA256/size inventory of collected evidence.
- `tsan-source-identity.json`: complete local per-file native inventories; remote inventories matched before/after execution.
- `run-tsan-modern.sh`: exact executed runner; no candidate source edits or branch changes were made by this execution task.
