# PR1 gates and exact reproduction — Tela API migration

2026-12-11 JST. Frozen base `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`; candidate `6b3d9166bce353e1746ba210826c9a701accc5b6`. Compatibility work is complete for this fixed target. Passing source review does not waive applicable pre-PR/merge gates. No PR/comment/CLA/public media action is authorized here.

## Current evidence

| Gate | Current result |
|---|---|
| Modern Release / full CPU | Base 68/68; candidate 69/69; skips0; CUDA12.9/GCC14,86/89/120(+120f) |
| SM70 fresh Release / install / default tests | 8/8; skips0; ordinary installed CLI/doctor |
| C11 ABI / exports / layouts | 6shared/static consumers PASS; ABI5;21exports;7struct sizes/alignments;104field offsets equal |
| Strict style / perf / Git diff | PASS;0dirty files,0perf violations; informational duplicate groups are not claimed absent |
| SM70 strict spills | 0hot / 1allowlisted cold; 200kernel-arch entries |
| Modern strict spills | FAIL both: hot17,cold18; full spilling records equal; no new records |
| Focused GPU tools | 6suites × memcheck/initcheck/racecheck/synccheck complete;0errors/hazards/skips |
| Actual request boundary | normal/memcheck/initcheck/synccheck/host-ASan PASS; packed-control refusal,cancel,retry,failed-set ownership,getter/free |
| Admission-only API harness | 4tools PASS; no model kernels; not full-model race proof |
| Linux host ASan/UBSan/LSan subset | Base 8/8; candidate 8/8; selected8tests/revision; no suppressions |
| Linux TSan subset / stress | Base 8/8; candidate 8/8; selected8tests/revision;4stress targets ×5 ×2revisions=40PASS |
| SM70 host ASan/UBSan/LSan | 8default tests + actual request PASS; leak detection on |
| Fresh mutations | 2/2detected at expected real API assertions; compile/link success; baseline preserved |
| Full installed native media | Container/RGB24/decodedPCM all bit-exact; finite/nonblank/moving; cleanup0leak/swap/orphans |
| House source audit | 3Code Auditors + Unslop106/106 APPROVE; test-rigor design reviewed; merge approval separate |
| Modern hardware / official goldens / full-model graph / native Windows / Nsight | NOT RUN; applicable gates remain open |
| Owner full native audiovisual review / CLA / external posting | PENDING; no PR/comment/signature/public-media upload |

Host warning comparison: modern: base2,candidate2,normalized records equal; asan: base61,candidate61,normalized records equal; tsan: base3,candidate3,normalized records equal. Modern strict spills remain failed even when every normalized full signature/resource record matches. Zero-warning and universal-zero-spill gates are not claimed. SM70 warning counts are preserved in warning-records.json.

Fresh modern Release CPU counts apply to the whole current CPU suite. Host ASan/UBSan/LSan and TSan counts apply only to eight selected changed/shared boundaries per revision: core_arena, engine_options, engine_request, model_controlnet, concurrency, engine_serve, engine_output_name and model_nvfp4_cache. Four latter stress targets are repeated five times per revision under TSan (40 executions). Historical full sanitizer suites retain their original IDs and are not relabeled as current full coverage.

No LSan suppression is used. Historical WSL1Pass/3Fail in the four-test subset, with the49,785-byte/four-allocation driver-only signature, remains historical; native Windows/MSVC and current full WSL coverage are not claimed. The previous full-request racecheck exit9 is interrupted, not Pass. Current kernel proof comes from focused six-suite runs; admission-only and actual request checks have distinct scopes.

## Build, install, ABI and runtime

Use the fixed source, existing CUDA12.9/GCC14/CMake/Ninja and existing pinned dependency roots. No toolchain/model installation is needed. `TELA_TESTS` and `TELA_VOLTA_*` are the actual current CMake options; some inherited CONTRIBUTING prose still shows old `H3_TESTS` examples. `H3_DATA` and upstream environment compatibility aliases are separate, meaningful runtime variables and are preserved.

```bash
cmake -S native -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DTELA_VOLTA_FMHA_ROOT="$FMHA_ROOT" -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build build-sm70 --parallel 4
cmake --install build-sm70 --prefix "$PWD/install-sm70"
ctest --test-dir build-sm70 --no-tests=error --output-on-failure
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
python3 scripts/check_spills.py build-sm70 --strict-hot
bash scripts/racecheck.sh build-sm70
```

Pinned roots: 1Cat `d02a050666497ba88c9c048f656f46ae544fc170`, CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Checkout and tracked-clean guards and complete BSD notices remain enforced. Build mixed70/modern rejects; CUDA13 cannot compile70. Installed targets are `tela-cli` (binary tela), shared `tela` (libtela) and `include/tela`; `tela_engine` is a build-tree static archive. The upstream standalone `tela_w4a4` interface remains unchanged. No old API/library alias was added.

ABI reproduction uses [abi.c](pr1-api-migration-results/abi.c) and [check-abi.py](pr1-api-migration-results/check-abi.py). The latter expects the documented base/candidate layout used by [commands.json](pr1-api-migration-results/commands.json), compiles C11 shared/static consumers, derives all21exports from installed headers and compares all7struct sizes/alignments and104field offsets. The old h3-prefixed21-export receipt is historical only.

The complete ordinary installed render command and exact fixture settings are in [the PR draft](pr1-draft-en.md). The directly executable argument array for initial measured cleanup is the `sm70-cli` record in [commands.json](pr1-api-migration-results/commands.json): `profile_mem.py --repeat 1`, with zero-leak/swap and nonzero/OOM/orphan refusal flags, wrapping that exact render. Its output is bit-exact, but latency was confounded by different cache/read I/O. One bounded [matched old/new pair](pr1-api-migration-results/matched-pair.json), using [matched-pair.py](pr1-api-migration-results/matched-pair.py), follows all heavy work: same profiler hash, inputs and GPU lock, prewarm before EACH, and existing fincore verifies full model residency. Total new task renders:3. There is no rerun loop or optimization search. Historical repeat2 RAM/warm-write testing keeps its original identities.

## Changed-boundary and kernel checks

The real `test_volta_pipeline` executable accepts explicit existing paths:

```bash
build-sm70/test_volta_pipeline "$CHECKPOINT" "$MODELS" \
  native/tests/fixtures/volta_t2va.txt "$REQUEST_OUTPUT" "$APPROVED_INPUTS" --request-only
```

This approved-input derivative is a small safety fixture, not a new quality/performance scene. It tests valid packed-control refusal before sampling, cancellation at the final diagnostic step, retry, failed-control-set output ownership and free/getter behavior. Normal request output is latent-only; this test does not substitute for full native video/audio generation. Its fresh normal, memcheck, initcheck, synccheck and host-ASan runs are recorded. No full-request racecheck is launched.

Focused numerical suites are `test_volta_a16`, `test_volta_component`, `test_volta_integration`, `test_volta_trajectory`, `test_volta_text`, `test_volta_video_ops`. The local racecheck script runs racecheck/synccheck, and the recorded command manifest adds memcheck (full leak check) and initcheck. Each tool must finish with exit0 and zero summaries; no skip/interruption is promoted to Pass. The admission harness [api_admission.cpp](pr1-api-migration-results/api_admission.cpp) uses the installed real API, runs four tools and executes no model kernels.

The two fresh mutation receipts record successful compilation/linking, exact alternate-library resolution and expected real assertion failures. Removing only packed-control refusal makes the actual request assertion fail; removing only the generator-path `validate_control` call makes the real API capability assertion fail. Source/object/binary inputs of the measured baseline remain unchanged. Original90+5 mutation proofs are linked in [carryforward.json](pr1-api-migration-results/carryforward.json).

## Modern hardware assistance and still-open requirements

PR #235's [actual maintainer note](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7583435443) describes Ampere/Ada CI, L0, spills and canonical verification on their hardware. The draft asks politely whether the same kind of help is possible for this PR; it does not promise cooperation or waive requirements.

For each frozen base/head on each required modern GPU, use separate source/build/output directories and identical toolchain, scene/ref, seed, resolution, frame count, attention/quant mode and cache state. The build itself was already compared here; runtime hardware is not available locally.

```bash
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON \
  '-DCMAKE_CUDA_ARCHITECTURES=86;89;120' \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build --parallel 4
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L l0 --output-on-failure
python3 scripts/check_spills.py build --strict-hot
build/test_model_cuda_graph
compute-sanitizer --tool memcheck --leak-check full build/test_nn_primitives
```

These modern runtime commands are proposed checks, not completed results. Full-model CFG1/CFG2 eager/graph bit equality, required canonical A/B on SM86+SM89, official TE/VAE/Sage/flash goldens with locked assets, and per-GPU PSNR/SSIM/visual checks remain open. Use exact current canonical scenes; do not invent a prompt, remove reference/LoRA assets, or count the T2VA toy-boat smoke as canonical proof. SM120 runtime is also unrun. Nsight/HBM/SOL measurement remains open; no optimization exploration was added to this compatibility task.

Native Windows/MSVC needs its own CUDA12.9 SM70 and modern Release builds, CTest/install, C11 DLL/import/static consumers, export/layout/Unicode path checks and approved fixture generation. Source macro parity and Linux tests are not native Windows proof. No Windows toolchain was installed or existing environment changed.

Owner full native audiovisual acceptance is Pending. CLA original authorship, third-party/employer rights and relicensing terms require owner confirmation; the agent has neither signed nor represented readiness to sign. Public attachments remain local until separately authorized.

## Upstream and stopping rule

Final read-only upstream observation at 2026-12-11T13:26:12.716102+09:00: main `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 0 commits / 0 changed paths after frozen `857a995`. Virtual merge is clean. Main still matches the already integrated and validated frozen base. No additional automatic pre-submission follow-up is started; future follow-up is ordinarily during PR review. Latest-HEAD equality itself is not a posting condition.

This fixed857a995 migration ends pre-submission compatibility work. Later upstream commits do not trigger another automatic sync. Further follow-up is ordinarily during PR review. Read-only observation is reported transparently, while applicable CONTRIBUTING gate gaps remain subject to the owner's/maintainer's decision; no PR/comment/signature is sent here.
