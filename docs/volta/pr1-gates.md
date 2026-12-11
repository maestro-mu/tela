# PR1 gates and reproduction

2026-12-11 JST. Base `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`; candidate
`55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`. Rules, document blob IDs and
SHA256s: [requirements.json](pr1-results/requirements.json). Build instructions
are in upstream `README.md:578`; this revision has no separate BUILD document.

`CONTRIBUTING.md` requires all applicable gates before opening a PR. Draft
status does not exempt them. A reviewable branch/body/media package and a
policy-compliant pre-PR/merge verdict are separate decisions.

Upstream advanced during the frozen-base work to
`d8f1785f81b0cfaa34056107552168c5566c66bc` (two commits). The measured base
remains the task-start SHA. Read-only merge analysis finds two conflicts:
`native/src/models/h3/options.h` and `pipeline.cpp`. A future refresh must keep
the upstream preset replay fixes and added audio-latent API, explicitly reject
new unsupported upscaler/stop-after options on SM70, then rebuild/retest the
new exact base/head. The current 20-export ABI comparison is against the
fixed base, not the newer upstream's added export. No force-push of either
saved branch or this published candidate is authorized by that procedure.

## Gate ledger

The final measured status is consolidated in [verification.json](pr1-results/verification.json)
and [the preparation report](pr1-preparation-report.md). A missing result is
Not run, never Pass. Historical Phase3B.2 results are context, not this run.

| Requirement | Current evidence / remaining work |
|---|---|
| Fixed latest upstream, isolated candidate | Worktree based directly on the fixed base; no merge/rebase of saved development branches |
| Strict style and performance lint | Base/head executed independently; final results in verification manifest |
| Release CPU suites | Independent same-toolchain base/head; final counts and zero-skip checks in manifest |
| SM70 Release CPU/L0 | Fresh build, 8/8 Pass: 2 CPU and 6 L0; two retired prototype suites removed |
| SM70 spills | 0 hot / 1 existing allowlisted cold / 198 kernel-arch entries |
| SM70 SASS | `cuobjdump -lelf` confirms `sm_70` cubins in ordinary CLI |
| CLI/shared/install/C consumer | Ordinary installed CLI works; ABI5, unchanged layouts/20 exports, library aliases and licenses verified |
| Native full-length smoke | Fresh ordinary CLI: 452.096 s; unchanged decoded video/audio vs saved implementation |
| Text/video/audio same-input oracles | Fresh TE relL2 .0001254834; Video 74.1300 dB/.999987512 SSIM; Audio relL2 1.1310e-6 |
| Lifecycle / memory / sanitizers / mutation | Executed current-code results and limits are in final verification manifest; no old results substituted |
| GPU uninitialized memory / mutation strength | Initcheck 6/6 after test-only fixture fix; original Fail retained. 90/90 semantic mutations detected |
| Host TSan | Base 66/66, head 67/67; four CI targets × five consecutive stress runs per revision; no diagnostics/skips |
| Host ASan/UBSan/LSan | Linux base 66/66, head 67/67, pure subset 4/4 each. WSL same ten driver-startup LSan failures on both, no new failures/skips; leak detection enabled without suppression |
| Parallel House review | Simplicity, Maintainability, Extensibility; full Unslop 106/106 file coverage including final docs delta, source findings fixed |
| Modern `sm86/sm89/120` compile/spill | Independent legal CUDA12.9 fatbin builds; full fresh results and baseline failures in manifest |
| Modern L0 / full-model graph / official goldens | **Not run:** no SM86/SM89/SM120 GPU; official `H3_DATA` not configured |
| Dual-GPU canonical A/B | **Not run:** only GTX1050Ti and V100 available; required public Pika/Realism LoRAs absent; SM70 intentionally lacks reference modes |
| Native Windows/MSVC | **Not run:** `cl.exe`/`nvcc.exe` unavailable in configured native Windows command environment; standard CUDA12.9/MSVC install locations absent |
| Full-native audiovisual acceptance | **Pending owner review:** local playable media and plates delivered; earlier stock-VAE approval does not apply automatically |
| CLA | **Pending contributor:** agreement read for requirements; no signature submitted by agent |

## Re-run the SM70 gates

Use the clean candidate checkout, CUDA12.9/GCC14, the pinned clean roots from
`docs/SM70.md`, and an idle V100 32 GB. No external model fetch is authorized by
these instructions. Set `MODELS`, `CHECKPOINT`, `FIXTURE` (approved full positive
conditioning/schedule) and `SMOKE_PROMPT` to existing approved assets. The
prompt must byte-match `native/tests/fixtures/volta_t2va.txt`.

```bash
cmake -S native -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CXX_COMPILER=g++-14 \
  -DH3_VOLTA_FMHA_ROOT="$FMHA_ROOT" -DH3_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build build-sm70 --parallel 3
cmake --install build-sm70 --prefix "$PWD/install-sm70"
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict
ctest --test-dir build-sm70 --output-on-failure
python3 scripts/check_spills.py build-sm70 --strict-hot --arch sm_70
bash scripts/racecheck.sh build-sm70
for test in a16 component integration text video_ops trajectory; do
  compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 \
    "build-sm70/test_volta_$test"
done
build-sm70/test_volta_pipeline "$CHECKPOINT" "$MODELS" "$SMOKE_PROMPT" \
  outputs/request "$FIXTURE" --request-only
python3 scripts/profile_mem.py --repeat 2 --ram-cap 64G --warm-max-write-mb 32 \
  --max-vram-leak-mb 0 --max-swap-mb 0 --forbid-nonzero --forbid-oom --forbid-orphans \
  --json outputs/api-memory.json -- build-sm70/test_volta_pipeline \
  "$CHECKPOINT" "$MODELS" "$SMOKE_PROMPT" outputs/c-api "$FIXTURE"
```

Use the GPU lock `/tmp/tela-volta-phase2a.lock` for all CUDA-linked execution on
the shared V100; do not start these concurrently with memory/timing runs.
`profile_mem --ram-cap` uses a dedicated process cgroup, not a system-wide
limit. The 32 MiB warm-write ceiling permits the requested output MP4s; it
does not permit hidden cache/spill writes. Report measured bytes and expected
output files separately. This 64 GiB host cap does not establish a 32 GiB host
or 24 GiB GPU full-pipeline support claim.

For host sanitizers, configure a separate build with the same source/arch and
`-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`, plus
matching executable/shared linker flags. Run the full default SM70 CTest and
the same `--request-only` call with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`
and `UBSAN_OPTIONS=halt_on_error=1`. Preserve real failures; do not suppress
driver leaks or turn a skipped test into Pass. Small synthetic sanitizers do
not establish a full 50-block × eight-step sanitizer run.

The actual dedicated SM70 run additionally used `protect_shadow_gap=0` in
`ASAN_OPTIONS` to permit CUDA driver mappings. Leak detection and fatal
ASan/UBSan checks remained enabled; this is host instrumentation, not device
memory instrumentation. The matched modern CPU sanitizer runs retain their
separate recorded environment without inheriting an undisclosed option.

The preparation branch retains the original 85-case semantic mutation tools.
`scripts/volta/pr1/prepare_mutations.py` adapts only the moved region-owner
name in an isolated harness copy. `mutate_guards.py` additionally breaks the
new writable/read/metadata span guards, pre-encode decoder admission and
unsupported-tuning rejection. Production sources and binaries stay intact.

For trajectory callers, `SAFETY_FIXTURE_DIR` is the **directory** containing
the existing two-step `inputs.safetensors`; the raw pipeline `FIXTURE` above
is a file. Use new output directories rather than overwriting a successful
trajectory destination:

```bash
build-sm70/test_volta_trajectory_api "$CHECKPOINT" "$SAFETY_FIXTURE_DIR" \
  outputs/trajectory-api
# From the preparation checkout; CANDIDATE_BUILD is an absolute build path.
python3 scripts/volta/pr1/prepare_mutations.py --output work/pr1-mutations
python3 work/pr1-mutations/a16.py --build "$CANDIDATE_BUILD" --policies
python3 work/pr1-mutations/component.py --build "$CANDIDATE_BUILD" --policies --scaling
python3 work/pr1-mutations/integration.py --build "$CANDIDATE_BUILD"
python3 work/pr1-mutations/trajectory.py --build "$CANDIDATE_BUILD" \
  --model "$CHECKPOINT" --fixture "$SAFETY_FIXTURE_DIR" \
  --expected "$TRAJECTORY_BASELINE"
python3 work/pr1-mutations/native.py --build "$CANDIDATE_BUILD"
python3 work/pr1-mutations/request.py --build "$CANDIDATE_BUILD" \
  --model "$CHECKPOINT" --models "$MODELS" --prompt "$SMOKE_PROMPT" --fixture "$FIXTURE"
python3 scripts/volta/pr1/mutate_guards.py --build "$CANDIDATE_BUILD" \
  --model "$CHECKPOINT" --models "$MODELS" --prompt "$SMOKE_PROMPT" --fixture "$FIXTURE"
python3 work/pr1-mutations/slots.py --build "$MODERN_CANDIDATE_BUILD"
```

Set `TRAJECTORY_BASELINE` to the absolute `outputs/trajectory-api/baseline`
just generated. Run CUDA-linked commands under the same exclusive lock.
The retained development harnesses use the recorded GCC14/Linux CUDA paths;
they are preparation evidence, not a Windows-portable production API.

Additional uninitialized-device-memory coverage:

```bash
for test in a16 component integration text video_ops trajectory; do
  compute-sanitizer --tool initcheck --error-exitcode 99 "build-sm70/test_volta_$test"
done
```

## Modern GPU and official asset gates — Not run

Required machines: SM86 and SM89 separately (for example RTX3090 and RTX4090),
with suitable drivers, CUDA12.9/GCC14 or the repository-supported equivalent,
existing licensed base INT8 stack and canonical assets. Build both revisions
on the **same** GPU and toolchain; repeat independently for the other GPU.
SM120 compilation is not SM120 runtime evidence.

```bash
git worktree add --detach ../tela-before 33e2ec1f4055d247b93fad6ae9064147fcc39a1e
git worktree add --detach ../tela-after 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3
# In each checkout, set ARCH to 86 or 89 for the actual GPU.
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CXX_COMPILER=g++-14
cmake --build build --parallel 3
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L l0 --output-on-failure
H3_DATA="$GOLDENS" ctest --test-dir build -L golden --output-on-failure
H3_DATA="$GOLDENS" ctest --test-dir build --output-on-failure \
  -R 'kernels_.*golden|vae_decode|vae_encode|audio_vae|model_cuda_graph'
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 build/test_nn_primitives
bash scripts/racecheck.sh build
python3 scripts/check_spills.py build --strict-hot
```

Required assets include `pattn1/goldens/oracle_cases.bin`, Sage/flash fixtures,
`R3-VAE/references/*`/`r3cap/*` and the matching TE/model fixtures expected by
the checked-in tests. Keep each test's existing FP64/FP32 error bar. Require
zero skips, zero sanitizer hazards and zero hot spills. `test_model_cuda_graph`
must retain `max_abs_diff == 0.0` for CFG1 and CFG2; tiny Volta block replay
does not substitute for that full-model gate.

## Canonical A/B commands — Not run

Use verbatim prompt files and input assets from the fixed base's
`docs/calibration/canonical_scenes.md`, with no replacement references,
seeds, resolutions, audio modes or LoRAs. `CANONICAL` names an existing local
copy with `prompts/`, `refs/` and `guides/`; `CKPT` is the exact same licensed
base INT8 checkpoint in Before and After. These commands are the **Dense
variant**: both sides explicitly disable Spark. A standard Spark-on baseline
must not be compared to a Dense head. Keep the same resolved sampler/schedule,
precision, residency/caps and cache state in the two run manifests.

```bash
# Scene 1: canonical six-step Pika schedule, forced original audio.
"$TELA" render --checkpoint "$CKPT" --models "$MODELS" \
  --quant dit=int8 --quant text=int8 --spark off \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 \
  --ref "$CANONICAL/refs/dama_sheet_final.png:0.92mp" \
  --ref "$CANONICAL/guides/guide-crush-3s.mp4" --size 0.92mp --frames 73 \
  --audio forced --seed 1489 --prompt "@$CANONICAL/prompts/01_dama_crush_ref2va.txt" -o "$OUT/crush.mp4"

# Scene 2: same canonical six-step schedule and original guide audio.
"$TELA" render --checkpoint "$CKPT" --models "$MODELS" \
  --quant dit=int8 --quant text=int8 --spark off \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 \
  --ref "$CANONICAL/refs/dama_sheet_final.png:0.92mp" \
  --ref "$CANONICAL/guides/drive-car-night-3s.mp4" --size 0.92mp --frames 73 \
  --audio forced --seed 1490 --prompt "@$CANONICAL/prompts/02_dama_night_car_ref2va.txt" -o "$OUT/night-car.mp4"

# Scene 3: retain the document's checkpoint defaults and record resolved parameters.
"$TELA" render --checkpoint "$CKPT" --models "$MODELS" \
  --quant dit=int8 --quant text=int8 --spark off --lora none \
  --ref "$CANONICAL/refs/dama_4mp_milan_cafe.png:736x1024" \
  --size 736x1024 --frames 73 --audio generate --seed 1494 \
  --prompt "@$CANONICAL/prompts/03_dama_milan_cafe_i2v.txt" -o "$OUT/milan-cafe.mp4"

# Scene 4: the explicitly documented 25-step base + RealismSlider variant.
"$TELA" render --checkpoint "$CKPT" --models "$MODELS" \
  --quant dit=int8 --quant text=int8 --spark off \
  --lora MMH3-RealismSlider-V1.safetensors:1.0 --steps 25 --shift 6/3 \
  --ref "$CANONICAL/refs/cara-face.png" --ref-tokens full \
  --size 736x1312 --frames 73 --audio generate --seed 42 \
  --prompt "@$CANONICAL/prompts/04_cara_bed_whisper_ugc.txt" -o "$OUT/cara.mp4"
```

First execute the House 25-frame fail-fast variant with otherwise unchanged
canonical inputs and compare against the matching cached INT8 baseline; halt
on broken quality. Then run all four full-length scenes on both GPUs, at least
three matched warm repetitions for timing. Freeze resolved defaults before
benchmarking; if base/head differ, stop and explain rather than silently
changing parameters. Wrap each run with `profile_mem` and save Total/DiT/
Encode/Decode, peak VRAM/RSS, faults, swap, writes and cleanup. Generate five
frames (0/18/36/54/72 for 73 frames) and a native-resolution detail/face crop
for each video; inspect every plate plus the playable MP4.

For this preservation change, require identical raw/decoded outputs where
the existing arithmetic is unchanged. Any nonzero difference needs measured
PSNR/SSIM and an explained review decision against existing oracle bars; no
new tolerance is granted here. Timing and memory regressions require analysis,
not a silently relaxed percentage threshold. The SM70 toy boat cannot close
these modern same-GPU gates or authorize removal of canonical references.

## Empirical SOL / Nsight — Not run

`nsys` is absent from the V100 PATH; the SM70 closure does not build the
modern roofline benchmark. Required SM86/SM89 hardware and licensed canonical
assets are also absent. No profiler/toolchain installation or paid hardware
was performed. The following is an additional **existing-modern-backend**
gate, not new SM70 Spark/INT4/Image support. On each idle modern GPU, record
the live silicon ceilings and Cold-L2 Graph dashboard before profiling:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
cmake --build build --target test_kernels_roofline --parallel 3
build/test_kernels_roofline > "$OUT/roofline.txt"
bash scripts/profile_nsys.sh -o "$OUT/crush-int8-fold" -- "$TELA" render \
  --checkpoint "$CKPT" --models "$MODELS" --quant dit=int8 --quant text=w4a8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 \
  --ref "$CANONICAL/refs/dama_sheet_final.png:0.92mp" \
  --ref "$CANONICAL/guides/guide-crush-3s.mp4" --size 0.92mp --frames 73 \
  --audio forced --spark on --encode-cache off --seed 1489 \
  --prompt "@$CANONICAL/prompts/01_dama_crush_ref2va.txt" -o "$OUT/crush-profile.mp4"
bash scripts/profile_nsys.sh -o "$OUT/ig01-w4a8" -- "$TELA" render \
  --checkpoint "$IMAGE_CKPT_W4" --models "$MODELS" \
  --quant dit=w4a8 --quant text=w4a8 --lora none --image-vae auto \
  --ref "$CANONICAL/refs/cara-face.png:640x768" --size 3552x4736 --frames 1 \
  --audio none --spark on --encode-cache off --seed 101 \
  --prompt "@$CANONICAL/prompts/05_ig_01_diner_cara_h3image.txt" -o "$OUT/ig01-profile.png"
```

Repeat crush with the corresponding existing INT4 checkpoint and `dit=w4a8`
for the House branch-path variant, keeping each base/head pair identical.
These commands explicitly test existing 4-bit modern paths; other showcase
runs above keep both `dit=int8` and `text=int8`. Use the checked-in six-step
image checkpoint defaults, record resolved parameters, and keep preview on.
The wrapper records CUDA/NVTX/OSRT and per-node CUDA graph traces plus stats.
Account for startup/load/fold, encode, pack/restore, DiT, decode and teardown.
Use measured HBM/TC ceilings, rotating buffers beyond max(64 MiB, 2×L2), the
House >=90% hot-kernel floor and >=95% Cold-L2 standalone norm/quantizer bar;
do not substitute datasheet percentages or claim unmeasured SOL results.

## Windows and contributor gates — Not run

Use a native x64 VS2022 developer shell with CUDA12.9 (verify `nvcc --version`),
Ninja/CMake, the same candidate and pinned dependency roots. Configure a fresh
`build-win70` with architectures `70`, compile ordinary CLI/shared library and
all tests, install, and compile the attached `scripts/volta/pr1/abi.c` consumer
with `cl /W4 /utf-8 /I install\include abi.c /link /LIBPATH:install\lib h3.lib`.
Run CPU CTest with no skips; validate DLL aliases/exports, Unicode model/cache/
output paths, invalid options/device errors and cleanup. On a supported native
Windows GPU, also run the applicable GPU tiers and runtime ABI/render checks.
Linux/WSL compilation and Linux ABI checks are not Windows proof.

Concrete native `cmd.exe` sequence (inside an x64 VS2022 developer shell,
from the candidate checkout; `PREP_ROOT` points to the preparation checkout):

```bat
nvcc --version
where cl.exe
cmake -S native -B build-win70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CXX_COMPILER=cl "-DH3_VOLTA_FMHA_ROOT=%FMHA_ROOT%" "-DH3_VOLTA_CUTLASS_ROOT=%CUTLASS_ROOT%"
cmake --build build-win70 --parallel 3
cmake --install build-win70 --prefix install-win70
ctest --test-dir build-win70 -L cpu --no-tests=error --output-on-failure
cl /W4 /WX /utf-8 /I install-win70\include "%PREP_ROOT%\scripts\volta\pr1\abi.c" /Fe:abi-win70.exe /link /LIBPATH:install-win70\lib h3.lib
set "PATH=%CD%\install-win70\bin;%PATH%"
abi-win70.exe
dumpbin /exports install-win70\bin\h3.dll
fc /b install-win70\bin\h3.dll install-win70\bin\tela.dll
```

Confirm `nvcc` resolves specifically to CUDA12.9 before configuring; do not
silently use a newer compiler that dropped SM70. Export a normalized 20-name
`h3_*` list and compare to the fixed-base Linux manifest. For a later upstream
refresh, account for its added export rather than forcing that old count.
Use the real GPU/model assets to repeat the exact smoke command above through
the installed `.exe`, with Unicode copies of approved local paths, and inspect
exit/error codes, output files, cancel/retry cleanup and DLL loading. Require
zero build diagnostics under the repository's applicable warning policy and
zero skipped required tests; this unrun procedure grants no portability Pass.

CLA review/signature belongs to the contributor. No agent signature, upstream
PR, comment, merge, paid compute, new model download or public media upload is
part of this preparation. The owner decides whether to seek early Draft
review while these disclosed gates remain open.
