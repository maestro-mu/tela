Proposed PR title: **Add NVIDIA Volta (SM70) support for native H3 text-to-video/audio inference**

## Summary

Refs #71; related to the separate SM75 work in #235.

Upstream generates H3 video/audio on modern NVIDIA GPUs. That workflow cannot run on V100. This PR adds a separate SM70 build using the ordinary installed `tela render` command and upstream's `tela_*` C ABI v5. A raw text prompt produces video and stereo audio without a Python/PyTorch/ComfyUI inference process. The measured V100 run takes 451.267 s and peaks at 27,454 MiB of process GPU memory; text weights and all 50 DiT blocks must fit at their respective stages, and a 24 GiB full-pipeline cap is rejected.

Scope: Dense, CFG1, LCM, generated audio, validated with Eros INT8 on V100 32 GB. Text/DiT use FP32 state and W8A16 operations; video uses native FP16 decoding and audio uses the shared FP32 decoder. Ref2VA/I2V/FL2VA, LoRA, vision/encoding, CFG2, other samplers/shifts, forced/reused audio, H3-Image, DWD, INT4/W4A16, Spark, ControlNet, latent upscaling and stop/resume/decode omission remain separate work. This PR does not require those features to be completed.

The integration is frozen at `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`; candidate `6b3d9166bce353e1746ba210826c9a701accc5b6`. Root namespace, public includes, macros, targets and exports follow Tela naming. The meaningful model family `h3`, checkpoint schema, `H3_DATA` and upstream environment aliases stay intact. No legacy C API aliases or ABI bump were added. Modern default architectures and upstream ControlNet behavior are retained. See [SM70 support/build instructions](https://github.com/maestro-mu/tela/blob/6b3d9166bce353e1746ba210826c9a701accc5b6/docs/SM70.md).

This last pre-submission compatibility pass preserves the accepted inference algorithms, precision, layouts, launch shapes and memory policy. Its only new SM70 behavior is rejecting newly serialized unsupported ControlNet requests at the existing admission boundary, rather than silently ignoring them. Real API tests cover that refusal, option capability validation, cancellation/retry and output ownership after failed configuration.

**Maintainer assistance requested:** following the Ampere/Ada verification planned in [PR #235](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7583435443), would you be willing to help run SM86 and SM89 regressions on your hardware? In particular, L0 parity, strict spill checks, full-model CFG1/CFG2 graph checks and identical-input canonical A/B renders against the frozen base would help establish that existing modern GPU paths have not regressed. I can provide the fixed base/head commands and evidence package. My available inference hardware is V100; no SM86/SM89 result or agreement to help is claimed here.

## Reproducible CLI & Parameters

GPU: Tesla V100-PCIE-32GB; CUDA 12.9.86, GCC 14, Linux, driver 580.196.07. Existing licensed model files only; no model/dependency download occurs during configuration or inference. The two explicit BSD-3-Clause source roots are pinned to 1Cat `d02a050666497ba88c9c048f656f46ae544fc170` and CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`; commit and tracked-tree checks plus complete installed notices remain enforced. Mixed SM70/modern builds are rejected. CUDA 13 cannot compile SM70.

```bash
cmake -S native -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DTELA_VOLTA_FMHA_ROOT="$FMHA_ROOT" \
  -DTELA_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build build-sm70 --parallel 4
cmake --install build-sm70 --prefix "$PWD/install-sm70"
ctest --test-dir build-sm70 --output-on-failure

install-sm70/bin/tela render \
  --checkpoint "$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors" \
  --models "$MODELS" --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 --lora none \
  --size 640x1152 --frames 141 --seed 702026 --sampler lcm --cfg 1 --shift 12/3 \
  --knots 1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0 \
  --spark off --reuse off --audio generate --cuda-graph off \
  --prompt @native/tests/fixtures/volta_t2va.txt -o native-t2va.mp4
```

The unchanged public CC0 toy-boat fixture has six sections, no references or speech, 141 frames at 24 fps and eight LCM steps. Companion files: `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`, `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors`. All four model hashes match the historical evidence. This fixture is a smoke/regression input, not a substitute for the locked canonical scenes and their references/LoRAs.

## Before vs After Proof / Benchmarks

Upstream has no supported SM70 baseline for this workflow, so no upstream speedup ratio is claimed. The table contains one fresh matched old/new pair on the same V100, inputs, weights, settings and timing boundaries. Each number belongs to its actual source revision. The first required render and previous historical measurement remain separately disclosed below.

| Metric | Fresh matched `1c02110` | Fresh matched `6b3d916` |
|---|---:|---:|
| Full process (s) | 451.494 | 451.267 |
| CLI render/output interval (s) | 450.877 | 450.637 |
| Text encode (s) | 2.691 | 2.683 |
| DiT (s) | 414.615 | 414.307 |
| Video + audio decode (s) | 31.965 | 31.985 |
| Peak process VRAM (MiB) | 27,454.000 | 27,454.000 |
| Peak host RSS (MiB) | 19,988.210 | 19,988.080 |
| Read I/O (MiB) | 0.000 | 0.000 |
| Write I/O (MiB) | 4.720 | 7.980 |
| Swap / VRAM leak / orphan processes | 0 / 0 / 0 | 0.0 / 0 / 0 |

The first required fresh render remains recorded separately: 463.621 s versus historical1c02110 452.809 s (+2.388%), with read I/O 28,114.18 versus 5,260.35 MiB. Its cache state was uncontrolled, so it did not establish a latency regression or a causal I/O explanation. One predeclared old-to-new pair was then run after all builds and sanitizers, with identical profiler/inputs/settings and an exclusive GPU lock covering prewarm+run. The same four model files and known binaries/libraries/tokenizers were prewarmed before EACH case; existing fincore measured all model pages resident immediately before both runs. That pair differs by -0.227 s (-0.050%). No end-to-end slowdown was observed in this pair. All stages/I/O are shown. Whole-host noise is not isolated, and one pair is not a statistical guarantee about small differences. All three newly generated containers match the historical media exactly. No further performance experiment, optimization or acceptance-threshold change was made.

The new MP4 container, all 141 RGB24 decoded frames and all FFmpeg-decoded PCM-f32 samples match `1c02110` bit-for-bit. Every frame is nonblank, motion is present and PCM values are finite. Decoded AAC includes codec padding; this is distinct from the historical raw native PCM oracle. New media SHA256: `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`. Five-frame strip and native crop were inspected; owner acceptance of the full native video/audio is still pending.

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

Historical same-input text/video/audio oracles, original 90+5 mutation checks and repeat2 memory evidence keep their source/test/binary/host identities. Explicit rename normalization, reviewed nonmechanical differences, fresh L0/API tests and the new full CLI comparison bound their applicability. Renamed source hashes are not called identical. Historical interrupted full-request racecheck (exit 9) remains NOT COMPLETED; it was not rerun as another oversized job.

Final read-only upstream observation at 2026-12-11T13:26:12.716102+09:00: main `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 0 commits / 0 changed paths after frozen `857a995`. Virtual merge is clean. Main still matches the already integrated and validated frozen base. No additional automatic pre-submission follow-up is started; future follow-up is ordinarily during PR review. Latest-HEAD equality itself is not a posting condition.

Detailed [evidence](https://github.com/maestro-mu/tela/blob/feature/volta-t2va-pr/docs/volta/pr1-evidence-en.md), [remaining gates/reproduction](https://github.com/maestro-mu/tela/blob/feature/volta-t2va-pr/docs/volta/pr1-gates.md) and [fixed source map](https://github.com/maestro-mu/tela/blob/feature/volta-t2va-pr/docs/volta/pr1-branch-map.md). Planned attachments: full native MP4, before/after pair, five-frame strip, native crop, decoded audio and existing same-input oracle media. They are prepared privately, with no public upload yet.

This is a source review candidate, not a merge-ready claim or an automatic exception to CONTRIBUTING. Modern GPU execution/canonical A/B, full-model graph, official golden/Block49, native Windows/MSVC, Nsight/SOL, owner audiovisual review and CLA remain open. Existing strict-spill/warning and historical WSL LSan failures are reported honestly. Future upstream follow-up is intended to happen during PR review; this frozen pass does not automatically chase later main commits.

## Pre-PR Checklist

- [ ] CLA owner review/signature (no signature or readiness representation made by the agent)
- [x] `python3 scripts/perf_lint.py --strict`: 0 violations
- [x] `python3 scripts/style_scan.py . --include-tests --strict`: 0 dirty files
- [ ] Strict spill gate on all required targets: SM70 passes; modern baseline failures remain
- [ ] CPU plus all applicable modern L0/graph/canonical requirements: fresh CPU/SM70 results above, modern hardware checks open
- [x] BIG_CHIEF_UNSLOP and the three Code Auditors reviewed all 106 source paths at the frozen candidate; source approval is separate from merge gates
- [x] Pinned permissive dependencies and complete third-party notices retained
