## Summary

Refs #71 (legacy GPU discussion); related to #235 (SM75, a separate implementation).

Upstream's maintained H3 pipeline targets modern NVIDIA GPUs and cannot run this workflow on V100. This PR adds an isolated SM70 build that generates video and stereo audio from a raw text prompt through the ordinary `tela render` command and C ABI v5, reusing the shared engine, memory owners and audio decoder.

Scope: Dense, CFG1, LCM, generated audio; validated with Eros INT8 on V100 32 GB. Text and DiT keep FP32 state with W8A16 operations; video uses native FP16 decoding and audio uses FP32 decoding. The full pipeline requires resident text weights and all 50 DiT blocks; a 24 GiB full-pipeline cap is rejected. Ref2VA/I2V/FL2VA, vision/encoding, LoRA, CFG2, other samplers/shifts, forced/reused audio, H3-Image, DWD, W4A16/INT4 and Spark remain unsupported and are deferred to separate PRs.

Modern default architectures and the public ABI layout remain unchanged. SM70 uses a separate executable/library build, requires CUDA 12.9 and two pinned BSD-3-Clause header dependencies, and rejects mixed SM70/modern fatbins. See [SM70 build and support documentation](docs/SM70.md). Please review this bounded source/registry arrangement and the proposed T2VA smoke fixture; the smoke does not replace the mandatory canonical gates.

**Draft status:** required modern GPU, official golden, canonical and Windows evidence remains open. This is a review candidate, not a merge-ready claim; applicable CONTRIBUTING gates are not waived.

## Reproducible CLI & Parameters

GPU: NVIDIA Tesla V100-PCIE-32GB; driver 580.196.07; CUDA 12.9.86; GCC 14; Linux. Same existing checkpoint and companion files throughout; no model download is performed by the build or these commands.

```bash
cmake -S native -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 \
  -DH3_VOLTA_FMHA_ROOT="$FMHA_ROOT" \
  -DH3_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build build-sm70 --parallel 3

build-sm70/tela render \
  --checkpoint "$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors" \
  --models "$MODELS" --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 --lora none \
  --size 640x1152 --frames 141 --seed 702026 --sampler lcm --cfg 1 --shift 12/3 \
  --knots 1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0 \
  --spark off --reuse off --audio generate --cuda-graph off \
  --prompt @native/tests/fixtures/volta_t2va.txt -o native-t2va.mp4
```

This is the unchanged public CC0 toy-boat smoke: no references, speech or singing; eight steps and 24 fps. Required companions: Qwen3-VL 32B INT8 ConvRot, `minimax_h3_video_vae_fp16.safetensors`, and `minimax_h3_audio_vae_fp32.safetensors`. Fixed external revisions: 1Cat `d02a050666497ba88c9c048f656f46ae544fc170`, CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Their complete licenses are included in the install.

## Before vs After Proof / Benchmarks

Fixed base: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`. Validated candidate: `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`.

Upstream advanced during preparation to `d8f1785f81b0cfaa34056107552168c5566c66bc` (preset replay fixes and latent upscaler/SelfLift). All measurements here remain bound to the explicitly frozen task-start base. A read-only merge check finds conflicts in `models/h3/options.h` and `pipeline.cpp`; refreshing the base, preserving the new upstream API/behavior and rejecting its unsupported SM70 options requires revalidation before merge. This submission does not claim that newer upstream revision was tested.

| Metric | Before (`main`, V100) | After (PR, V100) | Delta |
|---|---:|---:|---:|
| Full process, including load/output/cleanup | Unsupported | 452.096 s | N/A |
| CLI render/output interval | Unsupported | 451.539 s | N/A |
| DiT | Unsupported | 414.064 s | N/A |
| Encode | Unsupported | 2.907 s | N/A |
| Decode, video + audio | Unsupported | 32.337 s | N/A |
| Peak process GPU memory (NVML) | Unsupported | 27,454 MiB | N/A |
| Peak host RSS | Unsupported | 19,991.98 MiB | N/A |
| Swap / exit VRAM leak / orphan processes | N/A | 0 / 0 / 0 | N/A |

Single measured CLI process; OS cache warm, without a cold-disk guarantee. These numbers include loading, file I/O, muxing and cleanup. There is no measured modern GPU speedup and no infinite SM70 speedup claim. Historical ComfyUI timings use different arithmetic, random-number streams and timing boundaries and are not an apples-to-apples speedup baseline.

Fresh same-input numerical checks:

| Check | Candidate measurement | Scope |
|---|---:|---|
| Text encoder vs fixed positive conditioning | relL2 0.0001254834; cosine 0.99999999257; max abs 0.544921875 | All 91 × 5120 values |
| Video decoder vs stock, identical native input | PSNR 74.1300 dB; mean SSIM 0.999987512 | All 141 full-resolution float frames; minimum frame PSNR 73.0242 dB |
| Audio decoder vs stock, identical native input | relL2 1.1310e-6 | Full stereo PCM, before output-node gain |
| Preservation against saved SM70 implementation | Text states, raw video/audio decoder outputs and decoded CLI video/audio are bit-exact | Existing saved outputs, same weights/fixture; not an upstream modern-GPU comparison |

Attachment package: native full-length MP4, five-frame strip (0/25/50/75/100%), native-resolution detail crop, decoded audio, and same-input decoder comparison media. Static strips/crops were inspected; human full-video/audio approval remains pending. The detailed [validation attachment](https://github.com/maestro-mu/tela/blob/feature/volta-t2va-pr/docs/volta/pr1-evidence-en.md) separates fresh results, historical context and unrun gates.

Modern `sm_86`/`sm_89` same-GPU canonical A/B, full-model CFG1/CFG2 bit-exact graph testing, official Sage/flash/TE/VAE goldens and native Windows verification remain mandatory open gates. No canonical reference or LoRA has been removed to make the T2VA smoke count as canonical proof.

Fresh CPU Release, Linux host ASan/UBSan/LSan and TSan pass (base 66 tests, candidate 67; zero skips). All 90 semantic mutations are detected. WSL retains the same ten LSan startup failures on both revisions, matching a driver-only reproducer; no suppression is used. Strict modern spill checks fail on both with the identical 17 hot spill records and zero newly spilling entries. These baseline failures remain disclosed gate failures.

## Pre-PR Checklist

- [ ] Signed the [CLA](https://github.com/sfumato-ai/tela/blob/main/CLA.md) (owner review/signature pending)
- [x] `python3 scripts/perf_lint.py --strict` passes (`0` issues)
- [x] `python3 scripts/style_scan.py . --strict` passes (`0` issues; also checked with `--include-tests`)
- [ ] `python3 scripts/check_spills.py build --strict-hot` passes on all required targets (SM70: `0` hot spills; modern target results/gates are detailed in the attachment)
- [ ] `ctest --test-dir build -L cpu --output-on-failure` passes (+ relevant L0 GPU tests for CUDA changes; fresh results are detailed in the attachment)
- [x] Audited with [BIG_CHIEF_UNSLOP](https://github.com/sfumato-ai/tela/blob/main/docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](https://github.com/sfumato-ai/tela/blob/main/docs/CODING_STYLE.md), plus Simplicity/Maintainability/Extensibility reviews; concrete source findings resolved
- [x] Third-party dependencies remain permissively licensed and documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)
