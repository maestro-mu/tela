## Summary

Refs #71 (legacy GPU discussion); related to #235 (SM75, a separate implementation).

At the frozen `78240f6` base, upstream's maintained H3 pipeline targets modern NVIDIA GPUs and cannot run this workflow on V100. This PR adds an isolated SM70 build that generates video and stereo audio from a raw text prompt through the ordinary `tela render` command and frozen-base `h3_*` C ABI v5, reusing the shared engine, memory owners and audio decoder.

Scope: Dense, CFG1, LCM, generated audio; validated with Eros INT8 on V100 32 GB. Text and DiT keep FP32 state with W8A16 operations; video uses native FP16 decoding and audio uses FP32 decoding. The full pipeline requires resident text weights and all 50 DiT blocks; a 24 GiB full-pipeline cap is rejected. Ref2VA/I2V/FL2VA, vision/encoding, LoRA, CFG2, other samplers/shifts, forced/reused audio, H3-Image, DWD, W4A16/INT4, Spark, latent upscaler/SelfLift, stop/resume and decode omission remain unsupported and are deferred to separate PRs.

Relative to the frozen `78240f6` base, modern default architectures and the `h3_*` public ABI layout remain unchanged. SM70 uses a separate executable/library build, requires CUDA 12.9 and two pinned BSD-3-Clause header dependencies, and rejects mixed SM70/modern fatbins. See [SM70 build and support documentation](https://github.com/maestro-mu/tela/blob/1c02110bad18a7e6bd49c61b697b4c7642a7779b/docs/SM70.md). Please review this bounded source/registry arrangement and the proposed T2VA smoke fixture; the smoke does not replace the mandatory canonical gates.

**Draft posting on hold:** the final upstream observation contains a namespace/public-API migration and six new conflicts. Required modern GPU, official golden, canonical and Windows evidence also remains open. This is a review candidate, not a merge-ready claim; applicable CONTRIBUTING gates are not waived.

## Reproducible CLI & Parameters

GPU: NVIDIA Tesla V100-PCIE-32GB; driver 580.196.07; CUDA 12.9.86; GCC 14; Linux. Same existing checkpoint and companion files throughout; no model download is performed by the build or these commands.

```bash
cmake -S native -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
  -DH3_VOLTA_FMHA_ROOT="$FMHA_ROOT" \
  -DH3_VOLTA_CUTLASS_ROOT="$CUTLASS_ROOT"
cmake --build build-sm70 --parallel 3
cmake --install build-sm70 --prefix "$PWD/install-sm70"

install-sm70/bin/tela render \
  --checkpoint "$MODELS/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors" \
  --models "$MODELS" --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 --lora none \
  --size 640x1152 --frames 141 --seed 702026 --sampler lcm --cfg 1 --shift 12/3 \
  --knots 1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0 \
  --spark off --reuse off --audio generate --cuda-graph off \
  --prompt @native/tests/fixtures/volta_t2va.txt -o native-t2va.mp4
```

This is the unchanged public CC0 toy-boat smoke: no references, speech or singing; eight steps and 24 fps. Required companions: Qwen3-VL 32B INT8 ConvRot, `minimax_h3_video_vae_fp16.safetensors`, and `minimax_h3_audio_vae_fp32.safetensors`. Fixed external revisions: 1Cat `d02a050666497ba88c9c048f656f46ae544fc170`, CUTLASS `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Their complete licenses are included in the install.

## Before vs After Proof / Benchmarks

Fixed base: `78240f65a14f3ca046b8333a3e483870b4f462c7`. Validated candidate: `1c02110bad18a7e6bd49c61b697b4c7642a7779b` on `pr/volta-sm70-t2va`.

The previously validated candidate `55bb9b5` was refreshed by a normal merge of one frozen upstream snapshot, retaining published history. Conflicts in H3 options and pipeline were resolved by retaining the single shared schedule helper, upstream logging/validation and modern upscaler behavior. SM70 explicitly refuses the newly unsupported options. The additive audio-latent getter and all 21 `h3_*` exports from the frozen base are preserved at ABI v5; SM70 returns the documented empty optional latent while decoded stereo PCM remains available. No new SM70 inference feature or numerical kernel was added.

Final upstream observation: At 2026-12-11T11:35:30.958620+09:00, read-only main HEAD was `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 3 commits / 515 changed paths after the frozen base. The update includes namespace/public-header migration; merge-tree reports six conflicts (CMake, doctor, codecs, dit_embed.cu/.h and core_arena test). This revision is unvalidated and was not integrated. **HOLD Draft posting** for these major new conflicts. All current measurements remain bound to `78240f6`/`1c02110`; this task does not chase the moving upstream. See the [final observation manifest](pr1-final-sync-results/upstream-final.json). Its source header now uses `include/tela/engine.h` and `tela_*` declarations (`TELA_ABI_VERSION 5`); none of that later binary/API compatibility has been tested here. The frozen-base `h3_*` 21-export evidence applies only to the frozen base and this candidate.

| Metric | Before (`main`, V100) | After (PR, V100) | Delta |
|---|---:|---:|---:|
| Full process, including load/output/cleanup | Unsupported | 452.809 s | N/A |
| CLI render/output interval | Unsupported | 452.190 s | N/A |
| DiT | Unsupported | 413.267 s | N/A |
| Encode | Unsupported | 4.929 s | N/A |
| Decode, video + audio | Unsupported | 32.302 s | N/A |
| Peak process GPU memory (NVML) | Unsupported | 27,454 MiB | N/A |
| Peak host RSS | Unsupported | 19,992.01 MiB | N/A |
| Swap / exit VRAM leak / orphan processes | N/A | 0 / 0 / 0 | N/A |

Fresh installed CLI process after the final sync; OS cache warm, without a cold-disk guarantee. Previous candidate process time was 452.096 s; that historical measurement is retained separately. Every decoded RGB24 frame and PCM-f32 sample matches that candidate exactly. The full-process difference is +0.713 s (about 0.16% in these single samples); DiT/decode times and peak VRAM remain stable. Encode timing is higher (4.929 s vs 2.907 s), and measured reads differ (5,260.35 vs 1120.03 MiB). These are disclosed observations, not a causal or statistical performance claim; no numerical owner or acceptance bar was changed. These numbers include loading, file I/O, muxing and cleanup. There is no measured modern GPU speedup and no infinite SM70 speedup claim. Historical ComfyUI timings use different arithmetic, random-number streams and timing boundaries and are not an apples-to-apples speedup baseline.

Inherited same-input oracle measurements, with original source/binary/test hashes retained in the attachment. The numerical owners are byte-identical; fresh component tests and the full CLI output comparison bridge the refreshed engine/packing code:

| Check | Candidate measurement | Scope |
|---|---:|---|
| Text encoder vs fixed positive conditioning | relL2 0.0001254834; cosine 0.99999999257; max abs 0.544921875 | All 91 × 5120 values |
| Video decoder vs stock, identical native input | PSNR 74.1300 dB; mean SSIM 0.999987512 | All 141 full-resolution float frames; minimum frame PSNR 73.0242 dB |
| Audio decoder vs stock, identical native input | relL2 1.1310e-6 | Full stereo PCM, before output-node gain |
| Preservation against saved SM70 implementation | Text states, raw video/audio decoder outputs and decoded CLI video/audio are bit-exact | Existing saved outputs, same weights/fixture; not an upstream modern-GPU comparison |

Attachment package: native full-length MP4, five-frame strip (0/25/50/75/100%), native-resolution detail crop, decoded audio, and same-input decoder comparison media. Static strips/crops were inspected; human full-video/audio approval remains pending. The detailed [validation attachment](https://github.com/maestro-mu/tela/blob/feature/volta-t2va-pr/docs/volta/pr1-evidence-en.md) separates fresh results, historical context and unrun gates.

Modern `sm_86`/`sm_89` same-GPU canonical A/B, full-model CFG1/CFG2 bit-exact graph testing, official Sage/flash/TE/VAE goldens and native Windows verification remain mandatory open gates. No canonical reference or LoRA has been removed to make the T2VA smoke count as canonical proof.

Fresh Release, Linux ASan/UBSan/LSan and TSan CPU suites pass (base 67, candidate 68, skips 0); TSan stress 4 targets × 5 per revision also passes. SM70 defaults 8/8 and the full real request caller pass normal/memcheck/initcheck/synccheck and host ASan checks. The changed host API/admission boundary passes all 4 GPU tools with no model kernels. An oversized full-request racecheck was intentionally stopped and remains NOT COMPLETED (exit 9), never a pass; unchanged kernel race proof is supplied by the fresh six-suite gate and source identities. Five new independent mutants are detected; the old 90 mutations remain historical. WSL bounded 4-test subset: each revision 1 Pass/3 LSan Fail/0 skips; all failures (including new upstream latent_upscaler_cpu) match the fresh driver-only 49,785-byte/4-allocation signature, candidate-specific delta 0. This is not a current full WSL suite count. Modern strict spills still fail with identical 17 hot/18 cold records; Release host warnings are the same 2 on both. These baseline failures remain open.

## Pre-PR Checklist

- [ ] Signed the [CLA](https://github.com/sfumato-ai/tela/blob/main/CLA.md) (owner review/signature pending)
- [x] `python3 scripts/perf_lint.py --strict` passes (`0` issues)
- [x] `python3 scripts/style_scan.py . --strict` passes (`0` issues; also checked with `--include-tests`)
- [ ] `python3 scripts/check_spills.py build --strict-hot` passes on all required targets (SM70: `0` hot spills; modern target results/gates are detailed in the attachment)
- [ ] `ctest --test-dir build -L cpu --output-on-failure` passes (+ relevant L0 GPU tests for CUDA changes; fresh results are detailed in the attachment)
- [x] Audited with [BIG_CHIEF_UNSLOP](https://github.com/sfumato-ai/tela/blob/78240f65a14f3ca046b8333a3e483870b4f462c7/docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](https://github.com/sfumato-ai/tela/blob/78240f65a14f3ca046b8333a3e483870b4f462c7/docs/CODING_STYLE.md), plus refreshed Simplicity/Maintainability/Extensibility reviews; 106/106 file identities checked, concrete source findings resolved
- [x] Third-party dependencies remain permissively licensed and documented in [THIRD_PARTY_NOTICES.txt](https://github.com/maestro-mu/tela/blob/1c02110bad18a7e6bd49c61b697b4c7642a7779b/THIRD_PARTY_NOTICES.txt)
