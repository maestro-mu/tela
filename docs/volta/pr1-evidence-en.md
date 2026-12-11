# PR1 final-sync evidence — new measurements and inherited proof

2026-12-11 JST. Fixed base `78240f65a14f3ca046b8333a3e483870b4f462c7`;
candidate `1c02110bad18a7e6bd49c61b697b4c7642a7779b`, `pr/volta-sm70-t2va`.
This attachment supersedes the preparation attachment for the current candidate.
The unchanged [preparation report](pr1-preparation-report.md), [old verification manifest](pr1-results/verification.json), and [original preparation attachment](https://github.com/maestro-mu/tela/blob/ebe5b62197195bb515ab1bc11ac23b594f56c2f4/docs/volta/pr1-evidence-en.md) retain historical results and limitations. No old measured SHA or binary hash has been rewritten.

The source/packaging is ready for a Draft decision; merge readiness and complete pre-PR compliance remain open. CONTRIBUTING requires all applicable pre-PR gates even for Drafts. No PR, comment, signature or public media upload has been made.

## Frozen integration and identities

The task-start upstream was fetched once. Its five-commit update touches 71 paths.
The old four-commit candidate is retained in history; a normal merge and a test-only follow-up preserve published ancestry. No rebase or force push was used.

| Review item | Result |
|---|---|
| Conflicts | `models/h3/options.h` and `pipeline.cpp`; both option declarations and one canonical schedule owner retained; upstream log suppression and upscaler admission retained alongside FP16 guard |
| Auto-merged overlaps | All eleven owners traced, including CMake, doctor, public API, engine, sampler, options, stages, CPU tests and racecheck |
| Unchanged prior contribution | 92/106 submitted files exactly match old candidate blobs; eleven retain exactly the prior PR patch over new upstream context |
| New contribution in sync | 35 added lines: two early refusal lines, 27 net real-API regression lines, six support-document lines |
| Preserved upstream-only changes | All 60 files byte-identical to frozen base, including upscaler/SelfLift, pack/geometry, CLI/preview/serve/output, convolution/norm, Windows LoRA tests and seppia pin |
| Final diff | 106 files, +8,978/-816; six PR-side commits including the merge |
| Source review | Refreshed Simplicity/Maintainability/Extensibility and Unslop; 106/106 file identities, no source blocker |
| Protected refs | Saved SM70 and Ref2VA remain `38a2566ca4577f383fe3019eaaa85592d1e5df2f`; main refs untouched |

The new unsupported SM70 modes are latent upscale/SelfLift, positive stop/resume and decode suppression. They fail before codec/model loading; disabled/default settings still work. No inference/math feature was added. The frozen-base ABI remains v5 and has **21 exports**, including `h3_get_audio_latent`. SM70 returns its documented empty optional latent; generated PCM remains in `h3_outputs`.

Final upstream observation: At 2026-12-11T11:35:30.958620+09:00, read-only main HEAD was `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 3 commits / 515 changed paths after the frozen base. The update includes namespace/public-header migration; merge-tree reports six conflicts (CMake, doctor, codecs, dit_embed.cu/.h and core_arena test). This revision is unvalidated and was not integrated. **HOLD Draft posting** for these major new conflicts. All current measurements remain bound to `78240f6`/`1c02110`; this task does not chase the moving upstream. See the [final observation manifest](pr1-final-sync-results/upstream-final.json). Its source header now uses `include/tela/engine.h` and `tela_*` declarations (`TELA_ABI_VERSION 5`); none of that later binary/API compatibility has been tested here. The frozen-base `h3_*` 21-export evidence applies only to the frozen base and this candidate.

## Fresh build, API and verification results

| Gate | Current result |
|---|---|
| Same-configuration modern Release build | Base/head PASS; CUDA12.9/GCC14, default86/89/120 plus compiler-selected120f specialization |
| Release CPU CTest | Base 67/67, candidate 68/68, skips 0 |
| SM70 fresh build / install / CTest | PASS, 8/8 (2 CPU, 6 L0), skips 0 |
| C ABI / CLI / shared / alias / static | Frozen-base `h3_*` ABI v5; all 21 exports and seven struct sizes match; nine C11 shared/alias/static consumers PASS; installed CLI/doctor/licenses verified; doctor keeps the existing support=untested tier |
| Strict style / perf / diff | PASS, no violations; all 106 submitted paths and source identities audited |
| SM70 spills | PASS: hot 0, existing allowlisted cold 1, 198 kernel-arch entries |
| Modern strict spills | FAIL on both: hot 17/cold 18; all 35 complete spilling records identical, newly spilling records 0 |
| Modern Release host warnings | Both 2; normalized warning records identical; zero-warning gate not passed |
| SM70 GPU sanitizers | 6/6 suites under memcheck/initcheck plus 12/12 racecheck/synccheck PASS; full real request normal/memcheck/initcheck/synccheck PASS; errors/hazards/skips 0 in completed runs |
| Changed API boundary | Real-engine admission/getter/failed-geometry/free harness passes all 4 tools; it executes no model kernels and is not queued cancellation/retry proof |
| Extended full-request racecheck | NOT COMPLETED, intentionally stopped after an oversized unchanged-compute run; exit 9 and tool termination error retained, never Pass despite zero displayed hazards. Kernel proof comes from exact-source/fresh six-suite evidence; changed boundary and actual cancel/retry receive separate completed checks |
| SM70 host ASan/UBSan/LSan | Fresh default 8/8 plus changed request caller PASS, leak detection enabled, no suppressions |
| Linux CPU ASan/UBSan/LSan | Base 67/67, candidate 68/68 PASS, skips/runtime reports 0 |
| Linux CPU TSan | Base 67/67, candidate 68/68 plus 4 stress targets  × 5 runs per revision PASS, diagnostics/skips 0 |
| WSL ASan/UBSan/LSan | WSL bounded 4-test subset: each revision 1 Pass/3 LSan Fail/0 skips; all failures (including new upstream latent_upscaler_cpu) match the fresh driver-only 49,785-byte/4-allocation signature, candidate-specific delta 0. This is not a current full WSL suite count. |
| Fresh mutation proof | 5/5 detected: each new refusal term and empty getter; original90 retained with original identities |
| Full native CLI / decoded preservation | 452.809s; MP4 container and every decoded RGB24/PCM sample bit-exact to old candidate; finite/nonblank/moving checks PASS |
| Same-input TE/VAE oracles / repeat2 | Inherited with source/test/binary hashes and scope rationale; no relabeling as new measurements |
| House review | Refreshed Simplicity/Maintainability/Extensibility and Unslop106/106; source APPROVE; merge gate gaps remain |
| Modern GPU / official golden / full-model graph / canonical A/B / native Windows / Nsight | NOT RUN: required hardware/assets/toolchain unavailable; no waiver |
| Full-native owner audiovisual acceptance / CLA | PENDING owner; no posting, signature or public media upload |


Fresh Release compiler warnings are 2/2, ASan/UBSan build warnings 203/203 and TSan build warnings 3/3; each configuration has identical normalized base/head records. Modern strict-hot fails with the same 17 hot/18 cold complete spilling records, newly spilling entries 0. WSL results remain unsuppressed failures as measured above; the previous 10-case total is historical, not the new baseline. The deliberately stopped extended full-request racecheck is NOT COMPLETED (exit 9), even though its partial log displays 0 hazards. Full request memcheck covers memory accesses with the actual recorded flags (no --leak-check full); leak/cleanup evidence comes from fresh CLI, the complete six-suite device leak checks, host LSan and source-bound old repeat2. The refined real API admission boundary passes all 4 tools but executes no model kernels; it supplies no queued-cancel/retry or full-model race proof. Normal/full request memcheck/initcheck/synccheck and host ASan cover the actual cancel/retry path separately. SM70 Release has 0 host warnings; its fresh host sanitizer build has 19. No zero-warning claim is made.

Binary/test hashes, exact commands, log hashes and exit status are retained in the [new verification manifest](pr1-final-sync-results/verification.json). The source map identifies all submitted blobs against both bases/candidates; the carryforward manifest maps unchanged numerical owners and tests explicitly. The prior 90 detected mutations stay historical. Five new isolated mutants individually remove each new refusal or empty getter write and are all killed by the real API test. Production sources/binaries are never overwritten with mutants.

## Fresh full CLI preservation

Configuration remains the exact approved public CC0 toy-boat fixture: Eros INT8, Qwen3-VL 32B INT8 ConvRot, video FP16/audio FP32, 640×1152, 141 frames, 24 fps, seed 702026, Dense CFG1/LCM, eight steps, shift 12/3 and the nine unchanged explicit knots. Spark/reuse/graph are off, audio generated, no references or LoRA. The PR body contains the exact installed CLI reproduction command. This is a disclosed smoke, not an official canonical gate.

All four existing model files were freshly SHA256-checked against the previous manifest; all match. The prompt SHA256 is `c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5`. Pinned 1Cat/CUTLASS revisions, tracked clean state and BSD licenses remain unchanged; no model or dependency download was performed.

| Metric | Old candidate (historical) | Updated candidate (fresh) |
|---|---:|---:|
| Full process | 452.096 s | 452.809 s |
| CLI render/output interval | 451.539 s | 452.190 s |
| Text encode | 2.907 s | 4.929 s |
| DiT | 414.064 s | 413.267 s |
| Video + audio decode | 32.337 s | 32.302 s |
| Peak PID VRAM | 27,454.000 MiB | 27,454.000 MiB |
| Peak RSS | 19,991.980 MiB | 19,992.010 MiB |
| Measured reads | 1,120.030 MiB | 5,260.350 MiB |
| Swap / VRAM leak / orphan processes | 0 / 0 / 0 | 0 / 0 / 0 |


All 141 decoded RGB24 frames and all 376,832 PCM-f32 values match exactly. Both MP4 containers also have SHA256 `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`. Decoded RGB24 SHA256 `6605f4ba14a5463067799ce5a15946313f9a63b8de012512dff7adc6af52ed28` and PCM SHA256 `258c6fec92a6c0176e14aab7288fff63f6c4d3549e2b9393e8c4a2d386124b30` match the historical receipts. Every frame is nonblank and the clip moves; PCM is finite (peak 0.0060316757299, RMS 0.00109509095537). No new numerical repair was necessary. Static strip/crop inspection passed; owner full-native audiovisual approval remains Pending.

The process was measured after the fresh Release builds completed, with no validation build launched concurrently. All GPU execution uses `/tmp/tela-volta-phase2a.lock`. The host is shared, OS page cache warm, and no cold-disk or complete host-noise isolation is claimed. Previous Comfy timings use different arithmetic/RNG/boundaries and are not an equivalent speedup baseline. Upstream V100 remains unsupported; no infinite or modern GPU speedup is claimed.

## Evidence retained with original identity

| Prior measurement | Original result | Why retained / fresh bridge |
|---|---:|---|
| Text, identical positive conditioning | relL2 0.00012548343594, cosine 0.99999999257 | Native text/config/tokenizer computation unchanged; fresh text CTest and full-output comparison |
| Video, identical native latent vs stock | PSNR 74.13001647 dB, mean SSIM 0.99998751176, min-frame PSNR 73.0242 dB | Decoder and relevant tests unchanged; fresh component/full CLI checks |
| Audio, identical native latent vs stock | relL2 1.1310e-6 before output-node gain | Shared FP32 decoder unchanged; fresh component/decoded-PCM comparison |
| Wide-range/partial-warp/row/LSE and graph component tests | Recorded in old manifest | Numerical owners and test blobs unchanged; do not upgrade old exploratory raw/row/LSE limits into a full oracle pass |
| Existing 90 semantic mutations | 90/90 detected on old identities | Guarded numerical/span implementations unchanged; new guards/getter receive five fresh independent mutants |
| Full native repeat2, four complete C API renders | 64 GiB host cap, warm writes 12.68/12.71 MiB, zero VRAM leak | DensePipeline class/normal lifetime policy unchanged; independent Maintainability audit, fresh CLI cleanup and request cancel/retry/free bridge new engine/pack/types |

These are the old `55bb9b5` candidate's preparation measurements, whose measured full-inference revision was `f0a96dd0db002b396234f011c3c82c7bb6d3484a` with independently documented content equivalence. They are not new timings of `1c02110`. Source equality does not imply binary equality, and all new binaries have separate hashes.

## Local review media and unresolved gates

Media are only in the ignored mandarin directory `work/volta/pr1-final-sync/review/`: new playable MP4/WAV, old/new side-by-side, five-frame strips at 0/35/70/105/140 and a native 1:1 crop. Exact paths/hashes are in the media manifest. Static plates were inspected; owner full-native video/audio acceptance remains Pending. Bit-exact decoded equality permits retaining prior same-input comparison media, but it does not replace that pending acceptance. The older Phase3B.1 approval covered native DiT with stock VAE only.

Modern sm_86/sm_89/sm_120 runtime, full-model CFG1/CFG2 bit-exact graphs, official H3_DATA/Sage/flash/TE/VAE goldens, both modern-GPU canonical A/B, native Windows/MSVC and Nsight/SOL evidence remain unrun here. Only SM61 and SM70 hardware is available; required canonical LoRAs/assets and native Windows toolchains remain unavailable. No paid compute, toolchain installation or large model download was used. Imported modern kernels are byte-identical to frozen upstream; compilation is not runtime proof. Modern strict spills, warnings and WSL LSan failures remain disclosed failures, not waivers.

See [gate commands and acceptance bars](pr1-gates.md) and [final sync report](pr1-final-sync-report.md). The contributor must review and personally decide/sign the CLA later; the agent neither posts nor signs. Additional Ref2VA/LoRA/W4/Spark/upscale development is not a prerequisite for judging this bounded submission.

The recorded doctor result is [doctor.json](pr1-final-sync-results/doctor.json). Its exit is successful and SM70 model capability is available, while the existing profile policy still labels the GPU `untested`; this task does not promote that support tier.
