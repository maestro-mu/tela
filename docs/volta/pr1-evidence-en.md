# SM70 T2VA — frozen Tela API migration evidence

2026-12-11 JST. Fixed base `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`; measured candidate `6b3d9166bce353e1746ba210826c9a701accc5b6`, branch `pr/volta-sm70-t2va`. This document supersedes current-state claims from the previous preparation documents, whose historical manifests remain intact.

## Identities and scope

The previous accepted candidate is `1c02110bad18a7e6bd49c61b697b4c7642a7779b`, based on `78240f6`. A normal merge preserves both it and the frozen new upstream as ancestors. No rebase, force push or replacement candidate was used. The submitted difference is 106 files, +8,987/-816, seven PR-side commits. Protected SM70/Ref2VA refs stay at `38a2566ca4577f383fe3019eaaa85592d1e5df2f`.

The actual submission excludes internal preparation documents, historical experiments, credentials, private paths, media, tensors, weights and binaries. All 106 paths were inventoried and added lines scanned; no prohibited artifact or secret/private-path match was found. BSD-3-Clause dependencies stay at their explicit pinned SHAs, clean tracked trees and complete installed license notices. Main CI/release/presets and the standalone W4A4 interface match the frozen base.

Root namespace `tela`, public `include/tela/engine.h`, `tela_*`, `TELA_*`, `tela-cli`, shared `tela` and static `tela_engine` follow actual upstream definitions. `h3` model names, checkpoint keys, `H3_DATA`/upstream environment aliases and the external `kernel/h3` directory keep their meanings. No h3 API/library alias or ABI bump was invented. Static engine consumers link the build-tree archive; the installed shared-library import archive is not a separate static SDK.

## Source equivalence and changed behavior

Six original merge conflicts were resolved across CMake, doctor, codecs, embed CUDA/header and Arena test owners. All old contribution paths were compared after an explicit upstream-derived rename map, rather than trusting automatic merge results.

- 92/106 whole files match the old candidate after explicit normalization. This is not raw source-hash equality.
- Nine further normalized contribution patches match; five remaining owners were manually reviewed. Category lists, hashes and concrete explanations are in the machine-readable classification and audits.
- DensePipeline's class and family definitions match after normalization. FP32 state/A16 GEMM/head-specific Dense/TE/video/audio codecs/sampler math, tensor layouts, launch shapes and memory policy remain unchanged.
- Upstream ControlNet additions remain in modern owners exactly as supplied by the frozen base. Existing FP32 embed overloads and canonical tokenizer/schedule owners remain intact.
- The only new SM70 behavior refuses a nonempty serialized `control_latent` at the existing packed-request admission boundary. Common ControlNet options already use upstream capability validation. Tests exercise both paths and failed-set preservation of engine-owned output.

See [classification](pr1-api-migration-results/classification.json), [rename map](pr1-api-migration-results/rename-map.json), [carryforward](pr1-api-migration-results/carryforward.json) and [source/binary identities](pr1-api-migration-results/final-source-identity.json).

## Fresh build and API checks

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

Release base/head use identical CUDA12.9/GCC14 configurations and modern arches 86/89/120 plus selected120f specialization. Fresh SM70 is isolated, installed and run on V100. CPU tests have zero skips. Complete commands, exit statuses and log hashes are recorded; compile warnings and spills are compared with this new base, not with old h3 symbol counts.

C11 consumers use the new installed header and `-ltela` (shared) or `TELA_STATIC` plus build archives. Six consumers cover base-modern, candidate-modern and candidate-SM70. All 21 engine exports, ABI5, seven struct sizes/alignments and all104 member offsets match. Exact declarations/enums/callback/export macros are also source-compared. `tela_get_audio_latent` remains optional/empty on SM70; decoded stereo PCM is still produced by normal rendering. Native Windows/MSVC execution is not claimed.

Fresh host sanitizer suites are the selected8 CPU tests per revision, not a new full sanitizer matrix. Four concurrency/cache/server targets run five times per revision under TSan,40 stress executions. No leak suppression is set. Fresh SM70 host-ASan default8 tests and the real request test are separate from GPU sanitizers.

The six numerical suites complete memcheck/initcheck and racecheck/synccheck. The actual request test includes new control refusal, real sampling cancellation/retry, failed-set ownership, optional getter and free/cleanup. It runs normal/memcheck/initcheck/synccheck. The admission-only real API harness runs all four tools but invokes no model kernels; its racecheck result is not full-model race proof. Historical full-request racecheck exit9 remains interrupted. Full device leak checking is enabled for focused memcheck suites; request memcheck scope is memory access, with cleanup supported separately by fresh CLI and host LSan plus the historical repeat2 evidence.

Fresh2 mutations remove (1) packed-control refusal and (2) generator-path canonical control validation. Both compile/link successfully in isolated alternate libraries and fail the expected unchanged real API assertion. Runtime library resolution, source/test/binary hashes and baseline preservation are recorded. Original90+5 mutations retain their original revision identities.

Host warning comparison: modern: base2,candidate2,normalized records equal; asan: base61,candidate61,normalized records equal; tsan: base3,candidate3,normalized records equal. Modern strict spills remain failed even when every normalized full signature/resource record matches. Zero-warning and universal-zero-spill gates are not claimed. SM70 warning counts are preserved in warning-records.json.

## Installed CLI media and performance

Exact public CC0 toy boat, Eros INT8,640x1152,141frames,24fps,LCM8,CFG1,shift12/3,seed702026,exact knots,Dense,generated audio,no refs/LoRA. Both `--quant dit=int8` and `--quant text=int8` are explicit. Four existing model hashes were freshly verified against the old manifest. No validation build overlaps a timed render; a dedicated GPU lock serializes runs. The initial cache state was uncontrolled; the one matched recheck uses the explicit procedure below. Whole-host noise is not isolated.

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

The entire MP4 container,141 RGB24 decoded frames and all decoded PCM-f32 samples are bit-exact to `1c02110`. Every frame is nonblank, motion exists and decoded audio is finite. MP4 SHA256 `616809fb4f50028897688a4bbef116862402276e7c1415b4e20119fff2e7db92`; RGB24 SHA256 `6605f4ba14a5463067799ce5a15946313f9a63b8de012512dff7adc6af52ed28`; PCM-f32 SHA256 `258c6fec92a6c0176e14aab7288fff63f6c4d3549e2b9393e8c4a2d386124b30`. FFmpeg-decoded AAC padding and the historical raw C API PCM boundary are kept distinct.

Private review entry: mandarin `work/volta/pr1-api-migration/review/index.html`, containing full native MP4, previous/new pair,5-frame strips,native crops and decoded WAV. Static strips/crops were inspected. Full native owner audiovisual acceptance remains Pending, independently of older stock-VAE approval. Nothing has been publicly uploaded.

## Historical evidence retained

Historical manifests bind the original source, binary, test and host identities; current explicit rename normalization plus fresh affected tests bridge their applicability. TE relL2 .00012548343594/cosine .99999999257; same-input video74.13001647dB/SSIM .99998751176; audio relL2 1.1310e-6. Repeat2 covers four prior full renders,64GiB cap,12.68/12.71MiB warm writes and zero VRAM leak. These are not fresh `6b3d9166bce353e1746ba210826c9a701accc5b6` measurements. Historical old45x-second samples and the90+5 mutation proofs are likewise unchanged records.

The old WSL four-test probe had1Pass/3LSanFail per revision, the same driver-only49,785bytes/4allocations signature. It remains historical and unresolved; it is neither a current full WSL count nor Windows/MSVC proof. Official oracle/Block49 and other explicitly deferred explorations remain pending.

## Open gates and submission boundary

Final read-only upstream observation at 2026-12-11T13:26:12.716102+09:00: main `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`, 0 commits / 0 changed paths after frozen `857a995`. Virtual merge is clean. Main still matches the already integrated and validated frozen base. No additional automatic pre-submission follow-up is started; future follow-up is ordinarily during PR review. Latest-HEAD equality itself is not a posting condition.

Modern SM86/SM89/SM120 hardware execution, required same-input canonical A/B, full-model CFG1/CFG2 graph parity, official numerical goldens/locked assets, native Windows/MSVC and Nsight/SOL remain unrun. Existing strict-spill/warning failures and historical WSL LSan failures are not waived. Source approval from Unslop and the three auditors is distinct from merge approval.

The PR draft requests SM86/SM89 assistance with a link to the actual [PR235 verification precedent](https://github.com/sfumato-ai/tela/pull/235#issuecomment-7583435443). No agreement or successful modern result is implied. The user must separately decide on posting and confirm CLA rights/terms; no upstream PR, comment, signature or public-media upload has occurred. No paid GPU or new toolchain/model installation was used. This is the final pre-submission compatibility task; later follow-up is intended for PR review.
