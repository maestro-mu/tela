# BIG_CHIEF_UNSLOP — frozen namespace/API migration audit

**APPROVE the bounded migration source and retained submission shape: all 106 paths are justified, with 0 additional cuttable LOC (0.00%); merge readiness remains REQUEST_CHANGES until required missing/failing gates are resolved.**

This source verdict does not waive pre-PR gates, authorize posting, certify another agent's runtime work, or claim modern-GPU non-regression. The task permits only the frozen compatibility migration; no optimization or broad refactor was requested or performed by this auditor.

## Identity and complete coverage

- Frozen upstream: `857a995cb65c48ee4844c1ce7ee79fb9facc63ad`.
- Historical validated candidate: `1c02110bad18a7e6bd49c61b697b4c7642a7779b`, retained in ordinary merge history and backup ref.
- Reviewed candidate: `6b3d9166bce353e1746ba210826c9a701accc5b6`; merge parents are that historical candidate and frozen upstream.
- Whole tree: `8b6cce6b9647501f5bb6ae23fccfa06e53d718bc`; native tree: `7fad3cf156af81b74f253e47bbf6a7a92963f0dd`.
- Complete binary diff SHA256 against frozen upstream: `85b5a2145c06f552504e22f6879db3fbde0752d1cc864dbd1f6189b9db031f3f`.
- Submitted difference: 106 files, +8,987/-816, net +8,171; the normalized old contribution has exactly the same 106-path set.
- Mandatory pre-read: fixed CODING_STYLE first, then PERF_ENGINEERING, AGENTS and BIG_CHIEF_UNSLOP. The fixed CONTRIBUTING/PR template and release/CI naming were also read.

The complete local Git inventory was inspected, with current file hashes below. Coverage is deliberately bounded: the approved prior full source audit remains the basis for unchanged computation, while every namespace/API/build transform and every nonmechanical remainder was reviewed now. This does not relabel a historical review or measurement as a new full algorithm review.

1. Historical audit: `docs/volta/pr1-final-sync-results/audits/unslop.md`, SHA256 `fd6c7f6c0e17a9f2e361c760111d9d9a8de2b88c44d6c8d8ceabde0df423eb56`, retains the original 1c02110 identities and code/caller findings. Earlier full audit lineage is preserved there.
2. **92/106 current files equal explicitly normalized old source.** Root namespace context, explicit global namespace use, public C names/macros, custom TELA_VOLTA symbols and include/build paths were checked. This is normalized source equality, not raw source/binary hash identity. All 92 actual current blobs were inventoried and mapped to prior owning-source findings.
3. **14/106 files differ after normalization.** Both CMake owners, the public header, actual engine admission, modern sampler/pipeline, embed declarations/implementation, SM70 guard and integration test, CPU option regression, sanitizer harness and two documents were read in their current owning context. Their concrete differences are documented in `audit-simplicity.md` and `simplicity-nonmechanical.patch`.
4. The frozen base's modern ControlNet implementation and callers remain. The modern `broadcast`/`add_control_skip` leaves are retained alongside historical FP32 overloads. No full upstream file was replaced with an older owner to resolve conflicts.
5. Per-file findings from the historical source review carry forward only where normalized equality or the inspected merged owner justifies them. Fresh tests/builds/render evidence remains root-owned and separately identified.

## LOC breakdown

Categories are disjoint. Model-owned kernel files count as Production kernels; the seven explicit checkpoint/schema/config/weight owners count as Loaders. Core/engine/GPU/public-header/CMake/doctor and the runtime sanitizer harness count as Wiring. Test-only shell regression counts as Tests. Remaining model/NN/plan/app files count as Models.

| Category | Files | + | - | Net | % of + |
|---|---:|---:|---:|---:|---:|
| Production kernels | 21 | 1995 | 37 | 1958 | 22.20% |
| Models / nn / apps | 39 | 2928 | 494 | 2434 | 32.58% |
| Loaders/exporters | 7 | 354 | 257 | 97 | 3.94% |
| Wiring/core/CMake | 18 | 543 | 8 | 535 | 6.04% |
| Tests | 18 | 3028 | 20 | 3008 | 33.69% |
| Docs/CI | 3 | 139 | 0 | 139 | 1.55% |
| **Total** | **106** | **8987** | **816** | **8171** | **100.00%** |


The old submission against its old base was +8,978/-816. The new submission against 857a995 is +8,987/-816. This bounded net +9 reflects the real API regression/support clarification and removal of obsolete library-alias installation. New upstream feature implementation belongs to the frozen base. It is not a new SM70 feature or claimed performance work.

## Line-numbered structural and bug audit

No unresolved source defect was established. The following concrete migration hazards were checked or corrected; the rule references identify the reviewed failure classes, not violations claimed to remain.

| Location at reviewed head | Rule / failure class | Result and treatment | Required cut / replacement |
|---|---|---|---|
| `native/src/models/h3/pipeline_dense.cpp:95` | §1.3/§6, newly serialized unsupported feature bypass | Fixed: nonempty `control_latent` is rejected by the existing packed-request guard before sample/codec work. Ordinary options already use upstream central capability validation. | 0; keep one admission term. |
| `native/tests/volta/pipeline.cpp:117`, `:133`, `:187` | §6, actual production API and failure ownership | Real serialized-control refusal checks no block progress/output; prior result survives failed set; disabled defaults, cancel/retry/free and optional getter checks remain. Mutation/runtime execution is separate. | 0; retain semantic regressions. |
| `native/src/core/check.h:66`; `native/src/engine/registry_dense.cpp:15` | §4, root versus model-family naming | Explicit global `::tela::check` is correct; meaningful `models::h3::family()` is preserved. No namespace alias was introduced. | 0; preserve contextual rename. |
| `native/src/models/h3/tokenizer_path.cpp:15`; `codecs.cpp:181` | §1.6/§2, conflict-created duplicate ownership | One tokenizer implementation serves modern Codecs and DensePipeline. The old helper block was not duplicated from the upstream conflict side. | 0; keep canonical shared owner. |
| `native/src/models/h3/kernels/dit_embed.h:18`, `:22`; `dit_embed.cu:307` | §2/§5, losing one side of a compute/API conflict | Historical FP32 overloads and rounding defaults coexist with frozen modern ControlNet leaves and checks; old SM70 math/launch geometry is preserved after normalization. | 0; keep distinct ISA/precision leaves. |
| `native/CMakeLists.txt:40`; `native/cmake/VoltaPipeline.cmake:24` | §2/§3, isolated closure and public/export ownership | SM70-only arch guard, CUDA13 refusal and explicit closure remain. Shared/static/current CLI owners and `tela_*` export map match fixed naming. Obsolete alias copying/symlinking was removed. | 0; no shim library/API alias. |
| `native/src/models/h3/pipeline.cpp:1206`; `dit_sampler.cpp:1248`; `native/src/models/qwen3vl/qwen3vl_weights.cpp:2012` | §1.2, 1k-line smoke alarm | These existing cohesive modern owners shrink from 1,233/1,270/2,236 base lines to 1,206/1,248/2,012. Candidate adds no independent lifecycle domain there. Prior extraction keeps the private lifecycle owner intact; further splitting would exceed this compatibility task. | 0 additional cuts; retain existing extraction. |
| `native/cmake/VoltaDense.cmake:21`; `docs/SM70.md:25` | §7, third-party provenance and meaningful names | Pinned `kernel/h3` include path and BSD notices remain, while contribution-owned build knobs use TELA_VOLTA consistently. Model/schema/environment identities are not globally replaced. | 0; keep verified dependency identity. |

No new wrapper, helper layer, hidden `this` context, host GPU-model special case, arena policy, tensor layout, precision, rounding or memory lifecycle was introduced by the migration. Existing typed Slots/Ring and shared computational owners remain. All added production modules have existing explicit CMake and production callers mapped in the retained source audit; normalization preserves those references. Modern ControlNet helper callers were directly checked in `controlnet.cpp:289`, `:293` and `:311`. Same-name build-selected registry implementations remain mutually exclusive, rather than a duplicate runtime owner.

The long compatibility kernels are the historical architecture-enabling fallback, not new optimization work in this migration. Their inherited numerical/performance claims keep their original measurement identities and pending official-oracle limitations. No new standalone kernel or per-kernel speedup claim was introduced here.

## Before / after LOC target

| Item | Historical candidate | Reviewed migration | Required target |
|---|---:|---:|---|
| Submitted path count | 106 | 106 | Keep bounded source ownership. |
| Added / deleted lines, each against its fixed base | +8978/-816 | +8987/-816 | Current bounded size justified. |
| Net contribution | +8162 | +8171 | No unrelated cuts/refactor. |
| Packed-ControlNet refusal | Missing new field | One existing guard term | Retain explicit rejection. |
| Real API regression | Existing cancel/getter suite | +19 net lines | Keep new admission/ownership coverage. |
| Current public library ownership | Old h3 + tela alias | Single current tela owner | Keep new upstream convention. |
| Additional cuttable LOC | — | 0 (0.00%) | Only fix demonstrated issues. |

## Verification boundaries and open gates

The mandatory local static style pre-scan was run at the reviewed source and reported 0 dirty files across all four slices. Its informational output still lists 1 structural clone, 40 same-name helper groups and 10 seven-line copy-paste pairs; these are not misreported as zero informational duplicates. No new migration duplicate was found. `git diff --check 857a995 6b3d916` completed without findings. No builds or runtime tests were launched by this auditor.

Root owns the fresh strict style/perf gates, Release/SM70 build and install, ABI exports/layout/C11 consumers, bounded CPU/GPU/ASan/UBSan/LSan/TSan/mutation checks, spills/warnings baseline comparison, actual installed render and media/performance comparison. This report does not pre-mark their result. Old interrupted full-request racecheck exit9 is not a pass; scoped real boundary/kernel checks must retain their actual completion status.

SM86/SM89/SM120 execution, official golden/locked canonical assets, full-model CFG1/CFG2 graph, native Windows/MSVC and Nsight/SOL gaps remain unless separate completed evidence closes them. Human native-video/audio acceptance and CLA remain owner decisions. Upstream pre-PR gates are not automatically waived by a clean source audit, a Draft label or PR #235's precedent. Source APPROVE and merge REQUEST_CHANGES are intentionally distinct. No upstream post/comment/CLA/media upload occurred.

## Complete 106/106 file verdict table

`CLEAN` means no unresolved source-specific defect at this identity; it does not mark hardware/ABI/quality/portability proof passed. The evidence classes come from the full normalized classification manifest. Every hash below is current committed content, not a substituted old measurement identity. Historical per-file owning-source notes are retained only through the equality/merged-owner chain described above and updated where this migration changes them.

| File | Verdict | Evidence class | SHA256 | Concrete note |
|---|---|---|---|---|
| `README.md` | CLEAN | documentation | `37834b35deb14a2769590750f968613587664a7e79e45542ea213b9ef0e5788c` | Retains the scoped SM70 support link and all frozen upstream ControlNet documentation; no false modern support extension. |
| `THIRD_PARTY_NOTICES.txt` | CLEAN | mechanical-rename | `8912e67bb6e6a9d30bbb4e390c611842a031849a6eac25c7e34a219452363800` | Pinned BSD header scope and installed license paths; no weights bundled. |
| `docs/SM70.md` | CLEAN | documentation | `a70bf2cda6ea0273e51d474f86bd3f2cb024b07565b51b9d85c544c6fb89d74c` | Current TELA CMake/public API/library commands, unsupported ControlNet contract and unchanged public toy-boat fixture provenance. |
| `native/CMakeLists.txt` | CLEAN | build-ownership | `a67ae62049722dacd8fb84daf237692d1c4e8abcdef850314d6bd232f213f88f` | Current Tela owners plus frozen modern ControlNet sources/tests; prior SM70 early return, pinned roots and mixed-arch rejection remain. |
| `native/apps/tela/doctor.h` | CLEAN | mechanical-rename | `4da822ed6481cc46bd22d2c8fabe21e0e33a81d0198dce5bb4400b369e9ac431` | New tela/engine.h include and prior capability-aware backend reporting coexist; existing support tier unchanged. |
| `native/apps/volta/codecs.cpp` | CLEAN | mechanical-rename | `7b4bb3bf63cfc7b8b7233e44f887630d04919d29e573f3fc7bc89bea8c8b84a1` | Bounded latent/schema checks and explicit diagnostic output; device 0 diagnostic. |
| `native/apps/volta/text.cpp` | CLEAN | mechanical-rename | `4a2ebba1139cae872a4960c64097a19ec80628c6480ed2ad44897019e8bb0824` | Native token/TE diagnostic; no runtime Python dependency. |
| `native/apps/volta/trajectory.cpp` | CLEAN | mechanical-rename | `4cc61e95c2c1928e8fc67d7b5474cf86a0289f2461919abc355eebccb3b598f6` | Explicit diagnostic parameters and timing scope; no automatic fixture download. |
| `native/cmake/Volta.cmake` | CLEAN | mechanical-rename | `6b9213fd43d8368d4841491208b1a292961954623b0795c41503c7ed374bf594` | Explicit same SM70 source closure under TELA_VOLTA/TELA_TESTS; both pinned roots and all existing test targets remain. |
| `native/cmake/VoltaDense.cmake` | CLEAN | mechanical-rename | `712072d3cbd997f8660a4cb97666f1e1c12f070ffe00f3d4e249be7472f3d440` | TELA_VOLTA names retain fixed SHA/clean checks/BSD notices and the literal third-party kernel/h3 path. |
| `native/cmake/VoltaPipeline.cmake` | CLEAN | build-ownership | `6fc27cdd4b30bc924d8cc4031f7963c605af8080f25b8ccf98f79e2874cd75df` | Current tela/tela_engine/tela-cli owners and tela_* export map; obsolete old-library alias install deleted; notices retained. |
| `native/include/tela/engine.h` | CLEAN | upstream-context | `0766630491b95dd2131bc863dd69a73691c0e6f1c6f5e8585b910b399f250957` | Current fixed-base ABI5 declarations, Windows export macros and layout; PR changes only quant-label documentation. |
| `native/src/core/arena.h` | CLEAN | mechanical-rename | `1967df53bba04bd5602896a2d0a13ded8d964ea33804c9e4cc3762f97a936e0a` | Slots moved to canonical owner with overflow and atomic-allocation guards. |
| `native/src/core/check.h` | CLEAN | mechanical-rename | `9873e570dfd9860fd732949e733f4d3ae3b7f68df06bb09d5f4ea67c3c35f509` | Explicit global CUDA_CHECK target is ::tela::check; the single device-pointer ownership guard is preserved. |
| `native/src/core/ring.cpp` | CLEAN | mechanical-rename | `c156c8957507c91c8339d3fb4dc0da162c4ce4308a82c92bebb217eddcf6e270` | Optional trace events preserve upload/FIFO ownership; absent traces stay empty. |
| `native/src/core/ring.h` | CLEAN | mechanical-rename | `000be470be0b47762700a8f5a0d7aced9fbfa35c0e9e1f8c3c36b830b36c9001` | Non-owning trace spans have explicit constructor extent contract. |
| `native/src/engine/banner.cpp` | CLEAN | mechanical-rename | `2689b850aef2ed5ff1ad85fc8dbdb2b8aacbfc602d435668c25f5efbadf92dd9` | FP32/A16 label derived from profile state. |
| `native/src/engine/engine.cpp` | CLEAN | upstream-context | `545417d38f4e8b35b2003830a01b7cff438c9cb49e33778f63639cfa0cd20f44` | Frozen common ControlNet capability gate remains; contribution still adds only compiled-backend admission to quantization. |
| `native/src/engine/registry_dense.cpp` | CLEAN | mechanical-rename | `e1cc0844df5a59ff54ebac0183d8b12a1e8a7eebb0f2c06219945938c7d39e17` | Build-selected registry keeps meaningful models::h3::family and explicit unsupported operation errors. |
| `native/src/gpu/capability.cpp` | CLEAN | mechanical-rename | `7671a3f5658bf746faaf69d4bf473131cd0b6281e97aa471d62513f32feac715` | Runtime hardware plus compiled-ISA admission; no modern family removal. |
| `native/src/gpu/capability.h` | CLEAN | mechanical-rename | `959235f1f2a3e019e2862b83a8cd63a2313b2de7432981ba9a686b09a92d721f` | Typed build/capability and closed block policy; historical stage flags retained. |
| `native/src/gpu/profile.cpp` | CLEAN | mechanical-rename | `7d8c1921f69499ecfff4d8e6fbc8396d46dac1ff7e22cf76bdbccd80cf67111a` | Modern default math retained; SM70 profile rejects unsupported overrides. |
| `native/src/gpu/profile.h` | CLEAN | mechanical-rename | `deb536334b01e5cda1a143be397b2138ec2a9e7a3d2b6719caaf5ba1d4dfcea7` | Additive internal FP32-state metadata. |
| `native/src/kernels/attn/compat.h` | CLEAN | mechanical-rename | `d6f937c8bc83868ba60fb6fde41abe7820b36b8e7250f8ea12d786dd402a2ec8` | Typed views/topology/status API; explicit counts/strides and move-only component. |
| `native/src/kernels/attn/compat/component.cpp` | CLEAN | mechanical-rename | `5a5601c75a8e111399929f9b1b18c192742fd9cfebfec5f1003e3dc89fce14b9` | Host plan validates spans, aliases, device and immutable stream binding. |
| `native/src/kernels/attn/compat/component.h` | CLEAN | mechanical-rename | `45b21565b7c33e0af5767620bd7c55dbae3e5b5c6d8692c00a6a89a399530160` | Bounded component scratch and launch data; no family dimensions. |
| `native/src/kernels/attn/compat/kernel.cuh` | CLEAN | mechanical-rename | `1de063351d72c39e09eb6696b1d1625694b826b9835c09d6be5c3dc2fecc1790` | Small external BSD kernel instantiation and FP32 output contract. |
| `native/src/kernels/attn/compat/layout.h` | CLEAN | mechanical-rename | `8c13505e11c9e953587d857acec2e03c0527acc06f6c93e99c7cd1201b7eafe2` | Overflow-safe stride/span checks before launch. |
| `native/src/kernels/attn/compat/leaf.cu` | CLEAN | mechanical-rename | `788895e5a996c16616ae21d97ee6b9c56b33d5806fb3dc9768dc1c163fef0310` | Separate fast/general hot kernels; FP32 softmax/output; sanitizer/spill proof required. |
| `native/src/kernels/attn/compat/numeric.cuh` | CLEAN | mechanical-rename | `e703b9041fab835a4fdc6f9d617a093d7e58cd4b1dca8d9e9454d2d948644e07` | Canonical scale/admission helpers inside device leaf. |
| `native/src/kernels/attn/compat/prepare.cu` | CLEAN | mechanical-rename | `51822f07816d752dec3f267c13a53ec955a55de42c0f6aea4a07781fdd088edf` | Transform/narrow/restore and error flags stay distinct; empty inputs guarded. |
| `native/src/kernels/common/numeric.h` | CLEAN | mechanical-rename | `67cb30c558b74298509d7ba7e8a2dd9af18b342cd6bfe69527befbe87209c800` | Shared closed numeric policy; no model-specific literals. |
| `native/src/kernels/common/regions.h` | CLEAN | mechanical-rename | `ad28dd30fb97e1781ff05b7563a9d0d134fe5e44b5ec80a4fe2e7d3992232812` | One canonical checked alias/alignment primitive for kernel callers. |
| `native/src/kernels/linear/compat.h` | CLEAN | mechanical-rename | `a4b12101f91bd67ff64da072c204f5ee177668fd979e570b479f119218d08b79` | Bounded shape and optional timing event views. |
| `native/src/kernels/linear/compat/a16.cu` | CLEAN | mechanical-rename | `1ad636e8831d465cab764afbc3421dec05577a795503cb9886e51bfaeeda3f82` | Prepared immutable snapshot, version/device checks and chunked FP32 outputs. |
| `native/src/kernels/linear/compat/a16.h` | CLEAN | mechanical-rename | `34385d145d99aeab89032d7f9e0f134687e457702f190867212555701da2c427` | Typed plan/prepared/binding separation; explicit scratch extents. |
| `native/src/kernels/linear/compat/layout.h` | CLEAN | mechanical-rename | `21b1438303aeaf5b7889b91921983be59ae5b44fdf183a23b90cdbd664bb9f92` | Positive shapes, byte-overflow and trace-count checks. |
| `native/src/kernels/norm/f32.cu` | CLEAN | mechanical-rename | `7b0fdfa77f86bc1c6afe445760087fe45449dd012d8ec77925455591f73e4846` | Writable output/status disjoint from row/range metadata and shift/scale/dual before launch. |
| `native/src/kernels/norm/f32.h` | CLEAN | mechanical-rename | `a46c88e0dec69c08d6e53d8d1546cb494b0aa058d79485198f1738d9551ecda9` | Explicit row/modulation topology and numeric status interface. |
| `native/src/kernels/norm/norm.cu` | CLEAN | mechanical-rename | `77203db34375e6f7daab011b360a22d14fdbc6362cde02822098e5cfbaccbdeb` | Original vectorized AdaLN body retained; only upfront input guard added. |
| `native/src/models/common/checkpoint.cpp` | CLEAN | mechanical-rename | `7ce035b1264c3a4dabd2cfaeb6bab0b53ffd2219a06d2b002164f209fa629b6e` | Shared ConvRot/BF16 schema owner for actual DiT and TE callers. |
| `native/src/models/common/checkpoint.h` | CLEAN | mechanical-rename | `8266aef36d6785241be28393b245d8e9275bd1e91e4a0c9401ac771d45f2095f` | One narrow checkpoint-format query API. |
| `native/src/models/h3/audio_vae.h` | CLEAN | mechanical-rename | `4648b37a971f8c5d626ed8d31cb8696969c638fc5046d4fcb04ff0d9fe7cb863` | Adds model-owned decoder schema validation entry. |
| `native/src/models/h3/audio_vae_weights.cpp` | CLEAN | mechanical-rename | `bc28515b7c8c4069889ca63501bb72ffa62fd24f97009223ea72525436fc9c87` | Single decoder visitor shares schema/load order; modern loader traversal retained. |
| `native/src/models/h3/checkpoint.cpp` | CLEAN | mechanical-rename | `5f2d4034190ede56e650107b506729fcfc31c9e1efd5d329b11fbd34e9218798` | H3-only BF16-rounding contract for AdaLN bias. |
| `native/src/models/h3/checkpoint.h` | CLEAN | mechanical-rename | `5f278700ba4147bcf4e3f3f0b241164bca584dc6067b9791fe7998f2c6ec2b1a` | Family-owned bias conversion declaration. |
| `native/src/models/h3/codecs.cpp` | CLEAN | mechanical-rename | `9a64a66df6e5a5fd888fa0c45915e791edfe18d397cacb0edf1316e8347d3caa` | One tokenizer-path owner remains extracted; no conflict-created duplicate; FP16 label and modern codecs preserved. |
| `native/src/models/h3/dense.cpp` | CLEAN | mechanical-rename | `d2b523629c14a56f239af19d353ef82ae763e23a67f22489484d05dacdfb719d` | Shared workspace leases, immutable graph bindings and sticky status. |
| `native/src/models/h3/dense.h` | CLEAN | mechanical-rename | `d6d7faf2e44e27c8a0d001e0d67b8a4ddb84cd9caba9760d5d9a9c1edf89665b` | Explicit source/version/generation and move-only block ownership. |
| `native/src/models/h3/dit_sampler.cpp` | CLEAN | upstream-context | `8941bda57cc1b24577b5a220c3d36a36f55d66067e55c1fb0fc9851de982cf09` | Frozen modern ControlNet scratch/residency/progress retained; contribution only removes duplicate Slots class. |
| `native/src/models/h3/kernels/dit_embed.cu` | CLEAN | upstream-context | `3166d16c0b079fc57fbc34f1d5fccf25114a39b4b82a7d14270a3e47570f4259` | Inherited FP32 overload/math/launch/rounding remain; frozen upstream broadcast/control-skip leaves and checks also retained. |
| `native/src/models/h3/kernels/dit_embed.h` | CLEAN | upstream-context | `83661ff4754763a80b0a55390527d73f02325951ff0f36860ff1f818cc27bb6c` | Current root namespace; FP32 overloads and legacy defaults coexist with frozen ControlNet declarations. |
| `native/src/models/h3/kernels/video_vae_kernels.h` | CLEAN | mechanical-rename | `906c3ac728ae5fee0d3c745a47caea68ae9b79e898b0323e2e336d145b1a81c8` | Explicit native FP16 decoder operation interfaces. |
| `native/src/models/h3/kernels/video_vae_patch.cu` | CLEAN | mechanical-rename | `a1d4d477269d07cdad3bebc2ac36096e2b1ff046c546186257aaef17d25723bf` | FP16 path plus alias/bounds checks; modern quantized instantiation retained. |
| `native/src/models/h3/options.cpp` | CLEAN | mechanical-rename | `fc9b4fe5a6b44092ef57b3c2a5ff4457e3d873fc7438a592fc2467072613ccc3` | One schedule owner and precision extraction retained; upstream latent-upscaler parser, stop/resume admission and logging signatures intact. |
| `native/src/models/h3/options.h` | CLEAN | mechanical-rename | `c6ba44db724c46805c017e5e91cf5c4ac713c6e9d79c5cd16d15892cd6d1045d` | Conflict resolved by retaining both shared schedule declaration and upstream upscaler parser/types, with explicit decoder precision state unchanged. |
| `native/src/models/h3/options_precision.cpp` | CLEAN | mechanical-rename | `b47f3aaf3871f940795c57092e8c50cb18e746baede99af1d40f8f7d01843d57` | Modern precision discovery moved intact into independent owner. |
| `native/src/models/h3/pipeline.cpp` | CLEAN | upstream-context | `c0917d2e3dfcdf23280c6eded92ac29f62883eb585c509018fc9b96718e7299d` | Preserves frozen modern ControlNet lifecycle and historical schedule extraction/FP16 guard; cohesive upstream owner shrinks 27 lines. |
| `native/src/models/h3/pipeline_dense.cpp` | CLEAN | admission-only | `33ec126ba01844e0aa2870ab5635eb6c5d329dcbe6ae421739e1da4b518f78a7` | Single existing check_request guard now rejects nonempty control_latent; all valid-request computation/lifetime is normalized-old identical. |
| `native/src/models/h3/prompt_encode.cpp` | CLEAN | mechanical-rename | `c4fc4644475545f166d64ec23c911785012648b7655fe8bb065a467be23936c3` | Encoder-dependent format overloads separated without duplicate implementation. |
| `native/src/models/h3/prompt_format.cpp` | CLEAN | mechanical-rename | `d5a393b15b6de984a8f3be913b14d0d44de0b1cf32928f4bb2e9fab37861731a` | Tokenizer-only formatting remains in the common source closure. |
| `native/src/models/h3/stages.h` | CLEAN | mechanical-rename | `ef0f89e082c16c141de1899e49feae11d041433bc68d424f5fcf1c1c361a60a8` | Prior tokenizer declaration plus upstream canvas-audio, locked-latent and resume settings retained. |
| `native/src/models/h3/tokenizer_path.cpp` | CLEAN | mechanical-rename | `0dce11eb16ae9d8c3820a277eb71adfaae86e9649957b79d0be7c49c9df92af7` | Single actual tokenizer search owner for modern Codecs and native Dense; TELA_ASSETS_DIR and UTF8 ordering preserved. |
| `native/src/models/h3/trajectory.cpp` | CLEAN | mechanical-rename | `83065165d52db98cd61c5286d8d1e051ad60f9ee42d1e17c2daa7e8c33d0ee70` | Typed input extents, residency/stream validation and RAII run lifetime. |
| `native/src/models/h3/trajectory.h` | CLEAN | mechanical-rename | `74fa30b6d6fd7bd179596d5e548a2c77c3c405f143bb1ce56e9e70aae56bf97b` | Model-owned trajectory options/results; diagnostic overload distinguished. |
| `native/src/models/h3/video_vae.cpp` | CLEAN | mechanical-rename | `76e25aab8462f8ae2184a0aa9e75e77e43189be1f859f792c1add946193dfbee` | Modern tiling/L2/default overlap retained through extracted plan. |
| `native/src/models/h3/video_vae.h` | CLEAN | mechanical-rename | `c02df8aafc2a252905ccf46d4804978304e8ac051567c1e9ed3ed59c6cbb1532` | Internal additive FP16 precision enum; modern decoder rejects it. |
| `native/src/models/h3/video_vae_blend.cpp` | CLEAN | mechanical-rename | `27f3013d9154a3f1ff08093e2b01c4486e11d193d01d5b4e986582892f982119` | One canonical spatial blend implementation for both decoders. |
| `native/src/models/h3/video_vae_fp16.cpp` | CLEAN | mechanical-rename | `e0f01682bf85c75eb370e82232ace25d9a744a6101d165574c89ddf501bef332` | Bounded full decoder, stage-scoped weights, finite-before-clamp checks. |
| `native/src/models/h3/video_vae_fp16.h` | CLEAN | mechanical-rename | `ae44a8c95cd2179b94516634124e9c6e6d1bbfed8f68fb6cbf69fe2a8a4c40c2` | Move-disabled state owner and explicit device/budget API. |
| `native/src/models/h3/video_vae_plan.h` | CLEAN | mechanical-rename | `dfc12f0329ebde7680953b952d44f3eb2bb1788f22d23fe1a13571418a6e5ed5` | Pure tiling/frame plan reused; native shape cap separate from modern policy. |
| `native/src/models/qwen3vl/f32.cpp` | CLEAN | mechanical-rename | `2e889fd531824e20406c466b6ea29c70cf17d557ed231c09a8490677b784da0a` | LM-only loader and bounded TE; release/reload, stream and vocabulary guards. |
| `native/src/models/qwen3vl/f32.h` | CLEAN | mechanical-rename | `437eecfb8c051b8e4d93ef4c1b271b549b009d2afd92041198ee1d20ac992715` | Private implementation resource ownership; no new virtual hot-path API. |
| `native/src/models/qwen3vl/qwen3vl.h` | CLEAN | mechanical-rename | `9c46346a326865b6e0d7f8253378143793b2c32878aa59803af123e381670c43` | Shared configuration/prefix declaration extracted for second caller. |
| `native/src/models/qwen3vl/qwen3vl_config.cpp` | CLEAN | mechanical-rename | `5905e57b3332da5a8bd56a6f25fc1a1276e7c803ddbd21c1ed6964f01ce94a9a` | Checkpoint-driven current configuration body extracted intact. |
| `native/src/models/qwen3vl/qwen3vl_weights.cpp` | CLEAN | mechanical-rename | `66cb60ecb8ab01e3ebc03102374d8d64d28fc8bf5ffe8b1ccc3a39ba342efb0e` | Duplicate configuration owner deleted; existing weight loader remains. |
| `native/src/nn/bounds.cpp` | CLEAN | mechanical-rename | `a21c572797e955a08bbedf7daa976cba8ef58207aa2be60c020c97d06cf4a8d6` | Existing bounds error functions isolated from modern numeric implementation. |
| `native/src/nn/f32/linear.cpp` | CLEAN | mechanical-rename | `90979512dbb6365c8beca85242950c83aa1c44742a2f80687e4a96cbb1dd2abf` | One production forward for input types; measured scratch and status accumulation. |
| `native/src/nn/f32/linear.h` | CLEAN | mechanical-rename | `69a191e47bd2333f9b6b4595c287849a461f3c6d7ce44de7da24a5f021e701d9` | Explicit execution binding/status with plain weight/shape state. |
| `native/src/nn/f32/mlp.cpp` | CLEAN | mechanical-rename | `063c2169b9f9b6280087145be54250bb09e902e7bdfd627ee040b3f97851bdca` | Chunked AdaNorm/MLP/gate forward with scoped scratch lifetime. |
| `native/src/nn/f32/mlp.h` | CLEAN | mechanical-rename | `dd075bb9f28ea12de2b9c8a70915da890cc61e63f9a86fa66ede277715dfe8a5` | Plain two-projection MLP definition, no speculative hierarchy. |
| `native/src/nn/f32/norm.cpp` | CLEAN | mechanical-rename | `a60f31802a142189264fef0b7c9d281f997fac9d6db7bd2c4312b150267dedda` | Typed shape validation and canonical norm/gate kernel calls. |
| `native/src/nn/f32/norm.h` | CLEAN | mechanical-rename | `e6a258bdf202c308e509746696886af23f2f5bc3ac93d4643fa8c229a3793397` | Plain typed modulation/row map boundary. |
| `native/src/nn/norm.cpp` | CLEAN | mechanical-rename | `dee6928cecb39186d44b63f7609199e45ea61a6cfc1ed8f061d20ee8b5c70f46` | Duplicated layer methods removed; unrelated primitive bodies retained. |
| `native/src/nn/norm_layer.cpp` | CLEAN | mechanical-rename | `fdc7ea786dd12a89ed92fbaf0cbce7eae249301c65a6fdcde4b095de217b4d0f` | Same canonical norm layer implementations compiled by both closures. |
| `native/src/plan/make.cpp` | CLEAN | mechanical-rename | `01e156f42a27463025704d46b028ce37b31b002ece3e5a5e16151c846cd1c62e` | Option parsing removed from CUDA/model plan construction owner. |
| `native/src/plan/options.cpp` | CLEAN | mechanical-rename | `3931443319043d920302e85d2ad11985347d5be06d1394d00f352aa1dec98672` | Latest upstream parser including cuda-graph and swiglu-quant retained. |
| `native/tests/cpu/core_arena.cpp` | CLEAN | mechanical-rename | `a3a8ef1ae21c172b2361e6c4ec3183e48457e4969fe0499a16934889f46a12c9` | Real Slots fault/overflow test; allocation failure leaves zero state. |
| `native/tests/cpu/engine_options.cpp` | CLEAN | upstream-context | `aff852ea139d4b4dfe565824a7df8b7cc6989fc5c97a0ec0693cfb52c80ca0c8` | Keeps historical FP16 parser/modern rejection checks plus new upstream cache path and namespace-shadow correction. |
| `native/tests/cpu/gpu_pick.cpp` | CLEAN | mechanical-rename | `77ae02f6f76ffd7e624b5888e0c5964256fd41f181190aa38eae41802576a997` | Synthetic build facts separate policy tests from actual binary ISA coverage. |
| `native/tests/fixtures/volta_t2va.txt` | CLEAN | mechanical-rename | `c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5` | 424-byte verbatim existing CC0 boat; SHA256 checked against prior PROMPT; no media/reference. |
| `native/tests/volta/a16.cpp` | CLEAN | mechanical-rename | `a6d508ea5ccd2d02fd8238a109c37fed0344ca75a3641776eca9d1a69ecbe4f4` | Real GEMM FP64 oracle, dynamic range, graph/status and recovery cases. |
| `native/tests/volta/component.cpp` | CLEAN | mechanical-rename | `d9dfd48f9e0d57fd817c9c26d0276aed4c4e525a086812d5c5b4ebdee40d0518` | Line 81 allocates exactly the output span declared at line 182; removes the fixture-only two-thirds padding previously copied to the host. |
| `native/tests/volta/component_oracle.h` | CLEAN | mechanical-rename | `8479bcd606424688bfaf1b70b12be362dd553e5c6e636ba36b2e6e9c2716d659` | FP64 transform/softmax oracle is test-only and per-row/head bounded. |
| `native/tests/volta/contract.cpp` | CLEAN | mechanical-rename | `fb0e926783ab1af5e7e66dbe8423f374d2996a55682c2a17b8b0e16c289098b5` | Adds real prelaunch regressions for output/metadata and status/input alias classes. |
| `native/tests/volta/integration.cpp` | CLEAN | mechanical-rename | `03e512d0d187bf9323b963d1483ed8ae731f037f107e7fab57a706b29dd4ad01` | Real DiT block/Ring sequence, sticky status, graph and exception recovery. |
| `native/tests/volta/integration_oracle.h` | CLEAN | mechanical-rename | `1fbf54a2b818b09da4ff04b951ba77450d8c56d5472b534c7875f8249e7468b1` | Independent test-only full-row/column/key reference. |
| `native/tests/volta/pipeline.cpp` | CLEAN | regression | `10cd22edddc597ed3309a7ec8c4cb53446c87cd511d6ff06abde7df94fdfd50a` | Real C API control refusal, prior output ownership after failed set, and retained cancel/retry/free/empty-getter/decoded checks. |
| `native/tests/volta/text.cpp` | CLEAN | mechanical-rename | `b2a9324b7d1a89ebc955f6eca48a631d0cde499b601a1b1e47586f4445195269` | Two-layer real production TE versus independent FP64 all-output oracle. |
| `native/tests/volta/trajectory.cpp` | CLEAN | mechanical-rename | `32b409b459f2d1238a00bf9a94011b4dbbf69798dac14486daeedbcd308a4f14` | Full-width projection/head oracle, scheduler and sticky finite flags. |
| `native/tests/volta/trajectory_api.cpp` | CLEAN | mechanical-rename | `1df44fbf8accf746272d2bc268221437b18970d2262e4807ee921a8349a9cb19` | Full production trajectory graph/stream/cancel/retry and release checks. |
| `native/tests/volta/trajectory_repeat.cpp` | CLEAN | mechanical-rename | `0f60214acddebead6052411d902765a66a040a261e4d447ea8fa34b9ff821391` | Complete repeated graph/stream latent equality and allocation-release assertions. |
| `native/tests/volta/video_ops.cpp` | CLEAN | mechanical-rename | `71fd9419d9894a709b9309887fde73f9bc5170af39d4656507374fdb5f6824e0` | Real FP16 decoder operations vs FP64 plus bounds/alias rejection. |
| `native/tests/volta/video_plan.cpp` | CLEAN | mechanical-rename | `cc53db59bd7414d8976c8a03f530580433bf6684622c79e87f11352f3833c782` | Real schema/temporal/tiling plan; native limits do not change modern still plan. |
| `scripts/racecheck.sh` | CLEAN | upstream-context | `9e2d6cd6025e8e2c0bc97c8ee0774b42e77b81d3a73030bae8f7c0f83dfb0e29` | Frozen modern ControlNet target retained; explicit six-binary SM70 suite and missing-binary failure preserved; TELA_TESTS diagnostic. |
| `scripts/test_racecheck.py` | CLEAN | mechanical-rename | `20f7c7d99fdca2e007ad26283b0eaf0c91e59909a40a5c165b32a389826a097d` | Actual shell completeness regression remains normalized-old identical; no GPU sanitizer or fresh runtime pass is impersonated. |

